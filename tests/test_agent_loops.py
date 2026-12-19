"""Both agent loops and the explanation call, with fake Claude and Gemini clients. No API key needed."""

from types import SimpleNamespace

import pytest
from google.genai import errors as gerrors
from google.genai import types as gtypes

from agent import create_agent, get_provider, has_api_key, model_name
from agent.agent import FraudAgent, claude_complete
from agent.explain import EXPLAIN_SYSTEM, build_case, explain_with_llm
from agent.gemini_agent import GeminiFraudAgent, gemini_complete, gemini_tools
from agent.providers import friendly_error

SQL = {"query": "SELECT COUNT(*) AS n FROM transactions WHERE flagged = 1", "purpose": "count flags"}


# ---------- Claude
class FakeClaude:
    def __init__(self, responses):
        self.responses = iter(responses)
        self.calls = []
        self.beta = SimpleNamespace(messages=SimpleNamespace(create=self._create))
        self.messages = SimpleNamespace(create=self._create)

    def _create(self, **kwargs):
        self.calls.append({**kwargs, "messages": list(kwargs["messages"])})
        return next(self.responses)


def _tool(name, args, call_id):
    return SimpleNamespace(type="tool_use", id=call_id, name=name, input=args)


def _text(text):
    return SimpleNamespace(type="text", text=text)


def _resp(content, stop):
    return SimpleNamespace(content=content, stop_reason=stop, usage=SimpleNamespace(input_tokens=10, output_tokens=5))


def test_claude_loop_runs_sql_then_answers(data):
    fake = FakeClaude([
        _resp([_tool("run_sql", SQL, "t1")], "tool_use"),
        _resp([_tool("run_sql", {"query": "DELETE FROM transactions"}, "t2")], "tool_use"),
        _resp([_text(f"{len(data.flagged)} payments were flagged.")], "end_turn"),
    ])
    agent = FraudAgent(data, client=fake)
    result = agent.ask("How many flags?")
    assert result.answer == f"{len(data.flagged)} payments were flagged."
    assert result.tool_calls == ["run_sql", "run_sql"] and result.turns == 3
    first = fake.calls[1]["messages"][-1]["content"][0]
    assert not first["is_error"] and str(len(data.flagged)) in first["content"]
    refused = fake.calls[2]["messages"][-1]["content"][0]
    assert refused["is_error"]  # the write was refused and the model was told
    assert fake.calls[0]["model"] == "claude-opus-5-5" and f"{data.threshold:.2f}" in fake.calls[0]["system"]


def test_claude_step_limit_leaves_valid_history(data):
    fake = FakeClaude([_resp([_tool("run_sql", SQL, f"t{i}")], "tool_use") for i in range(2)])
    agent = FraudAgent(data, client=fake, max_turns=2)
    assert "step limit" in agent.ask("loop").answer
    assert agent.messages[-1]["role"] == "assistant"


def test_claude_complete_for_explanations(data):
    fake = FakeClaude([_resp([_text("**Verdict:** likely fraud")], "end_turn")])
    case = build_case(data, data.flagged.iloc[0]["txn_id"])
    note = explain_with_llm(case, lambda system, user: claude_complete(system, user, client=fake))
    assert note.startswith("**Verdict:**")
    assert fake.calls[0]["system"] == EXPLAIN_SYSTEM and case["txn_id"] in fake.calls[0]["messages"][0]["content"]


# ---------- Gemini
class FakeGemini:
    def __init__(self, responses):
        self.responses = iter(responses)
        self.calls = []
        self.models = SimpleNamespace(generate_content=self._generate)

    def _generate(self, *, model, contents, config):
        self.calls.append({"model": model, "contents": list(contents), "config": config})
        item = next(self.responses)
        if isinstance(item, Exception):
            raise item
        return item


def _gresp(parts, finish="STOP"):
    return gtypes.GenerateContentResponse(
        candidates=[gtypes.Candidate(content=gtypes.Content(role="model", parts=parts), finish_reason=finish)],
        usage_metadata=gtypes.GenerateContentResponseUsageMetadata(
            prompt_token_count=10, candidates_token_count=5, thoughts_token_count=2))


def _gcall(name, args, call_id):
    return gtypes.Part(function_call=gtypes.FunctionCall(id=call_id, name=name, args=args))


def _busy():
    return gerrors.ServerError(503, {"error": {"code": 503, "message": "high demand", "status": "UNAVAILABLE"}})


def test_gemini_tools_match_claude_tools():
    decls = gemini_tools()[0].function_declarations
    assert [d.name for d in decls] == ["run_sql", "get_transaction", "merchant_spikes"]
    assert "additionalProperties" not in str([d.parameters_json_schema for d in decls])


def test_gemini_loop_uses_tools_then_answers(data):
    txn = data.flagged.iloc[0]["txn_id"]
    fake = FakeGemini([
        _gresp([_gcall("get_transaction", {"txn_id": txn}, "c1"),
                _gcall("merchant_spikes", {"start_date": "2026-11-24", "end_date": "2026-11-30"}, "c2")]),
        _gresp([gtypes.Part(text="thinking", thought=True), gtypes.Part(text="Here is why.")]),
    ])
    result = GeminiFraudAgent(data, client=fake, model="gemini-test").ask("Why was it flagged?")
    assert result.answer == "Here is why." and result.txn_ids == [txn]
    parts = fake.calls[1]["contents"][-1].parts
    assert txn in parts[0].function_response.response["output"]
    assert "fm" in parts[1].function_response.response["output"]  # the planted fake merchant
    assert result.output_tokens == 14


def test_gemini_retries_then_falls_back(data):
    sleeps = []
    fake = FakeGemini([_busy(), _busy(), _busy(), _gresp([gtypes.Part(text="ok")])])
    agent = GeminiFraudAgent(data, client=fake, model="main", fallback_model="lite", max_attempts=3, sleep=sleeps.append)
    result = agent.ask("q")
    assert result.model == "lite" and len(sleeps) == 2 and sleeps[1] > sleeps[0]
    assert [c["model"] for c in fake.calls] == ["main", "main", "main", "lite"]


def test_gemini_failure_rewinds_history(data):
    fake = FakeGemini([_gresp([gtypes.Part(text="first")])] + [_busy()] * 6)
    agent = GeminiFraudAgent(data, client=fake, model="main", fallback_model="lite", sleep=lambda s: None)
    agent.ask("one")
    with pytest.raises(gerrors.ServerError):
        agent.ask("two")
    assert [c.role for c in agent.contents] == ["user", "model"]


def test_gemini_blocked_response(data):
    result = GeminiFraudAgent(data, client=FakeGemini([_gresp([gtypes.Part(text="")], "SAFETY")])).ask("x")
    assert result.answer.startswith("Sorry")


def test_gemini_complete(data):
    fake = FakeGemini([_busy(), _gresp([gtypes.Part(text="**Verdict:** suspicious")])])
    assert gemini_complete("sys", "case", client=fake, model="m", sleep=lambda s: None) == "**Verdict:** suspicious"


# ---------- providers
def test_provider_switch(monkeypatch, data):
    monkeypatch.delenv("LLM_PROVIDER", raising=False)
    monkeypatch.delenv("GEMINI_MODEL", raising=False)
    monkeypatch.setenv("GEMINI_API_KEY", "test-key")
    assert get_provider() == "gemini" and has_api_key() and model_name() == "gemini-3.8-flash"
    assert isinstance(create_agent(data), GeminiFraudAgent)
    monkeypatch.setenv("LLM_PROVIDER", "claude")
    monkeypatch.setenv("ANTHROPIC_API_KEY", "test-key")
    assert isinstance(create_agent(data), FraudAgent)
    monkeypatch.setenv("GEMINI_API_KEY", "AIza...")  # the .env.example placeholder is not a key
    monkeypatch.setenv("LLM_PROVIDER", "gemini")
    assert not has_api_key()
    monkeypatch.setenv("LLM_PROVIDER", "openai")
    with pytest.raises(ValueError):
        get_provider()


def test_friendly_errors():
    assert "busy" in friendly_error(_busy())
    assert "went wrong" in friendly_error(ValueError("boom"))
