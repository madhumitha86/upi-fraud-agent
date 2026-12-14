"""The agent loop with Claude: the model picks a tool, we run it, and repeat until it answers."""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from typing import Callable

from .prompts import system_prompt
from .tools import TOOLS, QueryRecord, ToolExecutor

DEFAULT_MODEL = "claude-opus-5-5"
# If the model's safety checks decline a request, the API retries it on a fallback model in the same call.
FALLBACK_BETA = "server-side-fallback-2026-07-01"


@dataclass
class AgentResult:
    answer: str
    queries: list[QueryRecord] = field(default_factory=list)
    txn_ids: list[str] = field(default_factory=list)
    tool_calls: list[str] = field(default_factory=list)
    stop_reason: str = ""
    model: str = ""
    turns: int = 0
    input_tokens: int = 0
    output_tokens: int = 0


class FraudAgent:
    def __init__(self, data, client=None, model: str | None = None, effort: str | None = None, max_turns: int = 10):
        if client is None:
            import anthropic

            client = anthropic.Anthropic()  # reads ANTHROPIC_API_KEY
        self.data = data
        self.client = client
        self.model = model or os.getenv("CLAUDE_MODEL", DEFAULT_MODEL)
        self.effort = effort or os.getenv("CLAUDE_EFFORT", "medium")
        self.max_turns = max_turns
        self.system = system_prompt(data.threshold)
        self.messages: list[dict] = []  # the conversation so far, so follow-up questions work

    def reset(self) -> None:
        self.messages = []

    def ask(self, question: str, on_step: Callable[[str, dict], None] | None = None) -> AgentResult:
        executor = ToolExecutor(self.data)
        result = AgentResult(answer="", model=self.model)
        self.messages.append({"role": "user", "content": question})

        for turn in range(1, self.max_turns + 1):
            response = self.client.beta.messages.create(
                model=self.model,
                max_tokens=16000,
                system=self.system,
                tools=TOOLS,
                messages=self.messages,
                thinking={"type": "adaptive"},
                output_config={"effort": self.effort},
                cache_control={"type": "ephemeral"},
                betas=[FALLBACK_BETA],
                fallbacks="default",
            )
            result.turns = turn
            result.input_tokens += response.usage.input_tokens
            result.output_tokens += response.usage.output_tokens
            result.stop_reason = response.stop_reason or ""
            self.messages.append({"role": "assistant", "content": response.content})

            if response.stop_reason == "pause_turn":
                continue
            if response.stop_reason == "refusal":
                result.answer = "Sorry, I can't help with that request."
                break
            calls = [b for b in response.content if b.type == "tool_use"]
            if not calls:
                result.answer = "\n".join(b.text for b in response.content if b.type == "text").strip()
                if response.stop_reason == "max_tokens":
                    result.answer += "\n\n(The answer was cut off at the length limit.)"
                break
            tool_results = []
            for call in calls:
                result.tool_calls.append(call.name)
                if on_step:
                    on_step("tool_call", {"name": call.name, "input": call.input})
                output, is_error = executor.run(call.name, call.input)
                if on_step:
                    on_step("tool_result", {"name": call.name, "output": output, "is_error": is_error})
                tool_results.append({"type": "tool_result", "tool_use_id": call.id, "content": output, "is_error": is_error})
            self.messages.append({"role": "user", "content": tool_results})
        else:
            result.answer = "I couldn't finish within the step limit. Try a narrower question."
            if self.messages and self.messages[-1]["role"] == "user":
                self.messages.append({"role": "assistant", "content": result.answer})

        result.queries = executor.queries
        result.txn_ids = executor.txn_ids
        return result


def claude_complete(system: str, user: str, client=None, model: str | None = None) -> str:
    """One-shot call used for the per-flag explanations."""
    if client is None:
        import anthropic

        client = anthropic.Anthropic()
    response = client.messages.create(
        model=model or os.getenv("CLAUDE_MODEL", DEFAULT_MODEL),
        max_tokens=2000,
        system=system,
        messages=[{"role": "user", "content": user}],
        output_config={"effort": "low"},
    )
    return "\n".join(b.text for b in response.content if b.type == "text")
