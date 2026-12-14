"""The same agent loop with Google Gemini (the default provider: free key at aistudio.google.com)."""

from __future__ import annotations

import copy
import os
import random
import time
from typing import Callable

from google import genai
from google.genai import errors, types

from .agent import AgentResult
from .prompts import system_prompt
from .tools import TOOLS, ToolExecutor

DEFAULT_GEMINI_MODEL = "gemini-3.8-flash"
# Lighter model to try when the main one stays busy. GEMINI_FALLBACK_MODEL=none turns it off.
DEFAULT_FALLBACK_MODEL = "gemini-3.5-flash-lite"
RETRYABLE_CODES = {429, 500, 502, 503, 504}
THINKING_LEVELS = {"low": "LOW", "medium": "MEDIUM", "high": "HIGH"}
BLOCKED = {"SAFETY", "PROHIBITED_CONTENT", "BLOCKLIST", "SPII", "RECITATION"}


def gemini_tools() -> list[types.Tool]:
    """Turn the Anthropic-style tool definitions into Gemini function declarations."""
    declarations = []
    for tool in TOOLS:
        schema = copy.deepcopy(tool["input_schema"])
        schema.pop("additionalProperties", None)
        declarations.append(types.FunctionDeclaration(
            name=tool["name"], description=tool["description"], parameters_json_schema=schema))
    return [types.Tool(function_declarations=declarations)]


class _Retrying:
    """Retry busy / rate-limit errors with backoff, then try the fallback model."""

    def __init__(self, client, model, fallback_model, max_attempts, base_delay, sleep):
        self.client, self.model = client, model
        fallback = fallback_model if fallback_model is not None else os.getenv("GEMINI_FALLBACK_MODEL", DEFAULT_FALLBACK_MODEL)
        self.fallback_model = None if fallback.strip().lower() in ("", "none", model) else fallback.strip()
        self.max_attempts = max_attempts or int(os.getenv("GEMINI_MAX_ATTEMPTS", "3"))
        self.base_delay, self.sleep = base_delay, sleep

    def generate(self, contents, config, result: AgentResult | None = None, on_step=None):
        current = result.model if result else self.model
        models = [current] + ([self.fallback_model] if self.fallback_model and self.fallback_model != current else [])
        last_error: Exception | None = None
        for model in models:
            if model != current:
                if on_step:
                    on_step("fallback", {"from": current, "to": model, "error": str(last_error)})
                if result:
                    result.model = model
            for attempt in range(self.max_attempts):
                try:
                    return self.client.models.generate_content(model=model, contents=contents, config=config)
                except errors.APIError as exc:
                    if exc.code not in RETRYABLE_CODES:
                        raise
                    last_error = exc
                    if attempt < self.max_attempts - 1:
                        delay = self.base_delay * 2**attempt + random.uniform(0, self.base_delay / 2)
                        if on_step:
                            on_step("retry", {"model": model, "attempt": attempt + 1, "delay": delay, "code": exc.code})
                        self.sleep(delay)
        raise last_error


class GeminiFraudAgent:
    def __init__(self, data, client=None, model: str | None = None, effort: str | None = None, max_turns: int = 10,
                 fallback_model: str | None = None, max_attempts: int | None = None, base_delay: float = 2.0,
                 sleep: Callable[[float], None] = time.sleep):
        self.data = data
        self.client = client or genai.Client()  # reads GEMINI_API_KEY (or GOOGLE_API_KEY)
        self.model = model or os.getenv("GEMINI_MODEL", DEFAULT_GEMINI_MODEL)
        self.retry = _Retrying(self.client, self.model, fallback_model, max_attempts, base_delay, sleep)
        self.effort = (effort or os.getenv("GEMINI_EFFORT") or "medium").lower()
        self.max_turns = max_turns
        self.config = types.GenerateContentConfig(
            system_instruction=system_prompt(data.threshold),
            tools=gemini_tools(),
            automatic_function_calling=types.AutomaticFunctionCallingConfig(disable=True),
            thinking_config=types.ThinkingConfig(thinking_level=THINKING_LEVELS.get(self.effort, "MEDIUM")),
            max_output_tokens=16000,
        )
        self.contents: list[types.Content] = []

    def reset(self) -> None:
        self.contents = []

    def ask(self, question: str, on_step: Callable[[str, dict], None] | None = None) -> AgentResult:
        executor = ToolExecutor(self.data)
        result = AgentResult(answer="", model=self.model)
        self.contents.append(types.Content(role="user", parts=[types.Part.from_text(text=question)]))
        for turn in range(1, self.max_turns + 1):
            try:
                response = self.retry.generate(self.contents, self.config, result, on_step)
            except Exception:
                self._rewind_to_last_answer()  # keep the conversation valid for the next question
                raise
            result.turns = turn
            usage = response.usage_metadata
            if usage:
                result.input_tokens += usage.prompt_token_count or 0
                result.output_tokens += (usage.candidates_token_count or 0) + (usage.thoughts_token_count or 0)
            candidate = response.candidates[0] if response.candidates else None
            finish = _finish_name(candidate)
            result.stop_reason = finish
            if candidate is None or candidate.content is None or finish in BLOCKED:
                result.answer = "Sorry, I can't help with that request."
                break
            self.contents.append(candidate.content)  # keeps Gemini's thought signatures
            calls = response.function_calls or []
            if not calls:
                parts = candidate.content.parts or []
                result.answer = "\n".join(p.text for p in parts if p.text and not p.thought).strip()
                if finish == "MAX_TOKENS":
                    result.answer += "\n\n(The answer was cut off at the length limit.)"
                break
            parts = []
            for call in calls:
                args = dict(call.args or {})
                result.tool_calls.append(call.name)
                if on_step:
                    on_step("tool_call", {"name": call.name, "input": args})
                output, is_error = executor.run(call.name, args)
                if on_step:
                    on_step("tool_result", {"name": call.name, "output": output, "is_error": is_error})
                parts.append(types.Part.from_function_response(
                    name=call.name, id=call.id, response={"error" if is_error else "output": output}))
            self.contents.append(types.Content(role="user", parts=parts))
        else:
            result.answer = "I couldn't finish within the step limit. Try a narrower question."
            if self.contents and self.contents[-1].role == "user":
                self.contents.append(types.Content(role="model", parts=[types.Part.from_text(text=result.answer)]))
        result.queries = executor.queries
        result.txn_ids = executor.txn_ids
        return result

    def _rewind_to_last_answer(self) -> None:
        while self.contents:
            last = self.contents.pop()
            if last.role == "user" and last.parts and last.parts[0].text is not None:
                break


def gemini_complete(system: str, user: str, client=None, model: str | None = None, sleep=time.sleep) -> str:
    """One-shot call used for the per-flag explanations, with the same retries and fallback."""
    client = client or genai.Client()
    model = model or os.getenv("GEMINI_MODEL", DEFAULT_GEMINI_MODEL)
    config = types.GenerateContentConfig(
        system_instruction=system, max_output_tokens=4000,
        thinking_config=types.ThinkingConfig(thinking_level="LOW"))
    contents = [types.Content(role="user", parts=[types.Part.from_text(text=user)])]
    response = _Retrying(client, model, None, None, 2.0, sleep).generate(contents, config)
    return response.text or ""


def _finish_name(candidate) -> str:
    reason = getattr(candidate, "finish_reason", None)
    if reason is None:
        return ""
    return getattr(reason, "name", None) or str(reason)
