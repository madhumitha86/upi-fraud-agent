"""Pick the model provider: LLM_PROVIDER=gemini (default, free key) or anthropic."""

from __future__ import annotations

import os
from typing import Callable

PROVIDERS = ("gemini", "anthropic")
DEFAULT_PROVIDER = "gemini"


def get_provider() -> str:
    provider = os.getenv("LLM_PROVIDER", DEFAULT_PROVIDER).strip().lower()
    provider = {"claude": "anthropic", "google": "gemini"}.get(provider, provider)
    if provider not in PROVIDERS:
        raise ValueError(f"LLM_PROVIDER must be one of {PROVIDERS}, got {provider!r}")
    return provider


def model_name(provider: str | None = None) -> str:
    provider = provider or get_provider()
    if provider == "gemini":
        from .gemini_agent import DEFAULT_GEMINI_MODEL

        return os.getenv("GEMINI_MODEL", DEFAULT_GEMINI_MODEL)
    from .agent import DEFAULT_MODEL

    return os.getenv("CLAUDE_MODEL", DEFAULT_MODEL)


PLACEHOLDERS = {"AIza...", "sk-ant-..."}  # the example values in .env.example


def has_api_key(provider: str | None = None) -> bool:
    provider = provider or get_provider()
    names = ("GEMINI_API_KEY", "GOOGLE_API_KEY") if provider == "gemini" else ("ANTHROPIC_API_KEY",)
    return any((os.getenv(n) or "").strip() not in ("", *PLACEHOLDERS) for n in names)


def create_agent(data, provider: str | None = None, **kwargs):
    """The Q&A agent for the chosen provider. Both have the same ask() and reset()."""
    provider = provider or get_provider()
    if provider == "gemini":
        from .gemini_agent import GeminiFraudAgent

        return GeminiFraudAgent(data, **kwargs)
    from .agent import FraudAgent

    return FraudAgent(data, **kwargs)


def make_completer(provider: str | None = None) -> Callable[[str, str], str]:
    """A one-shot `complete(system, user) -> text` call, used for the per-flag explanations."""
    provider = provider or get_provider()
    if provider == "gemini":
        from .gemini_agent import gemini_complete

        return gemini_complete
    from .agent import claude_complete

    return claude_complete


def friendly_error(exc: Exception) -> str:
    """A plain-English explanation of an API error, for the app to show instead of a stack trace."""
    code = getattr(exc, "code", None) or getattr(exc, "status_code", None)
    text = str(exc).lower()
    if code in (503, 529) or "overloaded" in text or "high demand" in text or "unavailable" in text:
        return "The AI model is busy right now and was still busy after a few retries. Please wait a minute and try again."
    if code == 429 or "rate limit" in text or "resource_exhausted" in text or "quota" in text:
        return "The API usage limit was reached (Gemini's free tier resets every minute and every day). Please wait and try again."
    if code in (401, 403) or "api key" in text or "api_key" in text or "authentication" in text:
        return "The API key was not accepted. Check the key in the app's settings."
    if code in (500, 502, 504):
        return "The AI service had a temporary problem. Please try again in a moment."
    return "Something went wrong while answering. Please try again, or rephrase the question."
