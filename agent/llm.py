"""LLM provider factory. Every supported provider speaks the OpenAI chat API, so one client covers
Ollama (local), Groq, OpenAI, Gemini and OpenRouter, or any custom LLM_BASE_URL."""
from __future__ import annotations

from langchain_openai import ChatOpenAI

from config import Settings


class LLMConfigError(Exception):
    pass


def make_llm(settings: Settings):
    if not settings.resolved_base_url:
        raise LLMConfigError(f"Unknown LLM_PROVIDER '{settings.llm_provider}'. Set LLM_BASE_URL for a custom one.")
    if not settings.resolved_model:
        raise LLMConfigError("Set LLM_MODEL in .env.")
    key = settings.resolved_api_key
    if not key:
        raise LLMConfigError(f"No API key for provider '{settings.llm_provider}'. Set it in .env "
                             "(see .env.example).")
    return ChatOpenAI(model=settings.resolved_model, base_url=settings.resolved_base_url, api_key=key,
                      temperature=settings.llm_temperature, timeout=settings.llm_timeout, max_retries=0,
                      max_tokens=settings.llm_max_tokens)


def check_connection(settings: Settings) -> tuple[bool, str]:
    """A tiny real call, used by the Settings panel."""
    try:
        reply = make_llm(settings).invoke("Reply with the single word: ready")
        return True, f"{settings.llm_provider} / {settings.resolved_model} answered: {str(reply.content)[:40]!r}"
    except LLMConfigError as exc:
        return False, str(exc)
    except Exception as exc:  # noqa: BLE001
        return False, f"{type(exc).__name__}: {str(exc)[:200]}"
