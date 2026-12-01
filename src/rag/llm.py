from __future__ import annotations

import logging

logger = logging.getLogger(__name__)


class ResilientLLM:
    """Calls the primary LLM, falling back to the secondary on any error."""

    def __init__(self, primary, secondary=None):
        self._primary = primary
        self._secondary = secondary

    def invoke(self, prompt: str) -> str:
        try:
            return self._primary.invoke(prompt).content
        except Exception as exc:  # noqa: BLE001 - resilience wrapper
            if self._secondary is None:
                raise
            logger.warning("Primary LLM failed (%s); falling back to secondary", exc)
            return self._secondary.invoke(prompt).content


def get_llm(settings, fallback: bool = True) -> ResilientLLM:
    """Build the generator. ``fallback=False`` disables the Groq fallback, which
    the eval uses so every answer comes from the model actually under test."""
    if settings.llm_provider == "ollama":
        return ResilientLLM(primary=_ollama(settings, settings.ollama_model))
    if settings.llm_provider != "gemini":
        raise ValueError(f"Unknown LLM_PROVIDER {settings.llm_provider!r}; use 'gemini' or 'ollama'")
    from langchain_google_genai import ChatGoogleGenerativeAI
    from langchain_groq import ChatGroq

    primary = ChatGoogleGenerativeAI(
        model=settings.gemini_model,
        google_api_key=settings.gemini_api_key,
        temperature=0,
    )
    secondary = None
    if fallback and settings.groq_api_key:
        secondary = ChatGroq(
            model=settings.groq_model,
            api_key=settings.groq_api_key,
            temperature=0,
        )
    return ResilientLLM(primary=primary, secondary=secondary)


def get_grader_llm(settings) -> ResilientLLM | None:
    """Separate guardrail grader, or None to let the generator grade itself."""
    if not settings.guardrail_model:
        return None
    provider = settings.guardrail_provider or settings.llm_provider
    if provider == "ollama":
        return ResilientLLM(primary=_ollama(settings, settings.guardrail_model))
    if provider == "gemini":
        from langchain_google_genai import ChatGoogleGenerativeAI

        return ResilientLLM(primary=ChatGoogleGenerativeAI(
            model=settings.guardrail_model, google_api_key=settings.gemini_api_key,
            temperature=0,
        ))
    raise ValueError(f"Unknown GUARDRAIL_PROVIDER {provider!r}; use 'gemini' or 'ollama'")


def generator_model(settings) -> str:
    """Name of the model that generates answers (fallback excluded)."""
    return settings.ollama_model if settings.llm_provider == "ollama" else settings.gemini_model


def _ollama(settings, model: str):
    from langchain_ollama import ChatOllama

    # Ollama's default 2k context silently truncates RAG and RAGAS prompts.
    return ChatOllama(model=model, base_url=settings.ollama_base_url, temperature=0,
                      num_ctx=8192)


def get_judge_llm(settings):
    """Build the eval judge chat model from JUDGE_PROVIDER / JUDGE_MODEL."""
    if settings.judge_provider == "groq":
        if not settings.groq_api_key:
            raise ValueError("JUDGE_PROVIDER=groq requires GROQ_API_KEY")
        from langchain_groq import ChatGroq

        return ChatGroq(
            model=settings.judge_model, api_key=settings.groq_api_key, temperature=0
        )
    if settings.judge_provider == "gemini":
        if not settings.gemini_api_key:
            raise ValueError("JUDGE_PROVIDER=gemini requires GEMINI_API_KEY")
        from langchain_google_genai import ChatGoogleGenerativeAI

        return ChatGoogleGenerativeAI(
            model=settings.judge_model, google_api_key=settings.gemini_api_key, temperature=0
        )
    if settings.judge_provider == "ollama":
        return _ollama(settings, settings.judge_model)
    raise ValueError(
        f"Unknown JUDGE_PROVIDER {settings.judge_provider!r}; use 'groq', 'gemini' or 'ollama'"
    )
