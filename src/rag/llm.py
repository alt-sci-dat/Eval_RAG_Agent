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


def get_llm(settings) -> ResilientLLM:
    from langchain_google_genai import ChatGoogleGenerativeAI
    from langchain_groq import ChatGroq

    primary = ChatGoogleGenerativeAI(
        model=settings.gemini_model,
        google_api_key=settings.gemini_api_key,
        temperature=0,
        timeout=settings.llm_timeout_s,
        max_retries=settings.llm_max_retries,
    )
    secondary = None
    if settings.groq_api_key:
        secondary = ChatGroq(
            model=settings.groq_model,
            api_key=settings.groq_api_key,
            temperature=0,
            request_timeout=settings.llm_timeout_s,
            max_retries=settings.llm_max_retries,
        )
    return ResilientLLM(primary=primary, secondary=secondary)
