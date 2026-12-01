from __future__ import annotations

import logging
import time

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


class FakeLLM:
    """Load-test stand-in for the real LLM: sleeps, then returns a canned reply.

    It lets a load test measure the service itself (retrieval, embedding, the API
    and the vector store) without spending provider quota. Never use it for real
    traffic: answers are not generated from the documents.
    """

    ANSWER = "This is a synthetic answer from the load-test LLM (LLM_PROVIDER=fake)."

    def __init__(self, latency_s: float = 0.0):
        self.latency_s = latency_s

    def invoke(self, prompt: str) -> str:
        if self.latency_s:
            time.sleep(self.latency_s)
        # The groundedness grader asks for a bare score; everything else gets the answer.
        return "0.95" if "strict grader" in prompt else self.ANSWER


def get_llm(settings) -> ResilientLLM | FakeLLM:
    if getattr(settings, "llm_provider", "gemini") == "fake":
        logger.warning("LLM_PROVIDER=fake: answers are synthetic. Use only for load tests.")
        return FakeLLM(settings.fake_llm_latency_s)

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
