from __future__ import annotations

import logging
import time
from typing import Any, Protocol

from opentelemetry import trace

from rag.observability import METRICS, record_llm_usage

logger = logging.getLogger(__name__)
tracer = trace.get_tracer(__name__)


class ChatModel(Protocol):
    def invoke(self, prompt: str, /) -> Any: ...


def _describe(model: Any) -> tuple[str, str]:
    """(provider, model name) for a LangChain chat model, for metrics labels."""
    name = getattr(model, "model", None) or getattr(model, "model_name", None) or "unknown"
    cls = type(model).__name__.lower()
    if "google" in cls or "gemini" in cls:
        provider = "gemini"
    elif "groq" in cls:
        provider = "groq"
    else:
        provider = cls or "unknown"
    return provider, str(name)


def _usage(message: Any) -> tuple[int, int]:
    """Input and output token counts from a LangChain AIMessage, or zeros."""
    meta = getattr(message, "usage_metadata", None) or {}
    try:
        return int(meta.get("input_tokens", 0) or 0), int(meta.get("output_tokens", 0) or 0)
    except (AttributeError, TypeError, ValueError):
        return 0, 0


def _text(message: Any) -> str:
    """Plain text of a chat model reply.

    langchain v1 providers (notably langchain-google-genai 4.x) may return
    ``content`` as a list of content blocks instead of a string; keep only the
    text blocks so callers always get a ``str``.
    """
    content = getattr(message, "content", message)
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts: list[str] = []
        for block in content:
            if isinstance(block, str):
                parts.append(block)
            elif isinstance(block, dict) and block.get("type") == "text":
                parts.append(str(block.get("text", "")))
        return "".join(parts)
    return str(content)


def _instrumented_invoke(model: ChatModel, prompt: str, role: str) -> str:
    provider, name = _describe(model)
    with tracer.start_as_current_span(f"llm.{provider}") as span:
        span.set_attribute("gen_ai.system", provider)
        span.set_attribute("gen_ai.request.model", name)
        span.set_attribute("llm.role", role)
        start = time.perf_counter()
        try:
            message = model.invoke(prompt)
        except Exception as exc:
            METRICS.llm_calls.labels(provider, name, "error").inc()
            span.record_exception(exc)
            span.set_status(trace.Status(trace.StatusCode.ERROR, str(exc)))
            raise
        finally:
            METRICS.llm_latency.labels(provider, name).observe(time.perf_counter() - start)
        METRICS.llm_calls.labels(provider, name, "success").inc()
        input_tokens, output_tokens = _usage(message)
        record_llm_usage(provider, name, input_tokens, output_tokens)
        return _text(message)


class ResilientLLM:
    """Calls the primary LLM, falling back to the secondary on any error."""

    def __init__(self, primary: ChatModel, secondary: ChatModel | None = None) -> None:
        self._primary = primary
        self._secondary = secondary

    def invoke(self, prompt: str) -> str:
        try:
            return _instrumented_invoke(self._primary, prompt, "primary")
        except Exception as exc:  # noqa: BLE001 - resilience wrapper
            if self._secondary is None:
                raise
            METRICS.llm_fallbacks.inc()
            logger.warning(
                "Primary LLM failed; falling back to secondary",
                extra={"error_type": type(exc).__name__, "error": str(exc)},
            )
            return _instrumented_invoke(self._secondary, prompt, "secondary")


def get_llm(settings: Any) -> ResilientLLM:
    from langchain_google_genai import ChatGoogleGenerativeAI
    from langchain_groq import ChatGroq

    primary = ChatGoogleGenerativeAI(
        model=settings.gemini_model,
        google_api_key=settings.gemini_api_key,
        temperature=0,
    )
    secondary = None
    if settings.groq_api_key:
        secondary = ChatGroq(
            model=settings.groq_model,
            api_key=settings.groq_api_key,
            temperature=0,
        )
    return ResilientLLM(primary=primary, secondary=secondary)
