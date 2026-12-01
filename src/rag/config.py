from __future__ import annotations

import os
from dataclasses import dataclass

from dotenv import load_dotenv

load_dotenv()


@dataclass(frozen=True)
class Settings:
    gemini_model: str
    groq_model: str
    embedding_model: str
    gemini_embedding_model: str
    chroma_dir: str
    collection_name: str
    groundedness_threshold: float
    chunk_size: int
    chunk_overlap: int
    top_k: int
    gemini_api_key: str | None
    groq_api_key: str | None
    # --- API hardening (see README "Running in production") ---
    # Comma-separated API keys accepted in the X-API-Key header. When empty, the
    # API refuses to start unless ALLOW_ANONYMOUS=true (local development only).
    api_keys: tuple[str, ...] = ()
    allow_anonymous: bool = False
    # Per-caller request budget (token bucket: refills continuously, bursts up to
    # the per-minute amount). 0 disables rate limiting.
    rate_limit_per_minute: int = 30
    max_question_chars: int = 2000
    max_request_bytes: int = 16_384
    # Wall-clock budget for one /query (retrieve + generate + grade).
    request_timeout_s: float = 60.0
    # Per-LLM-call network timeout and SDK retry count.
    llm_timeout_s: float = 30.0
    llm_max_retries: int = 2
    # --- Production deployment (see docs/DEPLOYMENT.md) ---
    # When CHROMA_HOST is set, the vector store is a shared Chroma server instead of
    # the embedded on-disk index at CHROMA_DIR, so every replica sees the same data.
    chroma_host: str | None = None
    chroma_port: int = 8000
    chroma_ssl: bool = False
    # Optional bearer token sent to the Chroma server (or to an auth proxy in front of it).
    chroma_auth_token: str | None = None
    # When REDIS_URL is set (Redis or Valkey), the rate limiter is shared by all
    # replicas. Without it each process keeps its own budget.
    redis_url: str | None = None
    # "gemini" (Gemini with Groq fallback) for real traffic. "fake" returns a canned
    # answer after FAKE_LLM_LATENCY_S seconds; it exists only for load tests.
    llm_provider: str = "gemini"
    fake_llm_latency_s: float = 0.0


def _bool(name: str, default: bool = False) -> bool:
    raw = os.getenv(name)
    if raw is None or raw.strip() == "":
        return default
    value = raw.strip().lower()
    if value in {"1", "true", "yes", "on"}:
        return True
    if value in {"0", "false", "no", "off"}:
        return False
    raise ValueError(f"{name} must be a boolean (true/false), got {raw!r}")


def _csv(name: str) -> tuple[str, ...]:
    return tuple(part.strip() for part in os.getenv(name, "").split(",") if part.strip())


def _positive(name: str, value: float, *, allow_zero: bool = False) -> None:
    if value < 0 or (value == 0 and not allow_zero):
        raise ValueError(f"{name} must be {'>= 0' if allow_zero else '> 0'}, got {value}")


def get_settings() -> Settings:
    rate_limit = int(os.getenv("RATE_LIMIT_PER_MINUTE", "30"))
    max_question = int(os.getenv("MAX_QUESTION_CHARS", "2000"))
    max_bytes = int(os.getenv("MAX_REQUEST_BYTES", "16384"))
    request_timeout = float(os.getenv("REQUEST_TIMEOUT_S", "60"))
    llm_timeout = float(os.getenv("LLM_TIMEOUT_S", "30"))
    llm_retries = int(os.getenv("LLM_MAX_RETRIES", "2"))
    chroma_port = int(os.getenv("CHROMA_PORT", "8000"))
    fake_latency = float(os.getenv("FAKE_LLM_LATENCY_S", "0"))
    llm_provider = os.getenv("LLM_PROVIDER", "gemini").strip().lower() or "gemini"
    if llm_provider not in {"gemini", "fake"}:
        raise ValueError(f"LLM_PROVIDER must be 'gemini' or 'fake', got {llm_provider!r}")
    _positive("RATE_LIMIT_PER_MINUTE", rate_limit, allow_zero=True)
    _positive("MAX_QUESTION_CHARS", max_question)
    _positive("MAX_REQUEST_BYTES", max_bytes)
    _positive("REQUEST_TIMEOUT_S", request_timeout)
    _positive("LLM_TIMEOUT_S", llm_timeout)
    _positive("LLM_MAX_RETRIES", llm_retries, allow_zero=True)
    _positive("CHROMA_PORT", chroma_port)
    _positive("FAKE_LLM_LATENCY_S", fake_latency, allow_zero=True)
    return Settings(
        gemini_model=os.getenv("GEMINI_MODEL", "gemini-2.5-flash"),
        groq_model=os.getenv("GROQ_MODEL", "llama-3.3-70b-versatile"),
        embedding_model=os.getenv(
            "EMBEDDING_MODEL", "sentence-transformers/all-MiniLM-L6-v2"
        ),
        gemini_embedding_model=os.getenv(
            "GEMINI_EMBEDDING_MODEL", "models/text-embedding-004"
        ),
        chroma_dir=os.getenv("CHROMA_DIR", "./chroma_db"),
        collection_name=os.getenv("COLLECTION_NAME", "docs"),
        groundedness_threshold=float(os.getenv("GROUNDEDNESS_THRESHOLD", "0.7")),
        chunk_size=int(os.getenv("CHUNK_SIZE", "800")),
        chunk_overlap=int(os.getenv("CHUNK_OVERLAP", "120")),
        top_k=int(os.getenv("TOP_K", "4")),
        gemini_api_key=os.getenv("GEMINI_API_KEY"),
        groq_api_key=os.getenv("GROQ_API_KEY"),
        api_keys=_csv("API_KEYS"),
        allow_anonymous=_bool("ALLOW_ANONYMOUS"),
        rate_limit_per_minute=rate_limit,
        max_question_chars=max_question,
        max_request_bytes=max_bytes,
        request_timeout_s=request_timeout,
        llm_timeout_s=llm_timeout,
        llm_max_retries=llm_retries,
        chroma_host=os.getenv("CHROMA_HOST") or None,
        chroma_port=chroma_port,
        chroma_ssl=_bool("CHROMA_SSL"),
        chroma_auth_token=os.getenv("CHROMA_AUTH_TOKEN") or None,
        redis_url=os.getenv("REDIS_URL") or None,
        llm_provider=llm_provider,
        fake_llm_latency_s=fake_latency,
    )
