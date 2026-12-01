from __future__ import annotations

import os
from dataclasses import dataclass, field

from dotenv import load_dotenv

from rag.auth import AuthConfig

load_dotenv()


@dataclass(frozen=True)
class Settings:
    llm_provider: str
    ollama_model: str
    ollama_base_url: str
    gemini_model: str
    groq_model: str
    embedding_model: str
    guardrail_provider: str
    guardrail_model: str
    judge_provider: str
    judge_model: str
    judge_embedding_model: str
    chroma_dir: str
    collection_name: str
    groundedness_threshold: float
    chunk_size: int
    chunk_overlap: int
    top_k: int
    llm_rpm: float
    gemini_api_key: str | None
    groq_api_key: str | None
    # --- API hardening (see README "Running in production") ---
    # Per-user bearer-token auth and roles (see rag/auth.py and README
    # "Authentication and roles"). The default, oidc, refuses to start until
    # OIDC_ISSUER and OIDC_AUDIENCE are set.
    auth: AuthConfig = field(default_factory=AuthConfig)
    # Per-user request budget (token bucket: refills continuously, bursts up to
    # the per-minute amount). 0 disables rate limiting.
    rate_limit_per_minute: int = 30
    max_question_chars: int = 2000
    max_request_bytes: int = 16_384
    # Wall-clock budget for one /query (retrieve + generate + grade).
    request_timeout_s: float = 60.0
    # Per-LLM-call network timeout and SDK retry count.
    llm_timeout_s: float = 30.0
    llm_max_retries: int = 2


def _csv(name: str) -> tuple[str, ...]:
    return tuple(part.strip() for part in os.getenv(name, "").split(",") if part.strip())


def _positive(name: str, value: float, *, allow_zero: bool = False) -> None:
    if value < 0 or (value == 0 and not allow_zero):
        raise ValueError(f"{name} must be {'>= 0' if allow_zero else '> 0'}, got {value}")


def get_auth_config() -> AuthConfig:
    leeway = int(os.getenv("AUTH_LEEWAY_S", "30"))
    _positive("AUTH_LEEWAY_S", leeway, allow_zero=True)
    return AuthConfig(
        mode=os.getenv("AUTH_MODE", "oidc").strip().lower(),
        issuer=os.getenv("OIDC_ISSUER", "").strip(),
        audience=os.getenv("OIDC_AUDIENCE", "").strip(),
        jwks_url=os.getenv("OIDC_JWKS_URL", "").strip(),
        algorithms=_csv("OIDC_ALGORITHMS") or ("RS256",),
        roles_claim=os.getenv("OIDC_ROLES_CLAIM", "roles").strip() or "roles",
        admin_roles=_csv("AUTH_ADMIN_ROLES") or ("admin",),
        user_roles=_csv("AUTH_USER_ROLES"),
        dev_secret=os.getenv("DEV_JWT_SECRET", ""),
        leeway_s=leeway,
    )


def get_settings() -> Settings:
    rate_limit = int(os.getenv("RATE_LIMIT_PER_MINUTE", "30"))
    max_question = int(os.getenv("MAX_QUESTION_CHARS", "2000"))
    max_bytes = int(os.getenv("MAX_REQUEST_BYTES", "16384"))
    request_timeout = float(os.getenv("REQUEST_TIMEOUT_S", "60"))
    llm_timeout = float(os.getenv("LLM_TIMEOUT_S", "30"))
    llm_retries = int(os.getenv("LLM_MAX_RETRIES", "2"))
    _positive("RATE_LIMIT_PER_MINUTE", rate_limit, allow_zero=True)
    _positive("MAX_QUESTION_CHARS", max_question)
    _positive("MAX_REQUEST_BYTES", max_bytes)
    _positive("REQUEST_TIMEOUT_S", request_timeout)
    _positive("LLM_TIMEOUT_S", llm_timeout)
    _positive("LLM_MAX_RETRIES", llm_retries, allow_zero=True)
    return Settings(
        # Generator provider: "gemini" (default, with Groq fallback) or "ollama"
        # (local open model, no API key; what CI uses for the eval).
        llm_provider=os.getenv("LLM_PROVIDER", "gemini").strip().lower(),
        ollama_model=os.getenv("OLLAMA_MODEL", "llama3.2:3b"),
        ollama_base_url=os.getenv("OLLAMA_BASE_URL", "http://localhost:11434"),
        gemini_model=os.getenv("GEMINI_MODEL", "gemini-2.5-flash"),
        groq_model=os.getenv("GROQ_MODEL", "llama-3.3-70b-versatile"),
        embedding_model=os.getenv(
            "EMBEDDING_MODEL", "sentence-transformers/all-MiniLM-L6-v2"
        ),
        # Groundedness guardrail grader. Empty model = the generator grades its
        # own answers (the original behaviour). Small local generators are poor
        # graders: Llama 3.2 3B scored correct answers 0 and the guardrail
        # replaced them, so CI uses a separate grader.
        guardrail_provider=os.getenv("GUARDRAIL_PROVIDER", "").strip().lower(),
        guardrail_model=os.getenv("GUARDRAIL_MODEL", ""),
        # Eval judge ("groq", "gemini" or "ollama"). Must differ from the model
        # under test: a model grading its own answers inflates scores. The eval
        # disables the Groq fallback, so the Llama judge never grades its own output.
        judge_provider=os.getenv("JUDGE_PROVIDER", "groq").strip().lower(),
        judge_model=os.getenv("JUDGE_MODEL", "llama-3.3-70b-versatile"),
        # Local embeddings used only by RAGAS answer_relevancy; a different model
        # from the retriever's so the judge doesn't share its blind spots.
        judge_embedding_model=os.getenv("JUDGE_EMBEDDING_MODEL", "BAAI/bge-small-en-v1.5"),
        chroma_dir=os.getenv("CHROMA_DIR", "./chroma_db"),
        collection_name=os.getenv("COLLECTION_NAME", "docs"),
        groundedness_threshold=float(os.getenv("GROUNDEDNESS_THRESHOLD", "0.7")),
        chunk_size=int(os.getenv("CHUNK_SIZE", "800")),
        chunk_overlap=int(os.getenv("CHUNK_OVERLAP", "120")),
        top_k=int(os.getenv("TOP_K", "4")),
        # Client-side cap on Gemini requests per minute, shared by generation and
        # guardrail grading (0 = no cap). Lets the eval fit a free-tier quota.
        llm_rpm=float(os.getenv("LLM_RPM", "0") or 0),
        gemini_api_key=os.getenv("GEMINI_API_KEY"),
        groq_api_key=os.getenv("GROQ_API_KEY"),
        auth=get_auth_config(),
        rate_limit_per_minute=rate_limit,
        max_question_chars=max_question,
        max_request_bytes=max_bytes,
        request_timeout_s=request_timeout,
        llm_timeout_s=llm_timeout,
        llm_max_retries=llm_retries,
    )
