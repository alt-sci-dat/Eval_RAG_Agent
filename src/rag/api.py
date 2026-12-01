from __future__ import annotations

import asyncio
import logging
from contextlib import asynccontextmanager

from fastapi import Depends, FastAPI, HTTPException, Request, Security, status
from fastapi.concurrency import run_in_threadpool
from fastapi.security import APIKeyHeader
from pydantic import BaseModel, Field

from rag.security import (
    API_KEY_HEADER,
    APIKeyAuth,
    BodySizeLimitMiddleware,
    RateLimiter,
    caller_id,
    retry_after_header,
)

logger = logging.getLogger(__name__)

# Absolute ceiling enforced by the schema; the configurable MAX_QUESTION_CHARS
# (default 2000) is checked in the handler and must not exceed this.
_SCHEMA_MAX_QUESTION_CHARS = 20_000


class QueryRequest(BaseModel):
    question: str = Field(min_length=1, max_length=_SCHEMA_MAX_QUESTION_CHARS)


class QueryResponse(BaseModel):
    answer: str
    confident: bool
    groundedness: float
    sources: list[str]


class ConfigError(RuntimeError):
    """Raised at startup when the API would otherwise run in an unsafe configuration."""


def _build_default_graph(settings):
    from rag.graph import build_graph
    from rag.llm import get_grader_llm, get_llm
    from rag.vectorstore import get_embeddings, load_vectorstore

    emb = get_embeddings(settings.embedding_model)
    vs = load_vectorstore(emb, settings.chroma_dir, settings.collection_name)
    return build_graph(vs, get_llm(settings), settings, grader=get_grader_llm(settings))


def create_app(graph=None, settings=None) -> FastAPI:
    if settings is None:
        from rag.config import get_settings

        settings = get_settings()

    auth = APIKeyAuth(settings.api_keys)
    limiter = RateLimiter(settings.rate_limit_per_minute)
    max_question_chars = min(settings.max_question_chars, _SCHEMA_MAX_QUESTION_CHARS)

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        if not auth.enabled:
            if not settings.allow_anonymous:
                raise ConfigError(
                    "No API keys configured. Set API_KEYS (comma-separated), or set "
                    "ALLOW_ANONYMOUS=true for local development only."
                )
            logger.warning("ALLOW_ANONYMOUS=true: /query is open to unauthenticated callers")
        # Build the real graph on startup, unless one was injected (tests).
        if getattr(app.state, "graph", None) is None:
            app.state.graph = await run_in_threadpool(_build_default_graph, settings)
        yield

    app = FastAPI(title="Evaluated RAG Agent", lifespan=lifespan)
    # install_observability(app)  # reserved for the observability module
    app.add_middleware(BodySizeLimitMiddleware, max_bytes=settings.max_request_bytes)

    if graph is not None:
        app.state.graph = graph

    api_key_header = APIKeyHeader(name=API_KEY_HEADER, auto_error=False)

    async def authorize(request: Request, api_key: str | None = Security(api_key_header)) -> str:
        """Authenticates the caller and charges one request to their rate-limit bucket."""
        if auth.enabled:
            if not auth.check(api_key):
                raise HTTPException(
                    status_code=status.HTTP_401_UNAUTHORIZED,
                    detail="Missing or invalid API key",
                    headers={"WWW-Authenticate": API_KEY_HEADER},
                )
        elif not settings.allow_anonymous:
            raise HTTPException(status.HTTP_503_SERVICE_UNAVAILABLE, "API keys not configured")
        ident = caller_id(
            api_key if auth.enabled else None, request.client.host if request.client else None
        )
        wait = limiter.acquire(ident)
        if wait > 0:
            raise HTTPException(
                status_code=status.HTTP_429_TOO_MANY_REQUESTS,
                detail="Rate limit exceeded",
                headers={"Retry-After": retry_after_header(wait)},
            )
        return ident

    @app.get("/health")
    async def health() -> dict:
        return {"status": "ok"}

    @app.post("/query", response_model=QueryResponse)
    async def query(req: QueryRequest, _caller: str = Depends(authorize)) -> QueryResponse:
        question = req.question.strip()
        if not question:
            raise HTTPException(422, "question must not be blank")
        if len(question) > max_question_chars:
            raise HTTPException(
                422,
                f"question exceeds {max_question_chars} characters",
            )
        # The graph is synchronous (blocking LLM and vector-store calls), so run it in
        # the threadpool to keep the event loop free, and bound the total wall time.
        # On timeout the worker thread finishes in the background; per-call LLM
        # timeouts (LLM_TIMEOUT_S) bound how long that can take.
        try:
            out = await asyncio.wait_for(
                run_in_threadpool(app.state.graph.invoke, {"question": question}),
                timeout=settings.request_timeout_s,
            )
        except asyncio.TimeoutError:
            logger.warning("/query timed out after %.1fs", settings.request_timeout_s)
            raise HTTPException(
                status.HTTP_504_GATEWAY_TIMEOUT, "Timed out while generating an answer"
            ) from None
        sources = sorted({d.metadata.get("source", "") for d in out.get("documents", [])})
        return QueryResponse(
            answer=out["answer"],
            confident=out.get("confident", True),
            groundedness=out.get("groundedness", 0.0),
            sources=[s for s in sources if s],
        )

    return app


app = create_app()
