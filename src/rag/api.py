from __future__ import annotations

import asyncio
import logging
import time
from collections.abc import Callable
from contextlib import asynccontextmanager

from fastapi import Depends, FastAPI, HTTPException, Request, Security, status
from fastapi.concurrency import run_in_threadpool
from fastapi.responses import JSONResponse
from fastapi.security import APIKeyHeader
from pydantic import BaseModel, Field

from rag.security import (
    API_KEY_HEADER,
    APIKeyAuth,
    BodySizeLimitMiddleware,
    build_rate_limiter,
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


# How long a single readiness check may take before the pod is reported not ready.
_READY_CHECK_TIMEOUT_S = 3.0
# How long startup waits for a shared Chroma server before giving up.
_CHROMA_STARTUP_WAIT_S = 120.0


def _build_default_graph(settings):
    """Returns (graph, vectorstore). The vector store is kept for readiness checks."""
    from rag.graph import build_graph
    from rag.llm import get_llm
    from rag.vectorstore import get_embeddings, load_vectorstore, make_chroma_client

    emb = get_embeddings(settings.embedding_model)
    # A shared Chroma server may still be starting (all pods start together on a
    # fresh deploy): wait for it rather than crash-looping.
    deadline = time.monotonic() + _CHROMA_STARTUP_WAIT_S
    while True:
        try:
            client = make_chroma_client(settings)
            vs = load_vectorstore(
                emb, settings.chroma_dir, settings.collection_name, client=client
            )
            break
        except Exception as exc:  # noqa: BLE001
            if not settings.chroma_host or time.monotonic() > deadline:
                raise
            logger.warning("Chroma at %s not reachable yet (%s); retrying", settings.chroma_host, exc)
            time.sleep(3)
    return build_graph(vs, get_llm(settings), settings), vs


def _index_check(vs, collection_name: str) -> Callable[[], None]:
    def count() -> int:
        try:
            return vs._collection.count()
        except Exception:  # noqa: BLE001
            # The collection may have been re-created (re-seeded, or restored with
            # --replace) and so has a new id: look it up again by name. If it is
            # still missing this raises, and the replica stays not ready.
            vs._chroma_collection = vs._client.get_collection(name=collection_name)
            return vs._collection.count()

    def check() -> None:
        # Reaches the (possibly remote) Chroma server and proves the index was seeded.
        if count() <= 0:
            raise RuntimeError("vector index is empty")

    return check


def create_app(graph=None, settings=None, ready_checks=None) -> FastAPI:
    """Build the API.

    `ready_checks` maps a name to a zero-argument callable that raises when a
    dependency is unavailable; `/ready` runs them all. When the real graph is built
    on startup, a vector-index check is added automatically.
    """
    if settings is None:
        from rag.config import get_settings

        settings = get_settings()

    auth = APIKeyAuth(settings.api_keys)
    limiter = build_rate_limiter(settings.rate_limit_per_minute, settings.redis_url)
    checks: dict[str, Callable[[], None]] = dict(ready_checks or {})
    # Checks whose failure degrades the service without breaking it: they are reported
    # but keep the replica in rotation (taking every replica out because the shared
    # rate limiter is down would turn a degraded service into an outage).
    soft_checks: set[str] = set()
    if hasattr(limiter, "ping"):

        def _redis_check() -> None:
            if not limiter.ping():
                raise RuntimeError("redis ping failed")

        checks.setdefault("redis", _redis_check)
        soft_checks.add("redis")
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
            app.state.graph, vs = await run_in_threadpool(_build_default_graph, settings)
            checks.setdefault("vector_index", _index_check(vs, settings.collection_name))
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
        """Liveness: the process is up and serving. Checks no dependencies."""
        return {"status": "ok"}

    @app.get("/ready")
    async def ready() -> JSONResponse:
        """Readiness: the graph is loaded and every required dependency answers in time.

        Returns 503 with the failing checks named, so a load balancer or Kubernetes
        stops routing to this replica until it recovers. A failed soft check (the shared
        rate limiter) shows as "degraded" but keeps the replica ready, since requests
        still work with per-replica limits. Error details stay in the logs.
        """
        results: dict[str, str] = {}
        if getattr(app.state, "graph", None) is None:
            results["graph"] = "not loaded"
        for name, check in checks.items():
            try:
                await asyncio.wait_for(run_in_threadpool(check), timeout=_READY_CHECK_TIMEOUT_S)
                results[name] = "ok"
            except Exception as exc:  # noqa: BLE001 - any failure means not ready
                logger.warning("Readiness check %s failed: %s", name, exc)
                results[name] = "degraded" if name in soft_checks else "failed"
        ok = all(v in ("ok", "degraded") for v in results.values())
        return JSONResponse(
            status_code=status.HTTP_200_OK if ok else status.HTTP_503_SERVICE_UNAVAILABLE,
            content={"status": "ready" if ok else "not ready", "checks": results},
        )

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
