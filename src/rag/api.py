from __future__ import annotations

import asyncio
import logging
from contextlib import asynccontextmanager

from fastapi import Depends, FastAPI, HTTPException, Security, status
from fastapi.concurrency import run_in_threadpool
from fastapi.security import HTTPAuthorizationCredentials, HTTPBearer
from pydantic import BaseModel, Field

from rag.auth import ROLE_ADMIN, ROLE_USER, AuthConfigError, Authenticator, AuthError, Principal
from rag.security import BodySizeLimitMiddleware, RateLimiter, retry_after_header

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


class MeResponse(BaseModel):
    id: str
    subject: str
    issuer: str
    name: str
    roles: list[str]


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

    auth_config_error = ""
    try:
        authenticator: Authenticator | None = Authenticator(settings.auth)
    except AuthConfigError as e:
        authenticator = None
        auth_config_error = str(e)
    limiter = RateLimiter(settings.rate_limit_per_minute)
    max_question_chars = min(settings.max_question_chars, _SCHEMA_MAX_QUESTION_CHARS)

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        if authenticator is None:
            raise ConfigError(f"Unsafe auth configuration: {auth_config_error}")
        if authenticator.mode == "none":
            logger.warning("AUTH_MODE=none: the API is open to unauthenticated callers")
        elif authenticator.mode == "dev":
            logger.warning("AUTH_MODE=dev: tokens are signed with a shared dev secret")
        # Build the real graph on startup, unless one was injected (tests).
        if getattr(app.state, "graph", None) is None:
            app.state.graph = await run_in_threadpool(_build_default_graph, settings)
        yield

    app = FastAPI(title="Evaluated RAG Agent", lifespan=lifespan)
    # install_observability(app)  # reserved for the observability module
    app.add_middleware(BodySizeLimitMiddleware, max_bytes=settings.max_request_bytes)

    if graph is not None:
        app.state.graph = graph

    bearer = HTTPBearer(auto_error=False)

    async def current_principal(
        creds: HTTPAuthorizationCredentials | None = Security(bearer),
    ) -> Principal:
        """Authenticates the caller from their bearer token."""
        if authenticator is None:
            raise HTTPException(status.HTTP_503_SERVICE_UNAVAILABLE, "Auth is not configured")
        token = creds.credentials if creds else None
        try:
            # JWKS fetches are blocking network calls; keep them off the event loop.
            return await run_in_threadpool(authenticator.authenticate, token)
        except AuthError as e:
            raise HTTPException(e.status, e.detail, headers=e.headers) from None

    def require_role(role: str):
        async def dependency(principal: Principal = Depends(current_principal)) -> Principal:
            if not principal.has_role(role):
                err = AuthError(403, f"Requires the {role} role")
                raise HTTPException(err.status, err.detail, headers=err.headers)
            wait = limiter.acquire(principal.id)
            if wait > 0:
                raise HTTPException(
                    status_code=status.HTTP_429_TOO_MANY_REQUESTS,
                    detail="Rate limit exceeded",
                    headers={"Retry-After": retry_after_header(wait)},
                )
            return principal

        return dependency

    @app.get("/health")
    async def health() -> dict:
        return {"status": "ok"}

    @app.post("/query", response_model=QueryResponse)
    async def query(
        req: QueryRequest, _user: Principal = Depends(require_role(ROLE_USER))
    ) -> QueryResponse:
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

    @app.get("/me", response_model=MeResponse)
    async def me(principal: Principal = Depends(require_role(ROLE_USER))) -> MeResponse:
        """Who the API thinks the caller is, and their roles."""
        return MeResponse(
            id=principal.id,
            subject=principal.subject,
            issuer=principal.issuer,
            name=principal.name,
            roles=sorted(principal.roles),
        )

    @app.post("/admin/reload-index")
    async def reload_index(admin: Principal = Depends(require_role(ROLE_ADMIN))) -> dict:
        """Reopen the vector store and rebuild the graph, e.g. after scripts/build_index.py.

        The new graph is built first and swapped in atomically, so in-flight and
        concurrent queries keep working while it loads.
        """
        logger.info("Index reload requested by %s", admin.id)
        app.state.graph = await run_in_threadpool(_build_default_graph, settings)
        return {"status": "reloaded"}

    return app


app = create_app()
