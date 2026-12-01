from __future__ import annotations

from contextlib import asynccontextmanager

from typing import Any

from fastapi import FastAPI
from pydantic import BaseModel

from rag.observability import install_observability


class QueryRequest(BaseModel):
    question: str


class QueryResponse(BaseModel):
    answer: str
    confident: bool
    groundedness: float
    sources: list[str]


def _build_default_graph() -> Any:
    from rag.config import get_settings
    from rag.graph import build_graph
    from rag.llm import get_llm
    from rag.vectorstore import get_embeddings, load_vectorstore

    s = get_settings()
    emb = get_embeddings(s.embedding_model)
    vs = load_vectorstore(emb, s.chroma_dir, s.collection_name)
    return build_graph(vs, get_llm(s), s)


def create_app(graph: Any = None) -> FastAPI:
    @asynccontextmanager
    async def lifespan(app: FastAPI):
        # Build the real graph lazily on startup, unless one was injected (tests).
        if not hasattr(app.state, "graph") or app.state.graph is None:
            app.state.graph = _build_default_graph()
        yield

    app = FastAPI(title="Evaluated RAG Agent", lifespan=lifespan)

    install_observability(app)

    if graph is not None:
        app.state.graph = graph

    @app.get("/health")
    def health() -> dict:
        return {"status": "ok"}

    @app.post("/query", response_model=QueryResponse)
    def query(req: QueryRequest) -> QueryResponse:
        out = app.state.graph.invoke({"question": req.question})
        sources = sorted({d.metadata.get("source", "") for d in out.get("documents", [])})
        return QueryResponse(
            answer=out["answer"],
            confident=out.get("confident", True),
            groundedness=out.get("groundedness", 0.0),
            sources=[s for s in sources if s],
        )

    return app


app = create_app()
