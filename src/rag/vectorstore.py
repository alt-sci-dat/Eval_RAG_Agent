from __future__ import annotations

from langchain_chroma import Chroma
from langchain_core.documents import Document


def get_embeddings(model_name: str):
    from langchain_huggingface import HuggingFaceEmbeddings

    return HuggingFaceEmbeddings(
        model_name=model_name,
        encode_kwargs={"normalize_embeddings": True},
    )


def make_chroma_client(settings):
    """A Chroma client for the configured store.

    With CHROMA_HOST set this is an HTTP client for a shared Chroma server, which is
    what lets several API replicas serve the same index. Otherwise it is the embedded
    on-disk store at CHROMA_DIR (one process per directory).
    """
    import chromadb
    from chromadb.config import Settings as ChromaSettings

    chroma_settings = ChromaSettings(anonymized_telemetry=False)
    if settings.chroma_host:
        headers = {}
        if settings.chroma_auth_token:
            headers["Authorization"] = f"Bearer {settings.chroma_auth_token}"
        return chromadb.HttpClient(
            host=settings.chroma_host,
            port=settings.chroma_port,
            ssl=settings.chroma_ssl,
            headers=headers or None,
            settings=chroma_settings,
        )
    return chromadb.PersistentClient(path=settings.chroma_dir, settings=chroma_settings)


def build_vectorstore(
    chunks: list[Document],
    embeddings,
    persist_dir: str | None,
    collection_name: str,
    client=None,
    ids: list[str] | None = None,
) -> Chroma:
    if client is not None:
        return Chroma.from_documents(
            documents=chunks,
            embedding=embeddings,
            client=client,
            collection_name=collection_name,
            ids=ids,
        )
    return Chroma.from_documents(
        documents=chunks,
        embedding=embeddings,
        persist_directory=persist_dir,
        collection_name=collection_name,
        ids=ids,
    )


def load_vectorstore(
    embeddings, persist_dir: str | None, collection_name: str, client=None
) -> Chroma:
    if client is not None:
        return Chroma(
            embedding_function=embeddings,
            client=client,
            collection_name=collection_name,
        )
    return Chroma(
        embedding_function=embeddings,
        persist_directory=persist_dir,
        collection_name=collection_name,
    )


def retrieve(vs: Chroma, query: str, k: int) -> list[Document]:
    return vs.similarity_search(query, k=k)
