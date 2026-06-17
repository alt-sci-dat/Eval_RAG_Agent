"""Build the persistent Chroma index from docs/corpus."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent / "src"))

from rag.config import get_settings
from rag.ingest import load_documents, chunk_documents
from rag.vectorstore import get_embeddings, build_vectorstore


def main() -> None:
    s = get_settings()
    docs = load_documents("docs/corpus")
    chunks = chunk_documents(docs, s.chunk_size, s.chunk_overlap)
    emb = get_embeddings(s.embedding_model)
    build_vectorstore(chunks, emb, s.chroma_dir, s.collection_name)
    print(f"Indexed {len(chunks)} chunks into {s.chroma_dir}")


if __name__ == "__main__":
    main()
