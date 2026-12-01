from __future__ import annotations

import os
from dataclasses import dataclass

from dotenv import load_dotenv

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


def get_settings() -> Settings:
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
    )
