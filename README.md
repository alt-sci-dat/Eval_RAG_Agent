# Evaluated RAG Agent

A production-grade Retrieval-Augmented Generation (RAG) agent that answers
questions over a document corpus, is continuously evaluated with RAGAS, and
refuses to answer when its answer isn't grounded in the source documents.

Built with LangGraph, Gemini 2.5 Flash (Groq fallback), local MiniLM
embeddings, Chroma, FastAPI, and a two-tier GitHub Actions CI. Deployable free
on Hugging Face Spaces.

## Quickstart

```bash
uv venv --python 3.11
uv sync --extra dev --extra eval
uv run pytest -m "not llm"      # fast, deterministic tests (no API keys)
```

> Full quickstart, architecture, evaluation, and deployment docs are completed
> in the final task.
