# Evaluated RAG Agent

![CI](https://github.com/alt-sci-dat/Eval_RAG_Agent/actions/workflows/ci.yml/badge.svg)
![Python](https://img.shields.io/badge/python-3.11-blue)
![License](https://img.shields.io/badge/license-MIT-green)

A production-grade Retrieval-Augmented Generation (RAG) agent that answers
questions over a document corpus, is continuously evaluated with RAGAS, and
refuses to answer when its answer is not grounded in the source documents.

Built with LangGraph, Gemini 2.5 Flash (Groq fallback), local MiniLM
embeddings, Chroma, FastAPI, and a two-tier GitHub Actions CI. Deployable free
on Hugging Face Spaces.

---

## Architecture

```
User question
      |
      v
 [LangGraph agent]
      |
      +---> retrieve node  --> Chroma (MiniLM embeddings, top-k chunks)
      |
      +---> generate node  --> Gemini 2.5 Flash (Groq fallback)
      |
      +---> grade node     --> groundedness score (LLM-as-judge, 0-1)
                          --> guardrail: if score < 0.7, answer = "not confident"
      |
      v
 FastAPI /query  OR  Gradio UI (HF Spaces)
```

**Offline ingestion:** markdown files in `docs/corpus/` are chunked with
overlapping windows and embedded with MiniLM (all-MiniLM-L6-v2, runs locally,
free). The vectors are persisted to `./chroma_db/`.

**Evaluation:** RAGAS measures faithfulness, answer relevancy, and context
precision against a human-written test set in `eval/testset.json`. CI runs
deterministic tests on every push; a gated RAGAS job runs only when
`GEMINI_API_KEY` is set as a GitHub secret.

---

## Local Quickstart

### Prerequisites

- Python 3.11
- [uv](https://docs.astral.sh/uv/) (install via `curl -Ls https://astral.sh/uv/install.sh | sh`)
- A free Gemini API key from [aistudio.google.com](https://aistudio.google.com)
- (Optional) A free Groq API key from [console.groq.com](https://console.groq.com)

### 1. Clone and install

```bash
git clone https://github.com/alt-sci-dat/Eval_RAG_Agent.git
cd Eval_RAG_Agent
uv sync --extra dev --extra eval
```

### 2. Configure secrets

```bash
cp .env.example .env
# Edit .env and fill in GEMINI_API_KEY (and optionally GROQ_API_KEY)
```

### 3. Build the vector index

```bash
uv run python scripts/build_index.py
# Prints: Indexed N chunks into ./chroma_db
# Note: first run downloads the MiniLM model (~80 MB)
```

### 4. Start the FastAPI server

```bash
uv run uvicorn rag.api:app --port 8000
# Then open http://localhost:8000/health  ->  {"status": "ok"}
# POST http://localhost:8000/query  body: {"question": "..."}
```

---

## Running Tests

All Tier 1 tests are deterministic and require no API keys:

```bash
uv run python -m pytest -m "not llm" --cov   # tests + coverage gate (fail_under in pyproject)
uv run mypy                                  # type-check src/rag
uv run ruff check .                          # lint
./scripts/audit_deps.sh                      # pip-audit against .pip-audit-baseline
```

LLM-dependent tests (marked `@pytest.mark.llm`) are skipped automatically when
`GEMINI_API_KEY` is not set.

CI runs lint, mypy and the coverage-gated tests on every push and PR
(`.github/workflows/ci.yml`). `.github/workflows/security.yml` runs pip-audit on PRs,
on `main` and weekly; it fails on any vulnerability not listed in `.pip-audit-baseline`,
which records the known, accepted findings. Dependabot (`.github/dependabot.yml`) opens
weekly grouped upgrade PRs for Python packages and GitHub Actions.

---

## Observability

The API (`rag.api`) is instrumented by `src/rag/observability.py`:

- **Structured logs.** One JSON object per line on stdout with `request_id`, and
  `trace_id`/`span_id` when tracing is on. Each request ends with a `request completed`
  line carrying route, status, `duration_ms`, LLM call count, input/output tokens and
  estimated cost in USD. Set `LOG_FORMAT=text` for human-readable local logs.
- **Request IDs.** An incoming `X-Request-ID` is kept (if it is a safe token) or a new
  one is generated; it is returned in the response header and attached to every log line.
- **Metrics** at `GET /metrics` (Prometheus format; disable with `METRICS_ENABLED=false`):
  `http_requests_total`, `http_request_duration_seconds`, `llm_requests_total`,
  `llm_request_duration_seconds`, `llm_tokens_total{kind=input|output}`,
  `llm_cost_usd_total`, `llm_fallbacks_total`, `rag_groundedness_score`,
  `rag_refusals_total`. Costs use list prices in `DEFAULT_PRICES`; override them with
  `LLM_PRICES_JSON` when providers change pricing.
- **Tracing.** OpenTelemetry spans for each HTTP request, each graph node
  (`rag.retrieve`, `rag.generate`, `rag.grade`) and each LLM call (with model and token
  attributes). Spans are exported only when `OTEL_EXPORTER_OTLP_ENDPOINT` is set and the
  `otlp` extra is installed (`uv sync --extra otlp`); this works with any OTLP backend
  (Jaeger, Tempo, Honeycomb, Datadog, Grafana Cloud).

---

## Running the RAGAS Evaluation

The eval pipeline calls Gemini to judge faithfulness, answer relevancy, and
context precision against `eval/testset.json`. Requires `GEMINI_API_KEY` in
your environment.

```bash
uv run python scripts/run_eval.py
# Prints RAGAS scores per metric and exits non-zero if thresholds fail:
#   faithfulness >= 0.7
#   answer_relevancy >= 0.7
#   context_precision >= 0.6
```

---

## Deploying to Hugging Face Spaces

1. Create a free account at [huggingface.co](https://huggingface.co), then
   click **New Space**, choose SDK: **Gradio**, and select free CPU hardware.

2. Push this repository to the Space's git remote (or connect your GitHub repo
   in the Space settings). The Space root must contain `app.py` and
   `requirements.txt` — both are already present.

3. In the Space **Settings → Variables and secrets**, add `GEMINI_API_KEY`
   (required) and optionally `GROQ_API_KEY` (enables the Groq fallback LLM).

4. The Space builds automatically when you push. On first boot it downloads the
   MiniLM embedding model and builds the Chroma index from `docs/corpus/`.

5. Note: the free-tier cold start (model download + index build) takes about
   one minute on the very first run. Subsequent queries are fast.

---

## Concepts Explained

### What is RAG (Retrieval-Augmented Generation)?

RAG is a pattern that combines a search engine with a language model. Instead
of asking the LLM to answer from memory (which can hallucinate), you first
retrieve the most relevant passages from a trusted document corpus, then ask
the LLM to answer using only those passages as context. This grounds the answer
in real source material and makes it auditable — you can always point to the
exact document chunk that supports the response.

### What is agent evaluation?

Evaluation means measuring answer quality with numbers, not gut feel. RAGAS
provides three key metrics: **faithfulness** (what fraction of the answer's
claims are actually supported by the retrieved context — a hallucination
detector), **answer relevancy** (does the answer address what was asked), and
**context precision** (were the retrieved chunks actually useful for answering
the question). Running these automatically in CI catches regressions before
they reach users.

### What is hallucination?

Hallucination is when a language model confidently states something that is
false or not present in its context. LLMs are trained to produce fluent,
plausible-sounding text, which means they can invent facts, dates, names, or
statistics that were never in the source documents. It is one of the biggest
reliability risks in production LLM systems. Faithfulness scoring directly
measures how often this happens.

### What are guardrails?

A guardrail is a safety check added after the LLM generates an answer. In this
project, a second LLM call grades the answer's groundedness on a 0-to-1 scale:
"does every claim in this answer have support in the retrieved context?" If the
score falls below the threshold (default 0.7), the system suppresses the
generated answer and returns a fixed "not confident" message instead. This
trades recall (sometimes refusing to answer) for trustworthiness (never
confidently lying). The threshold is configurable via the
`GROUNDEDNESS_THRESHOLD` environment variable.

---

## Project Structure

```
.
├── src/rag/
│   ├── config.py       # Settings dataclass + env loading
│   ├── ingest.py       # Document loading + chunking
│   ├── vectorstore.py  # Chroma + MiniLM embeddings
│   ├── llm.py          # ResilientLLM (Gemini + Groq fallback)
│   ├── graph.py        # LangGraph state machine (retrieve → generate → grade)
│   ├── guardrail.py    # Groundedness scoring + apply()
│   ├── evaluate.py     # RAGAS dataset builder + threshold checker
│   └── api.py          # FastAPI app with /health and /query
├── docs/corpus/        # Markdown knowledge base (billing, auth, deployment)
├── eval/testset.json   # Human-written Q&A pairs for RAGAS
├── scripts/
│   ├── build_index.py  # CLI: embed corpus into Chroma
│   └── run_eval.py     # CLI: run RAGAS and check thresholds
├── tests/              # Pytest test suite (Tier 1: no API keys required)
├── app.py              # Gradio entrypoint for Hugging Face Spaces
├── requirements.txt    # HF Spaces dependency list
├── .github/workflows/  # Two-tier CI (deterministic + gated RAGAS eval)
└── pyproject.toml      # uv/pip project definition
```

---

## Tech Stack

| Layer | Technology |
|---|---|
| Agent framework | LangGraph |
| Primary LLM | Gemini 2.5 Flash (free tier) |
| Fallback LLM | Groq — Llama 3.3 70B (free tier) |
| Embeddings | all-MiniLM-L6-v2 (local, free) |
| Vector store | Chroma (persisted to `./chroma_db`) |
| Evaluation | RAGAS |
| API server | FastAPI + Uvicorn |
| UI | Gradio (Hugging Face Spaces) |
| Dependency mgmt | uv |
| Linter | ruff |
| CI | GitHub Actions |
