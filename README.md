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
export AUTH_MODE=dev DEV_JWT_SECRET=$(openssl rand -hex 32)
uv run uvicorn rag.api:app --port 8000
# Then open http://localhost:8000/health  ->  {"status": "ok"}
TOKEN=$(uv run python -m rag.auth mint --sub alice)
curl -X POST http://localhost:8000/query \
  -H "Authorization: Bearer $TOKEN" -H "Content-Type: application/json" \
  -d '{"question": "When do access tokens expire?"}'
```

Dev mode signs tokens with a local secret, for development only. In production
the API validates tokens from your company's identity provider; see
[Authentication and roles](#authentication-and-roles).

---

## Running in production

### Authentication and roles

Every endpoint except `/health` needs `Authorization: Bearer <access token>`.
Each caller is a user identified by the token's issuer and `sub`, and has a
role:

| Role | Can call |
|---|---|
| `user` | `POST /query`, `GET /me` |
| `admin` | everything a user can, plus `POST /admin/reload-index` (reopen the vector store after `scripts/build_index.py`) |

`AUTH_MODE` picks where tokens come from:

| Mode | Use | Tokens |
|---|---|---|
| `oidc` *(default)* | Production | Access tokens from your OpenID Connect provider (Microsoft Entra ID, Okta, Keycloak, Auth0, Google). The API discovers the provider's signing keys from `OIDC_ISSUER`, caches them, and checks signature, `iss`, `aud`, `exp` and `nbf`. Only asymmetric algorithms are accepted. |
| `dev` | Local development, CI | HS256 tokens signed with `DEV_JWT_SECRET` (32+ chars). Mint one with `python -m rag.auth mint --sub alice [--role admin] [--ttl 3600]`. |
| `none` | Local only | No authentication; every caller is one anonymous `user`. |

The API refuses to start in `oidc` mode until `OIDC_ISSUER` and
`OIDC_AUDIENCE` are set, and in `dev` mode without a long enough secret.

| Setting | Default | Behaviour |
|---|---|---|
| `OIDC_ISSUER` | *(required for oidc)* | Issuer URL, e.g. `https://login.microsoftonline.com/<tenant>/v2.0`, `https://<org>.okta.com/oauth2/default`, `https://<host>/realms/<realm>`. |
| `OIDC_AUDIENCE` | *(required for oidc)* | This API's audience (`aud`), e.g. its Entra application ID URI. Tokens issued for other apps are rejected. |
| `OIDC_JWKS_URL` | *(discovered)* | Set to skip `/.well-known/openid-configuration` discovery. |
| `OIDC_ALGORITHMS` | `RS256` | Accepted signing algorithms (comma-separated). |
| `OIDC_ROLES_CLAIM` | `roles` | Claim holding role values. Dotted paths work (`realm_access.roles` for Keycloak); space-separated strings such as `scp` work too. Entra app roles and Okta custom claims use `roles`/`groups`. |
| `AUTH_ADMIN_ROLES` | `admin` | Role values that grant `admin`. |
| `AUTH_USER_ROLES` | *(empty)* | If set, a token needs one of these (or an admin role) to be a `user`; otherwise → `403`. If empty, every valid token is a `user`. |
| `AUTH_LEEWAY_S` | `30` | Allowed clock skew for `exp`/`nbf`. |

Missing, expired or invalid tokens → `401` with `WWW-Authenticate: Bearer`;
a valid token without the needed role → `403`; an unreachable identity
provider → `503`. `GET /me` shows how the API sees the caller.

### Limits

All limits are environment variables (see `.env.example`):

| Setting | Default | Behaviour |
|---|---|---|
| `RATE_LIMIT_PER_MINUTE` | `30` | Token bucket per user. Over the limit → `429` with `Retry-After`. `0` disables. |
| `MAX_QUESTION_CHARS` | `2000` | Longer or blank questions → `422`. |
| `MAX_REQUEST_BYTES` | `16384` | Larger request bodies → `413` (also enforced for chunked uploads). |
| `REQUEST_TIMEOUT_S` | `60` | Total budget for one `/query`; exceeded → `504`. |
| `LLM_TIMEOUT_S` / `LLM_MAX_RETRIES` | `30` / `2` | Per-call timeout and SDK retries for Gemini and Groq. |

`/health` is unauthenticated so load balancers can probe it. The endpoints are
`async`; the LangGraph pipeline runs in a worker thread so slow LLM calls do not
block other requests.

The rate limiter is in-process, so limits apply per worker. Run one uvicorn
worker per container and scale with replicas; for a hard global limit across
replicas, also rate-limit at your API gateway.

### Docker

```bash
docker build -t eval-rag-agent .
docker run -p 8000:8000 -e OIDC_ISSUER=https://idp.example.com -e OIDC_AUDIENCE=api://rag \
  -e GEMINI_API_KEY=... eval-rag-agent
```

The image installs exactly what `uv.lock` pins, runs as a non-root user, bakes
in the MiniLM model and the Chroma index (so it starts offline), and has a
`HEALTHCHECK` on `/health`. Behind a reverse proxy, set `FORWARDED_ALLOW_IPS` to
the proxy's address so client IPs are taken from `X-Forwarded-For`.

### Dependencies

`uv.lock` is the source of truth. `requirements.txt` (used by Hugging Face
Spaces) is generated from it, and CI fails if it drifts:

```bash
uv export --frozen --no-dev --extra ui --no-hashes --output-file requirements.txt
```

---

## Running Tests

All Tier 1 tests are deterministic and require no API keys:

```bash
uv run python -m pytest -m "not llm"
# Expected: all pass (tests that download the MiniLM model need network access)
```

LLM-dependent tests (marked `@pytest.mark.llm`) are skipped automatically when
`GEMINI_API_KEY` is not set.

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
│   ├── security.py     # API-key auth, rate limiter, body-size middleware
│   └── api.py          # FastAPI app with /health and /query
├── docs/corpus/        # Markdown knowledge base (billing, auth, deployment)
├── eval/testset.json   # Human-written Q&A pairs for RAGAS
├── scripts/
│   ├── build_index.py  # CLI: embed corpus into Chroma
│   └── run_eval.py     # CLI: run RAGAS and check thresholds
├── tests/              # Pytest test suite (Tier 1: no API keys required)
├── app.py              # Gradio entrypoint for Hugging Face Spaces
├── requirements.txt    # HF Spaces deps, generated from uv.lock
├── Dockerfile          # Production image (non-root, baked index, healthcheck)
├── .github/workflows/  # CI (tests + gated RAGAS eval) and build (lock drift, Docker)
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
