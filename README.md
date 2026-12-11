# IT Support RAG Assistant (Backend)

FastAPI and LangGraph backend for an enterprise IT support and employee self-service assistant. It combines a self-correcting Agentic RAG pipeline over internal IT documentation (Pinecone) with domain-restricted web search fallback (Tavily), three-layer input guardrails, SQLite workflow auditing, and Langfuse observability.

---

## Key Capabilities

- **Agentic RAG Workflow (LangGraph)**: Classifies queries into knowledge-base retrieval (`kb`), brief conversational replies (`direct`), benign off-topic refusals (`out_of_scope`), or unsafe refusals (`blocked`), grades retrieved evidence, rewrites weak queries when retries are enabled, and falls back to trusted IT vendor domains via Tavily when needed.
- **Hosted Vector Search & Embeddings**: Uses Pinecone (`PineconeVectorStore` + `PineconeEmbeddings` with `multilingual-e5-large`, 1024 dimensions) so the service runs cleanly in serverless environments with zero local PyTorch/GPU overhead.
- **Domain-Aware Document Ingestion**: Extracts structured Markdown from `.pdf` (via `pymupdf4llm` with page markers), `.docx` (preserving headings, lists, and Markdown tables), `.md`, `.markdown`, and `.txt` files, then chunks documents with specialized strategies per `document_type` (`faq`, `policy`, `program`, `operational`, `technical`, `general`).
- **3-Layer Guardrails & Rate Limiting**: Sanitizes control characters and spam patterns, enforces per-IP and global sliding-window rate limits (`429` + `Retry-After`), masks accidental PII/secrets before anything hits external APIs or logs, and blocks prompt injection / exfiltration attempts deterministically.
- **Admin Audit Trail & Observability**: Persists workflow metadata, citations, execution traces, confidence, and latency in SQLite (`audit.db`) and flushes OpenTelemetry-backed traces to Langfuse per request.

---

## Architecture

### System Architecture

```mermaid
flowchart LR
    Client["Frontend SPA (React + Vite)"] -->|"HTTPS JSON / Multipart + X-API-Key"| FastAPI["FastAPI App (app.py / main.py)"]

    subgraph API["API & Guardrail Layer"]
        CORS["CORS Middleware (CORS_ORIGINS + Expose Retry-After)"]
        RL["SlidingWindowRateLimiter (Per-IP & Global)"]
        Auth["Admin API Key Auth (X-API-Key)"]
        Guard["Layer 2 Guardrails (PII Redaction & Injection Check)"]
    end

    FastAPI --> CORS --> RL --> Guard
    FastAPI --> Auth

    Guard -->|"Sanitized Query"| Graph["LangGraph Workflow (CompiledStateGraph)"]
    Auth -->|"/ingest & /audit"| Ingest["Ingestion Pipeline (Loaders & Splitter)"]
    Auth -->|"/audit"| AuditDB[("SQLite Audit DB (audit.db)")]

    subgraph Providers["External Managed Services"]
        Groq["Groq LPU Inference (gpt-oss-120b & gpt-oss-20b)"]
        Pinecone[("Pinecone Vector Store + Hosted Embeddings")]
        Tavily["Tavily Web Search (12 Trusted IT Domains)"]
        Langfuse["Langfuse Cloud (Traces & Spans)"]
    end

    Graph <-->|"Route, Grade, Rewrite, Generate"| Groq
    Graph <-->|"Retrieve Top-K Chunks"| Pinecone
    Graph <-->|"Fallback Search"| Tavily
    Ingest -->|"Embed & Upsert Batches"| Pinecone
    Graph -->|"Log Execution"| AuditDB
    Graph -->|"Per-Request Flush"| Langfuse
    Ingest -->|"Ingestion Span + Flush"| Langfuse
```

### Agentic RAG Graph (`LangGraph`)

Before the graph executes, `handle_chat` (`src/it_support_rag_assistant/services/chat_service.py`) runs `redact_sensitive_data` and `detect_prompt_injection`. Injection attempts are refused and audited immediately with zero LLM or retrieval calls.

```mermaid
flowchart TD
    Start(["START"]) --> Router["router_node (fast LLM)"]

    Router -->|"route = 'kb'"| RetrieveKB["retrieve_kb_node (Pinecone top-k)"]
    Router -->|"route = 'direct'"| Fallback["fallback_answer_node (direct mode)"]
    Router -->|"route = 'out_of_scope'"| OutOfScope["out_of_scope_answer_node (0 LLM calls)"]
    Router -->|"route = 'blocked'"| Blocked["blocked_answer_node (0 LLM calls)"]

    RetrieveKB --> GradeKB["grade_kb_node (fast LLM)"]
    GradeKB -->|"kb_grade = 'good'"| GenerateKB["generate_kb_node (primary LLM)"]
    GradeKB -->|"kb_grade = 'weak' and retries below max_retries"| Rewrite["rewrite_query_node (fast LLM)"]
    Rewrite --> RetrieveKB
    GradeKB -->|"kb_grade = 'weak' and retries at max_retries"| WebSearch["web_search_node (Tavily)"]

    WebSearch --> GradeWeb["grade_web_node (fast LLM)"]
    GradeWeb -->|"web_grade = 'good'"| GenerateWeb["generate_web_node (primary LLM)"]
    GradeWeb -->|"web_grade = 'weak'"| Fallback

    GenerateKB --> End(["END"])
    GenerateWeb --> End
    Fallback --> End
    OutOfScope --> End
    Blocked --> End
```

- **Trusted Web Search Domains**: `web_search_node` restricts Tavily queries to official enterprise documentation domains (`learn.microsoft.com`, `support.microsoft.com`, `support.apple.com`, `docs.servicenow.com`, `help.salesforce.com`, `help.sap.com`, `community.workday.com`, `help.okta.com`, `help.duo.com`, `community.cisco.com`, `support.zoom.com`, `support.atlassian.com`).
- **Model Split**: Routing, grading, and query rewriting use `FAST_LLM_MODEL` (`openai/gpt-oss-20b`), while final grounded generation uses `LLM_MODEL` (`openai/gpt-oss-120b`).

### Document Ingestion Pipeline

1. **Extraction (`ingestion/loaders.py`)**:
   - `.pdf`: Extracted via `pymupdf4llm.to_markdown(..., page_chunks=True)` with `<!-- PAGE:{n} -->` markers for accurate citation page ranges.
   - `.docx`: Iterates document body paragraphs and tables in order via `python-docx`, converting styled headings, lists, and tables to Markdown.
   - `.md`, `.markdown`, `.txt`: Read as normalized UTF-8 text.
2. **Structure- & Domain-Aware Chunking (`ingestion/splitter.py`)**:
   - Splits headers with `MarkdownHeaderTextSplitter` (`h1`–`h4`) and strips page markers into `page_label` metadata.
   - Preserves Markdown tables cleanly and applies type-specific grouping for `faq` (Q&A pairs), `policy` (clauses and qualifiers like exceptions/restrictions), `program` (eligibility, deadlines, procedures), and `operational` (warnings, stop conditions, escalation steps), prepending contextual document/section headers to chunks (`chunk_size=750`, `chunk_overlap=120` by default).
3. **Embedding & Upsert (`rag/embeddings.py`, `rag/vectorstore.py`)**:
   - Lazily initializes cached `PineconeEmbeddings` and verifies/creates the serverless Pinecone index (`metric="cosine"`, `aws`/`us-east-1`, `1024` dims) before upserting chunks in batches of 100.

---

## Security & Guardrails

1. **Layer 1 — Schema & API Rate Limits (`schemas/chat.py`, `api/deps.py`)**:
   - Strips control characters, enforces `1..4000` character bounds, rejects symbol-only or `>=30` repeated-character spam queries, and validates `session_id` against `^[a-zA-Z0-9._:-]{1,128}$`.
   - Enforces sliding-window rate limits per client IP (`X-Forwarded-For` first hop) and globally across the process (`3/min` per IP, `4/min` global by default), returning HTTP `429` with `Retry-After` exposed via CORS.
2. **Layer 2 — PII/Secret Redaction & Injection Gate (`core/guardrails.py`)**:
   - Masks key-value secrets (`password`, `api_key`, `access_token`, etc.), known token prefixes (`Bearer`, `sk-`, `pk-`, `gsk-`, `pcsk-`, `tvly-`, `AKIA...`), SSNs, and Luhn-validated card numbers before sending text to Groq, Tavily, SQLite, or Langfuse.
   - Intercepts high-confidence instruction-override, jailbreak, and secret-exfiltration attempts before any LLM call.
3. **Layer 3 — Scope Routing & Admin Key Auth (`graph/nodes.py`, `api/deps.py`)**:
   - Non-IT requests and unsafe prompts route to deterministic zero-LLM-call refusal nodes (`out_of_scope_answer_node`, `blocked_answer_node`).
   - `/api/v1/ingest` and `/api/v1/audit` require `X-API-Key` verified with `secrets.compare_digest`.

---

## Tech Stack

- **Runtime**: Python `>=3.13` (`uv` package manager)
- **Web Framework**: FastAPI `0.165.0`, Uvicorn (`[standard]`), Pydantic v2 & `pydantic-settings`
- **Orchestration & AI**: LangGraph `1.2.24`, LangChain Core/Community, `langchain-groq`, `langchain-pinecone`, `langchain-tavily`
- **Vector Store & Embeddings**: Pinecone Serverless + `PineconeEmbeddings` (`multilingual-e5-large`)
- **Document Parsing**: `pymupdf` (`pymupdf4llm`), `pypdf`, `python-docx`
- **Storage & Observability**: SQLite (`sqlite3` in WAL mode), Langfuse `>=5.3.0`, LangSmith (optional)

---

## Project Structure

```text
IT-support-RAG-assistant/
├── app.py                              # Root Vercel ASGI entrypoint (imports main:app)
├── vercel.json                         # Vercel bundle exclusions for serverless packaging
├── .vercelignore                       # Excludes tests, data, notebooks, and local env files
├── pyproject.toml                      # Project metadata, runtime deps, dev test group
├── requirements.txt                    # Pinned runtime requirements
├── uv.lock                             # Reproducible lockfile (no PyTorch/CUDA dependencies)
├── scripts/
│   ├── ingest_sample_kb.py             # CLI batch ingestor for data/sample_kb/
│   └── run_app.py                      # Local Uvicorn launcher script
├── src/it_support_rag_assistant/
│   ├── __init__.py                     # CLI argument parser & Uvicorn runner
│   ├── main.py                         # FastAPI factory, lifespan, CORS configuration
│   ├── api/
│   │   ├── deps.py                     # Admin X-API-Key auth & sliding-window rate limiter
│   │   └── v1/
│   │       ├── router.py               # /api/v1 route registration
│   │       ├── health.py               # /health and /ready probes
│   │       ├── chat.py                 # POST /chat
│   │       ├── ingest.py               # POST /ingest
│   │       └── audit.py                # GET /audit and GET /audit/{record_id}
│   ├── core/
│   │   ├── config.py                   # Pydantic Settings loaded from env / .env
│   │   ├── guardrails.py               # Secret/PII redaction, injection check, rate limiter
│   │   ├── logging.py                  # Stdout logging formatter
│   │   └── tracing.py                  # Langfuse spans, CallbackHandler, flush/shutdown
│   ├── graph/
│   │   ├── state.py                    # GraphState TypedDict
│   │   ├── prompts.py                  # System, router, grader, rewrite, answer prompts
│   │   ├── nodes.py                    # LangGraph node implementations & citation builders
│   │   ├── edges.py                    # Conditional edge routing functions
│   │   └── workflow.py                 # StateGraph definition & compilation
│   ├── ingestion/
│   │   ├── loaders.py                  # PDF, DOCX, Markdown, and TXT extractors
│   │   ├── splitter.py                 # Structure- & document-type-aware text splitter
│   │   └── pipeline.py                 # Load -> split -> embed -> upsert orchestration
│   ├── rag/
│   │   ├── embeddings.py               # Cached PineconeEmbeddings factory
│   │   ├── llm.py                      # ChatGroq primary and fast LLM factories
│   │   └── vectorstore.py              # Pinecone index provisioning, retriever, batch upsert
│   ├── schemas/
│   │   ├── chat.py                     # ChatRequest (Layer 1 validation), ChatResponse, citations
│   │   ├── ingest.py                   # IngestResponse
│   │   └── audit.py                    # AuditRecord, AuditListResponse
│   └── services/
│       ├── audit_service.py            # SQLite schema init, logging, and queries
│       ├── chat_service.py             # Guardrails, workflow execution, tracing flush, auditing
│       └── ingest_service.py           # Multipart validation, temp storage, cleanup, tracing
└── tests/                              # Pytest unit and FastAPI integration test suite
```

---

## API Reference

All endpoints are mounted under `API_V1_PREFIX` (default `/api/v1`).

| Method | Path | Auth | Description |
| :--- | :--- | :--- | :--- |
| `GET` | `/api/v1/health` | Public | Liveness check (`{"status": "ok"}`). |
| `GET` | `/api/v1/ready` | Public | Initializes/verifies SQLite audit DB (`{"status": "ready"}` or `503`). |
| `POST` | `/api/v1/chat` | Rate-limited | Runs guardrails + LangGraph RAG workflow; returns answer, `answer_source`, `confidence`, `sources`, `trace`, `audit_id`, `session_id`. |
| `POST` | `/api/v1/ingest` | `X-API-Key` | Multipart upload (`file`, optional `document_type`); supports `.pdf`, `.docx`, `.md`, `.markdown`, `.txt` up to 20 MB. |
| `GET` | `/api/v1/audit` | `X-API-Key` | Paginated audit log list (`limit` 1–200, `offset`, optional `session_id`). |
| `GET` | `/api/v1/audit/{record_id}` | `X-API-Key` | Fetch a single workflow audit record by ID. |

---

## Environment Variables

| Variable | Default | Description |
| :--- | :--- | :--- |
| `APP_NAME` | `IT Support RAG Assistant` | FastAPI application title. |
| `APP_ENV` | `development` | Environment name (`development` enables `--reload` in CLI, `production` disables it). |
| `DEBUG` | `false` | FastAPI debug mode flag. |
| `API_V1_PREFIX` | `/api/v1` | Router prefix for v1 API endpoints. |
| `CORS_ORIGINS` | `http://localhost:5173,http://127.0.0.1:5173` | Comma-separated allowed browser origins (`*` allowed with `allow_credentials=False`). |
| `GROQ_API_KEY` | `""` (Required) | Groq API key for `ChatGroq`. |
| `LLM_MODEL` | `openai/gpt-oss-120b` | Primary model for final answer generation. |
| `FAST_LLM_MODEL` | `openai/gpt-oss-20b` | Fast model for routing, grading, and query rewriting. |
| `EMBEDDING_MODEL` | `multilingual-e5-large` | Pinecone hosted embedding model name. |
| `EMBEDDING_DIMENSION` | `1024` | Vector dimension passed when creating the Pinecone index. |
| `PINECONE_API_KEY` | `""` (Required) | Pinecone API key for vector search and hosted embeddings. |
| `PINECONE_INDEX_NAME` | `it-support-rag` | Pinecone serverless index name (e.g. `it-support-rag-v2`). |
| `PINECONE_NAMESPACE` | `""` | Optional Pinecone namespace (e.g. `company-it-kb`). |
| `TOP_K` | `4` | Number of KB chunks / Tavily results retrieved per query. |
| `TAVILY_API_KEY` | `""` (Optional) | Enables trusted IT web fallback; web search is skipped if blank. |
| `MAX_RETRIES` | `0` | Max KB query-rewrite attempts before falling back to web search. |
| `ADMIN_API_KEY` | `change-me` | Secret header value (`X-API-Key`) for `/ingest` and `/audit` — **must be rotated in production**. |
| `CHAT_RATE_LIMIT_REQUESTS` | `3` | Max `/chat` requests per client IP within `CHAT_RATE_LIMIT_WINDOW_SECONDS`. |
| `CHAT_GLOBAL_RATE_LIMIT_REQUESTS` | `4` | Max global `/chat` requests across all clients within the window. |
| `CHAT_RATE_LIMIT_WINDOW_SECONDS` | `60` | Sliding rate-limit window duration in seconds. |
| `AUDIT_DB_PATH` | `data/audit.db` | SQLite audit DB path (set to `/tmp/audit.db` on read-only serverless platforms). |
| `UPLOAD_DIR` | `uploads` | Temporary upload staging directory (set to `/tmp/uploads` on serverless platforms). |
| `SAMPLE_KB_DIR` | `data/sample_kb` | Default directory scanned by `scripts/ingest_sample_kb.py`. |
| `LANGFUSE_TRACING_ENABLED` | `true` | Enables Langfuse tracing when both Langfuse keys are provided. |
| `LANGFUSE_PUBLIC_KEY` | `""` (Optional) | Langfuse project public key. |
| `LANGFUSE_SECRET_KEY` | `""` (Optional) | Langfuse project secret key. |
| `LANGFUSE_BASE_URL` | `https://cloud.langfuse.com` | Langfuse host URL (e.g. `https://us.cloud.langfuse.com`). |
| `LANGCHAIN_TRACING_V2` | `false` | Optional LangSmith tracing toggle. |
| `LANGCHAIN_API_KEY` | `""` (Optional) | LangSmith API key. |
| `LANGCHAIN_PROJECT` | `it-support-rag-assistant` | LangSmith project name. |

---

## Local Setup & Running

### 1. Install Dependencies

Requires Python `>=3.13` and [`uv`](https://docs.astral.sh/uv/):

```bash
uv sync
```

### 2. Configure Environment

Create `.env` in the repository root with your keys:

```env
GROQ_API_KEY=your-groq-key
PINECONE_API_KEY=your-pinecone-key
PINECONE_INDEX_NAME=
PINECONE_NAMESPACE=
TAVILY_API_KEY=your-tavily-key
ADMIN_API_KEY=replace-with-strong-secret
```

### 3. Ingest the Sample Knowledge Base

Place `.pdf`, `.docx`, `.md`, or `.txt` documents in `data/sample_kb/` (or pass `--dir`) and run:

```bash
# Optional dry run (parses and chunks locally without calling Pinecone)
uv run python scripts/ingest_sample_kb.py --dry-run

# Create/verify the 1024-dim Pinecone index and upload chunks
uv run python scripts/ingest_sample_kb.py
```

### 4. Start the API Server

```bash
uv run it-support-rag-assistant
# or
uv run uvicorn it_support_rag_assistant.main:app --host 127.0.0.1 --port 8000 --reload
```

Interactive OpenAPI docs are available locally at `http://127.0.0.1:8000/docs`.

---

## Testing

The test suite mocks external providers (Groq, Pinecone, Tavily, Langfuse) and uses isolated temporary directories:

```bash
uv run pytest
```

Current suite coverage: **56 tests** across `tests/test_api.py`, `tests/test_audit.py`, `tests/test_embeddings.py`, `tests/test_graph.py`, `tests/test_guardrails.py`, `tests/test_ingestion.py`, `tests/test_tracing.py`, and `tests/test_vectorstore.py`.

---

## Deployment (Vercel Hobby / Fluid Compute)

This repository includes `app.py`, `vercel.json`, and `.vercelignore` preconfigured for Vercel's Python 3.13 runtime (`uv.lock` + `pyproject.toml`):

1. Push the repository to GitHub (keep `.env`, `data/`, and `.venv/` excluded).
2. Import the repository into Vercel with **Fluid Compute** enabled.
3. Configure production environment variables in Vercel:
   - `APP_ENV=production`
   - `AUDIT_DB_PATH=/tmp/audit.db`
   - `UPLOAD_DIR=/tmp/uploads`
   - `PINECONE_INDEX_NAME=`
   - `PINECONE_NAMESPACE=`
   - `GROQ_API_KEY`, `PINECONE_API_KEY`, `TAVILY_API_KEY`, `ADMIN_API_KEY` (and optional `LANGFUSE_*`)
   - `CORS_ORIGINS=https://<your-frontend-domain>` (comma-separated, no trailing slashes)
4. Verify `GET /api/v1/health` and `GET /api/v1/ready` after deployment.

> **Serverless caveats**: Vercel Functions cap inbound HTTP payloads at **4.5 MB** on the Hobby tier (uploads larger than 4.5 MB to `/api/v1/ingest` return `413`), `/tmp/audit.db` resets across cold function instances, and the in-memory `SlidingWindowRateLimiter` operates per warm instance.
