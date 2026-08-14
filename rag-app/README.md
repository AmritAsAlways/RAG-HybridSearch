# Hybrid RAG (BM25 + Vector + RRF)

A light, local-first RAG app: upload documents, ask questions, get back the
most relevant chunks — retrieved with **BM25 (lexical)** and **vector
search (semantic)**, merged with **Reciprocal Rank Fusion (RRF)**.

No external services required. Vector DB is embedded (Chroma, file-based),
BM25 index is in-memory + JSON-persisted, embeddings run locally via
`sentence-transformers` by default.

## Why hybrid?

- **BM25** catches exact keyword/entity matches (names, codes, jargon) that
  embeddings sometimes blur.
- **Vector search** catches paraphrases and conceptually related passages
  that share no vocabulary.
- **RRF** combines their two rankings using rank position only (`1/(k+rank)`),
  so you never have to normalize BM25 scores against cosine similarities —
  two incompatible scales that are otherwise hard to combine fairly.

## Project layout

```
rag-app/
├── backend/
│   └── app/
│       ├── core/          # chunking, embeddings, vector store, BM25 store, RRF
│       ├── services/      # framework-agnostic ingestion_service + query_service
│       ├── api/           # FastAPI routes (thin wrapper over services)
│       ├── models/        # pydantic request/response schemas
│       ├── mcp/           # skeleton for exposing services as MCP tools later
│       └── main.py
└── frontend/
    └── index.html         # single-file vanilla JS UI, no build step
```

**Why this structure:** `services/` never imports FastAPI. Every function
takes/returns plain Python types. That means `app/api/routes.py` and a
future MCP server are just two different thin wrappers calling the same
`ingest_file()` / `search()` functions — see `app/mcp/mcp_server_skeleton.py`
for exactly what that wrapper will look like when you're ready to add it.

## Run it

```bash
cd backend
python -m venv venv && source venv/bin/activate   # optional but recommended
pip install -r requirements.txt
cp .env.example .env
uvicorn app.main:app --reload --port 8000
```

The first run will download the embedding model (`all-MiniLM-L6-v2`, ~90MB)
from Hugging Face — needs internet once, then it's cached locally.

Then just open `frontend/index.html` in a browser (double-click it, or
`python -m http.server` inside `frontend/` and visit that URL). It talks to
the API at `http://localhost:8000`.

## API

| Method | Path                     | Purpose                          |
|--------|--------------------------|-----------------------------------|
| POST   | `/api/documents/upload`  | Upload + index a file (pdf/docx/txt/md) |
| GET    | `/api/documents`         | List indexed documents           |
| DELETE | `/api/documents/{id}`    | Remove a document + its chunks   |
| POST   | `/api/query`             | `{question, doc_id?, top_k?}` → fused hybrid results |
| GET    | `/api/health`            | Health check                     |

## Tuning knobs (`.env`)

- `CHUNK_SIZE` / `CHUNK_OVERLAP` — chunking granularity (default 500/50 chars)
- `TOP_K` — default number of results returned
- `RRF_K` — RRF damping constant (60 is the standard default; lower values
  weight top ranks more heavily)
- `EMBEDDING_PROVIDER` — `sentence-transformers` (default, local, free) or
  `openai` (needs `OPENAI_API_KEY`)

## Swapping in an LLM for answer synthesis

Right now `/api/query` returns the top fused **chunks**, not a generated
answer — that's the retrieval half of RAG, deliberately kept model-agnostic
so you can plug in whichever LLM you like. To add generation, call your LLM
of choice inside `query_service.search()` (or a new
`query_service.answer()`), passing the fused chunks as context. Keeping that
as a separate step is also what will make it trivial to expose "search" and
"generate" as two distinct MCP tools later, rather than one bundled one.

## Going MCP

`app/mcp/mcp_server_skeleton.py` shows the ~15 lines needed once you want
this running as an MCP server (`pip install mcp`, wrap `ingestion_service`
and `query_service` functions with `@mcp.tool()`). Nothing in `core/` or
`services/` needs to change.
