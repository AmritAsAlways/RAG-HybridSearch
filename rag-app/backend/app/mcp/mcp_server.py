"""
MCP server for the Hybrid RAG app.

Exposes the same service-layer functions used by the FastAPI routes
(app/services/ingestion_service.py, app/services/query_service.py) as MCP
tools, so an MCP client (Claude Desktop, Claude Code, etc.) can ingest
documents and run hybrid BM25 + vector + RRF search directly, sharing the
same on-disk index as the HTTP API.

All tunables (chunk size, top_k, RRF k, embedding provider/model, index
paths, transport) come from Settings (app/config.py), which reads them from
the environment / .env file. Nothing here hardcodes a value that's already
defined as an env-configurable setting -- tool arguments only override the
env default when the caller explicitly passes one.

Run directly:
    python -m app.mcp.mcp_server        # from inside backend/
    python /abs/path/backend/app/mcp/mcp_server.py   # from anywhere -- see note below

Note on "no module named 'app'": some MCP clients (notably Claude Desktop
on Windows) don't reliably honor a "cwd" field in the server config, so
`-m app.mcp.mcp_server` fails because "backend" was never actually the
process's working directory. The sys.path.insert below makes this file
locate its own project root at import time, so it works no matter what
directory the client actually launches it in -- point the client straight
at this file's absolute path instead of using -m:
    {
      "mcpServers": {
        "hybrid-rag": {
          "command": "C:\\path\\to\\python.exe",
          "args": ["C:\\path\\to\\rag-app\\backend\\app\\mcp\\mcp_server.py"],
          "env": { "MCP_TRANSPORT": "stdio" }
        }
      }
    }
"""
import os
import sys
import tempfile
from pathlib import Path
from typing import Optional

# Make this file runnable as a plain script from any working directory --
# don't rely on the launching client to set cwd or -m module resolution.
# app/mcp/mcp_server.py -> parents[2] == backend/, the dir containing app/
_BACKEND_ROOT = str(Path(__file__).resolve().parents[2])
if _BACKEND_ROOT not in sys.path:
    sys.path.insert(0, _BACKEND_ROOT)

from mcp.server.fastmcp import FastMCP

from app.config import settings
from app.core.document_store import document_store
from app.services import ingestion_service, query_service

mcp = FastMCP("hybrid-rag")

# Extensions ingest_text can safely handle -- pdf/docx are binary formats
# and need to come from an actual file on disk via ingest_document instead.
_TEXT_SUFFIXES = {".txt", ".md", ""}


@mcp.tool()
def ingest_document(file_path: str, filename: Optional[str] = None) -> dict:
    """Ingest a document already on disk (pdf/docx/txt/md) into the hybrid
    RAG index: extracts text, chunks it (CHUNK_SIZE/CHUNK_OVERLAP from env),
    embeds each chunk, and indexes it in both the vector store and BM25.

    Args:
        file_path: Absolute path to the file on the machine running this
            MCP server.
        filename: Display name / extension hint used to pick the extractor
            and shown in search results. Defaults to the file_path's own
            name if omitted.

    Returns:
        {"doc_id", "filename", "num_chunks"}
    """
    if not os.path.isfile(file_path):
        raise ValueError(f"No such file: {file_path}")
    resolved_name = filename or Path(file_path).name
    return ingestion_service.ingest_file(file_path, resolved_name)


@mcp.tool()
def ingest_text(content: str, filename: str = "note.txt") -> dict:
    """Ingest raw text or markdown content directly (no file needed) --
    useful when the MCP client can't share a filesystem path with this
    server. For pdf/docx files, use ingest_document instead.

    Args:
        content: The raw text to index.
        filename: Display name for this content; must end in .txt, .md,
            or have no extension. Shown in search results.

    Returns:
        {"doc_id", "filename", "num_chunks"}
    """
    suffix = Path(filename).suffix.lower()
    if suffix not in _TEXT_SUFFIXES:
        raise ValueError(
            f"ingest_text only supports plain text/markdown (.txt/.md), got '{suffix}'. "
            "Use ingest_document for pdf/docx files already on disk."
        )
    with tempfile.NamedTemporaryFile(
        mode="w", suffix=suffix or ".txt", delete=False, encoding="utf-8"
    ) as tmp:
        tmp.write(content)
        tmp_path = tmp.name
    try:
        return ingestion_service.ingest_file(tmp_path, filename)
    finally:
        os.unlink(tmp_path)


@mcp.tool()
def search_documents(
    question: str,
    doc_id: Optional[str] = None,
    top_k: Optional[int] = None,
) -> list[dict]:
    """Hybrid search over ingested documents: runs BM25 (lexical) and vector
    (semantic) search in parallel and fuses the two rankings with
    Reciprocal Rank Fusion. Returns the most relevant chunks, not a
    generated answer.

    Args:
        question: The natural-language question or query.
        doc_id: Optional -- restrict the search to one document (see
            list_documents for ids). Searches all documents if omitted.
        top_k: Optional -- number of results to return. Defaults to
            TOP_K from env (settings.top_k) if omitted.

    Returns:
        List of {"id", "text", "metadata", "rrf_score",
        "source_0_score" (vector similarity), "source_1_score" (bm25)},
        best match first.
    """
    return query_service.search(question, doc_id=doc_id, top_k=top_k)


@mcp.tool()
def list_documents() -> list[dict]:
    """List all documents currently indexed, most recently uploaded first.

    Returns:
        List of {"doc_id", "filename", "num_chunks", "uploaded_at"}.
    """
    return document_store.list_documents()


@mcp.tool()
def delete_document(doc_id: str) -> dict:
    """Remove a document and all of its chunks from both the vector store
    and the BM25 index.

    Args:
        doc_id: The document id, from list_documents or an ingest_* result.

    Returns:
        {"status": "deleted", "doc_id"}
    """
    if not document_store.get_document(doc_id):
        raise ValueError(f"No document with id: {doc_id}")
    ingestion_service.delete_document(doc_id)
    return {"status": "deleted", "doc_id": doc_id}


@mcp.resource("config://rag-settings")
def get_settings() -> dict:
    """Current retrieval/indexing configuration, as loaded from the
    environment (.env). Secrets are masked."""
    return {
        "embedding_provider": settings.embedding_provider,
        "embedding_model": settings.embedding_model,
        "chunk_size": settings.chunk_size,
        "chunk_overlap": settings.chunk_overlap,
        "top_k": settings.top_k,
        "rrf_k": settings.rrf_k,
        "data_dir": settings.data_dir,
        "chroma_dir": settings.chroma_dir,
        "bm25_index_path": settings.bm25_index_path,
        "documents_meta_path": settings.documents_meta_path,
        "openai_api_key_set": bool(settings.openai_api_key),
    }


def main():
    """Entry point. Transport + host/port come from env (MCP_TRANSPORT,
    MCP_HOST, MCP_PORT) so deployment doesn't require editing code."""
    if settings.mcp_transport == "stdio":
        mcp.run(transport="stdio")
    else:
        # streamable-http / sse transports bind to a host:port
        mcp.settings.host = settings.mcp_host
        mcp.settings.port = settings.mcp_port
        mcp.run(transport=settings.mcp_transport)


if __name__ == "__main__":
    main()
