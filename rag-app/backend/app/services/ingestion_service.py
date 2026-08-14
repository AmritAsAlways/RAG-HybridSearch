"""Framework-agnostic ingestion logic. Deliberately takes/returns plain
Python types (str, dict) rather than FastAPI request/response objects, so
this same function can be called directly from a future MCP tool, a CLI,
or a test -- not just the HTTP route."""
import uuid
from pathlib import Path

from pypdf import PdfReader
import docx

from app.core.chunking import chunk_text
from app.core.embeddings import get_embedding_provider
from app.core.vector_store import vector_store
from app.core.bm25_store import bm25_store
from app.core.document_store import document_store
from app.config import settings

embedding_provider = get_embedding_provider()


def extract_text(file_path: str, filename: str) -> str:
    suffix = Path(filename).suffix.lower()
    if suffix == ".pdf":
        reader = PdfReader(file_path)
        return "\n".join(page.extract_text() or "" for page in reader.pages)
    if suffix == ".docx":
        d = docx.Document(file_path)
        return "\n".join(p.text for p in d.paragraphs)
    # .txt, .md, and anything else: read as plain text
    with open(file_path, "r", encoding="utf-8", errors="ignore") as f:
        return f.read()


def ingest_file(file_path: str, filename: str) -> dict:
    """Extract -> chunk -> embed -> index (both vector + BM25) -> record metadata."""
    text = extract_text(file_path, filename)
    if not text.strip():
        raise ValueError("No extractable text found in document")

    chunks = chunk_text(text, settings.chunk_size, settings.chunk_overlap)
    if not chunks:
        raise ValueError("Document produced no chunks")

    doc_id = str(uuid.uuid4())
    chunk_ids = [f"{doc_id}::{i}" for i in range(len(chunks))]
    metadatas = [
        {"doc_id": doc_id, "filename": filename, "chunk_index": i}
        for i in range(len(chunks))
    ]

    embeddings = embedding_provider.embed(chunks)
    vector_store.add(chunk_ids, chunks, embeddings, metadatas)
    bm25_store.add(chunk_ids, chunks, metadatas)

    document_store.add_document(doc_id, filename, len(chunks))
    return {"doc_id": doc_id, "filename": filename, "num_chunks": len(chunks)}


def delete_document(doc_id: str) -> None:
    vector_store.delete_by_doc(doc_id)
    bm25_store.delete_by_doc(doc_id)
    document_store.delete_document(doc_id)
