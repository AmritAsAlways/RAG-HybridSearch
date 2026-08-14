"""Framework-agnostic hybrid search logic: run BM25 + vector search in
parallel, fuse with RRF, return the top_k most relevant chunks. This is the
function that both the /api/query route and a future MCP `search_documents`
tool would call."""
from app.core.embeddings import get_embedding_provider
from app.core.vector_store import vector_store
from app.core.bm25_store import bm25_store
from app.core.hybrid_search import reciprocal_rank_fusion
from app.config import settings

embedding_provider = get_embedding_provider()


def search(question: str, doc_id: str | None = None, top_k: int | None = None) -> list[dict]:
    top_k = top_k or settings.top_k
    fetch_k = max(top_k * 3, 10)  # over-fetch from each retriever before fusing

    where = {"doc_id": doc_id} if doc_id else None
    q_embedding = embedding_provider.embed([question])[0]

    vector_results = vector_store.query(q_embedding, top_k=fetch_k, where=where)
    bm25_results = bm25_store.query(question, top_k=fetch_k, doc_id=doc_id)

    return reciprocal_rank_fusion(
        [vector_results, bm25_results], k=settings.rrf_k, top_k=top_k
    )
