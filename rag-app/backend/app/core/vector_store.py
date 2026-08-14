"""Thin wrapper around a local, embedded Chroma vector DB (no server to run)."""
import chromadb
from app.config import settings


class VectorStore:
    def __init__(self):
        self.client = chromadb.PersistentClient(path=settings.chroma_dir)
        self.collection = self.client.get_or_create_collection(
            name="rag_chunks", metadata={"hnsw:space": "cosine"}
        )

    def add(self, ids: list[str], texts: list[str], embeddings: list[list[float]], metadatas: list[dict]):
        self.collection.add(ids=ids, documents=texts, embeddings=embeddings, metadatas=metadatas)

    def query(self, embedding: list[float], top_k: int = 10, where: dict | None = None) -> list[dict]:
        if self.collection.count() == 0:
            return []
        result = self.collection.query(
            query_embeddings=[embedding],
            n_results=min(top_k, self.collection.count()),
            where=where,
            include=["documents", "distances", "metadatas"],
        )
        output = []
        ids = result.get("ids", [[]])[0]
        docs = result.get("documents", [[]])[0]
        dists = result.get("distances", [[]])[0]
        metas = result.get("metadatas", [[]])[0]
        for cid, doc, dist, meta in zip(ids, docs, dists, metas):
            # cosine distance -> similarity score
            output.append({"id": cid, "text": doc, "score": 1 - dist, "metadata": meta})
        return output

    def delete_by_doc(self, doc_id: str):
        self.collection.delete(where={"doc_id": doc_id})


vector_store = VectorStore()
