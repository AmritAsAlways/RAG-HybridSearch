"""In-memory BM25 index (rank_bm25) with a simple JSON persistence layer so
it survives a restart. Kept intentionally simple/light -- rebuilt lazily
whenever the corpus changes rather than maintained incrementally."""
import json
import os
import re
from pathlib import Path
from rank_bm25 import BM25Okapi
from app.config import settings

_TOKEN_RE = re.compile(r"\w+")


def _tokenize(text: str) -> list[str]:
    return _TOKEN_RE.findall(text.lower())


class BM25Store:
    def __init__(self):
        self.path = settings.bm25_index_path
        self.chunk_ids: list[str] = []
        self.texts: list[str] = []
        self.metadatas: list[dict] = []
        self._bm25: BM25Okapi | None = None
        self._load()

    def add(self, ids: list[str], texts: list[str], metadatas: list[dict]):
        self.chunk_ids.extend(ids)
        self.texts.extend(texts)
        self.metadatas.extend(metadatas)
        self._bm25 = None  # invalidate, rebuild lazily on next query
        self._save()

    def delete_by_doc(self, doc_id: str):
        keep = [i for i, m in enumerate(self.metadatas) if m.get("doc_id") != doc_id]
        self.chunk_ids = [self.chunk_ids[i] for i in keep]
        self.texts = [self.texts[i] for i in keep]
        self.metadatas = [self.metadatas[i] for i in keep]
        self._bm25 = None
        self._save()

    def _build(self):
        self._bm25 = BM25Okapi([_tokenize(t) for t in self.texts]) if self.texts else None

    def query(self, query_text: str, top_k: int = 10, doc_id: str | None = None) -> list[dict]:
        if not self.texts:
            return []
        if self._bm25 is None:
            self._build()
        if self._bm25 is None:
            return []

        scores = self._bm25.get_scores(_tokenize(query_text))
        ranked = sorted(range(len(scores)), key=lambda i: scores[i], reverse=True)

        results = []
        for idx in ranked:
            if scores[idx] <= 0:
                continue
            meta = self.metadatas[idx]
            if doc_id and meta.get("doc_id") != doc_id:
                continue
            results.append({
                "id": self.chunk_ids[idx],
                "text": self.texts[idx],
                "score": float(scores[idx]),
                "metadata": meta,
            })
            if len(results) >= top_k:
                break
        return results

    def _save(self):
        Path(self.path).parent.mkdir(parents=True, exist_ok=True)
        with open(self.path, "w") as f:
            json.dump(
                {"chunk_ids": self.chunk_ids, "texts": self.texts, "metadatas": self.metadatas},
                f,
            )

    def _load(self):
        if os.path.exists(self.path):
            with open(self.path) as f:
                data = json.load(f)
            self.chunk_ids = data.get("chunk_ids", [])
            self.texts = data.get("texts", [])
            self.metadatas = data.get("metadatas", [])


bm25_store = BM25Store()
