"""Simple JSON-backed metadata store for uploaded documents (filename,
chunk count, upload time). Kept as plain JSON to stay light -- swap for a
real DB later without touching the service layer."""
import json
import os
import time
from pathlib import Path
from app.config import settings


class DocumentStore:
    def __init__(self):
        self.path = settings.documents_meta_path
        self.documents: dict[str, dict] = {}
        self._load()

    def add_document(self, doc_id: str, filename: str, num_chunks: int):
        self.documents[doc_id] = {
            "doc_id": doc_id,
            "filename": filename,
            "num_chunks": num_chunks,
            "uploaded_at": time.time(),
        }
        self._save()

    def get_document(self, doc_id: str) -> dict | None:
        return self.documents.get(doc_id)

    def list_documents(self) -> list[dict]:
        return sorted(self.documents.values(), key=lambda d: d["uploaded_at"], reverse=True)

    def delete_document(self, doc_id: str):
        self.documents.pop(doc_id, None)
        self._save()

    def _save(self):
        Path(self.path).parent.mkdir(parents=True, exist_ok=True)
        with open(self.path, "w") as f:
            json.dump(self.documents, f)

    def _load(self):
        if os.path.exists(self.path):
            with open(self.path) as f:
                self.documents = json.load(f)


document_store = DocumentStore()
