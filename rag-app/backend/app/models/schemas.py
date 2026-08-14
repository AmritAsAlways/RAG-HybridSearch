from typing import Optional
from pydantic import BaseModel


class IngestResponse(BaseModel):
    doc_id: str
    filename: str
    num_chunks: int


class DocumentInfo(BaseModel):
    doc_id: str
    filename: str
    num_chunks: int
    uploaded_at: float


class QueryRequest(BaseModel):
    question: str
    doc_id: Optional[str] = None
    top_k: Optional[int] = None


class QueryResultItem(BaseModel):
    id: str
    text: str
    metadata: dict
    rrf_score: float
    source_0_score: Optional[float] = None  # vector similarity
    source_1_score: Optional[float] = None  # bm25 score


class QueryResponse(BaseModel):
    question: str
    results: list[QueryResultItem]
