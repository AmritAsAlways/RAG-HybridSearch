import os
import tempfile

from fastapi import APIRouter, UploadFile, File, HTTPException

from app.models.schemas import QueryRequest, QueryResponse, DocumentInfo, IngestResponse
from app.services import ingestion_service, query_service
from app.core.document_store import document_store

router = APIRouter()


@router.post("/documents/upload", response_model=IngestResponse)
async def upload_document(file: UploadFile = File(...)):
    suffix = os.path.splitext(file.filename)[1]
    with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as tmp:
        tmp.write(await file.read())
        tmp_path = tmp.name
    try:
        result = ingestion_service.ingest_file(tmp_path, file.filename)
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))
    finally:
        os.unlink(tmp_path)
    return result


@router.get("/documents", response_model=list[DocumentInfo])
async def list_documents():
    return document_store.list_documents()


@router.delete("/documents/{doc_id}")
async def delete_document(doc_id: str):
    if not document_store.get_document(doc_id):
        raise HTTPException(status_code=404, detail="Document not found")
    ingestion_service.delete_document(doc_id)
    return {"status": "deleted", "doc_id": doc_id}


@router.post("/query", response_model=QueryResponse)
async def query_documents(request: QueryRequest):
    if not request.question.strip():
        raise HTTPException(status_code=400, detail="question must not be empty")
    results = query_service.search(request.question, request.doc_id, request.top_k)
    return {"question": request.question, "results": results}


@router.get("/health")
async def health():
    return {"status": "ok"}
