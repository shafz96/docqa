"""FastAPI service: upload documents, then ask questions about them."""
from __future__ import annotations

import os
from pathlib import Path

from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.responses import FileResponse
from pydantic import BaseModel, Field
from starlette.concurrency import run_in_threadpool

from .engine import SUPPORTED_EXTENSIONS, KnowledgeBase, Sessions, answer_question

MAX_UPLOAD_BYTES = 20 * 1024 * 1024
STATIC_DIR = Path(__file__).parent / "static"

app = FastAPI(title="DocQA", description="Ask questions about your documents.", version="1.0.0")
kb = KnowledgeBase(data_dir=os.getenv("DATA_DIR", "data"))
sessions = Sessions()


class QueryRequest(BaseModel):
    question: str = Field(..., min_length=2, max_length=1000)
    top_k: int = Field(4, ge=1, le=10)
    document_ids: list[str] | None = None
    session_id: str | None = Field(None, description="Reuse the same id to enable follow-up questions.")


@app.get("/health")
async def health():
    return {"status": "ok", "documents": len(kb.list_documents())}


@app.get("/documents")
async def list_documents():
    return kb.list_documents()


@app.post("/documents", status_code=201)
async def upload_document(file: UploadFile = File(...)):
    ext = Path(file.filename or "").suffix.lower()
    if ext not in SUPPORTED_EXTENSIONS:
        raise HTTPException(415, f"Unsupported file type '{ext}'. Use: {', '.join(sorted(SUPPORTED_EXTENSIONS))}")
    data = await file.read()
    if len(data) > MAX_UPLOAD_BYTES:
        raise HTTPException(413, "File is larger than 20 MB.")
    try:
        return await run_in_threadpool(kb.add_document, file.filename, data)
    except ValueError as exc:
        raise HTTPException(422, str(exc))
    except Exception:
        raise HTTPException(422, "Could not read this file. It may be corrupted or password-protected.")


@app.delete("/documents/{doc_id}", status_code=204)
async def delete_document(doc_id: str):
    if not kb.delete_document(doc_id):
        raise HTTPException(404, "Document not found.")


@app.post("/query")
async def query(req: QueryRequest):
    if not kb.list_documents():
        raise HTTPException(409, "Upload a document before asking questions.")
    return await run_in_threadpool(
        answer_question, kb, sessions, req.question, req.top_k, req.document_ids, req.session_id
    )


@app.get("/", include_in_schema=False)
async def index():
    return FileResponse(STATIC_DIR / "index.html")
