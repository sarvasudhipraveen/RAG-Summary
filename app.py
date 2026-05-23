"""
RAG-based Document Q&A System
==============================
Tech Stack: LangChain + ChromaDB + OpenAI/HuggingFace + FastAPI
"""

import os
from fastapi import FastAPI, UploadFile, File, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
from rag_engine import RAGEngine

app = FastAPI(title="RAG Document Q&A", version="1.0.0")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

rag = RAGEngine()

# ── Request/Response models ──────────────────────────────────────────────────

class QuestionRequest(BaseModel):
    question: str
    top_k: int = 3          # how many chunks to retrieve

class AnswerResponse(BaseModel):
    answer: str
    sources: list[dict]     # which chunks were used
    confidence: float

# ── Endpoints ────────────────────────────────────────────────────────────────

@app.post("/upload")
async def upload_document(file: UploadFile = File(...)):
    """Upload a PDF or TXT file and index it into ChromaDB."""
    if not file.filename.endswith((".pdf", ".txt")):
        raise HTTPException(400, "Only PDF and TXT files supported")

    content = await file.read()
    result = rag.ingest_document(content, file.filename)
    return {"message": f"Indexed {result['chunks']} chunks from '{file.filename}'"}


@app.post("/ask", response_model=AnswerResponse)
async def ask_question(req: QuestionRequest):
    """Ask a question; returns answer + source chunks."""
    if not rag.has_documents():
        raise HTTPException(400, "No documents uploaded yet. Use /upload first.")

    result = rag.answer(req.question, top_k=req.top_k)
    return result


@app.get("/documents")
async def list_documents():
    """List all indexed documents."""
    return {"documents": rag.list_documents()}


@app.delete("/documents")
async def clear_documents():
    """Clear the entire vector store."""
    rag.clear()
    return {"message": "All documents removed"}


@app.get("/health")
async def health():
    return {"status": "ok", "docs_indexed": rag.doc_count()}


# ── Run with:  uvicorn app:app --reload ──────────────────────────────────────
if __name__ == "__main__":
    import uvicorn
    uvicorn.run("app:app", host="0.0.0.0", port=8000, reload=True)
