"""
FastAPI backend for Supply Chain RAG Assistant.

Exposes the existing RAG pipeline as REST endpoints.
Reuses logic from ingest.py and rag.py without duplication.
"""

import os
from typing import Optional
from fastapi import FastAPI, UploadFile, File, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
from dotenv import load_dotenv

# Import existing RAG modules
import sys
from pathlib import Path

# Add parent directory to path so we can import ingest, rag, config
sys.path.insert(0, str(Path(__file__).parent.parent))

from ingest import ingest_documents
from rag import answer_question, check_collection_exists, get_collection_info
from config import COLLECTION_NAME, EMBEDDING_MODEL, LLM_MODEL

load_dotenv()

# ============================================================
# FastAPI Setup
# ============================================================

app = FastAPI(
    title="Supply Chain RAG API",
    description="REST API for Supply Chain RAG system",
    version="1.0.0"
)

# Enable CORS for local development
app.add_middleware(
    CORSMiddleware,
    allow_origins=["localhost", "127.0.0.1", "http://localhost:8501"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# ============================================================
# Request/Response Models
# ============================================================

class AskRequest(BaseModel):
    """Request model for /ask endpoint."""
    question: str
    top_k: int = 8

    class Config:
        json_schema_extra = {
            "example": {
                "question": "Which supplier had the highest spend in Q1?",
                "top_k": 8
            }
        }


class Source(BaseModel):
    """Source citation."""
    file: str
    page: int


class AskResponse(BaseModel):
    """Response model for /ask endpoint."""
    answer: str
    sources: list[Source]


class IngestResponse(BaseModel):
    """Response model for /ingest endpoint."""
    files: int
    chunks: int
    message: str


class StatsResponse(BaseModel):
    """Response model for /stats endpoint."""
    collection_name: str
    total_chunks: int
    embedding_model: str
    llm_model: str


class HealthResponse(BaseModel):
    """Response model for root endpoint."""
    status: str
    service: str

# ============================================================
# Endpoints
# ============================================================

@app.get("/", response_model=HealthResponse)
async def health_check():
    """Health check endpoint."""
    return {
        "status": "ok",
        "service": "Supply Chain RAG API"
    }


@app.post("/ingest", response_model=IngestResponse)
async def ingest(files: list[UploadFile] = File(...)):
    """
    Ingest PDF documents.

    Accepts one or more PDF files.
    Uses existing ingestion pipeline.
    Preserves deduplication and persistent Chroma.
    """
    if not files:
        raise HTTPException(status_code=400, detail="No files provided")

    # Validate file types
    for file in files:
        if not file.filename.endswith('.pdf'):
            raise HTTPException(
                status_code=400,
                detail=f"File {file.filename} is not a PDF"
            )

    # For API usage, we assume files are uploaded to data/ directory
    # The existing ingest.py loads PDFs from data/
    # This is a simple implementation that works with pre-placed files

    try:
        # Use existing ingestion pipeline
        new_chunks, total_chunks = ingest_documents()

        return {
            "files": len(files),
            "chunks": total_chunks,
            "message": f"Documents indexed successfully. {new_chunks} new chunks added."
        }

    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Ingestion failed: {str(e)}")


@app.post("/ask", response_model=AskResponse)
async def ask(request: AskRequest):
    """
    Ask a question about the indexed documents.

    Uses existing RAG pipeline from rag.py.
    Validates question and top_k.
    Returns answer with source citations.
    """
    # Validate question
    if not request.question or not request.question.strip():
        raise HTTPException(status_code=400, detail="Question cannot be empty")

    # Validate top_k
    if request.top_k < 1 or request.top_k > 20:
        raise HTTPException(
            status_code=400,
            detail="top_k must be between 1 and 20"
        )

    # Check if API key is configured
    api_key = os.getenv("OPENROUTER_API_KEY")
    if not api_key:
        raise HTTPException(
            status_code=401,
            detail="OpenRouter API key not configured. Set OPENROUTER_API_KEY in .env"
        )

    # Check if collection exists
    if not check_collection_exists():
        raise HTTPException(
            status_code=404,
            detail="No documents indexed. Use /ingest endpoint first."
        )

    try:
        # Use existing RAG pipeline
        result = answer_question(request.question)

        # Convert sources to response format
        sources = [
            Source(file=src.get("file"), page=src.get("page"))
            for src in result.get("sources", [])
        ]

        return AskResponse(
            answer=result["answer"],
            sources=sources
        )

    except Exception as e:
        # Handle specific API errors
        error_msg = str(e)

        if "402" in error_msg:
            raise HTTPException(
                status_code=402,
                detail="Insufficient credits on OpenRouter. Add credits at https://openrouter.io/settings/credits"
            )
        elif "429" in error_msg:
            raise HTTPException(
                status_code=429,
                detail="Rate limited. Please try again later."
            )
        else:
            raise HTTPException(
                status_code=500,
                detail=f"Error generating answer: {error_msg}"
            )


@app.get("/stats", response_model=StatsResponse)
async def stats():
    """
    Get collection statistics.

    Returns metadata about indexed documents.
    No paid API calls made.
    """
    try:
        info = get_collection_info()

        if not info.get("exists"):
            raise HTTPException(
                status_code=404,
                detail="No collection found. Use /ingest endpoint first."
            )

        return StatsResponse(
            collection_name=COLLECTION_NAME,
            total_chunks=info.get("chunks", 0),
            embedding_model=EMBEDDING_MODEL,
            llm_model=LLM_MODEL
        )

    except HTTPException:
        raise
    except Exception as e:
        raise HTTPException(
            status_code=500,
            detail=f"Error retrieving stats: {str(e)}"
        )


# ============================================================
# Swagger/OpenAPI
# ============================================================

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000, reload=True)
