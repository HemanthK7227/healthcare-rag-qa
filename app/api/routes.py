from fastapi import APIRouter, UploadFile, File, HTTPException
from app.api.schemas import QueryRequest, QueryResponse, IngestResponse
from app.services.rag_pipeline import RAGPipeline
from app.services.document_loader import DocumentLoader
from app.services.guardrails import Guardrails
import logging

logger = logging.getLogger(__name__)
router = APIRouter()

rag = RAGPipeline()
loader = DocumentLoader()
guardrails = Guardrails()

@router.post("/ask", response_model=QueryResponse)
async def ask_question(request: QueryRequest):
    """Submit a natural language query against indexed policy documents."""
    blocked, reason = guardrails.check_input(request.query)
    if blocked:
        raise HTTPException(status_code=400, detail=f"Query blocked: {reason}")
    try:
        result = rag.query(request.query, top_k=request.top_k)
        result["answer"] = guardrails.filter_output(result["answer"])
        return QueryResponse(**result, query=request.query)
    except Exception as e:
        logger.error(f"RAG query failed: {e}")
        raise HTTPException(status_code=500, detail="Internal server error")

@router.post("/ingest", response_model=IngestResponse)
async def ingest_document(file: UploadFile = File(...)):
    """Upload and index a new PDF document."""
    if not file.filename.endswith(".pdf"):
        raise HTTPException(status_code=400, detail="Only PDF files are supported")
    contents = await file.read()
    chunks_indexed = loader.ingest_bytes(contents, filename=file.filename)
    return IngestResponse(status="success", chunks_indexed=chunks_indexed, document=file.filename)
