from pydantic import BaseModel, Field
from typing import List, Optional

class QueryRequest(BaseModel):
    query: str = Field(..., min_length=5, max_length=1000, description="Natural language question")
    top_k: int = Field(default=5, ge=1, le=20, description="Number of chunks to retrieve")

class SourceCitation(BaseModel):
    document: str
    page: Optional[int] = None
    section: Optional[str] = None
    similarity_score: float

class QueryResponse(BaseModel):
    answer: str
    sources: List[SourceCitation]
    confidence: float
    query: str

class IngestRequest(BaseModel):
    s3_key: Optional[str] = None

class IngestResponse(BaseModel):
    status: str
    chunks_indexed: int
    document: str
