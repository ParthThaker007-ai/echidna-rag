# schemas.py
#
# Request/response contracts. FastAPI uses these to auto-validate
# incoming requests, auto-validate outgoing responses, and
# auto-generate the /docs page.

from pydantic import BaseModel, Field


class QueryRequest(BaseModel):
    query: str = Field(..., min_length=1, max_length=2000)
    n_results: int = Field(default=2, ge=1, le=10)


class Citation(BaseModel):
    text: str
    source: str | None = None
    page: int | None = None
    chunk_index: int | None = None


class QueryResponse(BaseModel):
    answer: str
    validated: bool
    attempts_used: int
    citations: list[Citation]
    from_cache: bool = False


class HealthResponse(BaseModel):
    status: str
    agent_ready: bool


class DocumentUploadResponse(BaseModel):
    filename: str
    chunks_ingested: int


class DocumentInfo(BaseModel):
    source: str
    chunk_count: int


class DocumentListResponse(BaseModel):
    documents: list[DocumentInfo]


class DocumentDeleteResponse(BaseModel):
    source: str
    chunks_deleted: int