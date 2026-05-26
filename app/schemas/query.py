from datetime import datetime

from pydantic import BaseModel, Field


class Citation(BaseModel):
    document_id: str
    document_title: str
    chunk_id: str
    chunk_index: int
    page_number: int | None
    content: str
    score: float


class QueryRequest(BaseModel):
    question: str = Field(..., min_length=1, max_length=2000)
    conversation_id: str | None = None
    document_ids: list[str] | None = None
    top_k: int = Field(default=6, ge=1, le=20)
    hybrid_alpha: float = Field(default=0.5, ge=0.0, le=1.0)


class MessageResponse(BaseModel):
    id: str
    role: str
    content: str
    citations: list[Citation] | None
    created_at: datetime

    model_config = {"from_attributes": True}


class ConversationResponse(BaseModel):
    id: str
    title: str | None
    created_at: datetime
    message_count: int = 0

    model_config = {"from_attributes": True}
