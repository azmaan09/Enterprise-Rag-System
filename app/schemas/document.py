from datetime import datetime

from pydantic import BaseModel

from app.models.document import DocumentAccess, DocumentStatus


class DocumentResponse(BaseModel):
    id: str
    title: str
    file_name: str
    file_type: str
    file_size: int
    status: DocumentStatus
    access: DocumentAccess
    chunk_count: int
    created_at: datetime

    model_config = {"from_attributes": True}


class DocumentUpdate(BaseModel):
    title: str | None = None
    access: DocumentAccess | None = None


class ChunkResponse(BaseModel):
    id: str
    chunk_index: int
    content: str
    page_number: int | None

    model_config = {"from_attributes": True}
