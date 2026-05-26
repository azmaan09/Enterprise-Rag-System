import uuid
from pathlib import Path

from fastapi import APIRouter, BackgroundTasks, Depends, File, HTTPException, UploadFile
from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from app.config import settings
from app.core.dependencies import get_current_user, require_roles
from app.database import AsyncSessionLocal, get_db
from app.models.document import Document, DocumentAccess, DocumentStatus
from app.models.user import User, UserRole
from app.rag.ingestion import DocumentIngestionPipeline
from app.schemas.document import DocumentResponse, DocumentUpdate

router = APIRouter(prefix="/documents", tags=["documents"])

_pipeline = DocumentIngestionPipeline()

Path(settings.UPLOAD_DIR).mkdir(exist_ok=True)


async def _run_ingestion(file_bytes: bytes, document_id: str) -> None:
    """Background task: creates its own DB session for safe async execution."""
    async with AsyncSessionLocal() as db:
        result = await db.execute(select(Document).where(Document.id == document_id))
        document = result.scalar_one_or_none()
        if document:
            await _pipeline.ingest(file_bytes, document, db)


@router.post("/", response_model=DocumentResponse, status_code=201)
async def upload_document(
    background_tasks: BackgroundTasks,
    file: UploadFile = File(...),
    current_user: User = Depends(require_roles(UserRole.user)),
    db: AsyncSession = Depends(get_db),
):
    ext = (file.filename or "").rsplit(".", 1)[-1].lower()
    if ext not in settings.ALLOWED_EXTENSIONS:
        raise HTTPException(status_code=400, detail=f"File type '.{ext}' not allowed")

    file_bytes = await file.read()
    size_limit = settings.MAX_FILE_SIZE_MB * 1024 * 1024
    if len(file_bytes) > size_limit:
        raise HTTPException(
            status_code=413, detail=f"File exceeds {settings.MAX_FILE_SIZE_MB} MB limit"
        )

    document = Document(
        id=str(uuid.uuid4()),
        title=file.filename or "Untitled",
        file_name=file.filename or f"upload.{ext}",
        file_type=ext,
        file_size=len(file_bytes),
        owner_id=current_user.id,
        status=DocumentStatus.processing,
    )
    db.add(document)
    await db.commit()
    await db.refresh(document)

    background_tasks.add_task(_run_ingestion, file_bytes, document.id)
    return document


@router.get("/", response_model=list[DocumentResponse])
async def list_documents(
    current_user: User = Depends(get_current_user),
    db: AsyncSession = Depends(get_db),
    skip: int = 0,
    limit: int = 50,
):
    if current_user.role == UserRole.admin:
        stmt = select(Document).offset(skip).limit(limit)
    elif current_user.role == UserRole.viewer:
        stmt = (
            select(Document).where(Document.access == DocumentAccess.shared).offset(skip).limit(limit)
        )
    else:
        stmt = (
            select(Document)
            .where(
                (Document.owner_id == current_user.id)
                | (Document.access == DocumentAccess.shared)
            )
            .offset(skip)
            .limit(limit)
        )

    result = await db.execute(stmt)
    return result.scalars().all()


@router.get("/{document_id}", response_model=DocumentResponse)
async def get_document(
    document_id: str,
    current_user: User = Depends(get_current_user),
    db: AsyncSession = Depends(get_db),
):
    result = await db.execute(select(Document).where(Document.id == document_id))
    doc = result.scalar_one_or_none()
    if not doc:
        raise HTTPException(status_code=404, detail="Document not found")

    if (
        current_user.role != UserRole.admin
        and doc.owner_id != current_user.id
        and doc.access != DocumentAccess.shared
    ):
        raise HTTPException(status_code=403, detail="Access denied")

    return doc


@router.patch("/{document_id}", response_model=DocumentResponse)
async def update_document(
    document_id: str,
    data: DocumentUpdate,
    current_user: User = Depends(get_current_user),
    db: AsyncSession = Depends(get_db),
):
    result = await db.execute(select(Document).where(Document.id == document_id))
    doc = result.scalar_one_or_none()
    if not doc:
        raise HTTPException(status_code=404, detail="Document not found")
    if current_user.role != UserRole.admin and doc.owner_id != current_user.id:
        raise HTTPException(status_code=403, detail="Access denied")

    if data.title is not None:
        doc.title = data.title
    if data.access is not None:
        doc.access = data.access

    await db.commit()
    await db.refresh(doc)
    return doc


@router.delete("/{document_id}", status_code=204)
async def delete_document(
    document_id: str,
    current_user: User = Depends(get_current_user),
    db: AsyncSession = Depends(get_db),
):
    result = await db.execute(select(Document).where(Document.id == document_id))
    doc = result.scalar_one_or_none()
    if not doc:
        raise HTTPException(status_code=404, detail="Document not found")
    if current_user.role != UserRole.admin and doc.owner_id != current_user.id:
        raise HTTPException(status_code=403, detail="Access denied")

    await _pipeline.delete_vectors(document_id)
    await db.delete(doc)
    await db.commit()
