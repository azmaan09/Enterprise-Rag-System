from fastapi import APIRouter, Depends
from fastapi.responses import StreamingResponse
from sqlalchemy.ext.asyncio import AsyncSession

from app.core.dependencies import get_current_user
from app.database import get_db
from app.models.user import User
from app.rag.pipeline import RAGPipeline
from app.schemas.query import QueryRequest

router = APIRouter(prefix="/query", tags=["query"])

_pipeline = RAGPipeline()


@router.post("/")
async def query(
    data: QueryRequest,
    current_user: User = Depends(get_current_user),
    db: AsyncSession = Depends(get_db),
):
    """
    Stream a RAG response as Server-Sent Events.

    Event types:
    - `meta`  — sent first; includes conversation_id and citations list
    - `token` — one LLM output token
    - `done`  — streaming complete; includes message_id
    - `error` — unrecoverable error
    """

    async def event_generator():
        async for event in _pipeline.query_stream(
            question=data.question,
            user=current_user,
            db=db,
            conversation_id=data.conversation_id,
            document_ids=data.document_ids,
            top_k=data.top_k,
            alpha=data.hybrid_alpha,
        ):
            yield event

    return StreamingResponse(
        event_generator(),
        media_type="text/event-stream",
        headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
    )
