"""Document ingestion pipeline: parse → chunk → embed → upsert to Pinecone."""
import asyncio
import io
import uuid

import tiktoken
from docx import Document as DocxDocument
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain_openai import OpenAIEmbeddings
from pinecone import Pinecone
from pinecone_text.sparse import BM25Encoder
from pypdf import PdfReader
from sqlalchemy import update
from sqlalchemy.ext.asyncio import AsyncSession

from app.config import settings
from app.models.document import Document, DocumentChunk, DocumentStatus

_tokenizer = tiktoken.get_encoding("cl100k_base")


def _count_tokens(text: str) -> int:
    return len(_tokenizer.encode(text))


def _parse_document(file_bytes: bytes, file_type: str) -> list[dict]:
    """Return list of {content, page_number} dicts, one per logical page/section."""
    pages: list[dict] = []

    if file_type == "pdf":
        reader = PdfReader(io.BytesIO(file_bytes))
        for i, page in enumerate(reader.pages):
            text = page.extract_text() or ""
            if text.strip():
                pages.append({"content": text, "page_number": i + 1})

    elif file_type in ("docx", "doc"):
        doc = DocxDocument(io.BytesIO(file_bytes))
        full_text = "\n".join(p.text for p in doc.paragraphs if p.text.strip())
        pages.append({"content": full_text, "page_number": None})

    else:  # txt, md
        content = file_bytes.decode("utf-8", errors="ignore")
        pages.append({"content": content, "page_number": None})

    return pages


def _create_page_aware_chunks(
    pages: list[dict], splitter: RecursiveCharacterTextSplitter
) -> list[dict]:
    """Split each page individually to preserve page-number attribution."""
    chunks: list[dict] = []
    for page in pages:
        for sub_text in splitter.split_text(page["content"]):
            chunks.append({"content": sub_text, "page_number": page["page_number"]})
    return chunks


class DocumentIngestionPipeline:
    def __init__(self) -> None:
        self.embeddings = OpenAIEmbeddings(
            model=settings.OPENAI_EMBEDDING_MODEL,
            openai_api_key=settings.OPENAI_API_KEY,
        )
        self.splitter = RecursiveCharacterTextSplitter(
            chunk_size=settings.CHUNK_SIZE,
            chunk_overlap=settings.CHUNK_OVERLAP,
            length_function=_count_tokens,
        )
        pc = Pinecone(api_key=settings.PINECONE_API_KEY)
        self.index = pc.Index(settings.PINECONE_INDEX_NAME)
        self.bm25 = BM25Encoder.default()

    async def ingest(self, file_bytes: bytes, document: Document, db: AsyncSession) -> int:
        try:
            pages = _parse_document(file_bytes, document.file_type)
            raw_chunks = _create_page_aware_chunks(pages, self.splitter)
            if not raw_chunks:
                raise ValueError("Document produced no text chunks")

            texts = [c["content"] for c in raw_chunks]

            # Embed in parallel: dense (OpenAI) + sparse (BM25)
            dense_task = asyncio.to_thread(self.embeddings.embed_documents, texts)
            sparse_task = asyncio.to_thread(self.bm25.encode_documents, texts)
            dense_vecs, sparse_vecs = await asyncio.gather(dense_task, sparse_task)

            # Build Pinecone vectors + DB chunk records
            pinecone_vectors: list[dict] = []
            db_chunks: list[DocumentChunk] = []

            for i, (chunk_info, dense, sparse) in enumerate(
                zip(raw_chunks, dense_vecs, sparse_vecs)
            ):
                pinecone_id = f"{document.id}_{i}"
                pinecone_vectors.append(
                    {
                        "id": pinecone_id,
                        "values": dense,
                        "sparse_values": {
                            "indices": sparse["indices"],
                            "values": sparse["values"],
                        },
                        "metadata": {
                            "document_id": document.id,
                            "document_title": document.title,
                            "owner_id": document.owner_id,
                            "access": document.access.value,
                            "chunk_index": i,
                            "page_number": chunk_info["page_number"],
                            # Store truncated preview — Pinecone metadata limit is 40 KB
                            "content": chunk_info["content"][:1500],
                        },
                    }
                )
                db_chunks.append(
                    DocumentChunk(
                        id=str(uuid.uuid4()),
                        document_id=document.id,
                        chunk_index=i,
                        content=chunk_info["content"],
                        page_number=chunk_info["page_number"],
                        token_count=_count_tokens(chunk_info["content"]),
                        pinecone_id=pinecone_id,
                    )
                )

            # Upsert to Pinecone in batches of 100
            for start in range(0, len(pinecone_vectors), 100):
                batch = pinecone_vectors[start : start + 100]
                await asyncio.to_thread(self.index.upsert, vectors=batch, namespace="default")

            # Persist chunk records + mark document ready
            db.add_all(db_chunks)
            await db.execute(
                update(Document)
                .where(Document.id == document.id)
                .values(status=DocumentStatus.ready, chunk_count=len(db_chunks))
            )
            await db.commit()
            return len(db_chunks)

        except Exception:
            await db.execute(
                update(Document)
                .where(Document.id == document.id)
                .values(status=DocumentStatus.failed)
            )
            await db.commit()
            raise

    async def delete_vectors(self, document_id: str) -> None:
        """Remove all vectors for a document from Pinecone (serverless filter delete)."""
        await asyncio.to_thread(
            self.index.delete,
            filter={"document_id": {"$eq": document_id}},
            namespace="default",
        )
