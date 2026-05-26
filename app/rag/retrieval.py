"""Hybrid retrieval: combines dense (semantic) + sparse (BM25) search via Pinecone."""
import asyncio
from dataclasses import dataclass

from langchain_openai import OpenAIEmbeddings
from pinecone import Pinecone
from pinecone_text.sparse import BM25Encoder

from app.config import settings


@dataclass
class RetrievedChunk:
    pinecone_id: str
    document_id: str
    document_title: str
    chunk_index: int
    page_number: int | None
    content: str
    score: float
    owner_id: str
    access: str


class HybridRetriever:
    """
    Performs hybrid search by blending:
      - Dense vectors (OpenAI embeddings) scaled by alpha
      - Sparse vectors (BM25) scaled by (1 - alpha)

    alpha=1.0 → pure semantic search
    alpha=0.0 → pure keyword search
    alpha=0.5 → balanced (recommended default)
    """

    def __init__(self) -> None:
        self.embeddings = OpenAIEmbeddings(
            model=settings.OPENAI_EMBEDDING_MODEL,
            openai_api_key=settings.OPENAI_API_KEY,
        )
        pc = Pinecone(api_key=settings.PINECONE_API_KEY)
        self.index = pc.Index(settings.PINECONE_INDEX_NAME)
        self.bm25 = BM25Encoder.default()

    async def retrieve(
        self,
        query: str,
        top_k: int = 6,
        alpha: float = 0.5,
        filter_dict: dict | None = None,
    ) -> list[RetrievedChunk]:
        # Generate both embedding types concurrently
        dense_task = asyncio.to_thread(self.embeddings.embed_query, query)
        sparse_task = asyncio.to_thread(self.bm25.encode_queries, [query])
        dense_vec, sparse_results = await asyncio.gather(dense_task, sparse_task)
        sparse_vec = sparse_results[0]

        # Scale vectors by alpha so they blend proportionally
        scaled_dense = [v * alpha for v in dense_vec]
        scaled_sparse_values = [v * (1.0 - alpha) for v in sparse_vec["values"]]

        query_params: dict = {
            "vector": scaled_dense,
            "sparse_vector": {
                "indices": sparse_vec["indices"],
                "values": scaled_sparse_values,
            },
            "top_k": top_k,
            "include_metadata": True,
            "namespace": "default",
        }
        if filter_dict:
            query_params["filter"] = filter_dict

        result = await asyncio.to_thread(self.index.query, **query_params)

        chunks: list[RetrievedChunk] = []
        for match in result.matches:
            meta = match.metadata or {}
            chunks.append(
                RetrievedChunk(
                    pinecone_id=match.id,
                    document_id=meta.get("document_id", ""),
                    document_title=meta.get("document_title", "Unknown"),
                    chunk_index=int(meta.get("chunk_index", 0)),
                    page_number=meta.get("page_number"),
                    content=meta.get("content", ""),
                    score=float(match.score),
                    owner_id=meta.get("owner_id", ""),
                    access=meta.get("access", "private"),
                )
            )
        return chunks
