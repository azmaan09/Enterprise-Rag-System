"""
Run once before starting the app:
    python scripts/setup_pinecone.py

Creates a serverless Pinecone index configured for hybrid search (dotproduct metric,
1536 dimensions matching text-embedding-3-small).
"""
import os
import sys

from pinecone import Pinecone, ServerlessSpec

api_key = os.environ.get("PINECONE_API_KEY")
if not api_key:
    print("ERROR: PINECONE_API_KEY environment variable not set")
    sys.exit(1)

index_name = os.environ.get("PINECONE_INDEX_NAME", "rag-index")

pc = Pinecone(api_key=api_key)
existing = [i.name for i in pc.list_indexes()]

if index_name in existing:
    print(f"Index '{index_name}' already exists — nothing to do.")
else:
    pc.create_index(
        name=index_name,
        dimension=1536,          # matches text-embedding-3-small
        metric="dotproduct",     # required for hybrid (dense + sparse)
        spec=ServerlessSpec(cloud="aws", region="us-east-1"),
    )
    print(f"Created Pinecone index '{index_name}' (1536-dim, dotproduct, serverless)")
