# Enterprise RAG System

> Production-grade Retrieval-Augmented Generation API — multi-document ingestion, hybrid search, RBAC, real-time streaming, and persistent conversation memory.

---

## Why This Stands Out

Most RAG demos are "chat with one PDF." This system is designed for **enterprise deployment**:

- **Hybrid search** blends semantic embeddings with BM25 keyword matching — better recall than either alone
- **Per-chunk citations** with document title and page number — every answer is traceable
- **Role-based access control** — admins, users, and viewers each see only what they should
- **Streaming SSE responses** — first token appears in milliseconds, not seconds
- **Persistent memory** — Redis keeps conversation context hot; PostgreSQL keeps it durable
- **Async throughout** — FastAPI + asyncpg + aioredis handle hundreds of concurrent requests

---

## Architecture

```
┌─────────────────────────────────────────────────────────┐
│                        Client                           │
└─────────────────────┬───────────────────────────────────┘
                      │ HTTPS / SSE
┌─────────────────────▼───────────────────────────────────┐
│               FastAPI  (async)                          │
│  /auth  /documents  /query  /conversations  /admin      │
└────┬──────────┬──────────────┬─────────────┬────────────┘
     │          │              │             │
  JWT/RBAC   PostgreSQL     Pinecone       Redis
  passlib    (SQLAlchemy)  hybrid index   conversation
  python-jose asyncpg      dense+sparse   memory cache
                           OpenAI embeds  LRU window
                                │
                          OpenAI GPT-4
                          (streamed SSE)
```

### RAG Pipeline (per query)

```
Question
   │
   ├─ embed_query (OpenAI text-embedding-3-small)
   ├─ encode_sparse (BM25Encoder, MSMarco weights)
   │
   ├─ Pinecone hybrid query  ← alpha blends dense/sparse
   │    filter: owner_id OR access=shared
   │
   ├─ top-k chunks + scores → Citations[]
   │
   ├─ Redis → last N conversation turns
   │
   ├─ GPT-4 prompt = system + context + history + question
   │
   └─ Stream tokens → SSE → client
         │
         └─ commit Message to PostgreSQL + update Redis
```

---

## Tech Stack

| Layer | Technology |
|---|---|
| API | FastAPI 0.110, uvicorn (4 workers) |
| Language | Python 3.11, fully async |
| Database | PostgreSQL 16 via SQLAlchemy 2.0 + asyncpg |
| Cache / Memory | Redis 7 |
| Vector Store | Pinecone (serverless, dotproduct metric) |
| Embeddings | OpenAI `text-embedding-3-small` (1536-dim) |
| Sparse Index | BM25Encoder (pinecone-text, MSMarco weights) |
| LLM | OpenAI `gpt-4-turbo-preview` |
| LangChain | Text splitting, embedding abstraction |
| Auth | JWT (access + refresh), bcrypt passwords |
| Containers | Docker + docker-compose |

---

## RBAC Matrix

| Action | admin | user | viewer |
|---|:---:|:---:|:---:|
| Upload documents | ✅ | ✅ | ❌ |
| Query own documents | ✅ | ✅ | ❌ |
| Query shared documents | ✅ | ✅ | ✅ |
| Share/privatize documents | ✅ | own only | ❌ |
| Delete documents | ✅ | own only | ❌ |
| View all documents | ✅ | ❌ | ❌ |
| Manage users | ✅ | ❌ | ❌ |

---

## Quick Start

### 1. Clone and configure

```bash
cp .env.example .env
# Fill in OPENAI_API_KEY, PINECONE_API_KEY, SECRET_KEY
```

### 2. Create Pinecone index (one-time)

```bash
pip install pinecone-client
PINECONE_API_KEY=your-key python scripts/setup_pinecone.py
```

### 3. Start with Docker

```bash
docker-compose up --build
```

API is live at **http://localhost:8000**  
Interactive docs at **http://localhost:8000/docs**

### 4. Create an account and upload a document

```bash
# Register
curl -X POST http://localhost:8000/auth/register \
  -H "Content-Type: application/json" \
  -d '{"email": "you@example.com", "password": "yourpassword"}'

# Login → get access_token
curl -X POST http://localhost:8000/auth/login \
  -H "Content-Type: application/json" \
  -d '{"email": "you@example.com", "password": "yourpassword"}'

# Upload a PDF
curl -X POST http://localhost:8000/documents/ \
  -H "Authorization: Bearer <token>" \
  -F "file=@your-document.pdf"
```

### 5. Query with streaming

```bash
curl -X POST http://localhost:8000/query/ \
  -H "Authorization: Bearer <token>" \
  -H "Content-Type: application/json" \
  -d '{"question": "What are the key findings?"}' \
  --no-buffer
```

**Response stream:**
```
data: {"type": "meta", "conversation_id": "...", "citations": [...]}

data: {"type": "token", "content": "The"}

data: {"type": "token", "content": " key"}

data: {"type": "done", "message_id": "..."}
```

---

## API Reference

| Method | Endpoint | Auth | Description |
|---|---|---|---|
| POST | `/auth/register` | — | Register new user |
| POST | `/auth/login` | — | Login → JWT tokens |
| POST | `/auth/refresh` | — | Rotate refresh token |
| GET | `/auth/me` | Required | Current user info |
| POST | `/documents/` | user+ | Upload document (async ingest) |
| GET | `/documents/` | Required | List accessible documents |
| GET | `/documents/{id}` | Required | Get document details |
| PATCH | `/documents/{id}` | Required | Update title or access level |
| DELETE | `/documents/{id}` | Required | Delete + remove vectors |
| POST | `/query/` | Required | **Streaming RAG query (SSE)** |
| GET | `/conversations/` | Required | List conversation history |
| GET | `/conversations/{id}/messages` | Required | Get messages with citations |
| DELETE | `/conversations/{id}` | Required | Delete conversation + Redis cache |
| GET | `/admin/users` | admin | List all users |
| PATCH | `/admin/users/{id}/role` | admin | Change user role |
| PATCH | `/admin/users/{id}/status` | admin | Enable / disable user |

---

## Hybrid Search — How It Works

```
Query: "quarterly revenue growth"

Dense vector  →  [0.021, -0.143, ...]  (1536-dim, semantic meaning)
Sparse vector →  {indices: [4821, 209], values: [0.94, 0.61]}  (BM25 tf-idf)

Pinecone score = (alpha × dense_score) + ((1-alpha) × sparse_score)

alpha = 0.5   ← balanced (default)
alpha = 1.0   ← pure semantic ("find conceptually similar")
alpha = 0.0   ← pure keyword ("find exact terms")
```

The client can tune `hybrid_alpha` per request — useful when queries are very specific (lower alpha) vs. conceptual (higher alpha).

---

## Document Ingestion Pipeline

```
File upload (PDF / DOCX / TXT / MD)
     │
     ├─ Parse text with page-number tracking
     │    PDF → pypdf (per-page)
     │    DOCX → python-docx
     │    TXT/MD → raw decode
     │
     ├─ RecursiveCharacterTextSplitter
     │    chunk_size=1000 tokens, overlap=200
     │    preserves page attribution
     │
     ├─ Parallel embed:
     │    OpenAI → dense vectors (1536-dim)
     │    BM25   → sparse vectors (indices + values)
     │
     ├─ Pinecone upsert (batches of 100)
     │    metadata: document_id, owner_id, access, page_number, content preview
     │
     └─ PostgreSQL: DocumentChunk records + Document.status = ready
```

Processing runs in a **FastAPI BackgroundTask** so the upload endpoint returns immediately.

---

## Environment Variables

| Variable | Required | Description |
|---|:---:|---|
| `SECRET_KEY` | ✅ | JWT signing key (32+ chars) |
| `DATABASE_URL` | ✅ | asyncpg PostgreSQL URL |
| `REDIS_URL` | ✅ | Redis connection string |
| `OPENAI_API_KEY` | ✅ | OpenAI API key |
| `PINECONE_API_KEY` | ✅ | Pinecone API key |
| `PINECONE_INDEX_NAME` | ✅ | Name of the Pinecone index |
| `OPENAI_CHAT_MODEL` | — | Default: `gpt-4-turbo-preview` |
| `OPENAI_EMBEDDING_MODEL` | — | Default: `text-embedding-3-small` |
| `HYBRID_ALPHA` | — | Default: `0.5` |
| `TOP_K` | — | Default: `6` chunks retrieved |
| `CHUNK_SIZE` | — | Default: `1000` tokens |
| `MAX_FILE_SIZE_MB` | — | Default: `50` MB |

---

## Running Tests

```bash
# Requires a test PostgreSQL database
pytest tests/ -v
```

---

## Project Structure

```
rag-system/
├── app/
│   ├── main.py              # FastAPI app + lifespan
│   ├── config.py            # Pydantic settings
│   ├── database.py          # Async SQLAlchemy engine
│   ├── redis_client.py      # Async Redis client
│   ├── models/              # SQLAlchemy ORM models
│   │   ├── user.py          # User + UserRole enum
│   │   ├── document.py      # Document + DocumentChunk
│   │   └── conversation.py  # Conversation + Message
│   ├── schemas/             # Pydantic request/response schemas
│   ├── core/
│   │   ├── security.py      # JWT, bcrypt, token creation
│   │   └── dependencies.py  # FastAPI dependency injection
│   ├── rag/
│   │   ├── ingestion.py     # Parse → chunk → embed → upsert
│   │   ├── retrieval.py     # Hybrid Pinecone search
│   │   ├── memory.py        # Redis conversation context
│   │   └── pipeline.py      # End-to-end RAG + SSE streaming
│   └── api/
│       ├── auth.py          # /auth routes
│       ├── documents.py     # /documents routes
│       ├── query.py         # /query streaming route
│       ├── conversations.py # /conversations routes
│       └── admin.py         # /admin routes
├── scripts/
│   └── setup_pinecone.py   # One-time index creation
├── tests/
│   ├── conftest.py
│   └── test_auth.py
├── docker-compose.yml
├── Dockerfile
└── .env.example
```
