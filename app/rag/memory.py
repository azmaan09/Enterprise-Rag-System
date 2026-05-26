"""Conversation memory backed by Redis with PostgreSQL as durable store."""
import json

from app.config import settings
from app.redis_client import get_redis

_MEMORY_TTL_SECONDS = 60 * 60 * 24  # 24 hours


async def get_conversation_context(conversation_id: str) -> list[dict]:
    """Return the last MAX_CONTEXT_MESSAGES * 2 messages for the conversation."""
    redis = await get_redis()
    key = f"conv:{conversation_id}:messages"
    raw_messages = await redis.lrange(key, -(settings.MAX_CONTEXT_MESSAGES * 2), -1)
    return [json.loads(m) for m in raw_messages]


async def append_message(conversation_id: str, role: str, content: str) -> None:
    """Append a message to Redis and trim to the sliding window."""
    redis = await get_redis()
    key = f"conv:{conversation_id}:messages"
    await redis.rpush(key, json.dumps({"role": role, "content": content}))
    await redis.ltrim(key, -(settings.MAX_CONTEXT_MESSAGES * 2), -1)
    await redis.expire(key, _MEMORY_TTL_SECONDS)


async def clear_conversation_context(conversation_id: str) -> None:
    redis = await get_redis()
    await redis.delete(f"conv:{conversation_id}:messages")
