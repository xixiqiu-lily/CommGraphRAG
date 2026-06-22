from __future__ import annotations

import json
import logging
from datetime import datetime, timezone
from typing import Any

from redis.exceptions import RedisError

from comm_graphrag.core.config import get_settings
from comm_graphrag.services.redis_client import get_redis_client

logger = logging.getLogger(__name__)

MAX_MEMORY_CONTENT_CHARS = 1200


class ConversationMemory:
    """Short-term session memory stored as Redis lists of compact chat messages."""

    def __init__(self):
        self.settings = get_settings()
        self.redis = get_redis_client()

    def get_recent_history(self, session_id: str, max_turns: int | None = None) -> list[dict[str, Any]]:
        limit = max(1, max_turns or self.settings.memory_max_turns) * 2
        key = self._key(session_id)
        try:
            rows = self.redis.lrange(key, -limit, -1)
        except RedisError as exc:
            logger.warning("Failed to read conversation memory from Redis key %s: %s", key, exc)
            raise
        messages: list[dict[str, Any]] = []
        for row in rows:
            try:
                messages.append(json.loads(row))
            except json.JSONDecodeError:
                logger.warning("Skipping invalid conversation memory row in Redis key %s", key)
        return messages

    def append_turn(self, session_id: str, question: str, answer: str) -> None:
        key = self._key(session_id)
        now = datetime.now(timezone.utc).isoformat()
        rows = [
            {"role": "user", "content": self._trim(question), "timestamp": now},
            {"role": "assistant", "content": self._trim(answer), "timestamp": now},
        ]
        max_messages = max(1, self.settings.memory_max_turns) * 2
        try:
            pipe = self.redis.pipeline()
            pipe.rpush(key, *[json.dumps(row, ensure_ascii=False) for row in rows])
            pipe.ltrim(key, -max_messages, -1)
            pipe.expire(key, self.settings.memory_ttl_seconds)
            pipe.execute()
        except RedisError as exc:
            logger.warning("Failed to append conversation memory to Redis key %s: %s", key, exc)
            raise

    def clear_session(self, session_id: str) -> None:
        key = self._key(session_id)
        try:
            self.redis.delete(key)
        except RedisError as exc:
            logger.warning("Failed to clear conversation memory Redis key %s: %s", key, exc)
            raise

    @staticmethod
    def _key(session_id: str) -> str:
        return f"memory:session:{session_id}"

    @staticmethod
    def _trim(content: str) -> str:
        text = content or ""
        return text[:MAX_MEMORY_CONTENT_CHARS]
