from __future__ import annotations

import json
import logging
import uuid
from datetime import datetime, timezone
from typing import Any

from redis.exceptions import RedisError

from comm_graphrag.core.config import get_settings
from comm_graphrag.services.redis_client import get_redis_client

logger = logging.getLogger(__name__)

TASK_INDEX_KEY = "task:upload:index"


class RedisTaskStoreError(RuntimeError):
    pass


class RedisTaskManager:
    """Redis-backed upload task status store.

    Each task is stored as JSON at task:upload:{task_id}; a ZSET index keeps
    recent task ids queryable for /api/documents/tasks.
    """

    def __init__(self):
        self.settings = get_settings()
        self.redis = get_redis_client()

    def create_task(self, filename: str) -> dict[str, Any]:
        now = _now()
        task = {
            "task_id": str(uuid.uuid4()),
            "filename": filename,
            "status": "pending",
            "stage": "saving",
            "progress": 0.0,
            "document_id": "",
            "message": "任务已创建",
            "result": None,
            "error": "",
            "created_at": now,
            "updated_at": now,
        }
        self._save(task)
        return dict(task)

    def update_task(
        self,
        task_id: str,
        status: str,
        stage: str | None = None,
        message: str | None = None,
        result: dict[str, Any] | None = None,
        error: str | None = None,
        progress: float | None = None,
        document_id: str | None = None,
    ) -> dict[str, Any] | None:
        task = self.get_task(task_id)
        if task is None:
            return None
        task["status"] = status
        if stage is not None:
            task["stage"] = stage
        if message is not None:
            task["message"] = message
        if result is not None:
            task["result"] = result
            task["document_id"] = result.get("document_id", task.get("document_id", ""))
        if error is not None:
            task["error"] = error
        if progress is not None:
            task["progress"] = max(0.0, min(100.0, float(progress)))
        if document_id is not None:
            task["document_id"] = document_id
        task["updated_at"] = _now()
        self._save(task)
        return dict(task)

    def get_task(self, task_id: str) -> dict[str, Any] | None:
        key = self._key(task_id)
        try:
            raw = self.redis.get(key)
        except RedisError as exc:
            logger.error("Failed to read upload task %s from Redis key %s: %s", task_id, key, exc)
            raise RedisTaskStoreError(f"Redis task status read failed: {exc}") from exc
        if raw is None:
            return None
        try:
            return json.loads(raw)
        except json.JSONDecodeError as exc:
            logger.error("Invalid JSON for upload task %s in Redis key %s", task_id, key)
            raise RedisTaskStoreError(f"Invalid Redis task status payload for task {task_id}") from exc

    def list_tasks(self, limit: int = 20) -> list[dict[str, Any]]:
        self._cleanup_index()
        try:
            task_ids = self.redis.zrevrange(TASK_INDEX_KEY, 0, max(0, limit - 1))
        except RedisError as exc:
            logger.error("Failed to list upload task ids from Redis index %s: %s", TASK_INDEX_KEY, exc)
            raise RedisTaskStoreError(f"Redis task status list failed: {exc}") from exc
        tasks: list[dict[str, Any]] = []
        for task_id in task_ids:
            task = self.get_task(task_id)
            if task is not None:
                tasks.append(task)
        return tasks

    def _save(self, task: dict[str, Any]) -> None:
        key = self._key(task["task_id"])
        ttl = self.settings.task_status_ttl_seconds
        try:
            pipe = self.redis.pipeline()
            pipe.set(key, json.dumps(task, ensure_ascii=False), ex=ttl)
            pipe.zadd(TASK_INDEX_KEY, {task["task_id"]: _timestamp(task["created_at"])})
            pipe.expire(TASK_INDEX_KEY, ttl)
            pipe.execute()
        except RedisError as exc:
            logger.error("Failed to save upload task %s to Redis key %s: %s", task.get("task_id"), key, exc)
            raise RedisTaskStoreError(f"Redis task status save failed: {exc}") from exc

    def _cleanup_index(self) -> None:
        cutoff = datetime.now(timezone.utc).timestamp() - self.settings.task_status_ttl_seconds
        try:
            self.redis.zremrangebyscore(TASK_INDEX_KEY, 0, cutoff)
        except RedisError as exc:
            logger.warning("Failed to cleanup Redis upload task index %s: %s", TASK_INDEX_KEY, exc)

    @staticmethod
    def _key(task_id: str) -> str:
        return f"task:upload:{task_id}"


def _now() -> str:
    return datetime.now(timezone.utc).isoformat()


def _timestamp(value: str) -> float:
    try:
        return datetime.fromisoformat(value).timestamp()
    except ValueError:
        return datetime.now(timezone.utc).timestamp()


task_manager = RedisTaskManager()
