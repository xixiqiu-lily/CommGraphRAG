from __future__ import annotations

import threading
import uuid
from datetime import datetime, timezone
from typing import Any


class InMemoryTaskManager:
    def __init__(self):
        self._tasks: dict[str, dict[str, Any]] = {}
        self._lock = threading.Lock()

    def create_task(self, filename: str) -> dict[str, Any]:
        now = _now()
        task = {
            "task_id": str(uuid.uuid4()),
            "filename": filename,
            "status": "pending",
            "stage": "saving",
            "message": "任务已创建",
            "result": None,
            "error": "",
            "created_at": now,
            "updated_at": now,
        }
        with self._lock:
            self._tasks[task["task_id"]] = task
        return dict(task)

    def update_task(
        self,
        task_id: str,
        status: str,
        stage: str | None = None,
        message: str | None = None,
        result: dict[str, Any] | None = None,
        error: str | None = None,
    ) -> dict[str, Any] | None:
        with self._lock:
            task = self._tasks.get(task_id)
            if task is None:
                return None
            task["status"] = status
            if stage is not None:
                task["stage"] = stage
            if message is not None:
                task["message"] = message
            if result is not None:
                task["result"] = result
            if error is not None:
                task["error"] = error
            task["updated_at"] = _now()
            return dict(task)

    def get_task(self, task_id: str) -> dict[str, Any] | None:
        with self._lock:
            task = self._tasks.get(task_id)
            return dict(task) if task is not None else None

    def list_tasks(self, limit: int = 20) -> list[dict[str, Any]]:
        with self._lock:
            tasks = sorted(self._tasks.values(), key=lambda item: item["created_at"], reverse=True)
            return [dict(task) for task in tasks[:limit]]


def _now() -> str:
    return datetime.now(timezone.utc).isoformat()


task_manager = InMemoryTaskManager()
