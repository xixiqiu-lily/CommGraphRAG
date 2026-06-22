from __future__ import annotations

import logging
from functools import lru_cache

from redis import Redis
from redis.exceptions import RedisError

from comm_graphrag.core.config import get_settings

logger = logging.getLogger(__name__)


@lru_cache
def get_redis_client() -> Redis:
    """Return a shared Redis client configured from REDIS_URL."""
    settings = get_settings()
    try:
        return Redis.from_url(settings.redis_url, decode_responses=True, socket_connect_timeout=2, socket_timeout=3)
    except (RedisError, ValueError) as exc:
        logger.error("Failed to create Redis client for %s: %s", settings.redis_url, exc)
        raise


def ping_redis() -> bool:
    try:
        return bool(get_redis_client().ping())
    except (RedisError, ValueError) as exc:
        logger.error("Redis ping failed for %s: %s", get_settings().redis_url, exc)
        return False
