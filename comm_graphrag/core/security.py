from __future__ import annotations

import logging
import secrets

from fastapi import Header, HTTPException, status

from comm_graphrag.core.config import get_settings

logger = logging.getLogger(__name__)


def verify_api_key(x_api_key: str | None = Header(default=None, alias="X-API-Key")) -> None:
    settings = get_settings()
    if not settings.enable_api_key_auth:
        return
    if not settings.api_key:
        logger.error("ENABLE_API_KEY_AUTH=true but API_KEY is empty")
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="API key authentication is enabled but API_KEY is not configured",
        )
    if settings.api_key == "change-me":
        logger.warning("API_KEY is still the default value 'change-me'; update it outside local testing")
    if not x_api_key or not secrets.compare_digest(x_api_key, settings.api_key):
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Invalid or missing API key",
        )
