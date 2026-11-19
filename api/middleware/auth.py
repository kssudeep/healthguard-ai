"""
api/middleware/auth.py

API-key authentication for the /api/v1/* endpoints.

Clients send the key in the `X-API-Key` header. The expected key comes from
the API_KEY environment variable (see .env.example). If API_KEY is not set,
protected endpoints fail closed with 503 rather than running unauthenticated.
"""
from __future__ import annotations

import logging
import secrets

from fastapi import HTTPException, Security, status
from fastapi.security import APIKeyHeader

from config.settings import settings

logger = logging.getLogger(__name__)

API_KEY_HEADER_NAME = "X-API-Key"

# auto_error=False so a missing header gets the same 401 as a wrong key
# (and so we can return 503 when the server itself is misconfigured).
_api_key_header = APIKeyHeader(
    name=API_KEY_HEADER_NAME,
    auto_error=False,
    description="API key from the API_KEY environment variable.",
)


def require_api_key(api_key: str | None = Security(_api_key_header)) -> None:
    """FastAPI dependency: rejects the request unless it carries the configured API key."""
    expected = settings.API_KEY
    if not expected:
        logger.error("[Auth] API_KEY is not set — rejecting request to a protected endpoint")
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="API authentication is not configured on the server (set API_KEY).",
        )

    # compare_digest: constant-time, so response timing doesn't leak the key
    if not api_key or not secrets.compare_digest(api_key.encode(), expected.encode()):
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail=f"Missing or invalid API key. Send it in the {API_KEY_HEADER_NAME} header.",
            headers={"WWW-Authenticate": "APIKey"},
        )
