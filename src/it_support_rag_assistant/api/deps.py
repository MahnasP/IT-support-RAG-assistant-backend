import secrets
from typing import Annotated

from fastapi import Depends, Header, HTTPException, status

from it_support_rag_assistant.core.config import Settings, get_settings


def require_admin_api_key(
    settings: Annotated[Settings, Depends(get_settings)],
    x_api_key: Annotated[str | None, Header(alias="X-API-Key")] = None,
) -> str:
    """Verify the admin API key header using constant-time comparison."""
    if not settings.admin_api_key:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="Admin API key is not configured.",
        )
    if not x_api_key or not secrets.compare_digest(x_api_key, settings.admin_api_key):
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Invalid or missing admin API key.",
        )
    return x_api_key


__all__ = ["Settings", "get_settings", "require_admin_api_key"]
