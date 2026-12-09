from functools import lru_cache
import secrets
from typing import Annotated

from fastapi import Depends, Header, HTTPException, Request, status

from it_support_rag_assistant.core.config import Settings, get_settings
from it_support_rag_assistant.core.guardrails import SlidingWindowRateLimiter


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


@lru_cache
def _get_chat_rate_limiter(
    max_requests: int,
    window_seconds: int,
) -> SlidingWindowRateLimiter:
    """Return a cached rate limiter instance per limit configuration."""
    return SlidingWindowRateLimiter(
        max_requests=max_requests,
        window_seconds=window_seconds,
    )


def _extract_client_key(request: Request) -> str:
    """Resolve client IP from X-Forwarded-For or direct socket peer."""
    forwarded_for = request.headers.get("X-Forwarded-For")
    if forwarded_for:
        first_hop = forwarded_for.split(",")[0].strip()
        if first_hop:
            return first_hop
    return request.client.host if request.client else "unknown"


def enforce_chat_rate_limit(
    request: Request,
    settings: Annotated[Settings, Depends(get_settings)],
) -> None:
    """Enforce per-client sliding-window rate limits on chat requests."""
    limiter = _get_chat_rate_limiter(
        settings.chat_rate_limit_requests,
        settings.chat_rate_limit_window_seconds,
    )
    allowed, retry_after = limiter.check(_extract_client_key(request))
    if not allowed:
        raise HTTPException(
            status_code=status.HTTP_429_TOO_MANY_REQUESTS,
            detail="Too many chat requests. Please wait before trying again.",
            headers={"Retry-After": str(retry_after)},
        )


__all__ = [
    "Settings",
    "enforce_chat_rate_limit",
    "get_settings",
    "require_admin_api_key",
]
