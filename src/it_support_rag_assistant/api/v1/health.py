import asyncio

from fastapi import APIRouter, HTTPException, status

from it_support_rag_assistant.services.audit_service import init_audit_db

router = APIRouter()


@router.get("/health")
async def health_check() -> dict[str, str]:
    """Liveness check endpoint."""
    return {"status": "ok"}


@router.get("/ready")
async def readiness_check() -> dict[str, str]:
    """Readiness check verifying local audit storage initialization."""
    try:
        await asyncio.to_thread(init_audit_db)
    except Exception as exc:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="Audit storage is unavailable.",
        ) from exc
    return {"status": "ready"}
