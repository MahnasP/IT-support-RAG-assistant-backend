import asyncio
from typing import Annotated

from fastapi import APIRouter, Depends, HTTPException, Query, status

from it_support_rag_assistant.api.deps import require_admin_api_key
from it_support_rag_assistant.schemas.audit import AuditListResponse, AuditRecord
from it_support_rag_assistant.services.audit_service import (
    get_audit_record,
    list_audit_records,
)

router = APIRouter(dependencies=[Depends(require_admin_api_key)])


@router.get("", response_model=AuditListResponse)
async def list_audits_endpoint(
    limit: Annotated[int, Query(ge=1, le=200)] = 50,
    offset: Annotated[int, Query(ge=0)] = 0,
    session_id: Annotated[str | None, Query(min_length=1, max_length=128)] = None,
) -> AuditListResponse:
    """List recent workflow audit records (admin only)."""
    items = await asyncio.to_thread(
        list_audit_records,
        limit=limit,
        offset=offset,
        session_id=session_id,
    )
    return AuditListResponse(items=items, limit=limit, offset=offset)


@router.get("/{record_id}", response_model=AuditRecord)
async def get_audit_endpoint(record_id: int) -> AuditRecord:
    """Fetch a single workflow audit record by ID (admin only)."""
    if record_id < 1:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Audit record ID must be a positive integer.",
        )
    record = await asyncio.to_thread(get_audit_record, record_id)
    if record is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Audit record {record_id} not found.",
        )
    return record
