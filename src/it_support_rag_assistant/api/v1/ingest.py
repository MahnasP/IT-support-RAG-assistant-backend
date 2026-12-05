from typing import Annotated

from fastapi import APIRouter, Depends, File, Form, HTTPException, UploadFile, status

from it_support_rag_assistant.api.deps import require_admin_api_key
from it_support_rag_assistant.schemas.ingest import IngestResponse
from it_support_rag_assistant.services.ingest_service import (
    IngestionFailedError,
    InvalidUploadError,
    UnsupportedMediaError,
    UploadTooLargeError,
    handle_ingest,
)

router = APIRouter()


@router.post(
    "",
    response_model=IngestResponse,
    dependencies=[Depends(require_admin_api_key)],
)
async def ingest_endpoint(
    file: Annotated[UploadFile, File()],
    document_type: Annotated[str | None, Form()] = None,
) -> IngestResponse:
    """Upload, validate, and index a knowledge-base document (admin only)."""
    try:
        return await handle_ingest(file, document_type=document_type)
    except UnsupportedMediaError as exc:
        raise HTTPException(
            status_code=status.HTTP_415_UNSUPPORTED_MEDIA_TYPE,
            detail=str(exc),
        ) from exc
    except UploadTooLargeError as exc:
        raise HTTPException(
            status_code=status.HTTP_413_CONTENT_TOO_LARGE,
            detail=str(exc),
        ) from exc
    except InvalidUploadError as exc:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=str(exc),
        ) from exc
    except IngestionFailedError as exc:
        raise HTTPException(
            status_code=status.HTTP_502_BAD_GATEWAY,
            detail=str(exc),
        ) from exc
