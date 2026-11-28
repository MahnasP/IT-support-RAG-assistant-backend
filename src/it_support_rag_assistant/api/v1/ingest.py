from fastapi import APIRouter, File, UploadFile

from it_support_rag_assistant.schemas.ingest import IngestResponse
from it_support_rag_assistant.services.ingest_service import handle_ingest

router = APIRouter()


@router.post("", response_model=IngestResponse)
async def ingest_endpoint(file: UploadFile = File(...)) -> IngestResponse:
    """Upload and index a knowledge-base document."""
    return await handle_ingest(file)
