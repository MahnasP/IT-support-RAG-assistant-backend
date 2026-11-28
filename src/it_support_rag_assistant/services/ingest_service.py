from fastapi import UploadFile

from it_support_rag_assistant.schemas.ingest import IngestResponse


async def handle_ingest(file: UploadFile) -> IngestResponse:
    """Persist and ingest an uploaded document."""
    # TODO: Save uploaded file temporarily and call run_ingestion(path)
    return IngestResponse(
        filename=file.filename or "unknown",
        chunks_indexed=0,
        status="pending_implementation",
    )
