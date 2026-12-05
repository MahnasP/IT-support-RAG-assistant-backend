from pydantic import BaseModel


class IngestResponse(BaseModel):
    """Response returned after document ingestion."""

    filename: str
    document_type: str
    chunks_indexed: int
    status: str = "indexed"
