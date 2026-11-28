from pydantic import BaseModel, Field


class ChatRequest(BaseModel):
    """Incoming chat query payload."""

    query: str = Field(..., min_length=1, description="User IT support question.")
    session_id: str | None = Field(default=None, description="Optional conversation ID.")


class SourceDocument(BaseModel):
    """Metadata for a retrieved knowledge-base source."""

    title: str | None = None
    source: str | None = None
    score: float | None = None


class ChatResponse(BaseModel):
    """Assistant response payload."""

    answer: str
    sources: list[SourceDocument] = Field(default_factory=list)
    session_id: str | None = None
