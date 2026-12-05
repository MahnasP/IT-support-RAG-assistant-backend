from typing import Literal

from pydantic import BaseModel, Field, field_validator


class ChatRequest(BaseModel):
    """Incoming chat query payload."""

    query: str = Field(
        ...,
        min_length=1,
        max_length=4000,
        description="User IT support question.",
    )
    session_id: str | None = Field(
        default=None,
        max_length=128,
        description="Optional conversation ID.",
    )

    @field_validator("query")
    @classmethod
    def validate_query_not_blank(cls, value: str) -> str:
        """Strip whitespace and reject blank queries."""
        cleaned = value.strip()
        if not cleaned:
            raise ValueError("Query must not be empty or whitespace only.")
        return cleaned

    @field_validator("session_id")
    @classmethod
    def normalize_session_id(cls, value: str | None) -> str | None:
        """Normalize empty session IDs to None."""
        if value is None:
            return None
        cleaned = value.strip()
        return cleaned or None


class SourceDocument(BaseModel):
    """Metadata for a retrieved KB or web citation."""

    type: str | None = None
    title: str | None = None
    source: str | None = None
    page_label: str | None = None
    section_path: str | None = None
    score: float | None = None


class ChatResponse(BaseModel):
    """Assistant response payload."""

    answer: str
    answer_source: Literal["kb", "web", "direct", "fallback"] | None = None
    confidence: Literal["high", "medium", "low"] | None = None
    sources: list[SourceDocument] = Field(default_factory=list)
    trace: list[str] = Field(default_factory=list)
    audit_id: int | None = None
    session_id: str | None = None
