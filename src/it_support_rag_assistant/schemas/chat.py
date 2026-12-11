import re
from typing import Literal

from pydantic import BaseModel, Field, field_validator

_CONTROL_CHARS_RE = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f]")
_REPEATED_CHAR_RE = re.compile(r"(.)\1{29,}")
_SESSION_ID_RE = re.compile(r"^[a-zA-Z0-9._:-]{1,128}$")


class ChatRequest(BaseModel):
    """Incoming chat query payload with Layer-1 input sanitization."""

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
    def validate_and_sanitize_query(cls, value: str) -> str:
        """Strip control chars, reject blank, symbol-only, or spam-repetition inputs."""
        cleaned = _CONTROL_CHARS_RE.sub("", value).strip()
        if not cleaned:
            raise ValueError("Query must not be empty or whitespace only.")
        if not any(ch.isalnum() for ch in cleaned):
            raise ValueError("Query must contain at least one alphanumeric character.")
        if _REPEATED_CHAR_RE.search(cleaned):
            raise ValueError("Query contains excessive repeated characters.")
        return cleaned

    @field_validator("session_id")
    @classmethod
    def normalize_session_id(cls, value: str | None) -> str | None:
        """Normalize empty session IDs to None and enforce safe identifier characters."""
        if value is None:
            return None
        cleaned = _CONTROL_CHARS_RE.sub("", value).strip()
        if not cleaned:
            return None
        if not _SESSION_ID_RE.fullmatch(cleaned):
            raise ValueError(
                "session_id may only contain letters, digits, '.', '_', ':', or '-'."
            )
        return cleaned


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
    answer_source: Literal["kb", "web", "direct", "fallback", "out_of_scope", "blocked"] | None = None
    confidence: Literal["high", "medium", "low"] | None = None
    sources: list[SourceDocument] = Field(default_factory=list)
    trace: list[str] = Field(default_factory=list)
    audit_id: int | None = None
    session_id: str | None = None
