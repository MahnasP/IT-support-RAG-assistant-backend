from typing import Any

from pydantic import BaseModel, Field


class AuditRecord(BaseModel):
    """Persisted audit entry for a single LangGraph workflow execution."""

    id: int
    created_at: str
    session_id: str | None = None
    question: str
    rewritten_query: str | None = None
    route: str | None = None
    kb_grade: str | None = None
    web_grade: str | None = None
    retries: int = 0
    kb_doc_count: int = 0
    web_result_count: int = 0
    answer_source: str | None = None
    confidence: str | None = None
    answer: str = ""
    citations: list[dict[str, Any]] = Field(default_factory=list)
    trace: list[str] = Field(default_factory=list)
    latency_ms: float | None = None
    status: str = "success"
    error_message: str | None = None


class AuditListResponse(BaseModel):
    """Paginated list of workflow audit records."""

    items: list[AuditRecord] = Field(default_factory=list)
    limit: int
    offset: int
