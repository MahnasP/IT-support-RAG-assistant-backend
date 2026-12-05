from collections.abc import Iterator, Mapping
from contextlib import contextmanager
from datetime import datetime, timezone
import json
from pathlib import Path
import sqlite3
from typing import Any

from it_support_rag_assistant.core.config import get_settings
from it_support_rag_assistant.schemas.audit import AuditRecord

_SCHEMA_SQL = """
CREATE TABLE IF NOT EXISTS workflow_audits (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    created_at TEXT NOT NULL,
    session_id TEXT,
    question TEXT NOT NULL,
    rewritten_query TEXT,
    route TEXT,
    kb_grade TEXT,
    web_grade TEXT,
    retries INTEGER NOT NULL DEFAULT 0,
    kb_doc_count INTEGER NOT NULL DEFAULT 0,
    web_result_count INTEGER NOT NULL DEFAULT 0,
    answer_source TEXT,
    confidence TEXT,
    answer TEXT NOT NULL DEFAULT '',
    citations_json TEXT NOT NULL DEFAULT '[]',
    trace_json TEXT NOT NULL DEFAULT '[]',
    latency_ms REAL,
    status TEXT NOT NULL DEFAULT 'success',
    error_message TEXT
);
CREATE INDEX IF NOT EXISTS idx_workflow_audits_created_at
    ON workflow_audits (created_at DESC);
CREATE INDEX IF NOT EXISTS idx_workflow_audits_session_id
    ON workflow_audits (session_id);
"""


def _resolve_db_path(db_path: str | Path | None) -> Path:
    """Resolve the SQLite file path and ensure its parent directory exists."""
    path = Path(db_path) if db_path is not None else Path(get_settings().audit_db_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    return path


@contextmanager
def _connect(db_path: str | Path | None = None) -> Iterator[sqlite3.Connection]:
    """Open a SQLite connection with WAL mode and ensure cleanup."""
    resolved = _resolve_db_path(db_path)
    conn = sqlite3.connect(str(resolved), timeout=10.0)
    conn.row_factory = sqlite3.Row
    try:
        conn.execute("PRAGMA journal_mode=WAL;")
        yield conn
        conn.commit()
    except Exception:
        conn.rollback()
        raise
    finally:
        conn.close()


def init_audit_db(db_path: str | Path | None = None) -> None:
    """Create the audit database schema and indexes if they do not exist."""
    with _connect(db_path) as conn:
        conn.executescript(_SCHEMA_SQL)


def _row_to_record(row: sqlite3.Row) -> AuditRecord:
    """Convert a SQLite row into a typed AuditRecord model."""
    return AuditRecord(
        id=row["id"],
        created_at=row["created_at"],
        session_id=row["session_id"],
        question=row["question"],
        rewritten_query=row["rewritten_query"],
        route=row["route"],
        kb_grade=row["kb_grade"],
        web_grade=row["web_grade"],
        retries=row["retries"],
        kb_doc_count=row["kb_doc_count"],
        web_result_count=row["web_result_count"],
        answer_source=row["answer_source"],
        confidence=row["confidence"],
        answer=row["answer"],
        citations=json.loads(row["citations_json"]),
        trace=json.loads(row["trace_json"]),
        latency_ms=row["latency_ms"],
        status=row["status"],
        error_message=row["error_message"],
    )


def log_workflow_execution(
    state: Mapping[str, Any],
    *,
    latency_ms: float | None = None,
    status: str = "success",
    error_message: str | None = None,
    db_path: str | Path | None = None,
) -> int:
    """Persist a LangGraph workflow execution record and return its row ID."""
    init_audit_db(db_path)

    kb_docs = state.get("kb_documents") or []
    web_results = state.get("web_results") or []
    citations = state.get("citations") or []
    trace = state.get("trace") or []
    created_at = datetime.now(timezone.utc).isoformat()

    with _connect(db_path) as conn:
        cursor = conn.execute(
            """
            INSERT INTO workflow_audits (
                created_at,
                session_id,
                question,
                rewritten_query,
                route,
                kb_grade,
                web_grade,
                retries,
                kb_doc_count,
                web_result_count,
                answer_source,
                confidence,
                answer,
                citations_json,
                trace_json,
                latency_ms,
                status,
                error_message
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                created_at,
                state.get("session_id"),
                state.get("question", ""),
                state.get("rewritten_query"),
                state.get("route"),
                state.get("kb_grade"),
                state.get("web_grade"),
                int(state.get("retries") or 0),
                len(kb_docs),
                len(web_results),
                state.get("answer_source"),
                state.get("confidence"),
                state.get("generation", ""),
                json.dumps(citations, ensure_ascii=False),
                json.dumps(trace, ensure_ascii=False),
                round(latency_ms, 2) if latency_ms is not None else None,
                status,
                error_message,
            ),
        )
        return int(cursor.lastrowid)


def get_audit_record(
    record_id: int,
    db_path: str | Path | None = None,
) -> AuditRecord | None:
    """Fetch a single workflow audit record by ID, or None if not found."""
    init_audit_db(db_path)
    with _connect(db_path) as conn:
        row = conn.execute(
            "SELECT * FROM workflow_audits WHERE id = ?",
            (record_id,),
        ).fetchone()
    return _row_to_record(row) if row is not None else None


def list_audit_records(
    limit: int = 50,
    offset: int = 0,
    session_id: str | None = None,
    db_path: str | Path | None = None,
) -> list[AuditRecord]:
    """Return workflow audit records ordered newest-first, with optional session filter."""
    init_audit_db(db_path)
    query = "SELECT * FROM workflow_audits"
    params: list[Any] = []
    if session_id is not None:
        query += " WHERE session_id = ?"
        params.append(session_id)
    query += " ORDER BY id DESC LIMIT ? OFFSET ?"
    params.extend([limit, offset])

    with _connect(db_path) as conn:
        rows = conn.execute(query, params).fetchall()
    return [_row_to_record(row) for row in rows]
