from pathlib import Path

from langchain_core.documents import Document

from it_support_rag_assistant.services.audit_service import (
    get_audit_record,
    list_audit_records,
    log_workflow_execution,
)


def test_log_and_get_workflow_execution_record(tmp_path: Path) -> None:
    """Verify workflow execution state is persisted to SQLite and deserialized accurately."""
    db_path = tmp_path / "nested" / "audit.db"
    state = {
        "session_id": "sess-123",
        "question": "How do I reset my MFA token?",
        "rewritten_query": "MFA token reset identity portal",
        "route": "kb",
        "kb_grade": "good",
        "retries": 1,
        "kb_documents": [
            Document(page_content="Open Identity Portal.", metadata={"source": "mfa.pdf"})
        ],
        "web_results": [],
        "answer_source": "kb",
        "confidence": "high",
        "generation": "Open the Identity Portal and choose Enroll or replace MFA.",
        "citations": [{"type": "kb", "source": "mfa.pdf", "page_label": "2"}],
        "trace": ["router:kb", "retrieve_kb:1", "grade_kb:weak", "rewrite_query:1", "generate_kb"],
    }

    row_id = log_workflow_execution(state, latency_ms=412.345, db_path=db_path)
    assert db_path.exists()

    record = get_audit_record(row_id, db_path=db_path)
    assert record is not None
    assert record.id == row_id
    assert record.session_id == "sess-123"
    assert record.question == "How do I reset my MFA token?"
    assert record.rewritten_query == "MFA token reset identity portal"
    assert record.route == "kb"
    assert record.kb_grade == "good"
    assert record.web_grade is None
    assert record.retries == 1
    assert record.kb_doc_count == 1
    assert record.web_result_count == 0
    assert record.answer_source == "kb"
    assert record.confidence == "high"
    assert record.citations == [{"type": "kb", "source": "mfa.pdf", "page_label": "2"}]
    assert record.trace == [
        "router:kb",
        "retrieve_kb:1",
        "grade_kb:weak",
        "rewrite_query:1",
        "generate_kb",
    ]
    assert record.latency_ms == 412.35
    assert record.status == "success"
    assert record.error_message is None


def test_list_audit_records_orders_newest_first_and_filters_by_session(tmp_path: Path) -> None:
    """Verify newest-first ordering, pagination, session filtering, and error logging."""
    db_path = tmp_path / "audit.db"

    id1 = log_workflow_execution(
        {"question": "Q1", "session_id": "s1", "route": "direct", "answer_source": "direct"},
        db_path=db_path,
    )
    id2 = log_workflow_execution(
        {"question": "Q2", "session_id": "s2", "route": "kb"},
        status="error",
        error_message="Pinecone timeout",
        db_path=db_path,
    )
    id3 = log_workflow_execution(
        {"question": "Q3", "session_id": "s1", "route": "kb", "answer_source": "web"},
        db_path=db_path,
    )

    all_records = list_audit_records(limit=2, offset=0, db_path=db_path)
    assert [r.id for r in all_records] == [id3, id2]
    assert all_records[1].status == "error"
    assert all_records[1].error_message == "Pinecone timeout"

    s1_records = list_audit_records(session_id="s1", db_path=db_path)
    assert [r.id for r in s1_records] == [id3, id1]
    assert get_audit_record(9999, db_path=db_path) is None
