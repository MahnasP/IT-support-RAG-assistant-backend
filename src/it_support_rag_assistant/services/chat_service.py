import asyncio
from functools import lru_cache
import logging
import time
from typing import Any

from langgraph.graph.state import CompiledStateGraph

from it_support_rag_assistant.graph.workflow import build_graph
from it_support_rag_assistant.schemas.chat import ChatRequest, ChatResponse, SourceDocument
from it_support_rag_assistant.services.audit_service import log_workflow_execution

logger = logging.getLogger(__name__)


class WorkflowExecutionError(RuntimeError):
    """Raised when executing the LangGraph RAG workflow fails."""


@lru_cache
def get_compiled_graph() -> CompiledStateGraph:
    """Return a cached compiled LangGraph workflow instance."""
    return build_graph()


def _to_source_documents(citations: list[dict[str, Any]]) -> list[SourceDocument]:
    """Convert raw citation dicts from GraphState into SourceDocument schemas."""
    return [
        SourceDocument(
            type=item.get("type"),
            title=item.get("title"),
            source=item.get("source"),
            page_label=item.get("page_label"),
            section_path=item.get("section_path"),
            score=item.get("score"),
        )
        for item in citations
        if isinstance(item, dict)
    ]


async def _safe_log_audit(
    state: dict[str, Any],
    *,
    latency_ms: float,
    status: str = "success",
    error_message: str | None = None,
) -> int | None:
    """Persist workflow execution audit without breaking the chat response on DB errors."""
    try:
        return await asyncio.to_thread(
            log_workflow_execution,
            state,
            latency_ms=latency_ms,
            status=status,
            error_message=error_message,
        )
    except Exception as exc:
        logger.warning("Failed to record workflow audit entry: %s", exc)
        return None


async def handle_chat(payload: ChatRequest) -> ChatResponse:
    """Execute the Agentic RAG workflow for a chat request and audit the result."""
    graph = get_compiled_graph()
    initial_state: dict[str, Any] = {
        "question": payload.query,
        "session_id": payload.session_id,
    }
    started = time.perf_counter()

    try:
        # Run synchronous LangGraph nodes in a worker thread so the FastAPI loop stays unblocked.
        result: dict[str, Any] = await asyncio.to_thread(graph.invoke, initial_state)
    except Exception as exc:
        latency_ms = (time.perf_counter() - started) * 1000
        logger.exception("Workflow execution failed for query.")
        await _safe_log_audit(
            initial_state,
            latency_ms=latency_ms,
            status="error",
            error_message=str(exc),
        )
        raise WorkflowExecutionError("Failed to generate an IT support response.") from exc

    latency_ms = (time.perf_counter() - started) * 1000
    audit_id = await _safe_log_audit(result, latency_ms=latency_ms, status="success")

    answer = (result.get("generation") or "").strip()
    if not answer:
        answer = "I could not generate an answer for this request. Please contact the IT Service Desk."

    return ChatResponse(
        answer=answer,
        answer_source=result.get("answer_source"),
        confidence=result.get("confidence"),
        sources=_to_source_documents(result.get("citations") or []),
        trace=list(result.get("trace") or []),
        audit_id=audit_id,
        session_id=payload.session_id,
    )
