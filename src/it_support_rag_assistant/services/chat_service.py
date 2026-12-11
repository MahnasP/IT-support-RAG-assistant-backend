import asyncio
from functools import lru_cache
import logging
import time
from typing import Any

from langgraph.graph.state import CompiledStateGraph

from it_support_rag_assistant.core.guardrails import (
    detect_prompt_injection,
    redact_sensitive_data,
)
from it_support_rag_assistant.core.tracing import flush_langfuse, trace_chat_workflow
from it_support_rag_assistant.graph.workflow import build_graph
from it_support_rag_assistant.schemas.chat import ChatRequest, ChatResponse, SourceDocument
from it_support_rag_assistant.services.audit_service import log_workflow_execution

logger = logging.getLogger(__name__)

_INJECTION_REFUSAL = (
    "I cannot process requests attempting to override instructions or expose "
    "system configuration. Please ask a standard enterprise IT support question."
)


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


def _run_traced_workflow(
    graph: CompiledStateGraph,
    initial_state: dict[str, Any],
    *,
    query: str,
    session_id: str | None,
    extra_metadata: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Invoke the compiled LangGraph workflow inside a Langfuse trace context."""
    with trace_chat_workflow(
        query=query,
        session_id=session_id,
        metadata={"endpoint": "/api/v1/chat", **(extra_metadata or {})},
    ) as (run_config, root_span):
        try:
            result: dict[str, Any] = (
                graph.invoke(initial_state, config=run_config)
                if run_config
                else graph.invoke(initial_state)
            )
        except Exception as exc:
            if root_span is not None:
                root_span.update(level="ERROR", status_message=str(exc))
            raise

        if root_span is not None:
            root_span.update(
                output={
                    "answer": (result.get("generation") or "").strip(),
                    "answer_source": result.get("answer_source"),
                    "confidence": result.get("confidence"),
                    "citations": result.get("citations") or [],
                },
                metadata={
                    "route": result.get("route"),
                    "kb_grade": result.get("kb_grade"),
                    "web_grade": result.get("web_grade"),
                    "retries": result.get("retries", 0),
                    "kb_doc_count": len(result.get("kb_documents") or []),
                    "web_result_count": len(result.get("web_results") or []),
                    "trace": result.get("trace") or [],
                },
            )
        return result


async def handle_chat(payload: ChatRequest) -> ChatResponse:
    """Apply input guardrails, execute the RAG workflow, and audit the result."""
    started = time.perf_counter()

    # Layer 2a: Redact accidental secrets/PII before anything touches LLM, web search, audit, or Langfuse.
    sanitized_query, redacted_categories = redact_sensitive_data(payload.query)
    guardrail_trace: list[str] = (
        [f"guardrail:redacted:{','.join(redacted_categories)}"]
        if redacted_categories
        else []
    )

    # Layer 2b: Block high-confidence prompt injection / exfiltration without calling LLM or tools.
    injection_category = detect_prompt_injection(sanitized_query)
    if injection_category is not None:
        trace = [*guardrail_trace, f"guardrail:blocked:{injection_category}"]
        blocked_state: dict[str, Any] = {
            "question": sanitized_query,
            "session_id": payload.session_id,
            "route": "blocked",
            "generation": _INJECTION_REFUSAL,
            "answer_source": "blocked",
            "confidence": "high",
            "citations": [],
            "trace": trace,
        }
        latency_ms = (time.perf_counter() - started) * 1000
        audit_id = await _safe_log_audit(blocked_state, latency_ms=latency_ms, status="success")
        return ChatResponse(
            answer=_INJECTION_REFUSAL,
            answer_source="blocked",
            confidence="high",
            sources=[],
            trace=trace,
            audit_id=audit_id,
            session_id=payload.session_id,
        )

    graph = get_compiled_graph()
    initial_state: dict[str, Any] = {
        "question": sanitized_query,
        "session_id": payload.session_id,
    }

    try:
        # Run synchronous LangGraph nodes in a worker thread so the FastAPI loop stays unblocked.
        result = await asyncio.to_thread(
            _run_traced_workflow,
            graph,
            initial_state,
            query=sanitized_query,
            session_id=payload.session_id,
            extra_metadata=(
                {"pii_redacted": ",".join(redacted_categories)}
                if redacted_categories
                else None
            ),
        )
    except Exception as exc:
        latency_ms = (time.perf_counter() - started) * 1000
        logger.exception("Workflow execution failed for query.")
        await _safe_log_audit(
            {**initial_state, "trace": guardrail_trace},
            latency_ms=latency_ms,
            status="error",
            error_message=str(exc),
        )
        raise WorkflowExecutionError("Failed to generate an IT support response.") from exc
    finally:
        await asyncio.to_thread(flush_langfuse)

    full_trace = [*guardrail_trace, *list(result.get("trace") or [])]
    result_for_audit = {**result, "trace": full_trace}

    latency_ms = (time.perf_counter() - started) * 1000
    audit_id = await _safe_log_audit(result_for_audit, latency_ms=latency_ms, status="success")

    answer = (result.get("generation") or "").strip()
    if not answer:
        answer = "I could not generate an answer for this request. Please contact the IT Service Desk."

    return ChatResponse(
        answer=answer,
        answer_source=result.get("answer_source"),
        confidence=result.get("confidence"),
        sources=_to_source_documents(result.get("citations") or []),
        trace=full_trace,
        audit_id=audit_id,
        session_id=payload.session_id,
    )
