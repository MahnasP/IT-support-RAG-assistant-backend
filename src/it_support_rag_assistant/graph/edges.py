from typing import Literal

from it_support_rag_assistant.core.config import get_settings
from it_support_rag_assistant.graph.state import GraphState


def route_after_router(
    state: GraphState,
) -> Literal["retrieve_kb", "fallback_answer", "out_of_scope_answer", "blocked_answer"]:
    """Route KB queries to retrieval, greetings to fallback, off-topic/unsafe to refusals."""
    route = state.get("route", "kb")
    if route == "blocked":
        return "blocked_answer"
    if route == "out_of_scope":
        return "out_of_scope_answer"
    if route == "direct":
        return "fallback_answer"
    return "retrieve_kb"


def route_after_kb_grade(
    state: GraphState,
) -> Literal["generate_kb", "rewrite_query", "web_search"]:
    """Proceed to KB answer if good; rewrite/retry up to max_retries, then fall back to web."""
    if state.get("kb_grade") == "good":
        return "generate_kb"
    retries = state.get("retries", 0)
    if retries < get_settings().max_retries:
        return "rewrite_query"
    return "web_search"


def route_after_web_grade(state: GraphState) -> Literal["generate_web", "fallback_answer"]:
    """Proceed to web answer if web evidence is good; otherwise give a transparent fallback."""
    return "generate_web" if state.get("web_grade") == "good" else "fallback_answer"
