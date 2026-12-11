from langgraph.graph import END, START, StateGraph
from langgraph.graph.state import CompiledStateGraph

from it_support_rag_assistant.graph.edges import (
    route_after_kb_grade,
    route_after_router,
    route_after_web_grade,
)
from it_support_rag_assistant.graph.nodes import (
    blocked_answer_node,
    fallback_answer_node,
    generate_kb_node,
    generate_web_node,
    grade_kb_node,
    grade_web_node,
    out_of_scope_answer_node,
    retrieve_kb_node,
    rewrite_query_node,
    router_node,
    web_search_node,
)
from it_support_rag_assistant.graph.state import GraphState


def build_graph() -> CompiledStateGraph:
    """Compile and return the Agentic IT Support RAG LangGraph workflow.

    Flow:
        START -> router
            ├── 'kb'           -> retrieve_kb -> grade_kb
            │                       ├── 'good' -> generate_kb -> END
            │                       ├── 'weak' (retries < max_retries) -> rewrite_query -> retrieve_kb
            │                       └── 'weak' (retries >= max_retries) -> web_search -> grade_web
            │                                       ├── 'good' -> generate_web -> END
            │                                       └── 'weak' -> fallback_answer -> END
            ├── 'direct'       -> fallback_answer -> END
            ├── 'out_of_scope' -> out_of_scope_answer -> END
            └── 'blocked'      -> blocked_answer -> END
    """
    builder = StateGraph(GraphState)

    builder.add_node("router", router_node)
    builder.add_node("retrieve_kb", retrieve_kb_node)
    builder.add_node("grade_kb", grade_kb_node)
    builder.add_node("rewrite_query", rewrite_query_node)
    builder.add_node("web_search", web_search_node)
    builder.add_node("grade_web", grade_web_node)
    builder.add_node("generate_kb", generate_kb_node)
    builder.add_node("generate_web", generate_web_node)
    builder.add_node("fallback_answer", fallback_answer_node)
    builder.add_node("out_of_scope_answer", out_of_scope_answer_node)
    builder.add_node("blocked_answer", blocked_answer_node)

    builder.add_edge(START, "router")
    builder.add_conditional_edges(
        "router",
        route_after_router,
        {
            "retrieve_kb": "retrieve_kb",
            "fallback_answer": "fallback_answer",
            "out_of_scope_answer": "out_of_scope_answer",
            "blocked_answer": "blocked_answer",
        },
    )
    builder.add_edge("retrieve_kb", "grade_kb")
    builder.add_conditional_edges(
        "grade_kb",
        route_after_kb_grade,
        {
            "generate_kb": "generate_kb",
            "rewrite_query": "rewrite_query",
            "web_search": "web_search",
        },
    )
    builder.add_edge("rewrite_query", "retrieve_kb")
    builder.add_edge("web_search", "grade_web")
    builder.add_conditional_edges(
        "grade_web",
        route_after_web_grade,
        {
            "generate_web": "generate_web",
            "fallback_answer": "fallback_answer",
        },
    )

    builder.add_edge("generate_kb", END)
    builder.add_edge("generate_web", END)
    builder.add_edge("fallback_answer", END)
    builder.add_edge("out_of_scope_answer", END)
    builder.add_edge("blocked_answer", END)

    # TODO: Keep stateless for now; when enabling multi-turn memory, accept a SQLite checkpointer
    #       (AsyncSqliteSaver) here. See TODO.md §4 for context-trimming and thread cleanup notes.
    return builder.compile()
