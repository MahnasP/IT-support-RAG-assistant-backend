import operator
from typing import Annotated, Any, Literal, NotRequired, TypedDict

from langchain_core.documents import Document


class GraphState(TypedDict):
    """Shared state passed between nodes in the Agentic RAG LangGraph workflow.

    Only ``question`` is required when invoking the compiled graph; intermediate
    and terminal fields are populated progressively by each node.
    """

    # --- 1. User Input ---
    question: str
    session_id: NotRequired[str | None]

    # --- 2. Router Decision ---
    route: NotRequired[Literal["kb", "direct", "out_of_scope", "blocked"]]

    # --- 3–4. Private Knowledge Base (Pinecone) Retrieval & Grading ---
    kb_documents: NotRequired[list[Document]]
    kb_grade: NotRequired[Literal["good", "weak"]]

    # --- 5–6. Web Search (Tavily) & Grading ---
    web_results: NotRequired[list[dict[str, Any]]]
    web_grade: NotRequired[Literal["good", "weak"]]

    # --- Optional Query Rewrite / Retry Tracking ---
    rewritten_query: NotRequired[str]
    retries: NotRequired[int]

    # --- 7–10. Final Answer, Citations, Source Confidence & Execution Trace ---
    generation: NotRequired[str]
    answer_source: NotRequired[
        Literal["kb", "web", "direct", "fallback", "out_of_scope", "blocked"]
    ]
    confidence: NotRequired[Literal["high", "medium", "low"]]
    citations: NotRequired[list[dict[str, Any]]]
    # Reducer appends each node's step label automatically across transitions.
    trace: NotRequired[Annotated[list[str], operator.add]]
