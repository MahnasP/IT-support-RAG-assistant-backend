from typing import TypedDict

from langchain_core.documents import Document


class GraphState(TypedDict):
    """State passed between LangGraph nodes."""

    question: str
    documents: list[Document]
    generation: str
    web_search: bool
