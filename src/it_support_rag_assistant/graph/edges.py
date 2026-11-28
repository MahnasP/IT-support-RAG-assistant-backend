from it_support_rag_assistant.graph.state import GraphState


def decide_to_generate(state: GraphState) -> str:
    """Route to web search or final generation."""
    return "web_search" if state.get("web_search") else "generate"
