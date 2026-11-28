from langgraph.graph import END, START, StateGraph

from it_support_rag_assistant.graph.nodes import generate_node, retrieve_node
from it_support_rag_assistant.graph.state import GraphState


def build_graph():
    """Compile and return the IT support RAG LangGraph workflow."""
    builder = StateGraph(GraphState)
    builder.add_node("retrieve", retrieve_node)
    builder.add_node("generate", generate_node)

    builder.add_edge(START, "retrieve")
    builder.add_edge("retrieve", "generate")
    builder.add_edge("generate", END)

    return builder.compile()
