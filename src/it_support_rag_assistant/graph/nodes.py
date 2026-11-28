from it_support_rag_assistant.graph.state import GraphState


def retrieve_node(state: GraphState) -> dict:
    """Retrieve relevant documents from the vector store."""
    return {"documents": []}


def generate_node(state: GraphState) -> dict:
    """Generate a response from the retrieved context."""
    return {"generation": ""}
