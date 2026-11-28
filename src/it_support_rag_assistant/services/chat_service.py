from it_support_rag_assistant.schemas.chat import ChatRequest, ChatResponse


async def handle_chat(payload: ChatRequest) -> ChatResponse:
    """Execute the RAG workflow for a chat request."""
    # TODO: Invoke compiled LangGraph workflow
    return ChatResponse(
        answer="RAG pipeline not yet connected.",
        sources=[],
        session_id=payload.session_id,
    )
