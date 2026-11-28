from fastapi import APIRouter

from it_support_rag_assistant.schemas.chat import ChatRequest, ChatResponse
from it_support_rag_assistant.services.chat_service import handle_chat

router = APIRouter()


@router.post("", response_model=ChatResponse)
async def chat_endpoint(payload: ChatRequest) -> ChatResponse:
    """Handle an IT support RAG query."""
    return await handle_chat(payload)
