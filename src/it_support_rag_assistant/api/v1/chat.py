from fastapi import APIRouter, Depends, HTTPException, status

from it_support_rag_assistant.api.deps import enforce_chat_rate_limit
from it_support_rag_assistant.schemas.chat import ChatRequest, ChatResponse
from it_support_rag_assistant.services.chat_service import (
    WorkflowExecutionError,
    handle_chat,
)

router = APIRouter()


@router.post(
    "",
    response_model=ChatResponse,
    dependencies=[Depends(enforce_chat_rate_limit)],
)
async def chat_endpoint(payload: ChatRequest) -> ChatResponse:
    """Handle an IT support RAG query."""
    try:
        return await handle_chat(payload)
    except WorkflowExecutionError as exc:
        raise HTTPException(
            status_code=status.HTTP_502_BAD_GATEWAY,
            detail=str(exc),
        ) from exc
