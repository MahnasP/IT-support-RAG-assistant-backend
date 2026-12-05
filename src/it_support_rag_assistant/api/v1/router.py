from fastapi import APIRouter

from it_support_rag_assistant.api.v1 import audit, chat, health, ingest

api_router = APIRouter()
api_router.include_router(health.router, tags=["health"])
api_router.include_router(chat.router, prefix="/chat", tags=["chat"])
api_router.include_router(ingest.router, prefix="/ingest", tags=["ingest"])
api_router.include_router(audit.router, prefix="/audit", tags=["audit"])
