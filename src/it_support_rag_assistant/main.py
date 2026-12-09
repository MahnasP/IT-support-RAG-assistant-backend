import asyncio
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from it_support_rag_assistant.api.v1.router import api_router
from it_support_rag_assistant.core.config import get_settings
from it_support_rag_assistant.core.logging import setup_logging
from it_support_rag_assistant.core.tracing import shutdown_langfuse
from it_support_rag_assistant.rag.embeddings import get_embeddings
from it_support_rag_assistant.services.audit_service import init_audit_db


@asynccontextmanager
async def lifespan(_app: FastAPI) -> AsyncIterator[None]:
    """Initialize startup resources, pre-warm embeddings, and flush telemetry on exit."""
    await asyncio.to_thread(init_audit_db)
    await asyncio.to_thread(get_embeddings)
    yield
    await asyncio.to_thread(shutdown_langfuse)


def create_app() -> FastAPI:
    """Create and configure the FastAPI application."""
    setup_logging()
    settings = get_settings()

    application = FastAPI(
        title=settings.app_name,
        debug=settings.debug,
        lifespan=lifespan,
    )
    application.add_middleware(
        CORSMiddleware,
        allow_origins=["*"],
        allow_credentials=False,
        allow_methods=["*"],
        allow_headers=["*"],
    )
    application.include_router(api_router, prefix=settings.api_v1_prefix)
    return application


app = create_app()
