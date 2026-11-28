from fastapi import FastAPI

from it_support_rag_assistant.api.v1.router import api_router
from it_support_rag_assistant.core.config import get_settings
from it_support_rag_assistant.core.logging import setup_logging


def create_app() -> FastAPI:
    """Create and configure the FastAPI application."""
    setup_logging()
    settings = get_settings()

    application = FastAPI(
        title=settings.app_name,
        debug=settings.debug,
    )
    application.include_router(api_router, prefix=settings.api_v1_prefix)
    return application


app = create_app()
