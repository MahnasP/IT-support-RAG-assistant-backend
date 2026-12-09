import argparse
import uvicorn

from it_support_rag_assistant.core.config import get_settings


def main(argv: list[str] | None = None) -> None:
    """Start the FastAPI backend server via Uvicorn."""
    settings = get_settings()
    parser = argparse.ArgumentParser(
        description="Run the IT Support RAG Assistant FastAPI server."
    )
    parser.add_argument(
        "--host",
        default="127.0.0.1",
        help="Host interface to bind (default: 127.0.0.1).",
    )
    parser.add_argument(
        "--port",
        type=int,
        default=8000,
        help="Port to listen on (default: 8000).",
    )
    parser.add_argument(
        "--reload",
        action=argparse.BooleanOptionalAction,
        default=settings.app_env == "development",
        help="Enable auto-reload (default: enabled in development).",
    )
    parser.add_argument(
        "--workers",
        type=int,
        default=1,
        help="Number of worker processes (forces --no-reload when > 1).",
    )
    args = parser.parse_args(argv)

    reload_enabled = args.reload and args.workers == 1
    uvicorn.run(
        "it_support_rag_assistant.main:app",
        host=args.host,
        port=args.port,
        reload=reload_enabled,
        workers=args.workers,
    )
