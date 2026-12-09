from collections.abc import Iterator
from contextlib import contextmanager
import logging
import os
from typing import Any

from it_support_rag_assistant.core.config import Settings, get_settings

logger = logging.getLogger(__name__)


def is_langfuse_enabled(settings: Settings | None = None) -> bool:
    """Return True when Langfuse tracing is enabled and both API keys are present."""
    cfg = settings or get_settings()
    return (
        cfg.langfuse_tracing_enabled
        and bool(cfg.langfuse_public_key.strip())
        and bool(cfg.langfuse_secret_key.strip())
    )


def _configure_langfuse_env(settings: Settings) -> bool:
    """Populate Langfuse env vars from Settings before importing/initializing the SDK."""
    if not is_langfuse_enabled(settings):
        return False

    # Langfuse reads os.environ on client init; pydantic-settings does not export .env.
    os.environ.setdefault("LANGFUSE_PUBLIC_KEY", settings.langfuse_public_key)
    os.environ.setdefault("LANGFUSE_SECRET_KEY", settings.langfuse_secret_key)
    os.environ.setdefault("LANGFUSE_BASE_URL", settings.langfuse_base_url)
    os.environ.setdefault("LANGFUSE_TRACING_ENVIRONMENT", settings.app_env)
    return True


def _stringify_metadata(metadata: dict[str, Any] | None) -> dict[str, str]:
    """Convert metadata values to strings for OpenTelemetry attribute propagation."""
    if not metadata:
        return {}
    return {str(k): str(v) for k, v in metadata.items() if v is not None}


@contextmanager
def trace_chat_workflow(
    *,
    query: str,
    session_id: str | None = None,
    metadata: dict[str, Any] | None = None,
) -> Iterator[tuple[dict[str, Any], Any]]:
    """Create a named Langfuse trace context and LangChain CallbackHandler for a chat turn.

    Yields ``(run_config, root_span)`` where ``run_config`` should be passed to
    ``graph.invoke(..., config=run_config)``. Yields ``({}, None)`` when disabled.
    """
    settings = get_settings()
    if not _configure_langfuse_env(settings):
        yield {}, None
        return

    from langfuse import get_client, propagate_attributes
    from langfuse.langchain import CallbackHandler

    client = get_client()
    prop_metadata = _stringify_metadata(
        {
            "llm_model": settings.llm_model,
            "fast_llm_model": settings.fast_llm_model,
            "embedding_model": settings.embedding_model,
            **(metadata or {}),
        }
    )

    with client.start_as_current_observation(
        as_type="span",
        name="it-support-chat",
        input={"query": query},
    ) as root_span:
        with propagate_attributes(
            trace_name="it-support-rag-chat",
            session_id=session_id,
            environment=settings.app_env,
            tags=["it-support-rag", "chat"],
            metadata=prop_metadata,
        ):
            handler = CallbackHandler()
            yield {
                "callbacks": [handler],
                "run_name": "agentic-rag-workflow",
            }, root_span


@contextmanager
def trace_ingestion(
    *,
    filename: str,
    document_type: str | None = None,
) -> Iterator[Any]:
    """Create a named Langfuse trace span for document ingestion pipelines."""
    settings = get_settings()
    if not _configure_langfuse_env(settings):
        yield None
        return

    from langfuse import get_client, propagate_attributes

    client = get_client()
    with client.start_as_current_observation(
        as_type="span",
        name="document-ingestion",
        input={
            "filename": filename,
            "document_type": document_type or "auto",
        },
    ) as span:
        with propagate_attributes(
            trace_name="document-ingestion",
            environment=settings.app_env,
            tags=["it-support-rag", "ingestion"],
            metadata=_stringify_metadata(
                {
                    "embedding_model": settings.embedding_model,
                    "pinecone_index": settings.pinecone_index_name,
                }
            ),
        ):
            yield span


def flush_langfuse() -> None:
    """Flush buffered Langfuse observations (useful at the end of CLI scripts)."""
    settings = get_settings()
    if not _configure_langfuse_env(settings):
        return
    try:
        from langfuse import get_client

        get_client().flush()
    except Exception as exc:
        logger.warning("Failed to flush Langfuse client: %s", exc)


def shutdown_langfuse() -> None:
    """Flush and shut down the Langfuse OpenTelemetry client on app exit."""
    settings = get_settings()
    if not _configure_langfuse_env(settings):
        return
    try:
        from langfuse import get_client

        get_client().shutdown()
    except Exception as exc:
        logger.warning("Failed to shut down Langfuse client: %s", exc)
