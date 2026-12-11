from functools import lru_cache
import time
from typing import Any

from langchain_core.documents import Document
from langchain_core.vectorstores import VectorStoreRetriever
from langchain_pinecone import PineconeVectorStore
from pinecone import Pinecone, ServerlessSpec

from it_support_rag_assistant.core.config import get_settings
from it_support_rag_assistant.rag.embeddings import get_embeddings

DEFAULT_EMBEDDING_DIMENSION = 1024


def ensure_index(
    index_name: str,
    api_key: str,
    dimension: int = DEFAULT_EMBEDDING_DIMENSION,
    cloud: str = "aws",
    region: str = "us-east-1",
    timeout: float = 60.0,
) -> None:
    """Create the Pinecone serverless index if it does not already exist."""
    if not api_key:
        raise ValueError("PINECONE_API_KEY must be configured.")

    pc = Pinecone(api_key=api_key)
    if not pc.has_index(index_name):
        pc.create_index(
            name=index_name,
            dimension=dimension,
            metric="cosine",
            spec=ServerlessSpec(cloud=cloud, region=region),
        )
        deadline = time.monotonic() + timeout
        while not pc.describe_index(index_name).status["ready"]:
            if time.monotonic() >= deadline:
                raise TimeoutError(
                    f"Timed out waiting for Pinecone index '{index_name}' to become ready."
                )
            time.sleep(1)


@lru_cache
def get_vectorstore() -> PineconeVectorStore:
    """Return a cached PineconeVectorStore bound to the configured index and namespace."""
    settings = get_settings()
    ensure_index(
        settings.pinecone_index_name,
        settings.pinecone_api_key,
        dimension=getattr(settings, "embedding_dimension", DEFAULT_EMBEDDING_DIMENSION),
    )
    return PineconeVectorStore(
        index_name=settings.pinecone_index_name,
        embedding=get_embeddings(),
        pinecone_api_key=settings.pinecone_api_key,
        namespace=settings.pinecone_namespace or None,
    )


def reset_vectorstore_cache() -> None:
    """Clear the cached PineconeVectorStore so the next call re-verifies the index."""
    if hasattr(get_vectorstore, "cache_clear"):
        get_vectorstore.cache_clear()


def get_retriever(
    k: int | None = None,
    search_type: str = "similarity",
    search_kwargs: dict[str, Any] | None = None,
) -> VectorStoreRetriever:
    """Return a LangChain retriever backed by the configured Pinecone vector store."""
    settings = get_settings()
    resolved_kwargs: dict[str, Any] = {
        "k": k if k is not None else settings.top_k,
        **(search_kwargs or {}),
    }
    return get_vectorstore().as_retriever(
        search_type=search_type,
        search_kwargs=resolved_kwargs,
    )


def add_documents(
    documents: list[Document],
    batch_size: int = 100,
    ids: list[str] | None = None,
) -> list[str]:
    """Embed and upsert LangChain Documents into Pinecone in batches."""
    if not documents:
        return []
    if ids is not None and len(ids) != len(documents):
        raise ValueError("Length of 'ids' must match length of 'documents'.")

    # TODO: Generate deterministic chunk IDs when `ids` is None (e.g., hash of source + chunk index + content)
    #       so re-ingesting the same document upserts in place instead of creating duplicate vectors.
    vectorstore = get_vectorstore()
    stored_ids: list[str] = []
    try:
        for start in range(0, len(documents), batch_size):
            batch = documents[start : start + batch_size]
            batch_ids = ids[start : start + batch_size] if ids is not None else None
            stored_ids.extend(vectorstore.add_documents(batch, ids=batch_ids))
    except Exception:
        reset_vectorstore_cache()
        raise
    return stored_ids
