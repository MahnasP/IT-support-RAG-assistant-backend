from functools import lru_cache

from langchain_pinecone import PineconeEmbeddings

from it_support_rag_assistant.core.config import get_settings


@lru_cache
def get_embeddings() -> PineconeEmbeddings:
    """Create and cache the configured Pinecone hosted embedding model."""
    settings = get_settings()
    return PineconeEmbeddings(
        model=settings.embedding_model,
        pinecone_api_key=settings.pinecone_api_key,
    )
