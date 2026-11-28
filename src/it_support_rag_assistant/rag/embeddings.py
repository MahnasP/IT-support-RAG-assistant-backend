from langchain_community.embeddings import HuggingFaceEmbeddings

from it_support_rag_assistant.core.config import get_settings


def get_embeddings() -> HuggingFaceEmbeddings:
    """Create the configured sentence-transformers embedding model."""
    settings = get_settings()
    return HuggingFaceEmbeddings(model_name=settings.embedding_model)
