from langchain_pinecone import PineconeVectorStore

from it_support_rag_assistant.core.config import get_settings
from it_support_rag_assistant.rag.embeddings import get_embeddings


def get_vectorstore() -> PineconeVectorStore:
    """Return a PineconeVectorStore bound to the configured index."""
    settings = get_settings()
    return PineconeVectorStore(
        index_name=settings.pinecone_index_name,
        embedding=get_embeddings(),
    )
