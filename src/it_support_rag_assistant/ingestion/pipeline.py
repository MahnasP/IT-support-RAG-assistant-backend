from pathlib import Path

from it_support_rag_assistant.ingestion.loaders import load_document
from it_support_rag_assistant.ingestion.splitter import split_documents


def run_ingestion(file_path: Path) -> int:
    """Load, split, and upsert a document into the vector store."""
    documents = load_document(file_path)
    chunks = split_documents(documents)
    # TODO: Upsert chunks to Pinecone vector store
    return len(chunks)
