from pathlib import Path

from it_support_rag_assistant.core.tracing import trace_ingestion
from it_support_rag_assistant.ingestion.loaders import load_document
from it_support_rag_assistant.ingestion.splitter import split_documents
from it_support_rag_assistant.rag.vectorstore import add_documents


def run_ingestion(
    file_path: Path,
    document_type: str | None = None,
    chunk_size: int = 750,
    chunk_overlap: int = 120,
) -> int:
    """Load, split, and upsert a document into the Pinecone vector store."""
    # TODO: Deduplicate ingestion using SHA-256 file hash in SQLite (settings.audit_db_path):
    #       skip if unchanged, or delete old Pinecone vectors for `source` before re-upserting if modified.
    with trace_ingestion(filename=file_path.name, document_type=document_type) as span:
        try:
            documents = load_document(file_path, document_type=document_type)
            if not documents:
                if span is not None:
                    span.update(output={"chunks_indexed": 0, "status": "empty"})
                return 0

            chunks = split_documents(
                documents,
                chunk_size=chunk_size,
                chunk_overlap=chunk_overlap,
                document_type=document_type,
            )
            if not chunks:
                if span is not None:
                    span.update(output={"chunks_indexed": 0, "status": "empty"})
                return 0

            stored_ids = add_documents(chunks)
            if span is not None:
                span.update(
                    output={"chunks_indexed": len(stored_ids), "status": "indexed"},
                    metadata={"document_type": chunks[0].metadata.get("document_type")},
                )
            return len(stored_ids)
        except Exception as exc:
            if span is not None:
                span.update(level="ERROR", status_message=str(exc))
            raise
