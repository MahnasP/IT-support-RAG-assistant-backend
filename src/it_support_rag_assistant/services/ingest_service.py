import asyncio
import logging
from pathlib import Path
import shutil
import uuid

from fastapi import UploadFile

from it_support_rag_assistant.core.config import get_settings
from it_support_rag_assistant.core.tracing import flush_langfuse
from it_support_rag_assistant.ingestion.pipeline import run_ingestion
from it_support_rag_assistant.ingestion.splitter import SUPPORTED_DOCUMENT_TYPES
from it_support_rag_assistant.schemas.ingest import IngestResponse

logger = logging.getLogger(__name__)

ALLOWED_EXTENSIONS = frozenset({".pdf", ".docx", ".md", ".markdown", ".txt"})
MAX_UPLOAD_BYTES = 20 * 1024 * 1024  # 20 MB
_READ_CHUNK_BYTES = 1024 * 1024  # 1 MB


class InvalidUploadError(ValueError):
    """Raised when an uploaded file or form parameter is invalid or empty."""


class UnsupportedMediaError(ValueError):
    """Raised when the uploaded file extension is not supported."""


class UploadTooLargeError(ValueError):
    """Raised when the uploaded file exceeds MAX_UPLOAD_BYTES."""


class IngestionFailedError(RuntimeError):
    """Raised when indexing into the vector store fails unexpectedly."""


def _sanitize_filename(raw_filename: str | None) -> str:
    """Strip any directory components to prevent path traversal."""
    if not raw_filename or not raw_filename.strip():
        raise InvalidUploadError("Uploaded file must include a filename.")
    # Normalize Windows/POSIX separators before extracting basename.
    safe_name = Path(raw_filename.replace("\\", "/")).name.strip()
    if not safe_name or safe_name in {".", ".."}:
        raise InvalidUploadError("Invalid filename.")
    return safe_name


def _validate_document_type(document_type: str | None) -> str | None:
    """Validate and normalize optional document_type."""
    if document_type is None:
        return None
    cleaned = document_type.strip().lower()
    if not cleaned:
        return None
    if cleaned not in SUPPORTED_DOCUMENT_TYPES:
        allowed = ", ".join(sorted(SUPPORTED_DOCUMENT_TYPES))
        raise InvalidUploadError(
            f"Unsupported document_type '{document_type}'. Allowed: {allowed}."
        )
    return cleaned


async def _write_upload_to_temp(file: UploadFile, dest_path: Path) -> int:
    """Stream UploadFile to disk while enforcing MAX_UPLOAD_BYTES."""
    total_bytes = 0
    with dest_path.open("wb") as out:
        while chunk := await file.read(_READ_CHUNK_BYTES):
            total_bytes += len(chunk)
            if total_bytes > MAX_UPLOAD_BYTES:
                raise UploadTooLargeError(
                    f"File exceeds maximum allowed size of {MAX_UPLOAD_BYTES // (1024 * 1024)} MB."
                )
            out.write(chunk)
    return total_bytes


async def handle_ingest(
    file: UploadFile,
    document_type: str | None = None,
) -> IngestResponse:
    """Validate, temporarily persist, ingest into Pinecone, and clean up an uploaded file."""
    safe_name = _sanitize_filename(file.filename)
    suffix = Path(safe_name).suffix.lower()
    if suffix not in ALLOWED_EXTENSIONS:
        allowed = ", ".join(sorted(ALLOWED_EXTENSIONS))
        raise UnsupportedMediaError(
            f"Unsupported file extension '{suffix or '<none>'}'. Supported: {allowed}."
        )

    normalized_doc_type = _validate_document_type(document_type)
    settings = get_settings()
    # Use a per-upload UUID directory so `temp_path.name` stays the clean original filename.
    temp_dir = Path(settings.upload_dir) / uuid.uuid4().hex
    temp_dir.mkdir(parents=True, exist_ok=True)
    temp_path = temp_dir / safe_name

    try:
        total_bytes = await _write_upload_to_temp(file, temp_path)
        if total_bytes == 0:
            raise InvalidUploadError("Uploaded file is empty.")

        try:
            chunks_indexed = await asyncio.to_thread(
                run_ingestion,
                temp_path,
                document_type=normalized_doc_type,
            )
        except ValueError as exc:
            # Raised by loaders for malformed/corrupt PDF or DOCX files.
            raise InvalidUploadError(str(exc)) from exc
        except Exception as exc:
            logger.exception("Ingestion failed for '%s'.", safe_name)
            raise IngestionFailedError(f"Failed to index '{safe_name}'.") from exc
        finally:
            await asyncio.to_thread(flush_langfuse)

        if chunks_indexed == 0:
            raise InvalidUploadError(
                f"No extractable text found in '{safe_name}'."
            )

        return IngestResponse(
            filename=safe_name,
            document_type=normalized_doc_type or "general",
            chunks_indexed=chunks_indexed,
            status="indexed",
        )
    finally:
        await file.close()
        shutil.rmtree(temp_dir, ignore_errors=True)
