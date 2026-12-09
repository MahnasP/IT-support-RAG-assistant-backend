import argparse
import sys
from pathlib import Path

from it_support_rag_assistant.core.config import get_settings
from it_support_rag_assistant.core.tracing import flush_langfuse
from it_support_rag_assistant.ingestion.loaders import load_document
from it_support_rag_assistant.ingestion.pipeline import run_ingestion
from it_support_rag_assistant.ingestion.splitter import split_documents

SUPPORTED_EXTENSIONS = {".pdf", ".docx", ".md", ".markdown", ".txt"}


def infer_document_type(file_path: Path) -> str:
    """Infer document_type from filename conventions in sample_kb."""
    name = file_path.stem.lower()
    if "faq" in name:
        return "faq"
    if "program" in name:
        return "program"
    if "policy" in name or "standard" in name:
        return "policy"
    if "playbook" in name or "runbook" in name:
        return "operational"
    if "guide" in name or "handbook" in name:
        return "technical"
    return "general"


def ingest_directory(
    kb_dir: Path,
    dry_run: bool = False,
) -> tuple[int, int, list[tuple[str, str]]]:
    """Ingest all supported files in kb_dir. Returns (files_ok, total_chunks, failures)."""
    if not kb_dir.exists() or not kb_dir.is_dir():
        raise FileNotFoundError(f"Knowledge base directory not found: {kb_dir}")

    files = sorted(
        path
        for path in kb_dir.iterdir()
        if path.is_file() and path.suffix.lower() in SUPPORTED_EXTENSIONS
    )
    if not files:
        print(f"No supported documents found in {kb_dir}")
        return 0, 0, []

    total_chunks = 0
    files_ok = 0
    failures: list[tuple[str, str]] = []

    for idx, file_path in enumerate(files, start=1):
        doc_type = infer_document_type(file_path)
        try:
            if dry_run:
                docs = load_document(file_path, document_type=doc_type)
                chunk_count = len(split_documents(docs, document_type=doc_type))
            else:
                chunk_count = run_ingestion(
                    file_path,
                    document_type=doc_type,
                )
            total_chunks += chunk_count
            files_ok += 1
            mode = "dry-run" if dry_run else "indexed"
            print(f"[{idx}/{len(files)}] {file_path.name} ({doc_type}) -> {chunk_count} chunks [{mode}]")
        except Exception as exc:
            failures.append((file_path.name, str(exc)))
            print(f"[{idx}/{len(files)}] FAILED {file_path.name}: {exc}", file=sys.stderr)

    return files_ok, total_chunks, failures


def main() -> int:
    settings = get_settings()
    parser = argparse.ArgumentParser(
        description="Load, chunk, and upsert all documents from sample_kb into Pinecone."
    )
    parser.add_argument(
        "--dir",
        type=Path,
        default=Path(settings.sample_kb_dir),
        help=f"Directory containing KB files (default: {settings.sample_kb_dir})",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Load and chunk documents without upserting to Pinecone.",
    )
    args = parser.parse_args()

    files_ok, total_chunks, failures = ingest_directory(
        kb_dir=args.dir,
        dry_run=args.dry_run,
    )
    if not args.dry_run:
        flush_langfuse()
    print(f"\nDone: {files_ok} files processed, {total_chunks} total chunks, {len(failures)} failures.")
    return 1 if failures else 0


if __name__ == "__main__":
    raise SystemExit(main())
