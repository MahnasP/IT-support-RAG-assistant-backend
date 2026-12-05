import re
from collections.abc import Callable
from pathlib import Path

import docx
import pymupdf4llm
from docx.table import Table
from docx.text.paragraph import Paragraph
from langchain_core.documents import Document

PAGE_MARKER_FMT = "<!-- PAGE:{page} -->"
_PROJECT_ROOT = Path(__file__).resolve().parents[3]


def _relative_file_path(file_path: Path) -> str:
    """Return a portable repo-relative POSIX path, or filename if outside the repo."""
    resolved = file_path.resolve()
    for root in (_PROJECT_ROOT, Path.cwd().resolve()):
        try:
            return resolved.relative_to(root).as_posix()
        except ValueError:
            continue
    return file_path.name

_HEADING_PREFIXES: dict[str, str] = {
    "Title": "# ",
    "Subtitle": "## ",
    "Heading 1": "# ",
    "Heading 2": "## ",
    "Heading 3": "### ",
    "Heading 4": "#### ",
}


def _normalize_markdown(text: str) -> str:
    """Normalize line endings and collapse excessive blank lines."""
    normalized = text.replace("\r\n", "\n").replace("\r", "\n")
    return re.sub(r"\n{3,}", "\n\n", normalized).strip()


def _format_markdown_table(rows: list[list[str]]) -> str:
    """Render a 2D list of cell strings as a Markdown table."""
    if not rows:
        return ""
    col_count = max(len(row) for row in rows)
    if col_count == 0:
        return ""
    normalized = [
        [
            " ".join(cell.split()).replace("|", "\\|")
            for cell in (row + [""] * (col_count - len(row)))
        ]
        for row in rows
    ]
    header = "| " + " | ".join(normalized[0]) + " |"
    separator = "| " + " | ".join(["---"] * col_count) + " |"
    body = ["| " + " | ".join(row) + " |" for row in normalized[1:]]
    return "\n".join([header, separator, *body])


def _format_docx_paragraph(paragraph: Paragraph) -> str:
    """Convert a python-docx Paragraph into Markdown using its style."""
    text = paragraph.text.strip()
    if not text:
        return ""
    style_name = paragraph.style.name if paragraph.style else ""
    if style_name in _HEADING_PREFIXES:
        return f"{_HEADING_PREFIXES[style_name]}{text}"
    if style_name.startswith("List Bullet"):
        return f"- {text}"
    if style_name.startswith("List Number"):
        return f"1. {text}"
    return text


def _load_pdf(file_path: Path) -> str:
    """Extract PDF content as Markdown with inline page-number markers."""
    try:
        page_chunks = pymupdf4llm.to_markdown(str(file_path), page_chunks=True)
    except Exception as exc:
        raise ValueError(f"Malformed or unreadable PDF '{file_path.name}': {exc}") from exc

    parts: list[str] = []
    has_text = False
    for idx, chunk in enumerate(page_chunks, start=1):
        meta = chunk.get("metadata") or {}
        page_num = meta.get("page_number") or idx
        text = (chunk.get("text") or "").strip()
        if text:
            has_text = True
        marker = PAGE_MARKER_FMT.format(page=page_num)
        parts.append(f"{marker}\n{text}" if text else marker)

    if not has_text:
        return ""
    return _normalize_markdown("\n\n".join(parts))


def _load_docx(file_path: Path) -> str:
    """Extract DOCX content in body order as Markdown without fabricating page numbers."""
    try:
        document = docx.Document(str(file_path))
        body = document.element.body
    except Exception as exc:
        raise ValueError(f"Malformed or unreadable DOCX '{file_path.name}': {exc}") from exc

    if body is None:
        return ""

    parts: list[str] = []
    for child in body:
        if child.tag.endswith("}p"):
            formatted = _format_docx_paragraph(Paragraph(child, document))
            if formatted:
                parts.append(formatted)
        elif child.tag.endswith("}tbl"):
            rows = [[cell.text.strip() for cell in row.cells] for row in Table(child, document).rows]
            table_md = _format_markdown_table(rows)
            if table_md:
                parts.append(table_md)

    return _normalize_markdown("\n\n".join(parts))


def _load_text(file_path: Path) -> str:
    """Read plain text or Markdown files as UTF-8."""
    return _normalize_markdown(file_path.read_text(encoding="utf-8", errors="replace"))


_LOADERS: dict[str, Callable[[Path], str]] = {
    ".pdf": _load_pdf,
    ".docx": _load_docx,
    ".md": _load_text,
    ".markdown": _load_text,
    ".txt": _load_text,
}


def load_document(file_path: Path, document_type: str | None = None) -> list[Document]:
    """Load a PDF, DOCX, Markdown, or TXT file into a normalized Markdown Document."""
    if not file_path.exists():
        raise FileNotFoundError(f"Document not found: {file_path}")
    if file_path.stat().st_size == 0:
        return []

    suffix = file_path.suffix.lower()
    loader = _LOADERS.get(suffix)
    if loader is None:
        supported = ", ".join(sorted(_LOADERS))
        raise ValueError(f"Unsupported file type '{suffix}'. Supported: {supported}")

    content = loader(file_path)
    if not content:
        return []

    metadata: dict[str, str] = {
        "source": file_path.name,
        "file_path": _relative_file_path(file_path),
        "file_type": suffix.lstrip("."),
    }
    if document_type:
        metadata["document_type"] = document_type

    return [Document(page_content=content, metadata=metadata)]
