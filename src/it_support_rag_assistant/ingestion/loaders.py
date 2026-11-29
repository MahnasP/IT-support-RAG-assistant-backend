from pathlib import Path
from typing import Callable

import docx
import pymupdf4llm
from docx.oxml.ns import qn
from docx.table import Table
from docx.text.paragraph import Paragraph
from langchain_core.documents import Document

PAGE_MARKER_FMT = "<!-- PAGE:{page} -->"

_HEADING_PREFIXES: dict[str, str] = {
    "Title": "# ",
    "Heading 1": "# ",
    "Heading 2": "## ",
    "Heading 3": "### ",
    "Heading 4": "#### ",
}


def _format_markdown_table(rows: list[list[str]]) -> str:
    """Render a 2D table of cell strings as a Markdown table."""
    if not rows:
        return ""
    col_count = max(len(r) for r in rows)
    normalized = [
        [
            " ".join(cell.split()).replace("|", "\\|")
            for cell in (r + [""] * (col_count - len(r)))
        ]
        for r in rows
    ]
    header = "| " + " | ".join(normalized[0]) + " |"
    separator = "| " + " | ".join(["---"] * col_count) + " |"
    body = ["| " + " | ".join(row) + " |" for row in normalized[1:]]
    return "\n".join([header, separator, *body])


def _extract_docx_table(table: Table) -> str:
    """Convert a python-docx Table to a Markdown table."""
    rows = [[cell.text.strip() for cell in row.cells] for row in table.rows]
    return _format_markdown_table(rows)


def _has_explicit_page_break(paragraph: Paragraph) -> bool:
    """Return True if the DOCX paragraph contains an explicit page break."""
    for br in paragraph._element.findall(f".//{qn('w:br')}"):
        if br.get(qn("w:type")) == "page":
            return True
    return False


def _format_docx_paragraph(paragraph: Paragraph) -> str:
    """Convert a python-docx Paragraph to Markdown using its style."""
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
    page_chunks = pymupdf4llm.to_markdown(str(file_path), page_chunks=True)
    parts: list[str] = []
    for idx, chunk in enumerate(page_chunks, start=1):
        meta = chunk.get("metadata") or {}
        page_num = meta.get("page_number") or idx
        text = (chunk.get("text") or "").strip()
        marker = PAGE_MARKER_FMT.format(page=page_num)
        parts.append(f"{marker}\n{text}" if text else marker)
    return "\n\n".join(parts).strip()


def _load_docx(file_path: Path) -> str:
    """Extract DOCX content in body order as Markdown preserving headings and tables."""
    document = docx.Document(str(file_path))
    has_breaks = any(
        _has_explicit_page_break(Paragraph(child, document))
        for child in document.element.body
        if child.tag.endswith("}p")
    )

    parts: list[str] = []
    page_num = 1
    if has_breaks:
        parts.append(PAGE_MARKER_FMT.format(page=page_num))

    for child in document.element.body:
        if child.tag.endswith("}p"):
            paragraph = Paragraph(child, document)
            if _has_explicit_page_break(paragraph):
                page_num += 1
                parts.append(PAGE_MARKER_FMT.format(page=page_num))
            formatted = _format_docx_paragraph(paragraph)
            if formatted:
                parts.append(formatted)
        elif child.tag.endswith("}tbl"):
            table_md = _extract_docx_table(Table(child, document))
            if table_md:
                parts.append(table_md)

    return "\n\n".join(parts).strip()


def _load_text(file_path: Path) -> str:
    """Read plain text or Markdown files as UTF-8."""
    return file_path.read_text(encoding="utf-8", errors="replace").strip()


_LOADERS: dict[str, Callable[[Path], str]] = {
    ".pdf": _load_pdf,
    ".docx": _load_docx,
    ".md": _load_text,
    ".markdown": _load_text,
    ".txt": _load_text,
}


def load_document(file_path: Path) -> list[Document]:
    """Load a PDF, DOCX, Markdown, or text file as structured Markdown Documents."""
    if not file_path.exists():
        raise FileNotFoundError(f"Document not found: {file_path}")

    suffix = file_path.suffix.lower()
    loader = _LOADERS.get(suffix)
    if loader is None:
        supported = ", ".join(sorted(_LOADERS))
        raise ValueError(f"Unsupported file type '{suffix}'. Supported: {supported}")

    content = loader(file_path)
    if not content:
        return []

    return [
        Document(
            page_content=content,
            metadata={
                "source": file_path.name,
                "file_path": str(file_path),
                "file_type": suffix.lstrip("."),
            },
        )
    ]
