import re
from dataclasses import dataclass, field

from langchain_core.documents import Document
from langchain_text_splitters import (
    MarkdownHeaderTextSplitter,
    RecursiveCharacterTextSplitter,
)

_PAGE_MARKER_RE = re.compile(r"<!--\s*PAGE:(\d+)\s*-->")
_TABLE_SEP_RE = re.compile(r"^\s*\|?(?:\s*:?-{3,}:?\s*\|)+\s*:?-{3,}:?\s*\|?\s*$")

_WARNING_RE = re.compile(
    r"(?:^|\b)(?:WARNING|CAUTION|IMPORTANT|CRITICAL|DO NOT|NEVER\b|\[!WARNING\]|\[!CAUTION\]|\[!IMPORTANT\])",
    re.IGNORECASE,
)
_STOP_RE = re.compile(
    r"(?:^|\b)(?:STOP CONDITION|STOP IMMEDIATELY|STOP:|HALT\b|ABORT\b|DO NOT PROCEED|IF .+ FAILS.*STOP)",
    re.IGNORECASE,
)
_ESCALATION_RE = re.compile(
    r"(?:^|\b)(?:ESCALAT(?:E|ION)|TIER[\s-]?[23]\b|L[23]\s+SUPPORT|ON-?CALL|SERVICE DESK|REASSIGN TICKET)",
    re.IGNORECASE,
)

_HEADER_SPLITTER = MarkdownHeaderTextSplitter(
    headers_to_split_on=[
        ("#", "h1"),
        ("##", "h2"),
        ("###", "h3"),
        ("####", "h4"),
    ],
    strip_headers=False,
)


@dataclass
class _Block:
    """A semantic unit inside a Markdown section."""

    kind: str  # "text" | "table" | "warning" | "stop_condition" | "escalation"
    text: str
    page_start: int | None = None
    page_end: int | None = None


@dataclass
class _SectionInfo:
    """Parsed section with heading metadata, page span, and semantic blocks."""

    metadata: dict[str, str]
    section_path: str
    topic_key: tuple[str, str]
    blocks: list[_Block] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)
    stop_conditions: list[str] = field(default_factory=list)
    escalation_routes: list[str] = field(default_factory=list)


def _classify_block(text: str, section_path: str) -> str:
    """Classify a non-table Markdown block by operational criticality."""
    if _STOP_RE.search(text):
        return "stop_condition"
    if _ESCALATION_RE.search(text) or "escalat" in section_path.lower():
        return "escalation"
    if _WARNING_RE.search(text):
        return "warning"
    return "text"


def _is_table_line(line: str) -> bool:
    stripped = line.strip()
    return stripped.startswith("|") and stripped.endswith("|") and stripped.count("|") >= 2


def _strip_page_markers(text: str, active_page: int | None) -> tuple[str, int | None, int | None, int | None]:
    """Return (clean_text, page_start, page_end, last_page) while stripping markers."""
    pages_seen = [int(m.group(1)) for m in _PAGE_MARKER_RE.finditer(text)]
    clean = _PAGE_MARKER_RE.sub("", text).strip()
    if not pages_seen and active_page is None:
        return clean, None, None, None
    page_start = active_page if active_page is not None else pages_seen[0]
    if pages_seen and active_page is None:
        page_start = pages_seen[0]
    page_end = pages_seen[-1] if pages_seen else page_start
    return clean, page_start, page_end, page_end


def _parse_blocks(
    raw_text: str,
    section_path: str,
    active_page: int | None,
) -> tuple[list[_Block], int | None]:
    """Split section Markdown into table, callout/rule, and text blocks with page spans."""
    lines = raw_text.splitlines()
    raw_blocks: list[tuple[str, str]] = []
    idx = 0
    buf: list[str] = []

    def flush_text_buf() -> None:
        nonlocal buf
        joined = "\n".join(buf).strip()
        buf = []
        if joined:
            raw_blocks.append(("prose", joined))

    while idx < len(lines):
        line = lines[idx]

        # Detect Markdown table: header line followed by separator line.
        if (
            idx + 1 < len(lines)
            and _is_table_line(line)
            and _TABLE_SEP_RE.match(lines[idx + 1])
        ):
            flush_text_buf()
            table_lines = [line.strip(), lines[idx + 1].strip()]
            idx += 2
            while idx < len(lines):
                stripped_line = lines[idx].strip()
                if _is_table_line(lines[idx]) or _PAGE_MARKER_RE.fullmatch(stripped_line):
                    table_lines.append(stripped_line)
                    idx += 1
                else:
                    break
            raw_blocks.append(("table", "\n".join(table_lines)))
            continue

        # Detect blockquote callout block.
        if line.lstrip().startswith(">"):
            flush_text_buf()
            quote_lines = [line]
            idx += 1
            while idx < len(lines) and lines[idx].lstrip().startswith(">"):
                quote_lines.append(lines[idx])
                idx += 1
            raw_blocks.append(("prose", "\n".join(quote_lines).strip()))
            continue

        # Blank line separates paragraphs/lists so rules stay isolated.
        if not line.strip():
            flush_text_buf()
            idx += 1
            continue

        # Keep page markers attached cleanly without merging unrelated blocks.
        if _PAGE_MARKER_RE.fullmatch(line.strip()):
            buf.append(line)
            idx += 1
            continue

        buf.append(line)
        idx += 1

    flush_text_buf()

    blocks: list[_Block] = []
    cur_page = active_page
    for raw_kind, raw_chunk in raw_blocks:
        # Advance page even if marker-only block.
        clean, p_start, p_end, cur_page = _strip_page_markers(raw_chunk, cur_page)
        if raw_kind == "table":
            clean = "\n".join(ln for ln in clean.splitlines() if ln.strip())
        if not clean:
            continue
        kind = "table" if raw_kind == "table" else _classify_block(clean, section_path)
        blocks.append(_Block(kind=kind, text=clean, page_start=p_start, page_end=p_end))

    return blocks, cur_page


def _split_table_block(block: _Block, max_chars: int) -> list[_Block]:
    """Split an oversized Markdown table by rows while repeating the table header."""
    lines = block.text.splitlines()
    if len(block.text) <= max_chars or len(lines) <= 3:
        return [block]

    header = "\n".join(lines[:2])
    data_rows = lines[2:]
    chunks: list[_Block] = []
    current_rows: list[str] = []

    for row in data_rows:
        candidate = "\n".join([header, *current_rows, row])
        if current_rows and len(candidate) > max_chars:
            chunks.append(
                _Block(
                    kind="table",
                    text="\n".join([header, *current_rows]),
                    page_start=block.page_start,
                    page_end=block.page_end,
                )
            )
            current_rows = [row]
        else:
            current_rows.append(row)

    if current_rows:
        chunks.append(
            _Block(
                kind="table",
                text="\n".join([header, *current_rows]),
                page_start=block.page_start,
                page_end=block.page_end,
            )
        )
    return chunks


def _split_text_block(block: _Block, chunk_size: int, chunk_overlap: int) -> list[_Block]:
    """Split an oversized prose block while preserving page bounds."""
    if len(block.text) <= chunk_size:
        return [block]
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
        separators=["\n\n", "\n", ". ", " ", ""],
    )
    return [
        _Block(
            kind=block.kind,
            text=piece,
            page_start=block.page_start,
            page_end=block.page_end,
        )
        for piece in splitter.split_text(block.text)
    ]


def _merge_small_text_blocks(blocks: list[_Block], max_chars: int) -> list[_Block]:
    """Group adjacent plain text blocks up to max_chars without absorbing atomic blocks."""
    merged: list[_Block] = []
    for block in blocks:
        if (
            merged
            and block.kind == "text"
            and merged[-1].kind == "text"
            and len(merged[-1].text) + 2 + len(block.text) <= max_chars
        ):
            prev = merged[-1]
            merged[-1] = _Block(
                kind="text",
                text=f"{prev.text}\n\n{block.text}",
                page_start=prev.page_start,
                page_end=block.page_end if block.page_end is not None else prev.page_end,
            )
        else:
            merged.append(block)
    return merged


def _summarize_rule(text: str, limit: int = 160) -> str:
    """Produce a single-line summary for context/metadata propagation."""
    single = " ".join(text.lstrip("> #").split())
    return single if len(single) <= limit else single[: limit - 3].rstrip() + "..."


def _format_page_label(page_start: int | None, page_end: int | None) -> str | None:
    if page_start is None:
        return None
    if page_end is None or page_end == page_start:
        return str(page_start)
    return f"{page_start}-{page_end}"


def _build_context_header(
    source: str | None,
    page_label: str | None,
    section_path: str,
) -> str:
    parts: list[str] = []
    if source:
        parts.append(f"Source: {source}")
    if page_label:
        parts.append(f"Page: {page_label}")
    if section_path:
        parts.append(f"Section: {section_path}")
    return f"[{' | '.join(parts)}]" if parts else ""


def split_documents(
    documents: list[Document],
    chunk_size: int = 750,
    chunk_overlap: int = 120,
) -> list[Document]:
    """Split structured Markdown Documents while preserving headings, tables, rules, and pages."""
    all_chunks: list[Document] = []

    for doc in documents:
        base_meta = {
            k: v
            for k, v in doc.metadata.items()
            if isinstance(v, (str, int, float, bool))
        }
        source = str(base_meta.get("source", "")) or None

        header_docs = _HEADER_SPLITTER.split_text(doc.page_content)
        sections: list[_SectionInfo] = []
        active_page: int | None = None

        for hdoc in header_docs:
            hmeta = {k: str(v) for k, v in hdoc.metadata.items() if v}
            section_path = " > ".join(
                hmeta[k] for k in ("h1", "h2", "h3", "h4") if k in hmeta
            )
            topic_key = (hmeta.get("h1", ""), hmeta.get("h2", ""))
            blocks, active_page = _parse_blocks(hdoc.page_content, section_path, active_page)

            section = _SectionInfo(
                metadata=hmeta,
                section_path=section_path,
                topic_key=topic_key,
                blocks=blocks,
            )
            for blk in blocks:
                if blk.kind == "warning":
                    section.warnings.append(_summarize_rule(blk.text))
                elif blk.kind == "stop_condition":
                    section.stop_conditions.append(_summarize_rule(blk.text))
                elif blk.kind == "escalation":
                    section.escalation_routes.append(_summarize_rule(blk.text))
            sections.append(section)

        # Share topic-level escalation routes and stop/warning flags across sibling subsections.
        topic_escalation: dict[tuple[str, str], str] = {}
        for sec in sections:
            if sec.escalation_routes and sec.topic_key not in topic_escalation:
                topic_escalation[sec.topic_key] = sec.escalation_routes[0]

        for sec in sections:
            # Split oversized blocks safely, then merge small adjacent prose blocks.
            sized_blocks: list[_Block] = []
            for blk in sec.blocks:
                if blk.kind == "table":
                    sized_blocks.extend(_split_table_block(blk, max_chars=chunk_size))
                elif blk.kind in ("warning", "stop_condition", "escalation"):
                    # Keep safety/escalation rules atomic unless extraordinarily long.
                    if len(blk.text) > chunk_size * 2:
                        sized_blocks.extend(_split_text_block(blk, chunk_size, chunk_overlap))
                    else:
                        sized_blocks.append(blk)
                else:
                    sized_blocks.extend(_split_text_block(blk, chunk_size, chunk_overlap))

            final_blocks = _merge_small_text_blocks(sized_blocks, max_chars=chunk_size)
            escalation_route = (
                sec.escalation_routes[0]
                if sec.escalation_routes
                else topic_escalation.get(sec.topic_key, "")
            )

            for blk in final_blocks:
                page_label = _format_page_label(blk.page_start, blk.page_end)
                header_line = _build_context_header(source, page_label, sec.section_path)
                body_parts = [p for p in (header_line, blk.text) if p]

                # Attach concise section safety/escalation reminders if not in this chunk.
                if blk.kind in ("text", "table"):
                    if sec.stop_conditions and not _STOP_RE.search(blk.text):
                        body_parts.append(f"[Stop Condition: {sec.stop_conditions[0]}]")
                    elif sec.warnings and not _WARNING_RE.search(blk.text):
                        body_parts.append(f"[Warning: {sec.warnings[0]}]")
                    if escalation_route and not _ESCALATION_RE.search(blk.text):
                        body_parts.append(f"[Escalation: {escalation_route}]")

                meta: dict[str, str | int | float | bool] = {
                    **base_meta,
                    **sec.metadata,
                    "chunk_type": blk.kind,
                    "has_warning": blk.kind == "warning" or bool(sec.warnings),
                    "has_stop_condition": blk.kind == "stop_condition" or bool(sec.stop_conditions),
                    "has_escalation": blk.kind == "escalation" or bool(escalation_route),
                }
                if sec.section_path:
                    meta["section_path"] = sec.section_path
                if blk.page_start is not None:
                    meta["page_start"] = blk.page_start
                if blk.page_end is not None:
                    meta["page_end"] = blk.page_end
                if page_label is not None:
                    meta["page_label"] = page_label
                if escalation_route:
                    meta["escalation_route"] = escalation_route

                all_chunks.append(
                    Document(page_content="\n".join(body_parts), metadata=meta)
                )

    return all_chunks
