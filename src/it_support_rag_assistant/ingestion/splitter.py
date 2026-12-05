import re
from pathlib import Path
from typing import Any

from langchain_core.documents import Document
from langchain_text_splitters import (
    MarkdownHeaderTextSplitter,
    RecursiveCharacterTextSplitter,
)

SUPPORTED_DOCUMENT_TYPES = frozenset(
    {"faq", "policy", "program", "operational", "general", "technical"}
)

_PAGE_MARKER_RE = re.compile(r"<!--\s*PAGE:(\d+)\s*-->")
_TABLE_SEP_RE = re.compile(r"^\s*\|?(?:\s*:?-{3,}:?\s*\|)+\s*:?-{3,}:?\s*\|?\s*$")
_FENCE_RE = re.compile(r"^\s*(```|~~~)")

# Operational rule patterns
_WARNING_RE = re.compile(
    r"(?:^|\b)(?:WARNING|CAUTION|IMPORTANT|CRITICAL|DO NOT|NEVER\b|\[!WARNING\]|\[!CAUTION\]|\[!IMPORTANT\])",
    re.IGNORECASE,
)
_STOP_RE = re.compile(
    r"(?:^|\b)(?:STOP CONDITION|STOP IMMEDIATELY|STOP:|HALT\b|ABORT\b|DO NOT PROCEED|IF .+ FAILS.*STOP)",
    re.IGNORECASE,
)
_ESCALATION_RE = re.compile(
    r"(?:^|\b)(?:escalat(?:e\s+(?:to|immediately|this|the|ticket|incident)|ion\s+(?:route|path|target|matrix|contact)\s*:)|tier[\s-]?[23]\b|l[23]\s+support|on-?call|reassign\s+ticket)",
    re.IGNORECASE,
)

# FAQ patterns
_FAQ_Q_LINE_RE = re.compile(
    r"^\s*(?:[-*]\s*)?(?:\*{1,2})?(?:Q\d*|Question\s*\d*)\s*:\s*(?:\*{1,2})?\s*(.+)$",
    re.IGNORECASE,
)
_FAQ_A_PREFIX_RE = re.compile(
    r"^\s*(?:[-*]\s*)?(?:\*{1,2})?(?:A\d*|Answer\s*\d*)\s*:\s*(?:\*{1,2})?\s*",
    re.IGNORECASE,
)

# Policy clause & qualifier patterns
_POLICY_BOUNDARY_RE = re.compile(
    r"^\s*(?:(?:\*{1,2})?(?:Clause|Section|Article)\s+\d+(?:\.\d+)*\b"
    r"|\d+(?:\.\d+)+\s+\S+"
    r"|(?:\*{1,2})?(?:Eligibility|Conditions?|Exceptions?|Restrictions?|Entitlements?|Definitions?|Effective\s+Dates?)\s*:)",
    re.IGNORECASE,
)
_POLICY_QUALIFIER_TYPES = frozenset({"exception", "condition", "restriction"})
_POLICY_CLAUSE_PATTERNS: tuple[tuple[str, re.Pattern[str]], ...] = (
    ("effective_date", re.compile(r"\beffective\s+date\b", re.IGNORECASE)),
    ("exception", re.compile(r"\b(?:exception|unless|exempt(?:ed|ion)?|waiver)\b", re.IGNORECASE)),
    ("restriction", re.compile(r"\b(?:restriction|prohibit(?:ed)?|must not|shall not|not permitted)\b", re.IGNORECASE)),
    ("condition", re.compile(r"\b(?:condition|provided that|subject to|contingent upon)\b", re.IGNORECASE)),
    ("eligibility", re.compile(r"\b(?:eligib(?:le|ility)|qualif(?:y|ies|ied))\b", re.IGNORECASE)),
    ("entitlement", re.compile(r"\b(?:entitlement|allowance|stipend|leave|reimbursement)\b", re.IGNORECASE)),
    ("definition", re.compile(r"\b(?:definition|means|defined as)\b", re.IGNORECASE)),
)

# Program section classification patterns
_PROGRAM_SECTION_PATTERNS: tuple[tuple[str, re.Pattern[str]], ...] = (
    ("eligibility", re.compile(r"\b(?:eligib(?:le|ility)|who can apply|criteria)\b", re.IGNORECASE)),
    ("required_documents", re.compile(r"\b(?:required documents?|documentation|supporting documents?)\b", re.IGNORECASE)),
    ("deadlines", re.compile(r"\b(?:deadlines?|due dates?|key dates?|timelines?|cutoff|closing dates?)\b", re.IGNORECASE)),
    ("application_procedures", re.compile(r"\b(?:applications?|how to apply|procedures?|submission|apply)\b", re.IGNORECASE)),
    ("exclusions", re.compile(r"\b(?:exclusions?|not covered|ineligible|excluded)\b", re.IGNORECASE)),
    ("renewal", re.compile(r"\b(?:renewals?|recertif(?:y|ication)|reapply)\b", re.IGNORECASE)),
    ("benefits", re.compile(r"\b(?:benefits?|coverage|funding|award|payout)\b", re.IGNORECASE)),
    ("overview", re.compile(r"\b(?:overview|about|summary|purpose)\b", re.IGNORECASE)),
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


def _clean_heading(text: str) -> str:
    """Strip Markdown bold/italic emphasis wrappers from extracted heading text."""
    return re.sub(r"(\*\*|__)(.*?)\1", r"\2", text).strip()


def _normalize_document_type(raw_type: object) -> str:
    """Resolve and normalize the document_type to a supported category."""
    if isinstance(raw_type, str):
        cleaned = raw_type.strip().lower()
        if cleaned in SUPPORTED_DOCUMENT_TYPES:
            return cleaned
    return "general"


def _is_table_line(line: str) -> bool:
    stripped = line.strip()
    return stripped.startswith("|") and stripped.endswith("|") and stripped.count("|") >= 2


def _extract_page_span(
    text: str,
    active_page: int | None,
) -> tuple[str, int | None, int | None, int | None]:
    """Strip inline page markers and return (clean_text, page_start, page_end, last_page)."""
    pages_seen = [int(m.group(1)) for m in _PAGE_MARKER_RE.finditer(text)]
    clean = _PAGE_MARKER_RE.sub("", text).strip()
    if not pages_seen and active_page is None:
        return clean, None, None, None
    page_start = active_page if active_page is not None else pages_seen[0]
    page_end = pages_seen[-1] if pages_seen else page_start
    return clean, page_start, page_end, page_end


def _parse_raw_blocks(
    raw_text: str,
    active_page: int | None,
) -> tuple[list[dict[str, Any]], int | None]:
    """Split section Markdown into table, code, and prose blocks with page spans."""
    lines = raw_text.splitlines()
    raw_items: list[tuple[str, str]] = []
    idx = 0
    buf: list[str] = []

    def flush_buf() -> None:
        nonlocal buf
        joined = "\n".join(buf).strip()
        buf = []
        if joined:
            raw_items.append(("prose", joined))

    while idx < len(lines):
        line = lines[idx]

        # Fenced code block
        fence_match = _FENCE_RE.match(line)
        if fence_match:
            flush_buf()
            fence = fence_match.group(1)
            code_lines = [line]
            idx += 1
            while idx < len(lines):
                code_lines.append(lines[idx])
                if lines[idx].strip().startswith(fence):
                    idx += 1
                    break
                idx += 1
            raw_items.append(("code", "\n".join(code_lines).strip()))
            continue

        # Markdown table
        if (
            idx + 1 < len(lines)
            and _is_table_line(line)
            and _TABLE_SEP_RE.match(lines[idx + 1])
        ):
            flush_buf()
            table_lines = [line.strip(), lines[idx + 1].strip()]
            idx += 2
            while idx < len(lines):
                stripped_line = lines[idx].strip()
                if _is_table_line(lines[idx]) or _PAGE_MARKER_RE.fullmatch(stripped_line):
                    table_lines.append(stripped_line)
                    idx += 1
                else:
                    break
            raw_items.append(("table", "\n".join(table_lines)))
            continue

        # Blockquote callout
        if line.lstrip().startswith(">"):
            flush_buf()
            quote_lines = [line]
            idx += 1
            while idx < len(lines) and lines[idx].lstrip().startswith(">"):
                quote_lines.append(lines[idx])
                idx += 1
            raw_items.append(("prose", "\n".join(quote_lines).strip()))
            continue

        if not line.strip():
            flush_buf()
            idx += 1
            continue

        buf.append(line)
        idx += 1

    flush_buf()

    blocks: list[dict[str, Any]] = []
    cur_page = active_page
    for raw_kind, raw_chunk in raw_items:
        clean, p_start, p_end, cur_page = _extract_page_span(raw_chunk, cur_page)
        if raw_kind == "table":
            clean = "\n".join(ln for ln in clean.splitlines() if ln.strip())
        if not clean:
            continue
        blocks.append(
            {
                "kind": raw_kind,
                "text": clean,
                "page_start": p_start,
                "page_end": p_end,
            }
        )
    return blocks, cur_page


def _recursive_split(text: str, chunk_size: int, chunk_overlap: int) -> list[str]:
    """Split oversized text with LangChain's RecursiveCharacterTextSplitter (character-based)."""
    if len(text) <= chunk_size:
        return [text]
    safe_overlap = min(chunk_overlap, max(0, chunk_size // 2))
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=safe_overlap,
        separators=["\n```\n", "\n\n", "\n", ". ", " ", ""],
        keep_separator="end",
    )
    return [piece.strip() for piece in splitter.split_text(text) if piece.strip()]


def _split_table_block(block: dict[str, Any], max_chars: int) -> list[dict[str, Any]]:
    """Split an oversized Markdown table by rows while repeating the table header."""
    lines = block["text"].splitlines()
    if len(block["text"]) <= max_chars or len(lines) <= 3:
        return [{**block, "chunk_type": "table"}]

    header = "\n".join(lines[:2])
    chunks: list[dict[str, Any]] = []
    current_rows: list[str] = []

    def emit(rows: list[str]) -> None:
        chunks.append(
            {
                **block,
                "chunk_type": "table",
                "text": "\n".join([header, *rows]),
            }
        )

    for row in lines[2:]:
        candidate = "\n".join([header, *current_rows, row])
        if current_rows and len(candidate) > max_chars:
            emit(current_rows)
            current_rows = [row]
        else:
            current_rows.append(row)

    if current_rows:
        emit(current_rows)
    return chunks


def _classify_operational_kind(text: str, section_path: str) -> str:
    if _STOP_RE.search(text):
        return "stop_condition"
    if _ESCALATION_RE.search(text) or "escalat" in section_path.lower():
        return "escalation"
    if _WARNING_RE.search(text):
        return "warning"
    return "text"


def _classify_match(
    text: str,
    patterns: tuple[tuple[str, re.Pattern[str]], ...],
    default: str,
) -> str:
    for label, pattern in patterns:
        if pattern.search(text):
            return label
    return default


def _merge_adjacent_text(blocks: list[dict[str, Any]], max_chars: int) -> list[dict[str, Any]]:
    """Merge consecutive plain text blocks up to max_chars within a single section."""
    merged: list[dict[str, Any]] = []
    for blk in blocks:
        if (
            merged
            and blk["chunk_type"] == "text"
            and merged[-1]["chunk_type"] == "text"
            and blk.get("extra_meta") == merged[-1].get("extra_meta")
            and len(merged[-1]["text"]) + 2 + len(blk["text"]) <= max_chars
        ):
            prev = merged[-1]
            merged[-1] = {
                **prev,
                "text": f"{prev['text']}\n\n{blk['text']}",
                "page_end": blk["page_end"] if blk["page_end"] is not None else prev["page_end"],
            }
        else:
            merged.append(blk)
    return merged


def _strip_heading_lines(text: str) -> str:
    """Remove leading Markdown heading lines when extracting pure body text."""
    lines = text.splitlines()
    idx = 0
    while idx < len(lines) and lines[idx].lstrip().startswith("#"):
        idx += 1
    return "\n".join(lines[idx:]).strip()


def _process_faq_blocks(
    blocks: list[dict[str, Any]],
    hmeta: dict[str, str],
    body_budget: int,
    chunk_overlap: int,
) -> list[dict[str, Any]]:
    """Preserve FAQ Q&A pairs and keep question context on long split answers."""
    # Determine category vs heading-based question.
    ordered_headings = [hmeta[k] for k in ("h1", "h2", "h3", "h4") if k in hmeta]
    deepest = ordered_headings[-1] if ordered_headings else ""
    heading_is_q = deepest.rstrip().endswith("?") or bool(_FAQ_Q_LINE_RE.match(deepest))
    faq_category = (
        " > ".join(ordered_headings[:-1])
        if heading_is_q and len(ordered_headings) > 1
        else (" > ".join(ordered_headings) if not heading_is_q else "")
    )

    units: list[dict[str, Any]] = []
    prose_buffer: list[dict[str, Any]] = []

    def flush_prose_as_faq() -> None:
        nonlocal prose_buffer
        if not prose_buffer:
            return
        combined_text = "\n\n".join(b["text"] for b in prose_buffer)
        p_start = prose_buffer[0]["page_start"]
        p_end = prose_buffer[-1]["page_end"]
        prose_buffer = []

        # Scan for explicit Q:/Question: lines across the combined prose.
        qa_pairs: list[tuple[str, list[str]]] = []
        preamble: list[str] = []
        current_q: str | None = None
        current_a: list[str] = []

        for line in combined_text.splitlines():
            q_match = _FAQ_Q_LINE_RE.match(line)
            if q_match:
                if current_q is not None:
                    qa_pairs.append((current_q, current_a))
                current_q = q_match.group(1).strip()
                current_a = []
            elif current_q is not None:
                current_a.append(line)
            else:
                preamble.append(line)

        if current_q is not None:
            qa_pairs.append((current_q, current_a))

        if qa_pairs:
            # Keep any non-heading preamble lines so no text is silently lost.
            preamble_body = _strip_heading_lines("\n".join(preamble))
            if preamble_body:
                units.append(
                    {
                        "chunk_type": "text",
                        "text": preamble_body,
                        "page_start": p_start,
                        "page_end": p_end,
                        "extra_meta": {"faq_category": faq_category} if faq_category else {},
                    }
                )
            for q_text, a_lines in qa_pairs:
                answer_body = "\n".join(a_lines).strip()
                units.extend(
                    _emit_faq_pair(
                        q_text, answer_body, faq_category, p_start, p_end, body_budget, chunk_overlap
                    )
                )
            return

        if heading_is_q:
            q_match = _FAQ_Q_LINE_RE.match(deepest)
            q_text = q_match.group(1).strip() if q_match else deepest.strip()
            answer_body = _strip_heading_lines(combined_text)
            units.extend(
                _emit_faq_pair(
                    q_text, answer_body, faq_category, p_start, p_end, body_budget, chunk_overlap
                )
            )
            return

        # Ordinary intro/explanatory text in an FAQ document.
        for piece in _recursive_split(combined_text, body_budget, chunk_overlap):
            units.append(
                {
                    "chunk_type": "text",
                    "text": piece,
                    "page_start": p_start,
                    "page_end": p_end,
                    "extra_meta": {"faq_category": faq_category} if faq_category else {},
                }
            )

    for blk in blocks:
        if blk["kind"] == "table":
            flush_prose_as_faq()
            for tbl in _split_table_block(blk, body_budget):
                extra = {"faq_category": faq_category} if faq_category else {}
                if heading_is_q:
                    q_match = _FAQ_Q_LINE_RE.match(deepest)
                    extra["question"] = q_match.group(1).strip() if q_match else deepest.strip()
                units.append({**tbl, "extra_meta": extra})
        elif blk["kind"] == "code":
            flush_prose_as_faq()
            extra = {"faq_category": faq_category} if faq_category else {}
            if heading_is_q:
                q_match = _FAQ_Q_LINE_RE.match(deepest)
                extra["question"] = q_match.group(1).strip() if q_match else deepest.strip()
            units.append({**blk, "chunk_type": "code", "extra_meta": extra})
        else:
            prose_buffer.append(blk)

    flush_prose_as_faq()
    return units


def _emit_faq_pair(
    question: str,
    answer_body: str,
    faq_category: str,
    page_start: int | None,
    page_end: int | None,
    body_budget: int,
    chunk_overlap: int,
) -> list[dict[str, Any]]:
    """Format a single Q&A pair, repeating the question if a long answer is split."""
    extra_meta: dict[str, str] = {"question": question}
    if faq_category:
        extra_meta["faq_category"] = faq_category

    q_prefix = f"Q: {question}"
    clean_answer = _FAQ_A_PREFIX_RE.sub("", answer_body, count=1).strip() if answer_body else ""
    full_qa = f"{q_prefix}\nA: {clean_answer}" if clean_answer else q_prefix

    if len(full_qa) <= body_budget or not clean_answer:
        return [
            {
                "chunk_type": "faq_qa",
                "text": full_qa,
                "page_start": page_start,
                "page_end": page_end,
                "extra_meta": extra_meta,
            }
        ]

    answer_budget = max(body_budget - len(q_prefix) - 18, max(80, body_budget // 2))
    parts = _recursive_split(clean_answer, answer_budget, chunk_overlap)
    return [
        {
            "chunk_type": "faq_qa",
            "text": f"{q_prefix}\nA (Part {idx}/{len(parts)}): {part}",
            "page_start": page_start,
            "page_end": page_end,
            "extra_meta": extra_meta,
        }
        for idx, part in enumerate(parts, start=1)
    ]


def _split_policy_clauses(text: str) -> list[str]:
    """Split a prose block on internal numbered or labeled policy clause boundaries."""
    clauses: list[str] = []
    current: list[str] = []
    for line in text.splitlines():
        if current and _POLICY_BOUNDARY_RE.match(line):
            clauses.append("\n".join(current).strip())
            current = [line]
        else:
            current.append(line)
    if current:
        clauses.append("\n".join(current).strip())
    return [c for c in clauses if c]


def _process_policy_blocks(
    blocks: list[dict[str, Any]],
    hmeta: dict[str, str],
    section_path: str,
    source: str | None,
    body_budget: int,
    chunk_overlap: int,
) -> list[dict[str, Any]]:
    """Keep policy clauses paired with their qualifying conditions and exceptions."""
    policy_name = hmeta.get("h1") or (Path(source).stem if source else "Policy")
    raw_clauses: list[dict[str, Any]] = []

    for blk in blocks:
        if blk["kind"] == "table":
            raw_clauses.extend(_split_table_block(blk, body_budget))
            continue
        if blk["kind"] == "code":
            raw_clauses.append({**blk, "chunk_type": "code"})
            continue

        for clause_text in _split_policy_clauses(blk["text"]):
            section_default = _classify_match(section_path, _POLICY_CLAUSE_PATTERNS, "clause")
            clause_type = _classify_match(
                clause_text, _POLICY_CLAUSE_PATTERNS, section_default
            )
            raw_clauses.append(
                {
                    "chunk_type": "policy_clause",
                    "text": clause_text,
                    "page_start": blk["page_start"],
                    "page_end": blk["page_end"],
                    "clause_type": clause_type,
                }
            )

    # Attach exceptions, conditions, and restrictions to the preceding rule/clause.
    grouped: list[dict[str, Any]] = []
    for item in raw_clauses:
        if (
            grouped
            and item["chunk_type"] == "policy_clause"
            and grouped[-1]["chunk_type"] == "policy_clause"
            and item.get("clause_type") in _POLICY_QUALIFIER_TYPES
            and len(grouped[-1]["text"]) + 2 + len(item["text"]) <= int(body_budget * 1.5)
        ):
            prev = grouped[-1]
            grouped[-1] = {
                **prev,
                "text": f"{prev['text']}\n\n{item['text']}",
                "page_end": item["page_end"] if item["page_end"] is not None else prev["page_end"],
            }
        else:
            grouped.append(item)

    output: list[dict[str, Any]] = []
    for item in grouped:
        extra_meta = {
            "policy_name": policy_name,
            "clause_type": item.get("clause_type", item["chunk_type"]),
        }
        if item["chunk_type"] != "policy_clause" or len(item["text"]) <= int(body_budget * 1.5):
            output.append({**item, "extra_meta": extra_meta})
        else:
            lead = " ".join(item["text"].splitlines()[0].lstrip("# ").split())[:120]
            for idx, piece in enumerate(_recursive_split(item["text"], body_budget, chunk_overlap)):
                text = piece if idx == 0 else f"[Policy Rule: {lead}]\n{piece}"
                output.append({**item, "text": text, "extra_meta": extra_meta})

    return output


def _resolve_program_name(hmeta: dict[str, str], source: str | None) -> str:
    h1 = hmeta.get("h1", "")
    h2 = hmeta.get("h2", "")
    if h1 and h2 and h1.lower().endswith("programs"):
        return h2
    return h1 or (Path(source).stem if source else "Program")


def _classify_program_section(hmeta: dict[str, str], text: str) -> str:
    """Classify a program section using its deepest heading first, then body text."""
    for key in ("h4", "h3", "h2", "h1"):
        if key in hmeta:
            match = _classify_match(hmeta[key], _PROGRAM_SECTION_PATTERNS, "details")
            if match != "details":
                return match
    return _classify_match(text, _PROGRAM_SECTION_PATTERNS, "details")


def _process_program_blocks(
    blocks: list[dict[str, Any]],
    hmeta: dict[str, str],
    section_path: str,
    source: str | None,
    body_budget: int,
    chunk_overlap: int,
) -> list[dict[str, Any]]:
    """Keep program details traceable to their program name and section."""
    program_name = _resolve_program_name(hmeta, source)
    output: list[dict[str, Any]] = []

    for blk in blocks:
        if blk["kind"] == "table":
            for tbl in _split_table_block(blk, body_budget):
                section_kind = _classify_program_section(hmeta, tbl["text"])
                output.append(
                    {
                        **tbl,
                        "extra_meta": {
                            "program_name": program_name,
                            "program_section": section_kind,
                        },
                    }
                )
            continue

        if blk["kind"] == "code":
            output.append(
                {
                    **blk,
                    "chunk_type": "code",
                    "extra_meta": {"program_name": program_name, "program_section": "details"},
                }
            )
            continue

        section_kind = _classify_program_section(hmeta, blk["text"])
        extra_meta = {"program_name": program_name, "program_section": section_kind}
        for piece in _recursive_split(blk["text"], body_budget, chunk_overlap):
            output.append(
                {
                    "chunk_type": "program_section",
                    "text": piece,
                    "page_start": blk["page_start"],
                    "page_end": blk["page_end"],
                    "extra_meta": extra_meta,
                }
            )

    return _merge_adjacent_text(output, body_budget)


def _process_default_blocks(
    blocks: list[dict[str, Any]],
    section_path: str,
    body_budget: int,
    chunk_overlap: int,
) -> list[dict[str, Any]]:
    """Handle operational and general/technical sections with rule and table preservation."""
    sized: list[dict[str, Any]] = []
    for blk in blocks:
        if blk["kind"] == "table":
            sized.extend(_split_table_block(blk, body_budget))
            continue
        if blk["kind"] == "code":
            if len(blk["text"]) <= int(body_budget * 1.5):
                sized.append({**blk, "chunk_type": "code"})
            else:
                for piece in _recursive_split(blk["text"], body_budget, chunk_overlap):
                    sized.append({**blk, "chunk_type": "code", "text": piece})
            continue

        chunk_type = _classify_operational_kind(blk["text"], section_path)
        if chunk_type in ("warning", "stop_condition", "escalation"):
            # Keep critical operational instructions atomic unless extraordinarily large.
            if len(blk["text"]) <= body_budget * 2:
                sized.append({**blk, "chunk_type": chunk_type})
            else:
                for piece in _recursive_split(blk["text"], body_budget, chunk_overlap):
                    sized.append({**blk, "chunk_type": chunk_type, "text": piece})
        else:
            for piece in _recursive_split(blk["text"], body_budget, chunk_overlap):
                sized.append({**blk, "chunk_type": "text", "text": piece})

    return _merge_adjacent_text(sized, body_budget)


def _summarize_line(text: str, limit: int = 160) -> str:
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
    document_type: str | None = None,
) -> list[Document]:
    """Split Markdown Documents using a unified hybrid document-type-aware pipeline.

    Note: ``chunk_size`` and ``chunk_overlap`` are measured in characters.
    Supported ``document_type`` values: ``faq``, ``policy``, ``program``,
    ``operational``, ``general``, and ``technical``.
    """
    all_chunks: list[Document] = []

    for doc in documents:
        if not doc.page_content or not doc.page_content.strip():
            continue

        base_meta: dict[str, Any] = {
            k: v
            for k, v in doc.metadata.items()
            if isinstance(v, (str, int, float, bool))
        }
        doc_type = _normalize_document_type(document_type or base_meta.get("document_type"))
        source = str(base_meta.get("source", "")) or None

        header_docs = _HEADER_SPLITTER.split_text(doc.page_content)
        sections: list[dict[str, Any]] = []
        active_page: int | None = None

        for hdoc in header_docs:
            hmeta = {k: _clean_heading(str(v)) for k, v in hdoc.metadata.items() if v}
            hmeta = {k: v for k, v in hmeta.items() if v}
            section_path = " > ".join(
                hmeta[k] for k in ("h1", "h2", "h3", "h4") if k in hmeta
            )
            topic_key = (hmeta.get("h1", ""), hmeta.get("h2", ""))
            raw_blocks, active_page = _parse_raw_blocks(hdoc.page_content, active_page)
            if not raw_blocks:
                continue

            header_overhead = len(_build_context_header(source, "99-99", section_path)) + 1
            body_budget = max(chunk_size - header_overhead, max(100, chunk_size // 2))

            if doc_type == "faq":
                units = _process_faq_blocks(raw_blocks, hmeta, body_budget, chunk_overlap)
            elif doc_type == "policy":
                units = _process_policy_blocks(
                    raw_blocks, hmeta, section_path, source, body_budget, chunk_overlap
                )
            elif doc_type == "program":
                units = _process_program_blocks(
                    raw_blocks, hmeta, section_path, source, body_budget, chunk_overlap
                )
            else:
                units = _process_default_blocks(
                    raw_blocks, section_path, body_budget, chunk_overlap
                )

            warnings = [
                _summarize_line(u["text"])
                for u in units
                if u["chunk_type"] == "warning" or _WARNING_RE.search(u["text"])
            ]
            stop_conditions = [
                _summarize_line(u["text"])
                for u in units
                if u["chunk_type"] == "stop_condition" or _STOP_RE.search(u["text"])
            ]
            escalations = [
                _summarize_line(u["text"])
                for u in units
                if u["chunk_type"] == "escalation" or _ESCALATION_RE.search(u["text"])
            ]

            sections.append(
                {
                    "hmeta": hmeta,
                    "section_path": section_path,
                    "topic_key": topic_key,
                    "units": units,
                    "warnings": warnings,
                    "stop_conditions": stop_conditions,
                    "escalations": escalations,
                }
            )

        # Share topic-level escalation routes across sibling subsections of the same topic.
        topic_escalation: dict[tuple[str, str], str] = {}
        for sec in sections:
            if sec["escalations"] and sec["topic_key"] not in topic_escalation:
                topic_escalation[sec["topic_key"]] = sec["escalations"][0]

        for sec in sections:
            escalation_route = (
                sec["escalations"][0]
                if sec["escalations"]
                else topic_escalation.get(sec["topic_key"], "")
            )

            for unit in sec["units"]:
                page_label = _format_page_label(unit["page_start"], unit["page_end"])
                header_line = _build_context_header(source, page_label, sec["section_path"])
                body_parts = [p for p in (header_line, unit["text"]) if p]

                if unit["chunk_type"] in ("text", "table"):
                    if sec["stop_conditions"] and not _STOP_RE.search(unit["text"]):
                        body_parts.append(f"[Stop Condition: {sec['stop_conditions'][0]}]")
                    elif sec["warnings"] and not _WARNING_RE.search(unit["text"]):
                        body_parts.append(f"[Warning: {sec['warnings'][0]}]")
                    if escalation_route and not _ESCALATION_RE.search(unit["text"]):
                        body_parts.append(f"[Escalation: {escalation_route}]")

                meta: dict[str, str | int | float | bool] = {
                    **base_meta,
                    **sec["hmeta"],
                    "document_type": doc_type,
                    "section_path": sec["section_path"],
                    "chunk_type": unit["chunk_type"],
                    "has_warning": bool(sec["warnings"]) or bool(_WARNING_RE.search(unit["text"])),
                    "has_stop_condition": (
                        bool(sec["stop_conditions"]) or bool(_STOP_RE.search(unit["text"]))
                    ),
                    "has_escalation": (
                        bool(escalation_route) or bool(_ESCALATION_RE.search(unit["text"]))
                    ),
                }
                if unit["page_start"] is not None:
                    meta["page_start"] = unit["page_start"]
                if unit["page_end"] is not None:
                    meta["page_end"] = unit["page_end"]
                if page_label is not None:
                    meta["page_label"] = page_label
                if escalation_route:
                    meta["escalation_route"] = escalation_route
                for k, v in (unit.get("extra_meta") or {}).items():
                    if v:
                        meta[k] = v

                all_chunks.append(
                    Document(page_content="\n".join(body_parts), metadata=meta)
                )

    return all_chunks
