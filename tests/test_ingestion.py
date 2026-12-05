from pathlib import Path

import docx
import pymupdf
import pytest
from langchain_core.documents import Document

from it_support_rag_assistant.ingestion import pipeline as pipeline_module
from it_support_rag_assistant.ingestion.loaders import load_document
from it_support_rag_assistant.ingestion.splitter import split_documents


# ---------------------------------------------------------------------------
# 1. Loaders: PDF, DOCX, Markdown, TXT, empty & malformed documents
# ---------------------------------------------------------------------------


def test_load_pdf_tracks_page_numbers(tmp_path: Path) -> None:
    """PDF loader preserves Markdown text and exact page markers across pages."""
    pdf_path = tmp_path / "guide.pdf"
    pdf = pymupdf.open()
    p1 = pdf.new_page()
    p1.insert_text((72, 72), "Section One\nInitial check step.")
    p2 = pdf.new_page()
    p2.insert_text((72, 72), "Escalate to Tier 2 if unresolved.")
    pdf.save(str(pdf_path))
    pdf.close()

    loaded = load_document(pdf_path, document_type="operational")
    assert len(loaded) == 1
    assert loaded[0].metadata["file_type"] == "pdf"
    assert loaded[0].metadata["document_type"] == "operational"

    chunks = split_documents(loaded, chunk_size=500, chunk_overlap=50)
    assert any(c.metadata.get("page_start") == 1 for c in chunks)
    assert any(c.metadata.get("page_end") == 2 for c in chunks)
    assert all(c.metadata.get("page_label") for c in chunks)


def test_load_docx_preserves_headings_and_tables_without_fake_pages(tmp_path: Path) -> None:
    """DOCX loader preserves headings and tables in order and omits fabricated page numbers."""
    docx_path = tmp_path / "sop.docx"
    doc = docx.Document()
    doc.add_heading("Password Reset SOP", level=1)
    doc.add_paragraph("Verify employee identity before resetting.")
    table = doc.add_table(rows=2, cols=2)
    table.cell(0, 0).text = "Tier"
    table.cell(0, 1).text = "Owner"
    table.cell(1, 0).text = "Tier 1"
    table.cell(1, 1).text = "Service Desk"
    doc.save(str(docx_path))

    loaded = load_document(docx_path)
    assert len(loaded) == 1
    content = loaded[0].page_content
    assert "# Password Reset SOP" in content
    assert "| Tier | Owner |" in content
    assert "| Tier 1 | Service Desk |" in content
    assert "<!-- PAGE:" not in content

    chunks = split_documents(loaded)
    for chunk in chunks:
        assert "page_start" not in chunk.metadata
        assert "page_end" not in chunk.metadata
        assert "page_label" not in chunk.metadata


def test_load_markdown_and_txt(tmp_path: Path) -> None:
    """Markdown and TXT loaders preserve text and source metadata."""
    md_path = tmp_path / "notes.md"
    md_path.write_text("# Setup\n\nInstall the VPN client.", encoding="utf-8")

    txt_path = tmp_path / "readme.txt"
    txt_path.write_text("Plain troubleshooting instructions.", encoding="utf-8")

    md_docs = load_document(md_path)
    txt_docs = load_document(txt_path)

    assert len(md_docs) == 1 and md_docs[0].metadata["file_type"] == "md"
    assert len(txt_docs) == 1 and txt_docs[0].metadata["file_type"] == "txt"
    assert "Install the VPN client." in md_docs[0].page_content
    assert "Plain troubleshooting instructions." in txt_docs[0].page_content


def test_empty_documents_handled_gracefully(tmp_path: Path) -> None:
    """Zero-byte, whitespace-only, and blank PDF/DOCX documents return empty lists."""
    empty_txt = tmp_path / "empty.txt"
    empty_txt.write_text("", encoding="utf-8")

    ws_md = tmp_path / "blank.md"
    ws_md.write_text("   \n\n  \t ", encoding="utf-8")

    blank_pdf = tmp_path / "blank.pdf"
    pdf = pymupdf.open()
    pdf.new_page()
    pdf.save(str(blank_pdf))
    pdf.close()

    blank_docx = tmp_path / "blank.docx"
    docx.Document().save(str(blank_docx))

    assert load_document(empty_txt) == []
    assert load_document(ws_md) == []
    assert load_document(blank_pdf) == []
    assert load_document(blank_docx) == []
    assert split_documents([Document(page_content="   ", metadata={"source": "x.txt"})]) == []


def test_malformed_and_unsupported_documents_raise_clear_errors(tmp_path: Path) -> None:
    """Malformed PDF/DOCX files and unsupported extensions raise ValueError."""
    bad_pdf = tmp_path / "corrupt.pdf"
    bad_pdf.write_bytes(b"not-a-valid-pdf-header")

    bad_docx = tmp_path / "corrupt.docx"
    bad_docx.write_bytes(b"not-a-valid-zip-docx")

    bad_ext = tmp_path / "archive.csv"
    bad_ext.write_text("a,b\n1,2\n", encoding="utf-8")

    with pytest.raises(ValueError, match="Malformed"):
        load_document(bad_pdf)
    with pytest.raises(ValueError, match="Malformed"):
        load_document(bad_docx)
    with pytest.raises(ValueError, match="Unsupported file type"):
        load_document(bad_ext)


# ---------------------------------------------------------------------------
# 2. FAQ document chunking
# ---------------------------------------------------------------------------


def test_faq_preserves_qa_pairs_and_heading_questions() -> None:
    """FAQ chunker keeps multiple Q&A pairs and heading-based questions intact."""
    faq_md = "\n".join(
        [
            "# IT Helpdesk FAQ",
            "",
            "## Authentication",
            "",
            "Q: How do I reset my MFA token?",
            "A: Open the self-service security portal and select Reset MFA.",
            "",
            "Question: Why is my SSO login failing?",
            "Answer: Verify your Active Directory password has not expired.",
            "",
            "### How do I request a hardware token?",
            "Submit a Hardware Request ticket in ServiceNow with manager approval.",
        ]
    )
    doc = Document(page_content=faq_md, metadata={"source": "it_faq.md", "document_type": "faq"})
    chunks = split_documents([doc], chunk_size=600, chunk_overlap=50)

    faq_chunks = [c for c in chunks if c.metadata["chunk_type"] == "faq_qa"]
    assert len(faq_chunks) == 3

    assert "Reset MFA" in faq_chunks[0].page_content
    assert faq_chunks[0].metadata["question"] == "How do I reset my MFA token?"
    assert faq_chunks[0].metadata["faq_category"] == "IT Helpdesk FAQ > Authentication"

    assert "Active Directory password" in faq_chunks[1].page_content
    assert faq_chunks[1].metadata["question"] == "Why is my SSO login failing?"

    assert "ServiceNow with manager approval" in faq_chunks[2].page_content
    assert faq_chunks[2].metadata["question"] == "How do I request a hardware token?"


def test_faq_long_answer_splitting_preserves_question_context() -> None:
    """Oversized FAQ answers repeat the associated question on every split chunk."""
    long_steps = " ".join(
        f"Step {i}: Verify certificate chain and restart the local network adapter."
        for i in range(1, 18)
    )
    faq_md = f"# Network FAQ\n\nQ: How do I fix recurring VPN TLS handshake failures?\nA: {long_steps}"
    doc = Document(page_content=faq_md, metadata={"source": "net_faq.md"})

    chunks = split_documents([doc], chunk_size=320, chunk_overlap=40, document_type="faq")
    assert len(chunks) >= 3
    for chunk in chunks:
        assert chunk.metadata["chunk_type"] == "faq_qa"
        assert "How do I fix recurring VPN TLS handshake failures?" in chunk.page_content
        assert chunk.metadata["question"] == "How do I fix recurring VPN TLS handshake failures?"


# ---------------------------------------------------------------------------
# 3. Policy document chunking
# ---------------------------------------------------------------------------


def test_policy_preserves_clauses_exceptions_and_conditions() -> None:
    """Policy chunker keeps exceptions and conditions paired with the rules they qualify."""
    policy_md = "\n".join(
        [
            "# Remote Work Policy",
            "",
            "Effective Date: 2026-01-01",
            "",
            "## Eligibility",
            "",
            "Clause 1.1: Full-time salaried employees are eligible after 90 days of employment.",
            "Exception: Contractors with written VP approval may work remotely for up to 30 days.",
            "",
            "## Equipment Entitlements",
            "",
            "1.2 Monitor Stipend: Employees receive up to $500 for an external monitor.",
            "Condition: Original itemized receipts must be submitted within 30 calendar days.",
        ]
    )
    doc = Document(page_content=policy_md, metadata={"source": "remote_policy.md"})
    chunks = split_documents([doc], chunk_size=600, chunk_overlap=50, document_type="policy")

    assert any(c.metadata.get("clause_type") == "effective_date" for c in chunks)

    elig_chunks = [c for c in chunks if "Clause 1.1" in c.page_content]
    assert len(elig_chunks) == 1
    assert "Exception: Contractors with written VP approval" in elig_chunks[0].page_content
    assert elig_chunks[0].metadata["policy_name"] == "Remote Work Policy"
    assert elig_chunks[0].metadata["clause_type"] == "eligibility"

    entitle_chunks = [c for c in chunks if "1.2 Monitor Stipend" in c.page_content]
    assert len(entitle_chunks) == 1
    assert "Condition: Original itemized receipts" in entitle_chunks[0].page_content
    assert entitle_chunks[0].metadata["clause_type"] == "entitlement"


# ---------------------------------------------------------------------------
# 4. Program details document chunking
# ---------------------------------------------------------------------------


def test_program_preserves_sections_and_separates_different_programs() -> None:
    """Program chunker preserves program metadata and avoids mixing distinct programs."""
    program_md = "\n".join(
        [
            "# Tuition Reimbursement Program",
            "",
            "## Program Overview",
            "Supports accredited job-related degree and certification coursework.",
            "",
            "## Eligibility Criteria",
            "Requires 12 months of continuous full-time service and good standing.",
            "",
            "## Deadlines",
            "Applications must be submitted by May 15 for Fall and November 15 for Spring.",
            "",
            "# Commuter Transit Program",
            "",
            "## Benefits",
            "Provides a $150 monthly pre-tax transit card subsidy.",
        ]
    )
    doc = Document(page_content=program_md, metadata={"source": "benefits_programs.md"})
    chunks = split_documents([doc], chunk_size=600, chunk_overlap=50, document_type="program")

    tuition_chunks = [
        c for c in chunks if c.metadata.get("program_name") == "Tuition Reimbursement Program"
    ]
    commuter_chunks = [
        c for c in chunks if c.metadata.get("program_name") == "Commuter Transit Program"
    ]

    assert len(tuition_chunks) == 3
    assert len(commuter_chunks) == 1
    assert {c.metadata["program_section"] for c in tuition_chunks} == {
        "overview",
        "eligibility",
        "deadlines",
    }
    assert commuter_chunks[0].metadata["program_section"] == "benefits"
    assert all("Commuter Transit" not in c.page_content for c in tuition_chunks)


# ---------------------------------------------------------------------------
# 5. Operational rules, tables, chunk sizing, and content preservation
# ---------------------------------------------------------------------------


def test_operational_warnings_stop_conditions_tables_and_escalation(tmp_path: Path) -> None:
    """Operational chunking preserves headings, table headers, rules, pages, and escalation."""
    md_path = tmp_path / "vpn_runbook.md"
    md_path.write_text(
        "\n".join(
            [
                "<!-- PAGE:1 -->",
                "# VPN Troubleshooting",
                "",
                "## MFA Errors",
                "",
                "WARNING: Do not disable MFA globally for any user account.",
                "",
                "STOP CONDITION: Halt automated retries if account locks twice.",
                "",
                "| Error Code | Meaning | Action |",
                "| --- | --- | --- |",
                "| 691 | Invalid token or locked AD account | Check AD lock status |",
                "| 809 | UDP 500/4500 blocked by firewall | Test alternate network |",
                "| 720 | PPP control protocol mismatch | Reinstall WAN Miniport |",
                "<!-- PAGE:2 -->",
                "| 812 | Policy mismatch on RADIUS | Verify VPN group membership |",
                "",
                "### Escalation",
                "",
                "Escalate to Tier 2 Network Ops (#netops-oncall) with session logs.",
            ]
        ),
        encoding="utf-8",
    )

    docs = load_document(md_path, document_type="operational")
    chunks = split_documents(docs, chunk_size=260, chunk_overlap=30)

    assert len(chunks) >= 3
    assert all("<!-- PAGE:" not in c.page_content for c in chunks)

    table_chunks = [c for c in chunks if c.metadata["chunk_type"] == "table"]
    assert len(table_chunks) >= 1
    for tbl in table_chunks:
        assert "| Error Code | Meaning | Action |" in tbl.page_content
        assert "| --- | --- | --- |" in tbl.page_content
        assert tbl.metadata["section_path"] == "VPN Troubleshooting > MFA Errors"
        assert tbl.metadata["has_warning"] is True
        assert tbl.metadata["has_stop_condition"] is True
        assert tbl.metadata["has_escalation"] is True
        assert "Tier 2 Network Ops" in tbl.metadata["escalation_route"]

    assert any(
        tbl.metadata.get("page_start") == 1 and tbl.metadata.get("page_end") == 2
        for tbl in table_chunks
    )

    esc_chunks = [c for c in chunks if c.metadata["chunk_type"] == "escalation"]
    assert len(esc_chunks) == 1
    assert esc_chunks[0].metadata["page_start"] == 2
    assert esc_chunks[0].metadata["page_label"] == "2"
    assert esc_chunks[0].metadata["section_path"] == (
        "VPN Troubleshooting > MFA Errors > Escalation"
    )


def test_chunk_size_overlap_and_no_silent_data_loss() -> None:
    """General technical docs respect chunk_size/overlap and preserve all content & code."""
    sentences = [
        f"SENTENCE_{i:02d}: Verify local DNS resolver cache and flush stale entries."
        for i in range(1, 21)
    ]
    tech_md = "\n".join(
        [
            "# DNS Diagnostics",
            "",
            " ".join(sentences),
            "",
            "```powershell",
            "ipconfig /flushdns",
            "Resolve-DnsName intranet.corp.local",
            "```",
        ]
    )
    doc = Document(page_content=tech_md, metadata={"source": "dns_guide.md"})
    chunks = split_documents([doc], chunk_size=300, chunk_overlap=90, document_type="technical")

    text_chunks = [c for c in chunks if c.metadata["chunk_type"] == "text"]
    code_chunks = [c for c in chunks if c.metadata["chunk_type"] == "code"]
    assert len(text_chunks) >= 3
    assert len(code_chunks) == 1
    assert "ipconfig /flushdns" in code_chunks[0].page_content

    # Ordinary text chunks stay bounded near chunk_size.
    for tc in text_chunks:
        assert len(tc.page_content) <= 340

    # Verify overlap between consecutive text chunks and zero silent data loss.
    joined_all = "\n".join(c.page_content for c in chunks)
    for token in [f"SENTENCE_{i:02d}" for i in range(1, 21)]:
        assert token in joined_all

    # Check that adjacent split chunks share at least one overlapping sentence/marker.
    overlaps = 0
    for left, right in zip(text_chunks, text_chunks[1:]):
        left_tokens = {w for w in left.page_content.split() if w.startswith("SENTENCE_")}
        right_tokens = {w for w in right.page_content.split() if w.startswith("SENTENCE_")}
        if left_tokens & right_tokens:
            overlaps += 1
    assert overlaps >= 1


def test_metadata_consistency_and_no_none_values() -> None:
    """Ensure chunk metadata uses Pinecone-safe primitives and consistent base fields."""
    doc = Document(page_content="# Title\nPlain text without page markers.", metadata={"source": "a.txt"})
    chunks = split_documents([doc])
    assert len(chunks) == 1
    meta = chunks[0].metadata
    for key in ("source", "document_type", "section_path", "chunk_type", "has_warning", "has_stop_condition", "has_escalation"):
        assert key in meta
    for value in meta.values():
        assert value is not None
        assert isinstance(value, (str, int, float, bool))


def test_run_ingestion_upserts_chunks_and_skips_empty(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """run_ingestion loads, splits, and passes chunks to add_documents."""
    captured: list[list[Document]] = []

    def fake_add_documents(chunks: list[Document]) -> list[str]:
        captured.append(chunks)
        return [f"id-{i}" for i in range(len(chunks))]

    monkeypatch.setattr(pipeline_module, "add_documents", fake_add_documents)

    empty_file = tmp_path / "empty.md"
    empty_file.write_text("", encoding="utf-8")
    assert pipeline_module.run_ingestion(empty_file) == 0
    assert captured == []

    faq_file = tmp_path / "faq.md"
    faq_file.write_text("# IT FAQ\n\nQ: Reset VPN?\nA: Reinstall the profile.", encoding="utf-8")
    count = pipeline_module.run_ingestion(faq_file, document_type="faq")

    assert count == 1
    assert len(captured) == 1
    assert captured[0][0].metadata["document_type"] == "faq"


def test_portable_file_path_clean_headings_and_no_false_escalation(tmp_path: Path) -> None:
    """Ensure portable file_path, clean bold headings, and no false escalation on boilerplate."""
    repo_sample = Path("data/sample_kb/14_SAP_S4HANA_Support_Guide.pdf")
    if repo_sample.exists():
        loaded = load_document(repo_sample, document_type="technical")
        assert loaded[0].metadata["file_path"] == "data/sample_kb/14_SAP_S4HANA_Support_Guide.pdf"

    outside_md = tmp_path / "guide.md"
    outside_md.write_text(
        "# **ERP Guide**\n\n"
        "PURPOSE AND SUMMARY: Overview text.\n"
        "Applicability: If outside authority, stop and use the stated escalation route.\n\n"
        "## **Recovery**\n\n"
        "Check transaction commit status first.",
        encoding="utf-8",
    )
    outside_docs = load_document(outside_md, document_type="technical")
    assert outside_docs[0].metadata["file_path"] == "guide.md"

    chunks = split_documents(outside_docs)
    assert chunks[0].metadata["h1"] == "ERP Guide"
    assert all(not c.metadata["has_escalation"] for c in chunks)
    assert all("escalation_route" not in c.metadata for c in chunks)
