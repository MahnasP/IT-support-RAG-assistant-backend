from pathlib import Path

import docx
import pymupdf
from langchain_core.documents import Document

from it_support_rag_assistant.ingestion.loaders import load_document
from it_support_rag_assistant.ingestion.splitter import split_documents


def test_preserves_headings_tables_rules_pages_and_escalation(tmp_path: Path) -> None:
    """Verify structure-aware chunking across pages, tables, warnings, and escalations."""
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

    docs = load_document(md_path)
    chunks = split_documents(docs, chunk_size=260, chunk_overlap=30)

    assert len(chunks) >= 3
    assert all("<!-- PAGE:" not in c.page_content for c in chunks)

    # Every table chunk must keep the Markdown table header row and valid pipe rows.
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

    # Page span across page 1 -> page 2 is captured on the multi-page table.
    assert any(
        tbl.metadata.get("page_start") == 1 and tbl.metadata.get("page_end") == 2
        for tbl in table_chunks
    )

    # Escalation chunk keeps its full heading path and page 2 citation.
    esc_chunks = [c for c in chunks if c.metadata["chunk_type"] == "escalation"]
    assert len(esc_chunks) == 1
    assert esc_chunks[0].metadata["page_start"] == 2
    assert esc_chunks[0].metadata["section_path"] == (
        "VPN Troubleshooting > MFA Errors > Escalation"
    )


def test_load_docx_preserves_headings_and_tables(tmp_path: Path) -> None:
    """Verify DOCX loader extracts headings and tables in body order as Markdown."""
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


def test_load_pdf_tracks_page_numbers(tmp_path: Path) -> None:
    """Verify PDF loader preserves page numbers across multi-page PDFs."""
    pdf_path = tmp_path / "guide.pdf"
    pdf = pymupdf.open()
    p1 = pdf.new_page()
    p1.insert_text((72, 72), "Section One\nInitial check step.")
    p2 = pdf.new_page()
    p2.insert_text((72, 72), "Escalate to Tier 2 if unresolved.")
    pdf.save(str(pdf_path))
    pdf.close()

    loaded = load_document(pdf_path)
    chunks = split_documents(loaded, chunk_size=500, chunk_overlap=50)
    assert any(c.metadata.get("page_start") == 1 for c in chunks)
    assert any(c.metadata.get("page_end") == 2 for c in chunks)


def test_metadata_contains_no_none_values() -> None:
    """Ensure all chunk metadata values are Pinecone-safe primitives (no None)."""
    doc = Document(page_content="# Title\nPlain text without page markers.", metadata={"source": "a.txt"})
    chunks = split_documents([doc])
    assert len(chunks) == 1
    for value in chunks[0].metadata.values():
        assert value is not None
        assert isinstance(value, (str, int, float, bool))
