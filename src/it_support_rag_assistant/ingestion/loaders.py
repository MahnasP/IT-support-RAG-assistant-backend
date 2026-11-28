from pathlib import Path

from langchain_core.documents import Document


def load_document(file_path: Path) -> list[Document]:
    """Load a PDF, DOCX, or text document into LangChain Documents."""
    raise NotImplementedError("Implement document loading for PDF/DOCX/TXT.")
