from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest
from langchain_core.documents import Document

from it_support_rag_assistant.rag import vectorstore as vs_module


def test_ensure_index_requires_api_key() -> None:
    """Raise ValueError when Pinecone API key is empty."""
    with pytest.raises(ValueError, match="PINECONE_API_KEY"):
        vs_module.ensure_index("it-support-rag", "")


def test_ensure_index_creates_missing_index_and_waits(monkeypatch: pytest.MonkeyPatch) -> None:
    """Create serverless index when missing and poll until ready."""
    mock_pc = MagicMock()
    mock_pc.has_index.return_value = False
    mock_pc.describe_index.side_effect = [
        SimpleNamespace(status={"ready": False}),
        SimpleNamespace(status={"ready": True}),
    ]

    monkeypatch.setattr(vs_module, "Pinecone", lambda api_key: mock_pc)
    monkeypatch.setattr(vs_module.time, "sleep", lambda _: None)

    vs_module.ensure_index("it-support-rag", "pc-test-key", dimension=384)

    mock_pc.create_index.assert_called_once()
    assert mock_pc.describe_index.call_count == 2


def test_get_retriever_uses_settings_top_k_and_custom_kwargs(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Pass configured top_k and optional search_kwargs to as_retriever."""
    fake_settings = SimpleNamespace(
        pinecone_index_name="it-support-rag",
        pinecone_api_key="pc-test-key",
        top_k=4,
    )
    mock_store = MagicMock()
    mock_store.as_retriever.return_value = "retriever-instance"

    monkeypatch.setattr(vs_module, "get_settings", lambda: fake_settings)
    monkeypatch.setattr(vs_module, "get_vectorstore", lambda: mock_store)

    retriever = vs_module.get_retriever(
        search_kwargs={"filter": {"document_type": "policy"}},
    )

    assert retriever == "retriever-instance"
    mock_store.as_retriever.assert_called_once_with(
        search_type="similarity",
        search_kwargs={"k": 4, "filter": {"document_type": "policy"}},
    )


def test_add_documents_batches_and_handles_empty(monkeypatch: pytest.MonkeyPatch) -> None:
    """Upsert documents in batches and return empty list for empty input."""
    assert vs_module.add_documents([]) == []

    mock_store = MagicMock()
    mock_store.add_documents.side_effect = [["id-1", "id-2"], ["id-3"]]
    monkeypatch.setattr(vs_module, "get_vectorstore", lambda: mock_store)

    docs = [Document(page_content=f"doc {i}") for i in range(3)]
    ids = vs_module.add_documents(docs, batch_size=2, ids=["id-1", "id-2", "id-3"])

    assert ids == ["id-1", "id-2", "id-3"]
    assert mock_store.add_documents.call_count == 2


def test_get_vectorstore_uses_configured_namespace(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Namespace comes solely from settings.pinecone_namespace (None when empty)."""
    captured: list[dict] = []

    def fake_store(**kwargs):
        captured.append(kwargs)
        return "store"

    monkeypatch.setattr(vs_module, "ensure_index", lambda *args, **kwargs: None)
    monkeypatch.setattr(vs_module, "get_embeddings", lambda: "embedder")
    monkeypatch.setattr(vs_module, "PineconeVectorStore", fake_store)
    vs_module.reset_vectorstore_cache()

    monkeypatch.setattr(
        vs_module,
        "get_settings",
        lambda: SimpleNamespace(
            pinecone_index_name="it-support-rag",
            pinecone_api_key="pc-test-key",
            pinecone_namespace="support-kb",
        ),
    )
    vs_module.get_vectorstore()
    vs_module.reset_vectorstore_cache()

    monkeypatch.setattr(
        vs_module,
        "get_settings",
        lambda: SimpleNamespace(
            pinecone_index_name="it-support-rag",
            pinecone_api_key="pc-test-key",
            pinecone_namespace="",
        ),
    )
    vs_module.get_vectorstore()
    vs_module.reset_vectorstore_cache()

    assert captured[0]["namespace"] == "support-kb"
    assert captured[1]["namespace"] is None


def test_get_vectorstore_passes_embedding_dimension_to_ensure_index(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """get_vectorstore forwards settings.embedding_dimension or defaults to 1024."""
    assert vs_module.DEFAULT_EMBEDDING_DIMENSION == 1024
    seen_dimensions: list[int | None] = []

    def fake_ensure_index(_name: str, _key: str, dimension: int | None = None) -> None:
        seen_dimensions.append(dimension)

    monkeypatch.setattr(vs_module, "ensure_index", fake_ensure_index)
    monkeypatch.setattr(vs_module, "get_embeddings", lambda: "embedder")
    monkeypatch.setattr(vs_module, "PineconeVectorStore", lambda **_kwargs: "store")
    vs_module.reset_vectorstore_cache()

    # Fallback when SimpleNamespace omits embedding_dimension
    monkeypatch.setattr(
        vs_module,
        "get_settings",
        lambda: SimpleNamespace(
            pinecone_index_name="it-support-rag",
            pinecone_api_key="pc-test-key",
            pinecone_namespace="",
        ),
    )
    vs_module.get_vectorstore()
    vs_module.reset_vectorstore_cache()

    # Explicit embedding_dimension on settings
    monkeypatch.setattr(
        vs_module,
        "get_settings",
        lambda: SimpleNamespace(
            pinecone_index_name="it-support-rag",
            pinecone_api_key="pc-test-key",
            pinecone_namespace="",
            embedding_dimension=1536,
        ),
    )
    vs_module.get_vectorstore()
    vs_module.reset_vectorstore_cache()

    assert seen_dimensions == [1024, 1536]


def test_get_vectorstore_caches_and_resets_on_error(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """get_vectorstore caches across calls and clears cache when add_documents fails."""
    vs_module.reset_vectorstore_cache()
    created: list[MagicMock] = []

    def fake_store(**_kwargs):
        store = MagicMock()
        if len(created) == 0:
            store.add_documents.side_effect = RuntimeError("stale host")
        else:
            store.add_documents.return_value = ["id-1"]
        created.append(store)
        return store

    monkeypatch.setattr(
        vs_module,
        "get_settings",
        lambda: SimpleNamespace(
            pinecone_index_name="it-support-rag",
            pinecone_api_key="pc-test-key",
            pinecone_namespace="",
        ),
    )
    monkeypatch.setattr(vs_module, "ensure_index", lambda *args, **kwargs: None)
    monkeypatch.setattr(vs_module, "get_embeddings", lambda: "embedder")
    monkeypatch.setattr(vs_module, "PineconeVectorStore", fake_store)

    assert vs_module.get_vectorstore() is vs_module.get_vectorstore()
    assert len(created) == 1

    with pytest.raises(RuntimeError, match="stale host"):
        vs_module.add_documents([Document(page_content="hello")])

    # Cache was cleared on error, so the next call reconstructs the store and succeeds.
    assert vs_module.add_documents([Document(page_content="hello")]) == ["id-1"]
    assert len(created) == 2
    vs_module.reset_vectorstore_cache()
