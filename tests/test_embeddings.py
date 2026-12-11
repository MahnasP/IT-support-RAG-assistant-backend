import pytest
from langchain_pinecone import PineconeEmbeddings

from it_support_rag_assistant.core.config import Settings
from it_support_rag_assistant.rag import embeddings as embeddings_module


def test_get_embeddings_returns_pinecone_embeddings_and_caches(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """get_embeddings builds a cached PineconeEmbeddings instance without network calls."""
    embeddings_module.get_embeddings.cache_clear()
    model_checks: list[str] = []

    def fake_list_supported_models(self: PineconeEmbeddings, vector_type: str | None = None) -> list[dict[str, str]]:
        model_checks.append(self.model)
        return [{"model": self.model}]

    monkeypatch.setattr(PineconeEmbeddings, "list_supported_models", fake_list_supported_models)
    monkeypatch.setattr(
        embeddings_module,
        "get_settings",
        lambda: Settings(
            embedding_model="multilingual-e5-large",
            pinecone_api_key="pc-test-key",
        ),
    )

    try:
        first = embeddings_module.get_embeddings()
        second = embeddings_module.get_embeddings()

        assert isinstance(first, PineconeEmbeddings)
        assert first is second
        assert first.model == "multilingual-e5-large"
        assert first.pinecone_api_key.get_secret_value() == "pc-test-key"
        assert first.dimension == 1024
        assert model_checks == ["multilingual-e5-large"]
    finally:
        embeddings_module.get_embeddings.cache_clear()
