from collections.abc import Iterator
from pathlib import Path

from fastapi.testclient import TestClient
import pytest

from it_support_rag_assistant.api import deps as deps_module
from it_support_rag_assistant.core import config as config_module
from it_support_rag_assistant.core import tracing as tracing_module
from it_support_rag_assistant.core.config import Settings, get_settings as _orig_get_settings
import it_support_rag_assistant.main as main_module
from it_support_rag_assistant.main import create_app
from it_support_rag_assistant.rag import embeddings as embeddings_module
from it_support_rag_assistant.services import audit_service, ingest_service


@pytest.fixture(autouse=True)
def test_settings(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Settings:
    """Provide isolated test settings backed by tmp_path with Langfuse disabled."""
    settings = Settings(
        audit_db_path=str(tmp_path / "audit.db"),
        upload_dir=str(tmp_path / "uploads"),
        sample_kb_dir=str(tmp_path / "sample_kb"),
        admin_api_key="test-admin-key",
        langfuse_tracing_enabled=False,
    )
    for mod in (
        config_module,
        main_module,
        deps_module,
        tracing_module,
        embeddings_module,
        audit_service,
        ingest_service,
    ):
        if hasattr(mod, "get_settings"):
            monkeypatch.setattr(mod, "get_settings", lambda: settings)
    deps_module._get_chat_rate_limiter.cache_clear()
    embeddings_module.get_embeddings.cache_clear()
    return settings


@pytest.fixture
def client(test_settings: Settings) -> Iterator[TestClient]:
    """Return a FastAPI TestClient wired to isolated test settings."""
    app = create_app()
    # FastAPI's Depends(get_settings) captured the original function object at import time.
    app.dependency_overrides[_orig_get_settings] = lambda: test_settings
    with TestClient(app) as test_client:
        yield test_client
    app.dependency_overrides.clear()
