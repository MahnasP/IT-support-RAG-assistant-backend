import pytest
from fastapi.testclient import TestClient

from it_support_rag_assistant.main import app


@pytest.fixture
def client() -> TestClient:
    """Return a FastAPI test client."""
    return TestClient(app)
