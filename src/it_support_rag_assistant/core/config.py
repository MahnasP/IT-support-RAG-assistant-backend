from functools import lru_cache
from pathlib import Path
from pydantic_settings import BaseSettings, SettingsConfigDict

BASE_DIR=Path(__file__).resolve().parents[3]

class Settings(BaseSettings):
    """Application settings loaded from environment variables and .env."""

    app_name: str = "IT Support RAG Assistant"
    app_env: str = "development"
    debug: bool = False
    api_v1_prefix: str = "/api/v1"
    cors_origins: str = "http://localhost:5173,http://127.0.0.1:5173"

    # LLM & Embedding Providers
    groq_api_key: str = ""
    openai_api_key: str = ""
    llm_model: str = "openai/gpt-oss-120b"
    fast_llm_model: str = "openai/gpt-oss-20b"
    embedding_model: str = "multilingual-e5-large"
    embedding_dimension: int = 1024

    # Vector Store (Pinecone)
    pinecone_api_key: str = ""
    pinecone_index_name: str = "it-support-rag"
    pinecone_namespace: str = ""
    top_k:int=4

    # Web Search (Tavily)
    tavily_api_key: str = ""

    # LangSmith
    langchain_tracing_v2: bool = False
    langchain_api_key: str = ""
    langchain_project: str = "it-support-rag-assistant"

    # Langfuse
    langfuse_public_key: str = ""
    langfuse_secret_key: str = ""
    langfuse_base_url: str = "https://cloud.langfuse.com"
    langfuse_tracing_enabled: bool = True

    max_retries: int = 0
    admin_api_key: str = "change-me"
    chat_rate_limit_requests: int = 3
    chat_global_rate_limit_requests: int = 4
    chat_rate_limit_window_seconds: int = 60

    audit_db_path:str=str(BASE_DIR/"data"/"audit.db")
    upload_dir:str=str(BASE_DIR/"uploads")
    sample_kb_dir:str=str(BASE_DIR/"data"/"sample_kb")

    model_config = SettingsConfigDict(
        env_file=str(BASE_DIR/".env"),
        env_file_encoding="utf-8",
        extra="ignore",
    )


@lru_cache
def get_settings() -> Settings:
    """Return cached application settings."""
    return Settings()
