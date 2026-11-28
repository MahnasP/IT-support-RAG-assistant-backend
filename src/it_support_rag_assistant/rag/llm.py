from langchain_groq import ChatGroq

from it_support_rag_assistant.core.config import get_settings


def get_llm(temperature: float = 0.0) -> ChatGroq:
    """Create the configured chat LLM."""
    settings = get_settings()
    return ChatGroq(
        model=settings.llm_model,
        temperature=temperature,
        api_key=settings.groq_api_key,
    )
