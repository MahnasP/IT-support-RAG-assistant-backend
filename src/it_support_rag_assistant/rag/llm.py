from langchain_groq import ChatGroq

from it_support_rag_assistant.core.config import get_settings


def _build_chat_groq(model: str, temperature: float) -> ChatGroq:
    """Construct a ChatGroq client for the specified model."""
    settings = get_settings()
    return ChatGroq(
        model=model,
        temperature=temperature,
        api_key=settings.groq_api_key,
    )


def get_llm(temperature: float = 0.0) -> ChatGroq:
    """Create the primary chat LLM used for final answer generation."""
    return _build_chat_groq(get_settings().llm_model, temperature)


def get_fast_llm(temperature: float = 0.0) -> ChatGroq:
    """Create the lightweight LLM used for routing, grading, and query rewriting."""
    return _build_chat_groq(get_settings().fast_llm_model, temperature)
