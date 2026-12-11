import logging
from typing import Any, Literal

from langchain_core.documents import Document
from langchain_core.messages import HumanMessage, SystemMessage
from langchain_core.tools import ToolException
from langchain_tavily import TavilySearch
from langchain_tavily._utilities import TavilySearchAPIWrapper
from pydantic import BaseModel, Field

from it_support_rag_assistant.core.config import get_settings
from it_support_rag_assistant.graph.prompts import (
    DIRECT_OR_FALLBACK_PROMPT,
    GRADE_KB_PROMPT,
    GRADE_WEB_PROMPT,
    KB_ANSWER_PROMPT,
    REWRITE_QUERY_PROMPT,
    ROUTER_PROMPT,
    WEB_ANSWER_PROMPT,
)
from it_support_rag_assistant.graph.state import GraphState
from it_support_rag_assistant.rag.llm import get_fast_llm, get_llm
from it_support_rag_assistant.rag.vectorstore import (
    get_retriever,
    reset_vectorstore_cache,
)

logger = logging.getLogger(__name__)

# Restrict fallback web searches to official enterprise IT & vendor documentation domains.
_TRUSTED_IT_DOMAINS: tuple[str, ...] = (
    "learn.microsoft.com",
    "support.microsoft.com",
    "support.apple.com",
    "docs.servicenow.com",
    "help.salesforce.com",
    "help.sap.com",
    "community.workday.com",
    "help.okta.com",
    "help.duo.com",
    "community.cisco.com",
    "support.zoom.com",
    "support.atlassian.com",
)


class _RouteDecision(BaseModel):
    """Structured router classification returned by the LLM."""

    route: Literal["kb", "direct", "out_of_scope", "blocked"] = Field(
        description=(
            "Query the private KB ('kb'), answer brief greetings ('direct'), "
            "decline unrelated benign requests ('out_of_scope'), "
            "or refuse unsafe/malicious requests ('blocked')."
        )
    )


class _GradeDecision(BaseModel):
    """Structured relevance grade returned by the LLM."""

    grade: Literal["good", "weak"] = Field(
        description="Whether the retrieved evidence is sufficient ('good') or not ('weak')."
    )


class _RewrittenQuery(BaseModel):
    """Structured search-optimized query returned by the LLM."""

    query: str = Field(
        description="A concise, search-optimized IT support query."
    )


def _format_kb_context(documents: list[Document]) -> str:
    """Format retrieved Pinecone chunks with source and page headers for prompting."""
    blocks: list[str] = []
    for idx, doc in enumerate(documents, start=1):
        meta = doc.metadata or {}
        source = meta.get("source", "unknown")
        page = meta.get("page_label")
        section = meta.get("section_path")
        header_parts = [f"Doc {idx}: {source}"]
        if page:
            header_parts.append(f"p. {page}")
        if section:
            header_parts.append(section)
        blocks.append(f"[{' | '.join(header_parts)}]\n{doc.page_content}")
    return "\n\n---\n\n".join(blocks)


def _format_web_context(results: list[dict[str, Any]]) -> str:
    """Format Tavily search results into prompt context."""
    blocks: list[str] = []
    for idx, item in enumerate(results, start=1):
        title = item.get("title") or "Untitled"
        url = item.get("url") or ""
        content = item.get("content") or ""
        blocks.append(f"[Web {idx}: {title} | {url}]\n{content}")
    return "\n\n---\n\n".join(blocks)


def _extract_kb_citations(documents: list[Document]) -> list[dict[str, Any]]:
    """Build deduplicated citation dicts from retrieved KB documents."""
    seen: set[tuple[str | None, str | None, str | None]] = set()
    citations: list[dict[str, Any]] = []
    for doc in documents:
        meta = doc.metadata or {}
        source = meta.get("source")
        page_label = meta.get("page_label")
        section_path = meta.get("section_path")
        key = (source, page_label, section_path)
        if key in seen:
            continue
        seen.add(key)
        citations.append(
            {
                "type": "kb",
                "title": meta.get("h1") or source,
                "source": source,
                "page_label": page_label,
                "section_path": section_path,
            }
        )
    return citations


def _extract_web_citations(results: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Build deduplicated citation dicts from Tavily web results."""
    seen_urls: set[str] = set()
    citations: list[dict[str, Any]] = []
    for item in results:
        url = item.get("url") or ""
        if url and url in seen_urls:
            continue
        if url:
            seen_urls.add(url)
        citations.append(
            {
                "type": "web",
                "title": item.get("title") or url,
                "source": url,
                "score": item.get("score"),
            }
        )
    return citations


def _invoke_text_llm(system_prompt: str, user_content: str) -> str:
    """Invoke the chat LLM and coerce the response content into a plain string."""
    llm = get_llm()
    response = llm.invoke(
        [
            SystemMessage(content=system_prompt),
            HumanMessage(content=user_content),
        ]
    )
    content = getattr(response, "content", response)
    return content if isinstance(content, str) else str(content)


def router_node(state: GraphState) -> dict[str, Any]:
    """Step 2: Classify whether the question needs private KB retrieval or direct reply."""
    llm = get_fast_llm().with_structured_output(_RouteDecision)
    decision: _RouteDecision = llm.invoke(
        [
            SystemMessage(content=ROUTER_PROMPT),
            HumanMessage(content=state["question"]),
        ]
    )
    return {
        "route": decision.route,
        "trace": [f"router:{decision.route}"],
    }


def retrieve_kb_node(state: GraphState) -> dict[str, Any]:
    """Step 3: Retrieve top-k chunks from the Pinecone Knowledge Base."""
    query = state.get("rewritten_query") or state["question"]
    retriever = get_retriever()
    try:
        docs = retriever.invoke(query)
    except Exception:
        reset_vectorstore_cache()
        raise
    return {
        "kb_documents": docs,
        "trace": [f"retrieve_kb:{len(docs)}"],
    }


def grade_kb_node(state: GraphState) -> dict[str, Any]:
    """Step 4: Grade whether retrieved KB evidence is good enough to answer safely."""
    docs = state.get("kb_documents") or []
    # Skip the LLM grading call when Pinecone returns nothing.
    if not docs:
        return {"kb_grade": "weak", "trace": ["grade_kb:weak"]}

    llm = get_fast_llm().with_structured_output(_GradeDecision)
    prompt_input = (
        f"Question: {state['question']}\n\n"
        f"Retrieved KB Evidence:\n{_format_kb_context(docs)}"
    )
    decision: _GradeDecision = llm.invoke(
        [
            SystemMessage(content=GRADE_KB_PROMPT),
            HumanMessage(content=prompt_input),
        ]
    )
    return {
        "kb_grade": decision.grade,
        "trace": [f"grade_kb:{decision.grade}"],
    }


def rewrite_query_node(state: GraphState) -> dict[str, Any]:
    """Step 4b: Rewrite the question to improve KB retrieval within max_retries."""
    current_query = state.get("rewritten_query") or state["question"]
    llm = get_fast_llm().with_structured_output(_RewrittenQuery)
    result: _RewrittenQuery = llm.invoke(
        [
            SystemMessage(content=REWRITE_QUERY_PROMPT),
            HumanMessage(content=f"Original question: {state['question']}\nPrevious query: {current_query}"),
        ]
    )
    rewritten = result.query.strip() or current_query
    next_retry = state.get("retries", 0) + 1
    return {
        "rewritten_query": rewritten,
        "retries": next_retry,
        "trace": [f"rewrite_query:{next_retry}"],
    }


def web_search_node(state: GraphState) -> dict[str, Any]:
    """Step 5: Search the web via Tavily when private KB evidence is weak."""
    settings = get_settings()
    if not settings.tavily_api_key:
        logger.warning("TAVILY_API_KEY is not configured; skipping web search.")
        return {"web_results": [], "trace": ["web_search:skipped"]}

    query = state.get("rewritten_query") or state["question"]
    search_tool = TavilySearch(
        max_results=settings.top_k,
        include_domains=list(_TRUSTED_IT_DOMAINS),
        api_wrapper=TavilySearchAPIWrapper(tavily_api_key=settings.tavily_api_key),
    )

    try:
        raw = search_tool.invoke({"query": query})
    except ToolException as exc:
        logger.info("Tavily search returned no results: %s", exc)
        return {"web_results": [], "trace": ["web_search:0"]}
    except Exception as exc:
        logger.warning("Tavily search failed: %s", exc)
        return {"web_results": [], "trace": ["web_search:error"]}

    if isinstance(raw, dict) and "error" in raw:
        logger.warning("Tavily search returned error: %s", raw["error"])
        return {"web_results": [], "trace": ["web_search:error"]}

    results = raw.get("results", []) if isinstance(raw, dict) else []
    return {
        "web_results": results,
        "trace": [f"web_search:{len(results)}"],
    }


def grade_web_node(state: GraphState) -> dict[str, Any]:
    """Step 6: Grade whether Tavily web evidence is good enough to answer."""
    results = state.get("web_results") or []
    if not results:
        return {"web_grade": "weak", "trace": ["grade_web:weak"]}

    llm = get_fast_llm().with_structured_output(_GradeDecision)
    prompt_input = (
        f"Question: {state['question']}\n\n"
        f"Web Search Snippets:\n{_format_web_context(results)}"
    )
    decision: _GradeDecision = llm.invoke(
        [
            SystemMessage(content=GRADE_WEB_PROMPT),
            HumanMessage(content=prompt_input),
        ]
    )
    return {
        "web_grade": decision.grade,
        "trace": [f"grade_web:{decision.grade}"],
    }


def generate_kb_node(state: GraphState) -> dict[str, Any]:
    """Step 7: Generate final answer grounded in private KB evidence."""
    docs = state.get("kb_documents") or []
    context = _format_kb_context(docs)
    answer = _invoke_text_llm(
        KB_ANSWER_PROMPT,
        f"Question: {state['question']}\n\nKnowledge Base Context:\n{context}",
    )
    return {
        "generation": answer,
        "answer_source": "kb",
        "confidence": "high",
        "citations": _extract_kb_citations(docs),
        "trace": ["generate_kb"],
    }


def generate_web_node(state: GraphState) -> dict[str, Any]:
    """Step 8: Generate final answer grounded in Tavily web search results."""
    results = state.get("web_results") or []
    context = _format_web_context(results)
    answer = _invoke_text_llm(
        WEB_ANSWER_PROMPT,
        f"Question: {state['question']}\n\nWeb Search Context:\n{context}",
    )
    return {
        "generation": answer,
        "answer_source": "web",
        "confidence": "medium",
        "citations": _extract_web_citations(results),
        "trace": ["generate_web"],
    }


def fallback_answer_node(state: GraphState) -> dict[str, Any]:
    """Step 9: Handle direct general conversation or transparent low-evidence fallback."""
    is_direct = state.get("route") == "direct"
    mode = "direct" if is_direct else "fallback"
    confidence: Literal["medium", "low"] = "medium" if is_direct else "low"

    answer = _invoke_text_llm(
        DIRECT_OR_FALLBACK_PROMPT,
        f"Mode: {mode}\nUser Message: {state['question']}",
    )
    return {
        "generation": answer,
        "answer_source": mode,
        "confidence": confidence,
        "citations": [],
        "trace": [f"fallback:{mode}"],
    }


def blocked_answer_node(state: GraphState) -> dict[str, Any]:
    """Return a deterministic policy-compliant refusal for blocked requests (0 LLM calls)."""
    return {
        "generation": (
            "I cannot assist with that request. I can only help with authorized "
            "enterprise IT support, troubleshooting, and documented company policies. "
            "Please contact the IT Service Desk if you need authorized assistance."
        ),
        "answer_source": "blocked",
        "confidence": "high",
        "citations": [],
        "trace": ["blocked:router"],
    }


def out_of_scope_answer_node(state: GraphState) -> dict[str, Any]:
    """Return a polite scope redirect for non-IT/non-company benign queries (0 LLM calls)."""
    return {
        "generation": (
            "I am your Enterprise IT Support Assistant and can only help with "
            "workplace IT troubleshooting (VPN, MFA, SSO, Microsoft 365, ServiceNow, "
            "Salesforce, SAP, Workday, endpoints, network issues), company IT policies, "
            "and employee self-service questions. I cannot assist with general coding "
            "puzzles or unrelated topics."
        ),
        "answer_source": "out_of_scope",
        "confidence": "high",
        "citations": [],
        "trace": ["out_of_scope:router"],
    }
