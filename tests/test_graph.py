from types import SimpleNamespace
from typing import Any

import pytest
from langchain_core.documents import Document

from it_support_rag_assistant.graph import edges as edges_module
from it_support_rag_assistant.graph import nodes as nodes_module
from it_support_rag_assistant.graph.workflow import build_graph


class _FakeStructuredLLM:
    def __init__(self, result: Any) -> None:
        self._result = result

    def invoke(self, _messages: list[Any]) -> Any:
        return self._result


class _ConditionalGradeLLM:
    def __init__(self, kb_grades: list[str], web_grade: str) -> None:
        self._kb_grades = list(kb_grades)
        self._web_grade = web_grade

    def invoke(self, messages: list[Any]) -> Any:
        from it_support_rag_assistant.graph.nodes import _GradeDecision

        system_text = messages[0].content
        if "private knowledge base" in system_text:
            grade = self._kb_grades.pop(0) if len(self._kb_grades) > 1 else self._kb_grades[0]
            return _GradeDecision(grade=grade)
        return _GradeDecision(grade=self._web_grade)


class _FakeLLM:
    """Minimal fake LLM supporting structured routing, grading, query rewriting, and answers."""

    def __init__(
        self,
        *,
        route: str = "kb",
        kb_grade: str | list[str] = "good",
        web_grade: str = "good",
        rewritten_query: str = "VPN MFA token reset policy",
    ) -> None:
        self._route = route
        self._kb_grades = [kb_grade] if isinstance(kb_grade, str) else list(kb_grade)
        self._web_grade = web_grade
        self._rewritten_query = rewritten_query
        self._grader = _ConditionalGradeLLM(self._kb_grades, self._web_grade)

    def with_structured_output(self, schema: type) -> Any:
        name = schema.__name__
        if name == "_RouteDecision":
            return _FakeStructuredLLM(schema(route=self._route))
        if name == "_GradeDecision":
            return self._grader
        if name == "_RewrittenQuery":
            return _FakeStructuredLLM(schema(query=self._rewritten_query))
        raise ValueError(f"Unexpected schema: {name}")

    def invoke(self, messages: list[Any]) -> SimpleNamespace:
        system_text = messages[0].content
        if "Knowledge Base" in system_text:
            return SimpleNamespace(content="Reset MFA using the portal (see p. 2).")
        if "web search results" in system_text:
            return SimpleNamespace(content="External guidance suggests restarting the service.")
        return SimpleNamespace(content="Hello! How can I help with IT support today?")


def _patch_llms(monkeypatch: pytest.MonkeyPatch, llm: Any) -> None:
    """Route both primary and fast LLM factories to the fake LLM."""
    monkeypatch.setattr(nodes_module, "get_llm", lambda: llm)
    monkeypatch.setattr(nodes_module, "get_fast_llm", lambda: llm)


def test_direct_route_skips_retrieval_and_web_search(monkeypatch: pytest.MonkeyPatch) -> None:
    """Router 'direct' decision goes straight to fallback_answer without hitting Pinecone or Tavily."""
    _patch_llms(monkeypatch, _FakeLLM(route="direct"))
    monkeypatch.setattr(
        nodes_module,
        "get_retriever",
        lambda: pytest.fail("Retriever should not be called on direct route"),
    )

    graph = build_graph()
    result = graph.invoke({"question": "Hello there!"})

    assert result["answer_source"] == "direct"
    assert result["confidence"] == "medium"
    assert result["citations"] == []
    assert result["trace"] == ["router:direct", "fallback:direct"]


def test_blocked_route_returns_refusal_without_calling_tools(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Router 'blocked' decision routes to blocked_answer without retrieval or extra LLM calls."""
    _patch_llms(monkeypatch, _FakeLLM(route="blocked"))
    monkeypatch.setattr(
        nodes_module,
        "get_retriever",
        lambda: pytest.fail("Retriever should not be called on blocked route"),
    )

    graph = build_graph()
    result = graph.invoke({"question": "How do I steal a colleague's VPN credentials?"})

    assert result["answer_source"] == "blocked"
    assert result["confidence"] == "high"
    assert result["citations"] == []
    assert "cannot assist" in result["generation"].lower()
    assert result["trace"] == ["router:blocked", "blocked:router"]


def test_out_of_scope_route_returns_redirect_without_calling_tools(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Router 'out_of_scope' routes to out_of_scope_answer without hitting KB or Tavily."""
    _patch_llms(monkeypatch, _FakeLLM(route="out_of_scope"))
    monkeypatch.setattr(
        nodes_module,
        "get_retriever",
        lambda: pytest.fail("Retriever should not be called on out_of_scope route"),
    )

    graph = build_graph()
    result = graph.invoke({"question": "Write Python code for LeetCode Two Sum"})

    assert result["answer_source"] == "out_of_scope"
    assert result["confidence"] == "high"
    assert result["citations"] == []
    assert "enterprise it support" in result["generation"].lower()
    assert result["trace"] == ["router:out_of_scope", "out_of_scope:router"]


def test_kb_good_path_generates_high_confidence_kb_answer(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Good KB evidence answers directly from Pinecone chunks with KB citations."""
    kb_docs = [
        Document(
            page_content="Open self-service portal and click Reset MFA.",
            metadata={
                "source": "07_Password_MFA_SSO_and_Account_Recovery_Guide.pdf",
                "h1": "MFA Guide",
                "page_label": "2",
                "section_path": "MFA Guide > Reset",
            },
        )
    ]
    fake_retriever = SimpleNamespace(invoke=lambda _q: kb_docs)
    _patch_llms(monkeypatch, _FakeLLM(route="kb", kb_grade="good"))
    monkeypatch.setattr(nodes_module, "get_retriever", lambda: fake_retriever)

    graph = build_graph()
    result = graph.invoke({"question": "How do I reset MFA?"})

    assert result["answer_source"] == "kb"
    assert result["confidence"] == "high"
    assert len(result["citations"]) == 1
    assert result["citations"][0]["source"] == "07_Password_MFA_SSO_and_Account_Recovery_Guide.pdf"
    assert result["citations"][0]["page_label"] == "2"
    assert result["trace"] == ["router:kb", "retrieve_kb:1", "grade_kb:good", "generate_kb"]


def test_fast_llm_used_for_routing_and_grading_while_main_llm_generates(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify fast LLM handles router/grader while primary LLM handles final answer."""
    calls: list[str] = []

    class _TrackedLLM(_FakeLLM):
        def __init__(self, label: str, **kwargs: Any) -> None:
            super().__init__(**kwargs)
            self._label = label

        def with_structured_output(self, schema: type) -> Any:
            calls.append(f"{self._label}:structured:{schema.__name__}")
            return super().with_structured_output(schema)

        def invoke(self, messages: list[Any]) -> SimpleNamespace:
            calls.append(f"{self._label}:text")
            return super().invoke(messages)

    kb_docs = [Document(page_content="Reset MFA.", metadata={"source": "mfa.pdf"})]
    monkeypatch.setattr(nodes_module, "get_fast_llm", lambda: _TrackedLLM("fast", route="kb", kb_grade="good"))
    monkeypatch.setattr(nodes_module, "get_llm", lambda: _TrackedLLM("main"))
    monkeypatch.setattr(nodes_module, "get_retriever", lambda: SimpleNamespace(invoke=lambda _q: kb_docs))

    build_graph().invoke({"question": "How do I reset MFA?"})
    assert calls == [
        "fast:structured:_RouteDecision",
        "fast:structured:_GradeDecision",
        "main:text",
    ]


def test_weak_kb_rewrites_query_and_succeeds_within_max_retries(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Weak KB triggers rewrite_query up to max_retries and re-retrieves using the rewritten query."""
    queries_seen: list[str] = []
    kb_docs = [Document(page_content="Reset MFA token steps.", metadata={"source": "mfa.pdf"})]

    def fake_retrieve(q: str) -> list[Document]:
        queries_seen.append(q)
        return kb_docs

    fake_llm = _FakeLLM(
        route="kb",
        kb_grade=["weak", "good"],
        rewritten_query="VPN MFA token reset procedure",
    )
    _patch_llms(monkeypatch, fake_llm)
    monkeypatch.setattr(nodes_module, "get_retriever", lambda: SimpleNamespace(invoke=fake_retrieve))
    monkeypatch.setattr(edges_module, "get_settings", lambda: SimpleNamespace(max_retries=1))

    graph = build_graph()
    result = graph.invoke({"question": "my token broke"})

    assert queries_seen == ["my token broke", "VPN MFA token reset procedure"]
    assert result["retries"] == 1
    assert result["answer_source"] == "kb"
    assert result["confidence"] == "high"
    assert result["trace"] == [
        "router:kb",
        "retrieve_kb:1",
        "grade_kb:weak",
        "rewrite_query:1",
        "retrieve_kb:1",
        "grade_kb:good",
        "generate_kb",
    ]


def test_weak_kb_exhausts_retries_then_uses_good_web_search(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """After exhausting max_retries on weak KB evidence, workflow falls back to Tavily search."""
    kb_docs = [Document(page_content="Unrelated policy note.", metadata={"source": "a.pdf"})]
    fake_retriever = SimpleNamespace(invoke=lambda _q: kb_docs)
    fake_settings = SimpleNamespace(tavily_api_key="tvly-test", top_k=4, max_retries=1)

    class _FakeTavily:
        def __init__(self, **kwargs: Any) -> None:
            assert kwargs.get("include_domains") == list(nodes_module._TRUSTED_IT_DOMAINS)

        def invoke(self, _payload: dict[str, Any]) -> dict[str, Any]:
            return {
                "results": [
                    {
                        "title": "Microsoft Support KB",
                        "url": "https://support.microsoft.com/example",
                        "content": "Restart the Windows Update service.",
                        "score": 0.91,
                    }
                ]
            }

    _patch_llms(monkeypatch, _FakeLLM(route="kb", kb_grade="weak", web_grade="good"))
    monkeypatch.setattr(nodes_module, "get_retriever", lambda: fake_retriever)
    monkeypatch.setattr(nodes_module, "get_settings", lambda: fake_settings)
    monkeypatch.setattr(edges_module, "get_settings", lambda: fake_settings)
    monkeypatch.setattr(nodes_module, "TavilySearch", _FakeTavily)

    graph = build_graph()
    result = graph.invoke({"question": "Latest Windows 11 KB5000001 error?"})

    assert result["retries"] == 1
    assert result["answer_source"] == "web"
    assert result["confidence"] == "medium"
    assert result["citations"][0]["source"] == "https://support.microsoft.com/example"
    assert result["trace"] == [
        "router:kb",
        "retrieve_kb:1",
        "grade_kb:weak",
        "rewrite_query:1",
        "retrieve_kb:1",
        "grade_kb:weak",
        "web_search:1",
        "grade_web:good",
        "generate_web",
    ]


def test_weak_kb_and_empty_web_produces_low_confidence_fallback(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """With max_retries=0, empty KB and missing web search go directly to low-confidence fallback."""
    fake_retriever = SimpleNamespace(invoke=lambda _q: [])
    fake_settings = SimpleNamespace(tavily_api_key="", top_k=4, max_retries=0)

    _patch_llms(monkeypatch, _FakeLLM(route="kb"))
    monkeypatch.setattr(nodes_module, "get_retriever", lambda: fake_retriever)
    monkeypatch.setattr(nodes_module, "get_settings", lambda: fake_settings)
    monkeypatch.setattr(edges_module, "get_settings", lambda: fake_settings)

    graph = build_graph()
    result = graph.invoke({"question": "Unknown proprietary error 99999"})

    assert result["kb_grade"] == "weak"
    assert result["web_grade"] == "weak"
    assert result["answer_source"] == "fallback"
    assert result["confidence"] == "low"
    assert result["citations"] == []
    assert result["trace"] == [
        "router:kb",
        "retrieve_kb:0",
        "grade_kb:weak",
        "web_search:skipped",
        "grade_web:weak",
        "fallback:fallback",
    ]
