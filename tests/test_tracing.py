from types import SimpleNamespace
from typing import Any

import pytest

from it_support_rag_assistant.core import tracing as tracing_module
from it_support_rag_assistant.core.config import Settings


def test_is_langfuse_enabled_checks_flag_and_both_keys() -> None:
    """Tracing is enabled only when flag is True and both keys are non-empty."""
    assert tracing_module.is_langfuse_enabled(
        Settings(langfuse_public_key="pk-1", langfuse_secret_key="sk-1", langfuse_tracing_enabled=True)
    )
    assert not tracing_module.is_langfuse_enabled(
        Settings(langfuse_public_key="pk-1", langfuse_secret_key="", langfuse_tracing_enabled=True)
    )
    assert not tracing_module.is_langfuse_enabled(
        Settings(langfuse_public_key="pk-1", langfuse_secret_key="sk-1", langfuse_tracing_enabled=False)
    )


def test_trace_chat_workflow_returns_empty_when_disabled(monkeypatch: pytest.MonkeyPatch) -> None:
    """When Langfuse is disabled/unconfigured, trace_chat_workflow yields empty config and None."""
    monkeypatch.setattr(
        tracing_module,
        "get_settings",
        lambda: Settings(langfuse_public_key="", langfuse_secret_key="", langfuse_tracing_enabled=True),
    )

    with tracing_module.trace_chat_workflow(query="VPN down?") as (run_config, root_span):
        assert run_config == {}
        assert root_span is None


def test_trace_chat_workflow_creates_span_propagates_and_builds_callback(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """When enabled, trace_chat_workflow opens span, propagates attributes, and yields CallbackHandler."""
    recorded: dict[str, Any] = {}

    class _FakeSpan:
        def __enter__(self) -> "_FakeSpan":
            return self

        def __exit__(self, *_args: object) -> None:
            return None

    class _FakeClient:
        def start_as_current_observation(self, **kwargs: Any) -> _FakeSpan:
            recorded["observation_kwargs"] = kwargs
            return _FakeSpan()

    class _FakePropagate:
        def __init__(self, **kwargs: Any) -> None:
            recorded["propagate_kwargs"] = kwargs

        def __enter__(self) -> None:
            return None

        def __exit__(self, *_args: object) -> None:
            return None

    class _FakeCallbackHandler:
        pass

    import langfuse
    import langfuse.langchain

    monkeypatch.setattr(
        tracing_module,
        "get_settings",
        lambda: Settings(
            app_env="staging",
            llm_model="openai/gpt-oss-120b",
            embedding_model="sentence-transformers/all-MiniLM-L6-v2",
            langfuse_public_key="pk-lf-test",
            langfuse_secret_key="sk-lf-test",
            langfuse_base_url="https://cloud.langfuse.com",
            langfuse_tracing_enabled=True,
        ),
    )
    monkeypatch.setattr(langfuse, "get_client", lambda: _FakeClient())
    monkeypatch.setattr(langfuse, "propagate_attributes", lambda **kw: _FakePropagate(**kw))
    monkeypatch.setattr(langfuse.langchain, "CallbackHandler", _FakeCallbackHandler)

    with tracing_module.trace_chat_workflow(
        query="How to reset MFA?",
        session_id="sess-42",
        metadata={"endpoint": "/api/v1/chat", "retries": 1},
    ) as (run_config, root_span):
        assert isinstance(root_span, _FakeSpan)
        assert run_config["run_name"] == "agentic-rag-workflow"
        assert isinstance(run_config["callbacks"][0], _FakeCallbackHandler)

    assert recorded["observation_kwargs"]["name"] == "it-support-chat"
    assert recorded["observation_kwargs"]["input"] == {"query": "How to reset MFA?"}
    assert recorded["propagate_kwargs"]["trace_name"] == "it-support-rag-chat"
    assert recorded["propagate_kwargs"]["session_id"] == "sess-42"
    assert recorded["propagate_kwargs"]["environment"] == "staging"
    assert recorded["propagate_kwargs"]["tags"] == ["it-support-rag", "chat"]
    assert recorded["propagate_kwargs"]["metadata"]["retries"] == "1"
