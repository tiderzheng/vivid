from __future__ import annotations

import json
from types import SimpleNamespace

import pytest

from app.adapters.gateway import (
    ChatGateway,
    ChatMessage,
    ChatRequest,
    ImageInput,
    ProviderFailure,
    ReasoningPlan,
)
from app.model_config.schema import Compat


class FakeResponse:
    def __init__(self, *, lines=None, payload=None, status_code: int = 200) -> None:
        self.lines = list(lines or [])
        self.payload = payload
        self.status_code = status_code
        self.text = json.dumps(payload, ensure_ascii=False) if payload is not None else ""
        self.closed = False
        self.json_calls = 0
        self.iter_lines_calls = 0

    def iter_lines(self, decode_unicode=False):
        del decode_unicode
        self.iter_lines_calls += 1
        yield from self.lines

    def json(self):
        self.json_calls += 1
        return self.payload

    def close(self):
        self.closed = True


class FakeSession:
    def __init__(self, responses=None, *, exc: BaseException | None = None) -> None:
        self.responses = list(responses or [])
        self.exc = exc
        self.calls: list[dict] = []
        self.closed = False

    def post(self, url, **kwargs):
        self.calls.append({"url": url, **kwargs})
        if self.exc is not None:
            raise self.exc
        if len(self.responses) > 1:
            return self.responses.pop(0)
        return self.responses[0]

    def close(self):
        self.closed = True


def anthropic_model(**overrides):
    values = dict(
        protocol="anthropic_messages",
        api="anthropic_messages",
        provider_id="acme-claude",
        model_id="claude-x",
        model_ref="acme-claude/claude-x",
        wire_model="claude-x-wire",
        base_url="https://messages.example.test/api/claude",
        api_path=None,
        api_key="sk-ant-test-secret",
        api_key_env="ACME_CLAUDE_KEY",
        headers={"X-Provider-Tag": "tag-1"},
        compat=Compat(protocol="anthropic_messages", anthropic_version="2023-06-01", stream=True),
        declared=True,
        legacy=False,
        credential=None,
        reasoning_level="off",
        reasoning_wire={},
        thinking_budget_tokens=0,
        context_window=200000,
    )
    values.update(overrides)
    return SimpleNamespace(**values)


def sse(event_type: str, payload: dict) -> list[str]:
    return [f"event: {event_type}", f"data: {json.dumps(payload, ensure_ascii=False)}", ""]


def anthropic_stream_events(*, text_parts=("字幕", "内容"), thinking="THINKING_MUST_NOT_LEAK"):
    lines = []
    lines += sse(
        "message_start",
        {"type": "message_start", "message": {"id": "msg_1", "content": [], "usage": {"input_tokens": 13}}},
    )
    lines += sse("content_block_start", {"type": "content_block_start", "index": 0, "content_block": {"type": "thinking", "thinking": ""}})
    lines += sse("content_block_delta", {"type": "content_block_delta", "index": 0, "delta": {"type": "thinking_delta", "thinking": thinking}})
    lines += sse("content_block_delta", {"type": "content_block_delta", "index": 0, "delta": {"type": "signature_delta", "signature": "sig-opaque"}})
    lines += sse("content_block_stop", {"type": "content_block_stop", "index": 0})
    lines += sse("content_block_start", {"type": "content_block_start", "index": 1, "content_block": {"type": "redacted_thinking", "data": "REDACTED_MUST_NOT_LEAK"}})
    lines += sse("content_block_stop", {"type": "content_block_stop", "index": 1})
    lines += sse("content_block_start", {"type": "content_block_start", "index": 2, "content_block": {"type": "text", "text": ""}})
    for part in text_parts:
        lines += sse("content_block_delta", {"type": "content_block_delta", "index": 2, "delta": {"type": "text_delta", "text": part}})
    lines += sse("content_block_stop", {"type": "content_block_stop", "index": 2})
    lines += sse("message_delta", {"type": "message_delta", "delta": {"stop_reason": "end_turn"}, "usage": {"output_tokens": 9}})
    lines += sse("message_stop", {"type": "message_stop"})
    return lines


def test_anthropic_declared_summary_stream_request_and_no_thinking_leak():
    response = FakeResponse(lines=anthropic_stream_events())
    session = FakeSession([response])
    gateway = ChatGateway(session_factory=lambda: session)
    request = ChatRequest(
        purpose="summary",
        model=anthropic_model(),
        system="system prompt",
        messages=[ChatMessage(role="user", text="hello")],
        temperature=0.2,
        max_tokens=24576,
        reasoning=ReasoningPlan(
            level="high",
            wire={"thinking": {"type": "enabled", "budget_tokens": 16384}},
            budget_tokens=16384,
        ),
        timeout_seconds=600,
    )

    result = gateway.complete(request)

    assert result.text == "字幕内容"
    assert "THINKING" not in result.text
    assert "REDACTED" not in result.text
    assert "sig-opaque" not in result.text
    assert result.protocol == "anthropic_messages"
    assert result.model_ref == "acme-claude/claude-x"
    assert result.streamed is True
    assert result.usage == {"input_tokens": 13, "output_tokens": 9}
    assert result.http_status == 200

    assert len(session.calls) == 1
    call = session.calls[0]
    assert call["url"] == "https://messages.example.test/api/claude/v1/messages"
    assert call["headers"]["x-api-key"] == "sk-ant-test-secret"
    assert call["headers"]["anthropic-version"] == "2023-06-01"
    assert call["headers"]["Content-Type"] == "application/json"
    assert call["headers"]["X-Provider-Tag"] == "tag-1"
    assert call["timeout"] == 600
    assert call["stream"] is True
    body = call["json"]
    assert body["model"] == "claude-x-wire"
    assert body["system"] == "system prompt"
    assert body["messages"] == [
        {"role": "user", "content": [{"type": "text", "text": "hello"}]}
    ]
    assert body["max_tokens"] == 24576
    assert body["thinking"] == {"type": "enabled", "budget_tokens": 16384}
    assert "temperature" not in body
    assert body["stream"] is True
    assert response.closed is True
    assert session.closed is True
    assert "sk-ant-test-secret" not in repr(result)


def test_anthropic_nonstream_uses_json_even_when_iter_lines_exists():
    response = FakeResponse(
        payload={
            "type": "message",
            "role": "assistant",
            "content": [
                {"type": "thinking", "thinking": "hidden", "signature": "sig"},
                {"type": "redacted_thinking", "data": "REDACTED"},
                {"type": "text", "text": " 第一段 "},
                {"type": "text", "text": "第二段"},
            ],
            "usage": {"input_tokens": 5, "output_tokens": 4},
        }
    )
    session = FakeSession([response])
    request = ChatRequest(
        purpose="diagnostic",
        model=anthropic_model(),
        system="sys",
        messages=[ChatMessage(role="user", text="ping")],
        stream=False,
        temperature=0,
        max_tokens=2048,
    )
    result = ChatGateway(session_factory=lambda: session).complete(request)
    assert result.text == "第一段 第二段"
    assert "hidden" not in result.text and "REDACTED" not in result.text
    assert result.usage == {"input_tokens": 5, "output_tokens": 4}
    assert response.json_calls == 1
    assert response.iter_lines_calls == 0
    call = session.calls[0]
    assert call["stream"] is False
    assert call["json"]["stream"] is False
    assert call["json"]["thinking"] == {"type": "disabled"}
    assert call["json"]["temperature"] == 0
    assert call["json"]["max_tokens"] == 2048


@pytest.mark.parametrize(
    "base_url,api_path,expected",
    [
        ("https://api.example.test", None, "https://api.example.test/v1/messages"),
        ("https://api.example.test/", None, "https://api.example.test/v1/messages"),
        ("https://api.example.test/v1", None, "https://api.example.test/v1/messages"),
        ("https://api.example.test/api/claude", None, "https://api.example.test/api/claude/v1/messages"),
        ("https://api.example.test/api/claude/v1/messages", None, "https://api.example.test/api/claude/v1/messages"),
        ("https://api.example.test", "/v1/messages", "https://api.example.test/v1/messages"),
        ("https://api.example.test/api/claude", "/custom", "https://api.example.test/api/claude/custom/v1/messages"),
        ("https://ignored.example.test", "https://direct.example.test/x/v1/messages", "https://direct.example.test/x/v1/messages"),
        ("https://api.example.test/x", "https://direct.example.test", "https://direct.example.test/v1/messages"),
    ],
)
def test_anthropic_url_rules(base_url, api_path, expected):
    response = FakeResponse(
        payload={
            "type": "message",
            "role": "assistant",
            "content": [{"type": "text", "text": "ok"}],
        }
    )
    session = FakeSession([response])
    model = anthropic_model(base_url=base_url, api_path=api_path)
    request = ChatRequest(
        purpose="summary",
        model=model,
        messages=[ChatMessage(role="user", text="hi")],
        stream=False,
        max_tokens=100,
    )
    ChatGateway(session_factory=lambda: session).complete(request)
    assert session.calls[0]["url"] == expected


def test_anthropic_off_reasoning_sends_disabled_and_temperature():
    response = FakeResponse(
        payload={
            "type": "message",
            "role": "assistant",
            "content": [{"type": "text", "text": "ok"}],
        }
    )
    session = FakeSession([response])
    request = ChatRequest(
        purpose="summary",
        model=anthropic_model(),
        system="sys",
        messages=[ChatMessage(role="user", text="hi")],
        stream=False,
        temperature=0.2,
        max_tokens=2048,
        reasoning=ReasoningPlan(level="off", wire={}, budget_tokens=0),
    )
    ChatGateway(session_factory=lambda: session).complete(request)
    body = session.calls[0]["json"]
    assert body["thinking"] == {"type": "disabled"}
    assert body["temperature"] == 0.2
    assert body["max_tokens"] == 2048
    assert body["stream"] is False

    # Explicit disabled wire behaves the same; implicit off comes from ReasoningPlan.
    response2 = FakeResponse(
        payload={
            "type": "message",
            "role": "assistant",
            "content": [{"type": "text", "text": "ok"}],
        }
    )
    session2 = FakeSession([response2])
    ChatGateway(session_factory=lambda: session2).complete(
        ChatRequest(
            purpose="vision_ocr",
            model=anthropic_model(),
            messages=[ChatMessage(role="user", text="hi")],
            temperature=0,
            max_tokens=1024,
            stream=False,
            allow_empty=True,
            reasoning=ReasoningPlan(
                level="off", wire={"thinking": {"type": "disabled"}}, budget_tokens=0
            ),
        )
    )
    body2 = session2.calls[0]["json"]
    assert body2["thinking"] == {"type": "disabled"}
    assert body2["temperature"] == 0
    assert body2["max_tokens"] == 1024


def test_anthropic_legacy_high_and_off_request_shapes_are_preserved():
    high_model = anthropic_model(declared=False, legacy=True)
    high_response = FakeResponse(lines=anthropic_stream_events(text_parts=["高"]))
    high_session = FakeSession([high_response])
    ChatGateway(session_factory=lambda: high_session).complete(
        ChatRequest(
            purpose="summary",
            model=high_model,
            system="sys",
            messages=[ChatMessage(role="user", text="hello")],
            temperature=0.2,
            timeout_seconds=600,
            reasoning=ReasoningPlan(
                level="high",
                wire={"thinking": {"type": "enabled", "budget_tokens": 16384}},
                budget_tokens=16384,
            ),
        )
    )
    high_body = high_session.calls[0]["json"]
    assert high_body == {
        "model": "claude-x-wire",
        "max_tokens": 24576,
        "messages": [{"role": "user", "content": [{"type": "text", "text": "hello"}]}],
        "system": "sys",
        "thinking": {"type": "enabled", "budget_tokens": 16384},
        "stream": True,
    }
    assert "temperature" not in high_body

    off_model = anthropic_model(declared=False, legacy=True)
    off_response = FakeResponse(lines=anthropic_stream_events(text_parts=["关"]))
    off_session = FakeSession([off_response])
    ChatGateway(session_factory=lambda: off_session).complete(
        ChatRequest(
            purpose="summary",
            model=off_model,
            system="sys",
            messages=[ChatMessage(role="user", text="hello")],
            temperature=0.2,
            reasoning=ReasoningPlan(level="off", wire={}, budget_tokens=0),
        )
    )
    off_body = off_session.calls[0]["json"]
    assert off_body["max_tokens"] == 8192
    assert off_body["thinking"] == {"type": "disabled"}
    assert off_body["temperature"] == 0.2
    assert off_body["stream"] is True


def test_anthropic_declared_max_tokens_must_exceed_thinking_budget():
    session = FakeSession([])
    request = ChatRequest(
        purpose="summary",
        model=anthropic_model(),
        messages=[ChatMessage(role="user", text="hi")],
        max_tokens=16384,
        reasoning=ReasoningPlan(
            level="high",
            wire={"thinking": {"type": "enabled", "budget_tokens": 16384}},
            budget_tokens=16384,
        ),
    )
    with pytest.raises(ProviderFailure) as exc_info:
        ChatGateway(session_factory=lambda: session).complete(request)
    assert exc_info.value.code == "configuration_error"
    assert exc_info.value.retryable is False
    assert "thinking budget" in str(exc_info.value)
    assert session.calls == []


def test_anthropic_reasoning_wire_validation_errors_before_post():
    session = FakeSession([])
    gateway = ChatGateway(session_factory=lambda: session)
    cases = [
        ReasoningPlan(level="high", wire={}, budget_tokens=16384),
        ReasoningPlan(level="high", wire={"thinking": {"type": "enabled", "budget_tokens": 100}}, budget_tokens=100),
        ReasoningPlan(level="off", wire={"thinking": {"type": "enabled", "budget_tokens": 16384}}, budget_tokens=16384),
        ReasoningPlan(level="high", wire={"thinking": {"type": "disabled"}}, budget_tokens=0),
        ReasoningPlan(level="high", wire={"thinking": {"type": "enabled", "budget_tokens": 16384}, "reasoning_effort": "high"}, budget_tokens=16384),
    ]
    for reasoning in cases:
        request = ChatRequest(
            purpose="summary",
            model=anthropic_model(),
            messages=[ChatMessage(role="user", text="hi")],
            temperature=0.2,
            max_tokens=24576,
            reasoning=reasoning,
        )
        with pytest.raises(ProviderFailure) as exc_info:
            gateway.complete(request)
        assert exc_info.value.code == "configuration_error"
        assert exc_info.value.retryable is False
    assert session.calls == []


def test_anthropic_missing_key_declared_vs_legacy_no_post():
    session = FakeSession([])
    with pytest.raises(ProviderFailure) as declared_info:
        ChatGateway(session_factory=lambda: session).complete(
            ChatRequest(
                purpose="summary",
                model=anthropic_model(api_key="", api_key_env="ACME_CLAUDE_KEY"),
                messages=[ChatMessage(role="user", text="hi")],
                max_tokens=100,
            )
        )
    assert declared_info.value.code == "configuration_error"
    assert declared_info.value.retryable is False
    assert session.calls == []

    session2 = FakeSession([])
    with pytest.raises(ProviderFailure) as legacy_info:
        ChatGateway(session_factory=lambda: session2).complete(
            ChatRequest(
                purpose="summary",
                model=anthropic_model(
                    declared=False, legacy=True, api_key="", api_key_env="ACME_CLAUDE_KEY"
                ),
                messages=[ChatMessage(role="user", text="hi")],
            )
        )
    assert legacy_info.value.code == "provider_error"
    assert legacy_info.value.retryable is False
    assert session2.calls == []
    assert "sk-ant-test-secret" not in str(legacy_info.value)


def test_anthropic_custom_version_and_system_message_lifting():
    response = FakeResponse(
        payload={
            "type": "message",
            "role": "assistant",
            "content": [{"type": "text", "text": "ok"}],
        }
    )
    session = FakeSession([response])
    model = anthropic_model(
        compat=Compat(protocol="anthropic_messages", anthropic_version="2024-01-01", stream=True)
    )
    request = ChatRequest(
        purpose="summary",
        model=model,
        system="top-system",
        messages=[
            ChatMessage(role="system", text="message-system"),
            ChatMessage(role="user", text="question"),
            ChatMessage(role="assistant", text="previous"),
            ChatMessage(role="user", text="follow-up"),
        ],
        stream=False,
        temperature=None,
        max_tokens=500,
    )
    ChatGateway(session_factory=lambda: session).complete(request)
    call = session.calls[0]
    assert call["headers"]["anthropic-version"] == "2024-01-01"
    body = call["json"]
    assert body["system"] == "top-system\n\nmessage-system"
    assert body["messages"] == [
        {"role": "user", "content": [{"type": "text", "text": "question"}]},
        {"role": "assistant", "content": [{"type": "text", "text": "previous"}]},
        {"role": "user", "content": [{"type": "text", "text": "follow-up"}]},
    ]
    assert "temperature" not in body


def test_anthropic_accepts_w1_resolved_candidate_shape():
    from app.model_config.credentials import CredentialResolution
    from app.model_config.resolve import ResolvedCandidate

    candidate = ResolvedCandidate(
        model_ref="generic-claude/claude-wire",
        provider_id="generic-claude",
        model_id="claude-wire",
        provider_name="Generic Claude",
        model_name="Claude Wire",
        api="anthropic_messages",
        base_url="https://claude.example.test/base",
        api_path=None,
        api_key_env="GENERIC_CLAUDE_KEY",
        dsh_ref=None,
        credential_sources=["env"],
        credential=CredentialResolution(
            value="generic-claude-secret", source="env", env_name="GENERIC_CLAUDE_KEY"
        ),
        headers={},
        compat=Compat(protocol="anthropic_messages"),
        reasoning_level="high",
        reasoning_wire={"thinking": {"type": "enabled", "budget_tokens": 12000}},
        thinking_budget_tokens=12000,
        declared=True,
        context_window=100000,
        max_output_tokens=4096,
    )
    response = FakeResponse(lines=anthropic_stream_events(text_parts=["候选"]))
    session = FakeSession([response])
    request = ChatRequest(
        purpose="summary",
        model=candidate,
        system="sys",
        messages=[ChatMessage(role="user", text="hi")],
        temperature=0.2,
        max_tokens=16000,
        timeout_seconds=600,
    )
    result = ChatGateway(session_factory=lambda: session).complete(request)
    assert result.text == "候选"
    assert result.protocol == "anthropic_messages"
    assert result.model_ref == "generic-claude/claude-wire"
    call = session.calls[0]
    assert call["url"] == "https://claude.example.test/base/v1/messages"
    assert call["headers"]["x-api-key"] == "generic-claude-secret"
    assert call["json"]["thinking"] == {"type": "enabled", "budget_tokens": 12000}
    assert call["json"]["max_tokens"] == 16000
    assert "temperature" not in call["json"]
    assert "generic-claude-secret" not in repr(result)


def test_anthropic_image_request_shape_and_empty_ocr_opt_in():
    response = FakeResponse(payload={"type": "message", "role": "assistant", "content": []})
    session = FakeSession([response])
    request = ChatRequest(
        purpose="vision_ocr",
        model=anthropic_model(),
        system="ocr-system",
        messages=[
            ChatMessage(
                role="user",
                text="读字幕",
                images=[ImageInput(media_type="image/png", data_base64="QUJD")],
            )
        ],
        temperature=0,
        max_tokens=2048,
        stream=False,
        allow_empty=True,
    )
    result = ChatGateway(session_factory=lambda: session).complete(request)
    assert result.text == ""
    body = session.calls[0]["json"]
    assert body["system"] == "ocr-system"
    assert body["temperature"] == 0
    assert body["max_tokens"] == 2048
    assert body["messages"] == [
        {
            "role": "user",
            "content": [
                {"type": "text", "text": "读字幕"},
                {"type": "image", "source": {"type": "base64", "media_type": "image/png", "data": "QUJD"}},
            ],
        }
    ]
