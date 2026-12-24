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
    def __init__(
        self,
        *,
        lines=None,
        payload=None,
        status_code: int = 200,
        json_error: Exception | None = None,
        text: str | None = None,
    ) -> None:
        self.lines = list(lines or [])
        self.payload = payload
        self.status_code = status_code
        self.json_error = json_error
        self.text = text if text is not None else (
            json.dumps(payload, ensure_ascii=False) if payload is not None else ""
        )
        self.closed = False
        self.json_calls = 0
        self.iter_lines_calls = 0

    def iter_lines(self, decode_unicode=False):
        del decode_unicode
        self.iter_lines_calls += 1
        yield from self.lines

    def json(self):
        self.json_calls += 1
        if self.json_error is not None:
            raise self.json_error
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


def openai_model(**overrides):
    values = dict(
        protocol="openai_chat",
        api="openai_chat",
        provider_id="acme",
        model_id="model-x",
        model_ref="acme/model-x",
        wire_model="vendor/model-x",
        base_url="https://api.example.test/v1",
        api_path=None,
        api_key="sk-test-openai-secret",
        api_key_env="ACME_API_KEY",
        headers={"X-Custom-Trace": "trace-1"},
        compat=Compat(protocol="openai_chat"),
        declared=True,
        legacy=False,
        credential=None,
        reasoning_level="off",
        reasoning_wire={},
        thinking_budget_tokens=0,
        context_window=131072,
    )
    values.update(overrides)
    return SimpleNamespace(**values)


def sse(payload: dict) -> list[str]:
    return [f"data: {json.dumps(payload, ensure_ascii=False)}", ""]


def test_openai_declared_summary_stream_sse_request_shape_and_usage():
    lines = []
    lines += sse({"choices": [{"delta": {"role": "assistant"}}]})
    lines += sse({"choices": [{"delta": {"content": " 你好"}}]})
    lines += sse({"choices": [{"delta": {"content": "，世界"}}]})
    lines += sse({"choices": [], "usage": {"prompt_tokens": 11, "completion_tokens": 7, "total_tokens": 18}})
    lines += ["data: [DONE]", ""]
    response = FakeResponse(lines=lines)
    session = FakeSession([response])
    gateway = ChatGateway(session_factory=lambda: session)
    request = ChatRequest(
        purpose="summary",
        model=openai_model(),
        system="system prompt",
        messages=[ChatMessage(role="user", text="hello")],
        temperature=0.2,
        max_tokens=1234,
        reasoning=ReasoningPlan(level="off", wire={}, budget_tokens=0),
        timeout_seconds=60,
    )

    result = gateway.complete(request)

    assert result.text == "你好，世界"
    assert result.protocol == "openai_chat"
    assert result.model_ref == "acme/model-x"
    assert result.streamed is True
    assert result.http_status == 200
    assert result.usage == {"input_tokens": 11, "output_tokens": 7, "total_tokens": 18}
    assert result.elapsed_ms >= 0

    assert len(session.calls) == 1
    call = session.calls[0]
    assert call["url"] == "https://api.example.test/v1/chat/completions"
    assert call["headers"]["Authorization"] == "Bearer sk-test-openai-secret"
    assert call["headers"]["Content-Type"] == "application/json"
    assert call["headers"]["X-Custom-Trace"] == "trace-1"
    assert call["timeout"] == 60
    assert call["stream"] is True
    body = call["json"]
    assert body["model"] == "vendor/model-x"
    assert body["messages"] == [
        {"role": "system", "content": "system prompt"},
        {"role": "user", "content": "hello"},
    ]
    assert body["temperature"] == 0.2
    assert body["stream"] is True
    assert body["max_tokens"] == 1234
    assert "max_completion_tokens" not in body
    assert "reasoning_effort" not in body
    assert "thinking" not in body
    assert response.closed is True
    assert session.closed is True
    assert "sk-test-openai-secret" not in repr(result)


def test_openai_nonstream_uses_json_even_when_iter_lines_exists():
    payload = {
        "choices": [{"message": {"role": "assistant", "content": "非流式回答"}}],
        "usage": {"prompt_tokens": 3, "completion_tokens": 2},
    }
    response = FakeResponse(payload=payload)
    session = FakeSession([response])
    gateway = ChatGateway(session_factory=lambda: session)
    request = ChatRequest(
        purpose="diagnostic",
        model=openai_model(compat=Compat(protocol="openai_chat", stream=False)),
        system="sys",
        messages=[ChatMessage(role="user", text="ping")],
        temperature=None,
        max_tokens=100,
        stream=False,
    )

    result = gateway.complete(request)

    assert result.text == "非流式回答"
    assert result.streamed is False
    assert result.usage == {"input_tokens": 3, "output_tokens": 2}
    assert response.json_calls == 1
    assert response.iter_lines_calls == 0
    assert response.closed is True
    call = session.calls[0]
    assert call["stream"] is False
    assert call["json"]["stream"] is False
    assert "temperature" not in call["json"]
    assert call["json"]["max_tokens"] == 100


def test_openai_default_stream_and_temperature_come_from_request_and_compat():
    response = FakeResponse(payload={"choices": [{"message": {"content": "默认非流式"}}]})
    session = FakeSession([response])
    gateway = ChatGateway(session_factory=lambda: session)
    model = openai_model(compat=Compat(protocol="openai_chat", stream=False))
    request = ChatRequest(
        purpose="summary",
        model=model,
        messages=[ChatMessage(role="user", text="hi")],
        max_tokens=512,
    )
    assert request.stream is False
    result = gateway.complete(request)
    assert result.text == "默认非流式"
    assert session.calls[0]["stream"] is False
    assert session.calls[0]["json"]["stream"] is False


@pytest.mark.parametrize(
    "base_url,api_path,expected",
    [
        ("https://api.example.test/v1", None, "https://api.example.test/v1/chat/completions"),
        ("https://api.example.test", None, "https://api.example.test/v1/chat/completions"),
        ("https://api.example.test/v1/", None, "https://api.example.test/v1/chat/completions"),
        ("https://api.example.test/v1/chat/completions", None, "https://api.example.test/v1/chat/completions"),
        ("https://api.example.test", "/v1/chat/completions", "https://api.example.test/v1/chat/completions"),
        ("https://api.example.test/v1", "chat/completions", "https://api.example.test/v1/chat/completions"),
        ("https://api.example.test/custom", "/alt-endpoint", "https://api.example.test/custom/alt-endpoint"),
        ("https://ignored.example.test", "https://direct.example.test/v/chat/completions", "https://direct.example.test/v/chat/completions"),
    ],
)
def test_openai_url_rules(base_url, api_path, expected):
    model = openai_model(base_url=base_url, api_path=api_path)
    request = ChatRequest(
        purpose="summary",
        model=model,
        messages=[ChatMessage(role="user", text="hi")],
        max_tokens=16,
        stream=False,
    )
    response = FakeResponse(payload={"choices": [{"message": {"content": "ok"}}]})
    session = FakeSession([response])
    ChatGateway(session_factory=lambda: session).complete(request)
    assert session.calls[0]["url"] == expected


def test_openai_reasoning_wire_effort_thinking_and_off():
    response = FakeResponse(payload={"choices": [{"message": {"content": "ok"}}]})
    session = FakeSession([response])
    gateway = ChatGateway(session_factory=lambda: session)
    model = openai_model(
        compat=Compat(
            protocol="openai_chat",
            supports_reasoning_effort=True,
            max_tokens_field="max_completion_tokens",
        )
    )
    request = ChatRequest(
        purpose="summary",
        model=model,
        system="sys",
        messages=[ChatMessage(role="user", text="hi")],
        stream=False,
        temperature=0.2,
        max_tokens=777,
        reasoning=ReasoningPlan(
            level="high",
            wire={"reasoning_effort": "high", "thinking": {"type": "enabled"}},
            budget_tokens=0,
        ),
    )
    gateway.complete(request)
    body = session.calls[0]["json"]
    assert body["reasoning_effort"] == "high"
    assert body["thinking"] == {"type": "enabled"}
    assert body["max_completion_tokens"] == 777
    assert "max_tokens" not in body

    null_effort = FakeResponse(payload={"choices": [{"message": {"content": "ok"}}]})
    session2 = FakeSession([null_effort])
    gateway2 = ChatGateway(session_factory=lambda: session2)
    request2 = ChatRequest(
        purpose="summary",
        model=model,
        messages=[ChatMessage(role="user", text="hi")],
        stream=False,
        max_tokens=777,
        reasoning=ReasoningPlan(
            level="high",
            wire={"reasoning_effort": None, "thinking": {"type": "disabled"}},
            budget_tokens=0,
        ),
    )
    gateway2.complete(request2)
    body2 = session2.calls[0]["json"]
    assert "reasoning_effort" not in body2
    assert body2["thinking"] == {"type": "disabled"}

    off_response = FakeResponse(payload={"choices": [{"message": {"content": "ok"}}]})
    session3 = FakeSession([off_response])
    ChatGateway(session_factory=lambda: session3).complete(
        ChatRequest(
            purpose="summary",
            model=openai_model(),
            messages=[ChatMessage(role="user", text="hi")],
            stream=False,
            max_tokens=10,
            reasoning=ReasoningPlan(level="off", wire={}, budget_tokens=0),
        )
    )
    body3 = session3.calls[0]["json"]
    assert "reasoning_effort" not in body3 and "thinking" not in body3


def test_openai_reasoning_wire_validation_errors_before_post():
    session = FakeSession([])
    gateway = ChatGateway(session_factory=lambda: session)
    request = ChatRequest(
        purpose="summary",
        model=openai_model(),  # supports_reasoning_effort defaults to False
        messages=[ChatMessage(role="user", text="hi")],
        max_tokens=10,
        reasoning=ReasoningPlan(level="high", wire={"budget_tokens": 100}, budget_tokens=0),
    )
    with pytest.raises(ProviderFailure) as exc_info:
        gateway.complete(request)
    assert exc_info.value.code == "configuration_error"
    assert exc_info.value.retryable is False
    assert exc_info.value.protocol == "openai_chat"
    assert exc_info.value.provider_id == "acme"
    assert exc_info.value.model_ref == "acme/model-x"
    assert session.calls == []

    bad_key_session = FakeSession([])
    with pytest.raises(ProviderFailure) as bad_info:
        ChatGateway(session_factory=lambda: bad_key_session).complete(
            ChatRequest(
                purpose="summary",
                model=openai_model(
                    compat=Compat(protocol="openai_chat", supports_reasoning_effort=True)
                ),
                messages=[ChatMessage(role="user", text="hi")],
                max_tokens=10,
                reasoning=ReasoningPlan(level="high", wire={"budget_tokens": 100}, budget_tokens=0),
            )
        )
    assert bad_info.value.code == "configuration_error"
    assert bad_key_session.calls == []


def test_openai_system_role_developer_and_message_system_merge():
    response = FakeResponse(payload={"choices": [{"message": {"content": "ok"}}]})
    session = FakeSession([response])
    model = openai_model(compat=Compat(protocol="openai_chat", system_role="developer"))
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
        max_tokens=32,
    )
    ChatGateway(session_factory=lambda: session).complete(request)
    messages = session.calls[0]["json"]["messages"]
    assert messages[0] == {"role": "developer", "content": "top-system\n\nmessage-system"}
    assert messages[1:] == [
        {"role": "user", "content": "question"},
        {"role": "assistant", "content": "previous"},
        {"role": "user", "content": "follow-up"},
    ]


def test_openai_legacy_request_shape_is_preserved_exactly():
    response = FakeResponse(lines=[
        'data: {"choices":[{"delta":{"content":"旧路径"}}]}',
        "data: [DONE]",
    ])
    session = FakeSession([response])
    legacy = openai_model(declared=False, legacy=True, reasoning_level="off", reasoning_wire={})
    request = ChatRequest(
        purpose="summary",
        model=legacy,
        system="legacy-system",
        messages=[ChatMessage(role="user", text="legacy-user")],
        stream=True,
        temperature=0.2,
        max_tokens=None,
        reasoning=ReasoningPlan(level="off", wire={}, budget_tokens=0),
    )
    result = ChatGateway(session_factory=lambda: session).complete(request)
    assert result.text == "旧路径"
    call = session.calls[0]
    assert call["json"] == {
        "model": "vendor/model-x",
        "messages": [
            {"role": "system", "content": "legacy-system"},
            {"role": "user", "content": "legacy-user"},
        ],
        "temperature": 0.2,
        "stream": True,
    }
    assert set(call["json"].keys()) == {"model", "messages", "temperature", "stream"}


def test_openai_declared_requires_max_tokens_and_base_url():
    session = FakeSession([])
    with pytest.raises(ProviderFailure) as exc_info:
        ChatGateway(session_factory=lambda: session).complete(
            ChatRequest(
                purpose="summary",
                model=openai_model(),
                messages=[ChatMessage(role="user", text="hi")],
                max_tokens=None,
            )
        )
    assert exc_info.value.code == "configuration_error"
    assert exc_info.value.retryable is False

    with pytest.raises(ProviderFailure) as url_info:
        ChatGateway(session_factory=lambda: session).complete(
            ChatRequest(
                purpose="summary",
                model=openai_model(base_url=""),
                messages=[ChatMessage(role="user", text="hi")],
                max_tokens=10,
            )
        )
    assert url_info.value.code == "configuration_error"
    assert session.calls == []


def test_openai_missing_key_policy_for_declared_legacy_and_local_no_auth():
    # Declared provider with an env reference requires a resolved key.
    session = FakeSession([])
    with pytest.raises(ProviderFailure) as declared_info:
        ChatGateway(session_factory=lambda: session).complete(
            ChatRequest(
                purpose="summary",
                model=openai_model(api_key="", api_key_env="ACME_API_KEY"),
                messages=[ChatMessage(role="user", text="hi")],
                max_tokens=10,
            )
        )
    assert declared_info.value.code == "configuration_error"
    assert declared_info.value.retryable is False
    assert session.calls == []

    # Legacy OpenAI-compatible requests keep the baseline no-key behavior:
    # no Authorization header is sent and no local error is raised.
    legacy_response = FakeResponse(
        payload={"choices": [{"message": {"content": "legacy no auth"}}]}
    )
    session2 = FakeSession([legacy_response])
    legacy_result = ChatGateway(session_factory=lambda: session2).complete(
        ChatRequest(
            purpose="summary",
            model=openai_model(
                declared=False, legacy=True, api_key="", api_key_env="ACME_API_KEY"
            ),
            messages=[ChatMessage(role="user", text="hi")],
            stream=False,
            temperature=0.2,
        )
    )
    assert legacy_result.text == "legacy no auth"
    assert len(session2.calls) == 1
    assert "Authorization" not in session2.calls[0]["headers"]

    # Local no-auth OpenAI-compatible provider: no api_key_env and no key.
    response = FakeResponse(payload={"choices": [{"message": {"content": "local ok"}}]})
    session3 = FakeSession([response])
    result = ChatGateway(session_factory=lambda: session3).complete(
        ChatRequest(
            purpose="summary",
            model=openai_model(api_key="", api_key_env=None, declared=False, legacy=True),
            messages=[ChatMessage(role="user", text="hi")],
            stream=False,
            temperature=0,
        )
    )
    assert result.text == "local ok"
    assert "Authorization" not in session3.calls[0]["headers"]


def test_openai_accepts_w1_resolved_candidate_shape():
    from app.model_config.credentials import CredentialResolution
    from app.model_config.resolve import ResolvedCandidate

    candidate = ResolvedCandidate(
        model_ref="generic-vendor/wire-model",
        provider_id="generic-vendor",
        model_id="wire-model",
        provider_name="Generic Vendor",
        model_name="Wire Model",
        api="openai_chat",
        base_url="https://generic.example.test",
        api_path=None,
        api_key_env="GENERIC_KEY",
        dsh_ref=None,
        credential_sources=["env"],
        credential=CredentialResolution(
            value="generic-secret-value", source="env", env_name="GENERIC_KEY"
        ),
        headers={},
        compat=Compat(protocol="openai_chat"),
        reasoning_level="off",
        reasoning_wire={},
        thinking_budget_tokens=0,
        declared=True,
        context_window=8192,
        max_output_tokens=1024,
    )
    response = FakeResponse(lines=[
        'data: {"choices":[{"delta":{"content":"W1兼容"}}]}',
        "data: [DONE]",
    ])
    session = FakeSession([response])
    request = ChatRequest(
        purpose="summary",
        model=candidate,
        system="sys",
        messages=[ChatMessage(role="user", text="hi")],
        temperature=0.2,
        max_tokens=1024,
        timeout_seconds=45,
    )
    result = ChatGateway(session_factory=lambda: session).complete(request)
    assert result.text == "W1兼容"
    assert result.model_ref == "generic-vendor/wire-model"
    call = session.calls[0]
    assert call["url"] == "https://generic.example.test/v1/chat/completions"
    assert call["headers"]["Authorization"] == "Bearer generic-secret-value"
    assert call["json"]["model"] == "wire-model"
    assert call["json"]["max_tokens"] == 1024
    assert call["timeout"] == 45
    assert "generic-secret-value" not in repr(result)


def test_openai_image_request_shape_and_allow_empty_ocr(tmp_path):
    response = FakeResponse(lines=[
        'data: {"choices":[{"delta":{"content":""}}]}',
        "data: [DONE]",
    ])
    session = FakeSession([response])
    request = ChatRequest(
        purpose="vision_ocr",
        model=openai_model(),
        messages=[
            ChatMessage(
                role="user",
                text="读字幕",
                images=[ImageInput(media_type="image/png", data_base64="QUJD")],
            )
        ],
        temperature=0,
        max_tokens=2048,
        allow_empty=True,
        stream=True,
    )
    result = ChatGateway(session_factory=lambda: session).complete(request)
    assert result.text == ""
    body = session.calls[0]["json"]
    assert body["temperature"] == 0
    assert body["max_tokens"] == 2048
    assert body["messages"] == [
        {
            "role": "user",
            "content": [
                {"type": "text", "text": "读字幕"},
                {"type": "image_url", "image_url": {"url": "data:image/png;base64,QUJD"}},
            ],
        }
    ]


# --------------------------------------------------------------------------- F-A-06: content-part whitelist (reasoning never visible)
_HIDDEN_REASONING_PARTS = [
    {"type": "reasoning_content", "text": "SECRET_REASONING_CONTENT"},
    {"type": "reasoning_text", "text": "SECRET_REASONING_TEXT"},
    {"type": "reasoning_summary", "text": "SECRET_REASONING_SUMMARY"},
    {"type": "reasoning", "text": "SECRET_REASONING"},
    {"type": "thinking", "text": "SECRET_THINKING"},
    {"type": "redacted_thinking", "data": "SECRET_REDACTED"},
    {"type": "future_reasoning_variant", "text": "SECRET_FUTURE_REASONING"},
    {"type": "reasoning_content_delta", "text": "SECRET_REASONING_PREFIX"},
    {"type": "refusal", "refusal": "SECRET_REFUSAL"},
    {"type": "text", "text": "SECRET_WITH_REASONING_FIELD", "reasoning_content": "x"},
    {"type": "output_text", "text": "SECRET_OUTPUT_WITH_THINKING_FIELD", "thinking": "x"},
    {"type": "image_url", "image_url": {"url": "data:image/png;base64,SECRET_IMAGE"}},
]


@pytest.mark.parametrize("purpose,allow_empty", [("vision_ocr", True), ("summary", False), ("calibration", False)])
@pytest.mark.parametrize("stream", [False, True], ids=["non_stream", "stream"])
def test_openai_reasoning_content_parts_never_enter_visible_text(purpose, allow_empty, stream) -> None:
    parts = [*_HIDDEN_REASONING_PARTS, {"type": "text", "text": "VISIBLE_TEXT"}, {"type": "output_text", "text": ""}]
    model = openai_model()
    request = ChatRequest(
        purpose=purpose,
        model=model,
        system=None,
        messages=[ChatMessage(role="user", text="hi")],
        stream=stream,
        temperature=0.2,
        max_tokens=2048,
        reasoning=ReasoningPlan(level="off", wire={}, budget_tokens=0),
        timeout_seconds=30,
        allow_empty=allow_empty,
    )
    if stream:
        chunk = {"choices": [{"delta": {"content": parts}}]}
        response = FakeResponse(lines=sse(chunk) + ["data: [DONE]", ""])
    else:
        response = FakeResponse(payload={"choices": [{"message": {"role": "assistant", "content": parts}}]})
    session = FakeSession([response])
    result = ChatGateway(session_factory=lambda: session).complete(request)
    assert result.text == "VISIBLE_TEXT"
    for token in ("SECRET_", "SECRET_REASONING", "SECRET_REFUSAL", "SECRET_IMAGE"):
        assert token not in result.text


@pytest.mark.parametrize("purpose,allow_empty", [("vision_ocr", True), ("summary", False), ("calibration", False)])
@pytest.mark.parametrize("stream", [False, True], ids=["non_stream", "stream"])
def test_openai_reasoning_only_parts_are_empty_not_ocr_text(purpose, allow_empty, stream) -> None:
    model = openai_model()
    parts = list(_HIDDEN_REASONING_PARTS[:10])  # reasoning/thinking parts only (no visible text)
    request = ChatRequest(
        purpose=purpose,
        model=model,
        system=None,
        messages=[ChatMessage(role="user", text="hi")],
        stream=stream,
        temperature=0.2,
        max_tokens=2048,
        reasoning=ReasoningPlan(level="off", wire={}, budget_tokens=0),
        timeout_seconds=30,
        allow_empty=allow_empty,
    )
    if stream:
        response = FakeResponse(lines=sse({"choices": [{"delta": {"content": parts}}]}) + ["data: [DONE]", ""])
    else:
        response = FakeResponse(payload={"choices": [{"message": {"role": "assistant", "content": parts}}]})
    session = FakeSession([response])
    gateway = ChatGateway(session_factory=lambda: session)
    if allow_empty:
        result = gateway.complete(request)
        assert result.text == ""
    else:
        with pytest.raises(ProviderFailure) as exc_info:
            gateway.complete(request)
        assert exc_info.value.code == "empty_response" and exc_info.value.retryable is True
        assert "SECRET_" not in str(exc_info.value)


@pytest.mark.parametrize("stream", [False, True], ids=["non_stream", "stream"])
def test_openai_visible_part_types_whitelist_and_legacy_bare_parts(stream) -> None:
    model = openai_model()
    request = ChatRequest(
        purpose="summary",
        model=model,
        system=None,
        messages=[ChatMessage(role="user", text="hi")],
        stream=stream,
        temperature=0.2,
        max_tokens=2048,
        reasoning=ReasoningPlan(level="off", wire={}, budget_tokens=0),
        timeout_seconds=30,
    )
    parts = [
        {"type": "text", "text": "A"},
        {"type": "output_text", "text": "B"},
        "C",
        {"text": "D_LEGACY_NO_TYPE"},
        {"content": "E_LEGACY_CONTENT"},
        {"type": "unknown_future_visible_type", "text": "MUST_NOT_LEAK"},
    ]
    if stream:
        response = FakeResponse(lines=sse({"choices": [{"delta": {"content": parts}}]}) + ["data: [DONE]", ""])
    else:
        response = FakeResponse(payload={"choices": [{"message": {"role": "assistant", "content": parts}}]})
    session = FakeSession([response])
    result = ChatGateway(session_factory=lambda: session).complete(request)
    compact = result.text.replace("\n", "")
    assert compact == "ABCD_LEGACY_NO_TYPEE_LEGACY_CONTENT"
    assert "MUST_NOT_LEAK" not in result.text
