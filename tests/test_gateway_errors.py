from __future__ import annotations

import json
from types import SimpleNamespace

import pytest
import requests

from app.adapters.gateway import (
    ANTHROPIC_MESSAGES_PROTOCOL,
    OPENAI_CHAT_PROTOCOL,
    ChatGateway,
    ChatMessage,
    ChatRequest,
    ImageInput,
    ProviderFailure,
    RetryPolicy,
    provider_failure_to_record,
)
from app.model_config.schema import Compat


class FakeResponse:
    def __init__(self, *, lines=None, payload=None, status_code: int = 200, text: str | None = None, json_error=None) -> None:
        self.lines = list(lines or [])
        self.payload = payload
        self.status_code = status_code
        self.json_error = json_error
        if text is not None:
            self.text = text
        elif payload is not None:
            self.text = json.dumps(payload, ensure_ascii=False)
        else:
            self.text = ""
        self.closed = False

    def iter_lines(self, decode_unicode=False):
        del decode_unicode
        yield from self.lines

    def json(self):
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


def make_model(protocol_name: str = OPENAI_CHAT_PROTOCOL, **overrides):
    is_anthropic = protocol_name == ANTHROPIC_MESSAGES_PROTOCOL
    values = dict(
        protocol=protocol_name,
        api=protocol_name,
        provider_id="generic-vendor",
        model_id="model-wire",
        model_ref="generic-vendor/model-wire",
        wire_model="model-wire",
        base_url="https://generic.example.test",
        api_path=None,
        api_key="sk-test-generic-secret",
        api_key_env="GENERIC_VENDOR_KEY",
        headers={},
        compat=Compat(protocol=protocol_name),
        declared=True,
        legacy=False,
        credential=None,
        reasoning_level="off",
        reasoning_wire={"thinking": {"type": "disabled"}} if is_anthropic else {},
        thinking_budget_tokens=0,
        context_window=100000,
    )
    values.update(overrides)
    return SimpleNamespace(**values)


def success_response(protocol: str, text: str = "ok"):
    if protocol == ANTHROPIC_MESSAGES_PROTOCOL:
        return FakeResponse(
            payload={
                "type": "message",
                "role": "assistant",
                "content": [{"type": "text", "text": text}],
            }
        )
    return FakeResponse(payload={"choices": [{"message": {"content": text}}]})


def make_request(protocol: str, *, model=None, stream=False, allow_empty=False, purpose="summary", **overrides):
    values = dict(
        purpose=purpose,
        model=model or make_model(protocol),
        system="sys",
        messages=[ChatMessage(role="user", text="hello")],
        stream=stream,
        temperature=0.2,
        max_tokens=2048,
        allow_empty=allow_empty,
        timeout_seconds=30,
    )
    values.update(overrides)
    return ChatRequest(**values)


BOTH = [OPENAI_CHAT_PROTOCOL, ANTHROPIC_MESSAGES_PROTOCOL]


@pytest.mark.parametrize("protocol", BOTH)
@pytest.mark.parametrize(
    "status,retryable,subtype",
    [
        (401, False, "invalid_api_key"),
        (403, False, "invalid_api_key"),
        (429, True, "rate_limited"),
        (408, True, None),
        (425, True, None),
        (500, True, None),
        (502, True, None),
        (503, True, None),
        (400, False, None),
        (404, False, "model_not_found"),
        (413, False, None),
        (422, False, None),
    ],
)
def test_http_error_classification_both_protocols(protocol, status, retryable, subtype):
    response = FakeResponse(
        status_code=status,
        text=json.dumps({"error": {"message": f"upstream status {status}"}}),
    )
    session = FakeSession([response])
    with pytest.raises(ProviderFailure) as exc_info:
        ChatGateway(session_factory=lambda: session).complete(make_request(protocol))

    error = exc_info.value
    assert error.code == "http_error"
    assert error.http_status == status
    assert error.retryable is retryable
    assert error.subtype == subtype
    assert error.protocol == protocol
    assert error.provider_id == "generic-vendor"
    assert error.model_ref == "generic-vendor/model-wire"
    assert f"HTTP {status} error" in str(error)
    assert "sk-test-generic-secret" not in str(error)
    assert response.closed is True
    assert session.closed is True
    assert isinstance(error, Exception)


@pytest.mark.parametrize("protocol", BOTH)
@pytest.mark.parametrize(
    "status,detail",
    [
        (400, "This model's maximum context length is 8192 tokens."),
        (413, "prompt is too long for the model context window"),
        (422, "too many tokens in request"),
        (400, "context_length_exceeded: reduce input"),
    ],
)
def test_http_context_length_subtype_detection(protocol, status, detail):
    response = FakeResponse(status_code=status, text=json.dumps({"error": {"message": detail}}))
    session = FakeSession([response])
    with pytest.raises(ProviderFailure) as exc_info:
        ChatGateway(session_factory=lambda: session).complete(make_request(protocol))
    error = exc_info.value
    assert error.code == "http_error"
    assert error.http_status == status
    assert error.retryable is False
    assert error.subtype == "context_length_exceeded"


@pytest.mark.parametrize("protocol", BOTH)
@pytest.mark.parametrize(
    "exc_factory,code,retryable",
    [
        (lambda: requests.Timeout("timed out"), "timeout", True),
        (lambda: TimeoutError("builtin timeout"), "timeout", True),
        (lambda: requests.ConnectionError("connection refused"), "connection_error", True),
        (lambda: requests.RequestException("generic request failure"), "request_error", True),
    ],
)
def test_transport_exception_classification(protocol, exc_factory, code, retryable):
    exc = exc_factory()
    session = FakeSession(exc=exc)
    with pytest.raises(ProviderFailure) as exc_info:
        ChatGateway(session_factory=lambda: session).complete(make_request(protocol))
    error = exc_info.value
    assert error.code == code
    assert error.retryable is retryable
    assert error.http_status is None
    assert error.protocol == protocol
    assert error.error_class == type(exc).__name__
    assert len(session.calls) == 1
    assert "sk-test-generic-secret" not in str(error)


@pytest.mark.parametrize("protocol", BOTH)
@pytest.mark.parametrize(
    "exc_factory",
    [
        lambda: requests.exceptions.InvalidURL("bad url"),
        lambda: requests.exceptions.MissingSchema("missing schema"),
        lambda: requests.exceptions.InvalidSchema("invalid schema"),
    ],
)
def test_invalid_url_depends_on_declared_vs_legacy(protocol, exc_factory):
    declared_session = FakeSession(exc=exc_factory())
    with pytest.raises(ProviderFailure) as declared_info:
        ChatGateway(session_factory=lambda: declared_session).complete(make_request(protocol))
    assert declared_info.value.code == "configuration_error"
    assert declared_info.value.retryable is False

    legacy_model = make_model(protocol, declared=False, legacy=True)
    legacy_session = FakeSession(exc=exc_factory())
    with pytest.raises(ProviderFailure) as legacy_info:
        ChatGateway(session_factory=lambda: legacy_session).complete(
            make_request(protocol, model=legacy_model)
        )
    assert legacy_info.value.code == "request_error"
    assert legacy_info.value.retryable is False


@pytest.mark.parametrize("protocol", BOTH)
def test_http_error_raised_by_session_post_is_classified(protocol):
    response = FakeResponse(status_code=503, text="overloaded")
    error = requests.HTTPError("503 Service Unavailable", response=response)
    session = FakeSession(exc=error)
    with pytest.raises(ProviderFailure) as exc_info:
        ChatGateway(session_factory=lambda: session).complete(make_request(protocol))
    failure = exc_info.value
    assert failure.code == "http_error"
    assert failure.http_status == 503
    assert failure.retryable is True
    assert "overloaded" in failure.message


@pytest.mark.parametrize(
    "lines,code,retryable",
    [
        (['data: {"type": "content_block_delta", broken'], "invalid_json", True),
        (['data: {"delta": {"type": "text_delta", "text": "x"}}'], "provider_response_error", True),
        (['data: {"type": "content_block_delta", "index": 0, "delta": {"type": "thinking_delta", "thinking": "hidden"}}'], "empty_response", True),
        (['event: error', 'data: {"type": "error", "error": {"message": "stream exploded"}}'], "provider_error", False),
    ],
)
def test_anthropic_stream_parse_error_classification(lines, code, retryable):
    response = FakeResponse(lines=lines)
    session = FakeSession([response])
    with pytest.raises(ProviderFailure) as exc_info:
        ChatGateway(session_factory=lambda: session).complete(
            make_request(ANTHROPIC_MESSAGES_PROTOCOL, stream=True)
        )
    failure = exc_info.value
    assert failure.code == code
    assert failure.retryable is retryable
    assert response.closed is True
    if code == "invalid_json":
        assert "invalid stream chunk" in failure.message
    if code == "provider_response_error":
        assert "invalid stream event" in failure.message


@pytest.mark.parametrize(
    "stream,response_factory,code,retryable",
    [
        (True, lambda: FakeResponse(lines=['data: {"choices":[{"delta":', 'data: ", broken"]}']), "invalid_json", True),
        (True, lambda: FakeResponse(lines=[]), "empty_response", True),
        (True, lambda: FakeResponse(lines=['data: {"choices":[{"delta":{"reasoning_content":"hidden"}}]}', "data: [DONE]"]), "empty_response", True),
        (True, lambda: FakeResponse(lines=["<html>not json</html>"]), "non_json_response", True),
        (False, lambda: FakeResponse(json_error=ValueError("bad json")), "non_json_response", True),
        (False, lambda: FakeResponse(payload=["not", "an", "object"]), "provider_response_error", True),
        (False, lambda: FakeResponse(payload={"choices": []}), "provider_response_error", True),
        (False, lambda: FakeResponse(payload={"choices": [{"message": {"content": ""}}]}), "empty_response", True),
        (False, lambda: FakeResponse(payload={"error": {"message": "bad request"}}), "provider_error", False),
    ],
)
def test_openai_parse_failure_classification(stream, response_factory, code, retryable):
    response = response_factory()
    session = FakeSession([response])
    with pytest.raises(ProviderFailure) as exc_info:
        ChatGateway(session_factory=lambda: session).complete(
            make_request(OPENAI_CHAT_PROTOCOL, stream=stream)
        )
    failure = exc_info.value
    assert failure.code == code
    assert failure.retryable is retryable
    assert response.closed is True


@pytest.mark.parametrize(
    "stream,response_factory,code,retryable",
    [
        (True, lambda: FakeResponse(lines=['data: {"type": "content_block_delta", broken']), "invalid_json", True),
        (True, lambda: FakeResponse(lines=[]), "empty_response", True),
        (True, lambda: FakeResponse(lines=["<html>not json</html>"]), "non_json_response", True),
        (False, lambda: FakeResponse(json_error=ValueError("bad json")), "non_json_response", True),
        (False, lambda: FakeResponse(payload=["not", "an", "object"]), "provider_response_error", True),
        (False, lambda: FakeResponse(payload={"type": "message"}), "provider_response_error", True),
        (False, lambda: FakeResponse(payload={"type": "message", "content": []}), "empty_response", True),
        (False, lambda: FakeResponse(payload={"type": "error", "error": {"message": "bad request"}}), "provider_error", False),
    ],
)
def test_anthropic_parse_failure_classification(stream, response_factory, code, retryable):
    response = response_factory()
    session = FakeSession([response])
    with pytest.raises(ProviderFailure) as exc_info:
        ChatGateway(session_factory=lambda: session).complete(
            make_request(ANTHROPIC_MESSAGES_PROTOCOL, stream=stream)
        )
    failure = exc_info.value
    assert failure.code == code
    assert failure.retryable is retryable
    assert response.closed is True


@pytest.mark.parametrize("protocol", BOTH)
def test_allow_empty_ocr_success_and_non_ocr_rejection(protocol):
    empty_response = {"type": "message", "content": []} if protocol == ANTHROPIC_MESSAGES_PROTOCOL else {"choices": [{"message": {"content": ""}}]}
    session = FakeSession([FakeResponse(payload=empty_response)])
    result = ChatGateway(session_factory=lambda: session).complete(
        make_request(
            protocol,
            purpose="vision_ocr",
            allow_empty=True,
            stream=False,
            temperature=0,
        )
    )
    assert result.text == ""
    assert len(session.calls) == 1

    for purpose in ("summary", "calibration", "diagnostic"):
        no_post_session = FakeSession([])
        with pytest.raises(ProviderFailure) as exc_info:
            ChatGateway(session_factory=lambda: no_post_session).complete(
                make_request(protocol, purpose=purpose, allow_empty=True, stream=False)
            )
        assert exc_info.value.code == "configuration_error"
        assert exc_info.value.retryable is False
        assert "allow_empty" in str(exc_info.value)
        assert no_post_session.calls == []


@pytest.mark.parametrize("protocol", BOTH)
def test_request_shape_and_config_errors_before_post(protocol):
    session = FakeSession([])
    gateway = ChatGateway(session_factory=lambda: session)
    bad_requests = [
        make_request(protocol, purpose="unknown-purpose"),
        make_request(protocol, messages=[]),
        make_request(protocol, messages=[ChatMessage(role="system", text="only system")]),
        make_request(protocol, messages=[ChatMessage(role="tool", text="bad role")]),
        make_request(protocol, messages=[ChatMessage(role="user", text=None)]),
        make_request(protocol, messages=[ChatMessage(role="system", text="s", images=[ImageInput("image/png", "QUJD")])]),
        make_request(protocol, messages=[ChatMessage(role="assistant", text="a", images=[ImageInput("image/png", "QUJD")])]),
        make_request(protocol, messages=[ChatMessage(role="user", text="u", images=[ImageInput("image/png", "QUJD")])]),
        make_request(protocol, timeout_seconds=0),
        make_request(protocol, timeout_seconds=-5),
        make_request(protocol, timeout_seconds=None),
        make_request(protocol, timeout_seconds=True),
    ]
    for request in bad_requests:
        with pytest.raises(ProviderFailure) as exc_info:
            gateway.complete(request)
        assert exc_info.value.code == "configuration_error"
        assert exc_info.value.retryable is False
        assert exc_info.value.protocol == protocol
    assert session.calls == []


def test_unsupported_protocol_and_missing_model():
    factory_calls = []

    def factory():
        factory_calls.append(1)
        return FakeSession([])

    bad_declared = make_model(
        OPENAI_CHAT_PROTOCOL, protocol="google-generative-ai", api="google-generative-ai"
    )
    with pytest.raises(ProviderFailure) as declared_info:
        ChatGateway(session_factory=factory).complete(
            make_request(OPENAI_CHAT_PROTOCOL, model=bad_declared)
        )
    assert declared_info.value.code == "configuration_error"
    assert declared_info.value.retryable is False
    assert declared_info.value.protocol is None

    bad_legacy = make_model(
        OPENAI_CHAT_PROTOCOL,
        declared=False,
        legacy=True,
        protocol="google-generative-ai",
        api="google-generative-ai",
    )
    with pytest.raises(ProviderFailure) as legacy_info:
        ChatGateway(session_factory=factory).complete(
            make_request(OPENAI_CHAT_PROTOCOL, model=bad_legacy)
        )
    assert legacy_info.value.code == "provider_error"
    assert legacy_info.value.retryable is False

    request = make_request(OPENAI_CHAT_PROTOCOL)
    request.model = None  # deliberate invalid request
    with pytest.raises(ProviderFailure) as none_info:
        ChatGateway(session_factory=factory).complete(request)
    assert none_info.value.code == "configuration_error"
    assert none_info.value.retryable is False
    assert factory_calls == []


@pytest.mark.parametrize("protocol", BOTH)
@pytest.mark.parametrize("via_http", [False, True])
def test_secret_sanitization_in_messages_and_records(protocol, via_http):
    secret = "sk-super-secret-vendor-key-9876"
    raw = (
        f"failed for {secret} Bearer abc.def token=sk-paramsecret987 "
        "https://user:pass@host.example.test/v1?api_key=sk-querysecret987"
    )
    model = make_model(protocol, api_key=secret, api_key_env="GENERIC_VENDOR_KEY")
    if via_http:
        response = FakeResponse(status_code=429, text=json.dumps({"error": {"message": raw}}))
        session = FakeSession([response])
    else:
        response = None
        session = FakeSession(exc=requests.ConnectionError(raw))
    with pytest.raises(ProviderFailure) as exc_info:
        ChatGateway(session_factory=lambda: session).complete(make_request(protocol, model=model))
    failure = exc_info.value
    message = failure.message
    assert failure.retryable is True
    for forbidden in (
        secret,
        "Bearer abc.def",
        "sk-paramsecret987",
        "sk-querysecret987",
        "user:pass",
        "abc.def",
    ):
        assert forbidden not in message
        assert forbidden not in str(failure)
    assert "***" in message
    assert len(message) <= 300
    record = provider_failure_to_record(failure)
    assert record["error_type"] == failure.code
    assert record["retryable"] is True
    assert record["message"] == message
    assert record["protocol"] == protocol
    assert record["model_ref"] == "generic-vendor/model-wire"
    assert record["error_class"] == ("ProviderFailure" if via_http else "ConnectionError")
    assert secret not in json.dumps(record, ensure_ascii=False)
    assert failure.to_record() == record
    if failure.code == "http_error":
        assert record["http_status"] == 429
    if response is not None:
        assert response.closed is True


@pytest.mark.parametrize("protocol", BOTH)
def test_retry_policy_is_opt_in_and_retryable_only(protocol):
    # Default: no retry even for retryable HTTP failures.
    r503 = FakeResponse(status_code=503, text="overloaded")
    ok = success_response(protocol, "recovered")
    session = FakeSession([r503, ok])
    with pytest.raises(ProviderFailure) as exc_info:
        ChatGateway(session_factory=lambda: session).complete(make_request(protocol))
    assert exc_info.value.code == "http_error"
    assert len(session.calls) == 1

    # Opt-in policy retries a retryable failure then succeeds.
    r503b = FakeResponse(status_code=503, text="overloaded")
    ok2 = success_response(protocol, "recovered")
    session2 = FakeSession([r503b, ok2])
    result = ChatGateway(session_factory=lambda: session2).complete(
        make_request(protocol, retry_policy=RetryPolicy(max_attempts=2, backoff_seconds=0.0))
    )
    assert result.text == "recovered"
    assert len(session2.calls) == 2
    assert r503b.closed is True

    # Non-retryable HTTP 401 fails fast even with attempts left.
    r401 = FakeResponse(status_code=401, text="invalid key")
    session3 = FakeSession([r401, success_response(protocol)])
    with pytest.raises(ProviderFailure) as auth_info:
        ChatGateway(session_factory=lambda: session3).complete(
            make_request(protocol, retry_policy=RetryPolicy(max_attempts=3, backoff_seconds=0.0))
        )
    assert auth_info.value.http_status == 401
    assert len(session3.calls) == 1

    # Exhausted retryable attempts surface the last failure.
    r503c = FakeResponse(status_code=503, text="one")
    r503d = FakeResponse(status_code=503, text="two")
    session4 = FakeSession([r503c, r503d])
    with pytest.raises(ProviderFailure) as exhausted:
        ChatGateway(session_factory=lambda: session4).complete(
            make_request(protocol, retry_policy=RetryPolicy(max_attempts=2, backoff_seconds=0.0))
        )
    assert exhausted.value.code == "http_error"
    assert exhausted.value.http_status == 503
    assert exhausted.value.retryable is True
    assert len(session4.calls) == 2

    # Retryable parse failures (invalid JSON stream) also follow the policy.
    bad = FakeResponse(lines=['data: {broken'])
    if protocol == OPENAI_CHAT_PROTOCOL:
        good = FakeResponse(lines=['data: {"choices":[{"delta":{"content":"stream-ok"}}]}', "data: [DONE]"])
    else:
        good = FakeResponse(lines=[
            'data: {"type":"content_block_start","index":0,"content_block":{"type":"text","text":""}}',
            'data: {"type":"content_block_delta","index":0,"delta":{"type":"text_delta","text":"stream-ok"}}',
        ])
    session5 = FakeSession([bad, good])
    stream_result = ChatGateway(session_factory=lambda: session5).complete(
        make_request(
            protocol,
            stream=True,
            retry_policy=RetryPolicy(max_attempts=2, backoff_seconds=0.0),
        )
    )
    assert stream_result.text == "stream-ok"
    assert len(session5.calls) == 2

    # Non-retryable provider_error is not retried.
    error_payload = (
        {"type": "error", "error": {"message": "provider exploded"}}
        if protocol == ANTHROPIC_MESSAGES_PROTOCOL
        else {"error": {"message": "provider exploded"}}
    )
    session6 = FakeSession([FakeResponse(payload=error_payload), success_response(protocol)])
    with pytest.raises(ProviderFailure) as provider_info:
        ChatGateway(session_factory=lambda: session6).complete(
            make_request(
                protocol,
                stream=False,
                retry_policy=RetryPolicy(max_attempts=3, backoff_seconds=0.0),
            )
        )
    assert provider_info.value.code == "provider_error"
    assert provider_info.value.retryable is False
    assert len(session6.calls) == 1

    # Budget exhaustion prevents another attempt.
    session7 = FakeSession([FakeResponse(status_code=503, text="busy"), success_response(protocol)])
    with pytest.raises(ProviderFailure) as budget_info:
        ChatGateway(session_factory=lambda: session7).complete(
            make_request(
                protocol,
                retry_policy=RetryPolicy(max_attempts=3, backoff_seconds=0.2, budget_seconds=0.0),
            )
        )
    assert budget_info.value.code == "http_error"
    assert len(session7.calls) == 1
