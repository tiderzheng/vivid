from __future__ import annotations

import json
from types import SimpleNamespace

import pytest

from app.adapters.gateway import (
    ANTHROPIC_MESSAGES_PROTOCOL,
    OPENAI_CHAT_PROTOCOL,
    ChatGateway,
    ChatMessage,
    ChatRequest,
    ImageInput,
    ProviderFailure,
    ReasoningPlan,
)
from app.model_config.schema import Compat


class FakeResponse:
    def __init__(self, *, lines=None, payload=None) -> None:
        self.lines = list(lines or [])
        self.payload = payload
        self.status_code = 200
        self.text = ""
        self.closed = False

    def iter_lines(self, decode_unicode=False):
        del decode_unicode
        yield from self.lines

    def json(self):
        return self.payload

    def close(self):
        self.closed = True


class FakeSession:
    def __init__(self, responses=None) -> None:
        self.responses = list(responses or [])
        self.calls: list[dict] = []

    def post(self, url, **kwargs):
        self.calls.append({"url": url, **kwargs})
        return self.responses[0]

    def close(self):
        pass


def make_model(protocol: str, *, legacy: bool = False):
    is_anthropic = protocol == ANTHROPIC_MESSAGES_PROTOCOL
    return SimpleNamespace(
        protocol=protocol,
        api=protocol,
        provider_id="vision-vendor",
        model_id="vision-wire",
        model_ref="vision-vendor/vision-wire",
        wire_model="vision-wire",
        base_url="https://vision.example.test",
        api_path=None,
        api_key="sk-vision-test-secret",
        api_key_env="VISION_TEST_KEY",
        headers={},
        compat=Compat(protocol=protocol),
        declared=not legacy,
        legacy=legacy,
        credential=None,
        reasoning_level="off",
        reasoning_wire={"thinking": {"type": "disabled"}} if is_anthropic else {},
        thinking_budget_tokens=0,
        context_window=None if legacy else 100000,
    )


def success(protocol: str, text: str):
    if protocol == ANTHROPIC_MESSAGES_PROTOCOL:
        return FakeResponse(
            payload={
                "type": "message",
                "role": "assistant",
                "content": [{"type": "text", "text": text}],
            }
        )
    return FakeResponse(payload={"choices": [{"message": {"content": text}}]})


def ocr_request(protocol: str, messages, *, legacy: bool = False, allow_empty: bool = True, stream: bool = False):
    return ChatRequest(
        purpose="vision_ocr",
        model=make_model(protocol, legacy=legacy),
        messages=messages,
        stream=stream,
        temperature=0,
        max_tokens=None if legacy else 2048,
        reasoning=ReasoningPlan(
            level="off",
            wire={"thinking": {"type": "disabled"}} if protocol == ANTHROPIC_MESSAGES_PROTOCOL else {},
            budget_tokens=0,
        ),
        timeout_seconds=30,
        allow_empty=allow_empty,
    )


@pytest.mark.parametrize("media_type", ["image/png", "image/jpeg", "image/webp", "image/gif"])
def test_openai_image_mime_whitelist_and_block_shape(media_type):
    protocol = OPENAI_CHAT_PROTOCOL
    response = success(protocol, "识别结果")
    session = FakeSession([response])
    request = ocr_request(
        protocol,
        [
            ChatMessage(
                role="user",
                text="读字幕",
                images=[ImageInput(media_type=media_type, data_base64="QUJDRA==")],
            )
        ],
    )
    result = ChatGateway(session_factory=lambda: session).complete(request)
    assert result.text == "识别结果"
    body = session.calls[0]["json"]
    assert body["messages"] == [
        {
            "role": "user",
            "content": [
                {"type": "text", "text": "读字幕"},
                {
                    "type": "image_url",
                    "image_url": {"url": f"data:{media_type};base64,QUJDRA=="},
                },
            ],
        }
    ]
    assert body["temperature"] == 0
    assert body["max_tokens"] == 2048
    assert body["stream"] is False
    assert "reasoning_effort" not in body and "thinking" not in body


@pytest.mark.parametrize("media_type", ["image/png", "image/jpeg", "image/webp", "image/gif"])
def test_anthropic_image_mime_whitelist_and_block_shape(media_type):
    protocol = ANTHROPIC_MESSAGES_PROTOCOL
    response = success(protocol, "识别结果")
    session = FakeSession([response])
    request = ocr_request(
        protocol,
        [
            ChatMessage(
                role="user",
                text="读字幕",
                images=[ImageInput(media_type=media_type, data_base64="QUJDRA==")],
            )
        ],
    )
    result = ChatGateway(session_factory=lambda: session).complete(request)
    assert result.text == "识别结果"
    body = session.calls[0]["json"]
    assert body["messages"] == [
        {
            "role": "user",
            "content": [
                {"type": "text", "text": "读字幕"},
                {
                    "type": "image",
                    "source": {"type": "base64", "media_type": media_type, "data": "QUJDRA=="},
                },
            ],
        }
    ]
    assert body["temperature"] == 0
    assert body["max_tokens"] == 2048
    assert body["thinking"] == {"type": "disabled"}
    assert body["stream"] is False


@pytest.mark.parametrize("protocol", [OPENAI_CHAT_PROTOCOL, ANTHROPIC_MESSAGES_PROTOCOL])
def test_image_input_accepts_data_url_and_raw_base64_string_and_normalizes(protocol):
    if protocol == OPENAI_CHAT_PROTOCOL:
        images = [
            "data:image/jpeg;base64,QUJD",
            ImageInput(media_type="image/png", data_base64="data:image/webp;base64,REVG"),
            "RAw=",
        ]
        expected = [
            "data:image/jpeg;base64,QUJD",
            "data:image/webp;base64,REVG",
            "data:image/png;base64,RAw=",
        ]
    else:
        images = [
            "data:image/jpeg;base64,QUJD",
            ImageInput(media_type="image/png", data_base64="data:image/webp;base64,REVG"),
            "RAw=",
        ]
        expected = [
            ("image/jpeg", "QUJD"),
            ("image/webp", "REVG"),
            ("image/png", "RAw="),
        ]
    response = success(protocol, "多图")
    session = FakeSession([response])
    request = ocr_request(
        protocol,
        [ChatMessage(role="user", text="多图输入", images=images)],
    )
    result = ChatGateway(session_factory=lambda: session).complete(request)
    assert result.text == "多图"
    content = session.calls[0]["json"]["messages"][0]["content"]
    assert content[0] == {"type": "text", "text": "多图输入"}
    image_parts = content[1:]
    if protocol == OPENAI_CHAT_PROTOCOL:
        assert [part["image_url"]["url"] for part in image_parts] == expected
    else:
        assert [
            (part["source"]["media_type"], part["source"]["data"]) for part in image_parts
        ] == expected


@pytest.mark.parametrize("protocol", [OPENAI_CHAT_PROTOCOL, ANTHROPIC_MESSAGES_PROTOCOL])
@pytest.mark.parametrize(
    "image",
    [
        ImageInput(media_type="image/bmp", data_base64="QUJD"),
        ImageInput(media_type="image/svg+xml", data_base64="PHN2Zz4="),
        ImageInput(media_type="application/pdf", data_base64="JVBERi0="),
        ImageInput(media_type="image/png", data_base64=""),
        "data:image/png,not-base64-encoded",
        "data:image/png;base64,",
    ],
)
def test_invalid_image_input_is_configuration_class_provider_error_without_post(protocol, image):
    session = FakeSession([success(protocol, "must not be called")])
    request = ocr_request(
        protocol,
        [ChatMessage(role="user", text="坏图片", images=[image])],
    )
    with pytest.raises(ProviderFailure) as exc_info:
        ChatGateway(session_factory=lambda: session).complete(request)
    failure = exc_info.value
    assert failure.code == "provider_error"
    assert failure.retryable is False
    assert failure.http_status is None
    assert failure.protocol == protocol
    assert failure.provider_id == "vision-vendor"
    assert failure.model_ref == "vision-vendor/vision-wire"
    assert failure.subtype == "invalid_image"
    assert session.calls == []


@pytest.mark.parametrize("protocol", [OPENAI_CHAT_PROTOCOL, ANTHROPIC_MESSAGES_PROTOCOL])
def test_user_text_only_message_shape_without_images(protocol):
    response = success(protocol, "文本")
    session = FakeSession([response])
    request = ocr_request(
        protocol,
        [ChatMessage(role="user", text="仅文本")],
    )
    result = ChatGateway(session_factory=lambda: session).complete(request)
    assert result.text == "文本"
    body = session.calls[0]["json"]
    if protocol == OPENAI_CHAT_PROTOCOL:
        assert body["messages"] == [{"role": "user", "content": "仅文本"}]
    else:
        assert body["messages"] == [
            {"role": "user", "content": [{"type": "text", "text": "仅文本"}]}
        ]


@pytest.mark.parametrize("protocol", [OPENAI_CHAT_PROTOCOL, ANTHROPIC_MESSAGES_PROTOCOL])
def test_multiple_messages_with_image_in_user_turn_only(protocol):
    response = success(protocol, "多轮")
    session = FakeSession([response])
    request = ocr_request(
        protocol,
        [
            ChatMessage(role="user", text="第一轮"),
            ChatMessage(role="assistant", text="回答"),
            ChatMessage(
                role="user",
                text="看图",
                images=[ImageInput(media_type="image/png", data_base64="QUJD")],
            ),
        ],
    )
    result = ChatGateway(session_factory=lambda: session).complete(request)
    assert result.text == "多轮"
    messages = session.calls[0]["json"]["messages"]
    assert [message["role"] for message in messages] == ["user", "assistant", "user"]
    if protocol == OPENAI_CHAT_PROTOCOL:
        assert messages[2]["content"] == [
            {"type": "text", "text": "看图"},
            {"type": "image_url", "image_url": {"url": "data:image/png;base64,QUJD"}},
        ]
    else:
        assert messages[2]["content"] == [
            {"type": "text", "text": "看图"},
            {"type": "image", "source": {"type": "base64", "media_type": "image/png", "data": "QUJD"}},
        ]


def test_anthropic_legacy_ocr_shape_matches_baseline():
    protocol = ANTHROPIC_MESSAGES_PROTOCOL
    response = FakeResponse(
        lines=[
            'data: {"type":"content_block_start","index":0,"content_block":{"type":"text","text":""}}',
            'data: {"type":"content_block_delta","index":0,"delta":{"type":"text_delta","text":"旧OCR"}}',
        ]
    )
    session = FakeSession([response])
    request = ocr_request(
        protocol,
        [
            ChatMessage(
                role="user",
                text="只返回画面中的可读字幕文本。",
                images=[ImageInput(media_type="image/png", data_base64="QUJD")],
            )
        ],
        legacy=True,
        stream=True,
    )
    request.system = "ocr-system"
    result = ChatGateway(session_factory=lambda: session).complete(request)
    assert result.text == "旧OCR"
    call = session.calls[0]
    body = call["json"]
    assert call["url"] == "https://vision.example.test/v1/messages"
    assert call["headers"]["x-api-key"] == "sk-vision-test-secret"
    assert body == {
        "model": "vision-wire",
        "max_tokens": 8192,
        "messages": [
            {
                "role": "user",
                "content": [
                    {"type": "text", "text": "只返回画面中的可读字幕文本。"},
                    {"type": "image", "source": {"type": "base64", "media_type": "image/png", "data": "QUJD"}},
                ],
            }
        ],
        "system": "ocr-system",
        "thinking": {"type": "disabled"},
        "temperature": 0,
        "stream": True,
    }


def test_openai_legacy_ocr_shape_matches_baseline():
    protocol = OPENAI_CHAT_PROTOCOL
    response = FakeResponse(lines=['data: {"choices":[{"delta":{"content":"旧OCR"}}]}', "data: [DONE]"])
    session = FakeSession([response])
    request = ocr_request(
        protocol,
        [
            ChatMessage(
                role="user",
                text="只返回画面中的可读字幕文本。",
                images=[ImageInput(media_type="image/png", data_base64="QUJD")],
            )
        ],
        legacy=True,
        stream=True,
    )
    result = ChatGateway(session_factory=lambda: session).complete(request)
    assert result.text == "旧OCR"
    call = session.calls[0]
    assert call["json"] == {
        "model": "vision-wire",
        "messages": [
            {
                "role": "user",
                "content": [
                    {"type": "text", "text": "只返回画面中的可读字幕文本。"},
                    {"type": "image_url", "image_url": {"url": "data:image/png;base64,QUJD"}},
                ],
            }
        ],
        "temperature": 0,
        "stream": True,
    }
    assert "max_tokens" not in call["json"]


@pytest.mark.parametrize("protocol", [OPENAI_CHAT_PROTOCOL, ANTHROPIC_MESSAGES_PROTOCOL])
@pytest.mark.parametrize("purpose", ["summary", "calibration"])
def test_summary_and_calibration_reject_images_before_post(protocol, purpose):
    session = FakeSession([success(protocol, "must not be called")])
    request = ChatRequest(
        purpose=purpose,
        model=make_model(protocol),
        system="sys",
        messages=[
            ChatMessage(
                role="user",
                text="summary input",
                images=[ImageInput(media_type="image/png", data_base64="QUJD")],
            )
        ],
        stream=False,
        temperature=0.2,
        max_tokens=2048,
    )
    with pytest.raises(ProviderFailure) as exc_info:
        ChatGateway(session_factory=lambda: session).complete(request)
    assert exc_info.value.code == "configuration_error"
    assert exc_info.value.retryable is False
    assert "image input is not supported" in str(exc_info.value)
    assert session.calls == []


@pytest.mark.parametrize("protocol", [OPENAI_CHAT_PROTOCOL, ANTHROPIC_MESSAGES_PROTOCOL])
def test_diagnostic_purpose_allows_images_with_strict_empty(protocol):
    response = success(protocol, "诊断图像")
    session = FakeSession([response])
    request = ChatRequest(
        purpose="diagnostic",
        model=make_model(protocol),
        system=None,
        messages=[
            ChatMessage(
                role="user",
                text="describe",
                images=[ImageInput(media_type="image/png", data_base64="QUJD")],
            )
        ],
        stream=False,
        temperature=0,
        max_tokens=1024,
        allow_empty=False,
    )
    result = ChatGateway(session_factory=lambda: session).complete(request)
    assert result.text == "诊断图像"
    assert len(session.calls) == 1


# --------------------------------------------------------------------------- F-A-06 / A-17: OCR must ignore reasoning-typed content parts
@pytest.mark.parametrize("stream", [False, True], ids=["json", "sse"])
def test_openai_ocr_ignores_reasoning_content_parts_and_keeps_visible_parts(stream) -> None:
    messages = [ChatMessage(role="user", text="读字幕", images=[ImageInput(media_type="image/png", data_base64="QUJD")])]
    hidden_only = [
        {"type": "reasoning_content", "text": "SECRET_REASONING_CONTENT"},
        {"type": "reasoning_text", "text": "SECRET_REASONING_TEXT"},
        {"type": "reasoning_summary", "text": "SECRET_REASONING_SUMMARY"},
    ]
    if stream:
        lines = [
            'data: ' + json.dumps({"choices": [{"delta": {"content": hidden_only}}]}, ensure_ascii=False),
            "",
            'data: ' + json.dumps({"choices": [{"delta": {"content": [{"type": "text", "text": "字幕"}]}}]}, ensure_ascii=False),
            "",
            "data: [DONE]",
            "",
        ]
        response = FakeResponse(lines=lines)
    else:
        response = FakeResponse(payload={"choices": [{"message": {"content": [*hidden_only, {"type": "text", "text": "字幕"}]}}]})
    session = FakeSession([response])
    result = ChatGateway(session_factory=lambda: session).complete(ocr_request(OPENAI_CHAT_PROTOCOL, messages, stream=stream))
    assert result.text == "字幕"
    assert "SECRET_" not in result.text


@pytest.mark.parametrize("stream", [False, True], ids=["json", "sse"])
def test_openai_ocr_reasoning_only_parts_allow_empty_returns_blank_frame(stream) -> None:
    messages = [ChatMessage(role="user", text="读字幕", images=[ImageInput(media_type="image/png", data_base64="QUJD")])]
    parts = [{"type": "reasoning_content", "text": "SECRET_THINKING_MUST_NOT_BE_SUBTITLE"}]
    if stream:
        lines = [
            'data: ' + json.dumps({"choices": [{"delta": {"content": parts}}]}, ensure_ascii=False),
            "",
            "data: [DONE]",
            "",
        ]
        response = FakeResponse(lines=lines)
    else:
        response = FakeResponse(payload={"choices": [{"message": {"content": parts}}]})
    session = FakeSession([response])
    result = ChatGateway(session_factory=lambda: session).complete(ocr_request(OPENAI_CHAT_PROTOCOL, messages, stream=stream, allow_empty=True))
    assert result.text == ""
    assert "SECRET_THINKING" not in result.text
    # Without allow_empty the same response is an empty_response failure, never visible text.
    session2 = FakeSession([response])
    with pytest.raises(ProviderFailure) as exc_info:
        ChatGateway(session_factory=lambda: session2).complete(ocr_request(OPENAI_CHAT_PROTOCOL, messages, stream=stream, allow_empty=False))
    assert exc_info.value.code == "empty_response"
    assert "SECRET_THINKING" not in str(exc_info.value)
