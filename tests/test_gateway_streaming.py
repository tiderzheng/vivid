from __future__ import annotations

import json
import time
from types import SimpleNamespace

import pytest
import requests

from app.adapters.gateway import (
    ANTHROPIC_MESSAGES_PROTOCOL,
    OPENAI_CHAT_PROTOCOL,
    ChatGateway,
    ChatMessage,
    ChatRequest,
    ProviderFailure,
    ReasoningPlan,
)
from app.model_config.schema import Compat


class FakeResponse:
    def __init__(self, *, lines=None, payload=None, status_code: int = 200, explode_iter_lines: bool = False) -> None:
        self.lines = list(lines or [])
        self.payload = payload
        self.status_code = status_code
        self.explode_iter_lines = explode_iter_lines
        self.text = ""
        self.closed = False
        self.json_calls = 0

    def iter_lines(self, decode_unicode=False):
        del decode_unicode
        if self.explode_iter_lines:
            raise AssertionError("iter_lines must not be used for stream=false")
        yield from self.lines

    def json(self):
        self.json_calls += 1
        return self.payload

    def close(self):
        self.closed = True


class JSONOnlyResponse:
    def __init__(self, payload) -> None:
        self.payload = payload
        self.status_code = 200
        self.closed = False

    def json(self):
        return self.payload

    def close(self):
        self.closed = True


class FakeSession:
    def __init__(self, responses) -> None:
        self.responses = list(responses)
        self.calls: list[dict] = []

    def post(self, url, **kwargs):
        self.calls.append({"url": url, **kwargs})
        if len(self.responses) > 1:
            return self.responses.pop(0)
        return self.responses[0]

    def close(self):
        pass


def make_model(protocol: str):
    is_anthropic = protocol == ANTHROPIC_MESSAGES_PROTOCOL
    return SimpleNamespace(
        protocol=protocol,
        api=protocol,
        provider_id="stream-vendor",
        model_id="stream-model",
        model_ref="stream-vendor/stream-model",
        wire_model="stream-model",
        base_url="https://stream.example.test",
        api_path=None,
        api_key="sk-stream-secret",
        api_key_env="STREAM_KEY",
        headers={},
        compat=Compat(protocol=protocol),
        declared=True,
        legacy=False,
        credential=None,
        reasoning_level="off",
        reasoning_wire={"thinking": {"type": "disabled"}} if is_anthropic else {},
        thinking_budget_tokens=0,
        context_window=100000,
    )


def request_for(protocol: str, *, stream: bool = True, allow_empty: bool = False, purpose: str = "summary"):
    return ChatRequest(
        purpose=purpose,
        model=make_model(protocol),
        system="sys",
        messages=[ChatMessage(role="user", text="hello")],
        stream=stream,
        temperature=0.2,
        max_tokens=4096,
        reasoning=ReasoningPlan(
            level="off",
            wire={"thinking": {"type": "disabled"}} if protocol == ANTHROPIC_MESSAGES_PROTOCOL else {},
            budget_tokens=0,
        ),
        timeout_seconds=30,
        allow_empty=allow_empty,
    )


def run(protocol: str, response, *, stream: bool = True, allow_empty: bool = False, purpose: str = "summary"):
    session = FakeSession([response])
    gateway = ChatGateway(session_factory=lambda: session)
    result = gateway.complete(
        request_for(protocol, stream=stream, allow_empty=allow_empty, purpose=purpose)
    )
    return result, session


def openai_chunk(delta: dict) -> str:
    return "data: " + json.dumps({"choices": [{"delta": delta}]}, ensure_ascii=False)


def anthropic_text_events(parts: list[str]) -> list[str]:
    lines = [
        "event: message_start",
        'data: {"type":"message_start","message":{"usage":{"input_tokens":4}}}',
        "",
        "event: content_block_start",
        'data: {"type":"content_block_start","index":0,"content_block":{"type":"text","text":""}}',
        "",
    ]
    for part in parts:
        lines += [
            "event: content_block_delta",
            "data: " + json.dumps({"type": "content_block_delta", "index": 0, "delta": {"type": "text_delta", "text": part}}, ensure_ascii=False),
            "",
        ]
    lines += [
        "event: message_delta",
        'data: {"type":"message_delta","usage":{"output_tokens":3}}',
        "",
        "event: message_stop",
        'data: {"type":"message_stop"}',
        "",
    ]
    return lines


def test_openai_multiline_data_event_and_blank_separators():
    lines = [
        "event: message",
        ": keep-alive comment",
        'data: {"choices":[',
        'data:   {"delta":{"content":"多行"}}',
        "data: ]}",
        "",
        'data: {"choices":[{"delta":{"content":"数据"}}]}',
        "",
        "data: [DONE]",
        "",
    ]
    result, _ = run(OPENAI_CHAT_PROTOCOL, FakeResponse(lines=lines))
    assert result.text == "多行数据"


def test_openai_event_comments_bytes_and_done_termination():
    done = "data: [DONE]"
    trailing_error = 'data: {"error":{"message":"MUST_BE_IGNORED_AFTER_DONE"}}'
    lines = [
        b": comment line",
        b"event: message",
        b'data: {"choices":[{"delta":{"content":"byte"}}]}',
        "",
        b'data: {"choices":[{"delta":{"content":" lines"}}]}',
        "",
        done.encode("utf-8"),
        trailing_error,
    ]
    result, _ = run(OPENAI_CHAT_PROTOCOL, FakeResponse(lines=lines))
    assert result.text == "byte lines"


def test_openai_bare_json_fallback_and_single_line_raw_json():
    pretty_payload = {
        "choices": [{"message": {"content": "JSON回退"}}],
        "usage": {"prompt_tokens": 2, "completion_tokens": 3},
    }
    pretty_lines = json.dumps(pretty_payload, ensure_ascii=False, indent=2).splitlines()
    result, _ = run(OPENAI_CHAT_PROTOCOL, FakeResponse(lines=pretty_lines))
    assert result.text == "JSON回退"
    assert result.usage == {"input_tokens": 2, "output_tokens": 3}

    raw_single = json.dumps({"choices": [{"message": {"content": "单行裸JSON"}}]}, ensure_ascii=False)
    result2, _ = run(OPENAI_CHAT_PROTOCOL, FakeResponse(lines=[raw_single]))
    assert result2.text == "单行裸JSON"


def test_openai_chunked_and_truncated_stream_return_collected_text():
    full = 'data: {"choices":[{"delta":{"content":"分块完整"}}]}\n'
    # Split at arbitrary mid-line boundaries without any newline in the first chunk.
    chunks = [full[:15], full[15:31], full[31:]]
    result, _ = run(OPENAI_CHAT_PROTOCOL, FakeResponse(lines=chunks))
    assert result.text == "分块完整"

    truncated = [
        'data: {"choices":[{"delta":{"content":"断流前半"}}]}',
        "",
        'data: {"choices":[{"delta":{"content":"断流后半"}}]}',
        # iterator ends without [DONE]
    ]
    result2, _ = run(OPENAI_CHAT_PROTOCOL, FakeResponse(lines=truncated))
    assert result2.text == "断流前半断流后半"


def test_openai_thinking_and_reasoning_content_never_enter_result():
    lines = [
        'data: {"choices":[{"delta":{"reasoning_content":"REASONING_MUST_NOT_LEAK"}}]}',
        "",
        'data: {"choices":[{"delta":{"thinking":"THINKING_MUST_NOT_LEAK"}}]}',
        "",
        'data: {"choices":[{"delta":{"content":null,"reasoning":"REASONING2"}}]}',
        "",
        'data: {"choices":[{"delta":{"content":"答案"}}]}',
        "",
        "data: [DONE]",
    ]
    result, _ = run(OPENAI_CHAT_PROTOCOL, FakeResponse(lines=lines))
    assert result.text == "答案"
    for hidden in ("REASONING", "THINKING", "REASONING2"):
        assert hidden not in result.text

    # Reasoning-only stream with allow_empty=false is an empty_response, never leaks reasoning.
    only_reasoning = FakeResponse(lines=[
        'data: {"choices":[{"delta":{"reasoning_content":"SECRET_THOUGHT"}}]}',
        "data: [DONE]",
    ])
    session = FakeSession([only_reasoning])
    with pytest.raises(ProviderFailure) as exc_info:
        ChatGateway(session_factory=lambda: session).complete(request_for(OPENAI_CHAT_PROTOCOL))
    assert exc_info.value.code == "empty_response"
    assert "SECRET_THOUGHT" not in str(exc_info.value)

    # Non-stream message with reasoning_content and empty visible content is also empty.
    response = FakeResponse(payload={"choices": [{"message": {"content": "", "reasoning_content": "HIDDEN"}}]})
    session2 = FakeSession([response])
    with pytest.raises(ProviderFailure) as nonstream_info:
        ChatGateway(session_factory=lambda: session2).complete(
            request_for(OPENAI_CHAT_PROTOCOL, stream=False)
        )
    assert nonstream_info.value.code == "empty_response"
    assert "HIDDEN" not in str(nonstream_info.value)


def test_openai_stream_empty_skeleton_and_allow_empty_ocr():
    for lines in ([], ["data: [DONE]"], ['data: {"choices":[{"delta":{"content":"   "}}]}', "data: [DONE]"]):
        response = FakeResponse(lines=lines)
        session = FakeSession([response])
        with pytest.raises(ProviderFailure) as exc_info:
            ChatGateway(session_factory=lambda: session).complete(request_for(OPENAI_CHAT_PROTOCOL))
        assert exc_info.value.code == "empty_response"
        assert exc_info.value.retryable is True
        assert response.closed is True

        response2 = FakeResponse(lines=lines)
        result, _ = run(
            OPENAI_CHAT_PROTOCOL,
            response2,
            allow_empty=True,
            purpose="vision_ocr",
        )
        assert result.text == ""


def test_anthropic_multiline_data_event_comments_and_bytes():
    lines = [
        b": comment",
        b"event: message_start",
        b'data: {"type":"message_start",',
        b'data: "message":{"usage":{"input_tokens":6}}}',
        b"",
        "event: content_block_start",
        'data: {"type":"content_block_start","index":0,"content_block":{"type":"text","text":""}}',
        "",
        "event: content_block_delta",
        'data: {"type":"content_block_delta","index":0,',
        'data: "delta":{"type":"text_delta","text":"多行事件"}}',
        "",
        "event: message_stop",
        'data: {"type":"message_stop"}',
        "",
    ]
    result, _ = run(ANTHROPIC_MESSAGES_PROTOCOL, FakeResponse(lines=lines))
    assert result.text == "多行事件"
    assert result.usage == {"input_tokens": 6}


def test_anthropic_bare_json_fallback_and_chunked_truncated_streams():
    pretty = json.dumps(
        {
            "type": "message",
            "role": "assistant",
            "content": [
                {"type": "thinking", "thinking": "HIDDEN"},
                {"type": "text", "text": "裸JSON回退"},
            ],
            "usage": {"input_tokens": 2, "output_tokens": 1},
        },
        ensure_ascii=False,
        indent=2,
    ).splitlines()
    result, _ = run(ANTHROPIC_MESSAGES_PROTOCOL, FakeResponse(lines=pretty))
    assert result.text == "裸JSON回退"
    assert result.usage == {"input_tokens": 2, "output_tokens": 1}

    full_lines = anthropic_text_events(["分块", "完整"])
    raw = "\n".join(full_lines) + "\n"
    chunks = [raw[:17], raw[17:55], raw[55:]]
    result2, _ = run(ANTHROPIC_MESSAGES_PROTOCOL, FakeResponse(lines=chunks))
    assert result2.text == "分块完整"
    assert result2.usage == {"input_tokens": 4, "output_tokens": 3}

    truncated = anthropic_text_events(["断流前半", "断流后半"])
    # Drop everything from message_stop onward: the partial text deltas still return.
    stop_index = next(i for i, line in enumerate(truncated) if line == "event: message_stop")
    result3, _ = run(ANTHROPIC_MESSAGES_PROTOCOL, FakeResponse(lines=truncated[:stop_index]))
    assert result3.text == "断流前半断流后半"


def test_anthropic_thinking_redacted_signature_deltas_never_enter_result():
    lines = [
        'data: {"type":"message_start","message":{"usage":{"input_tokens":1}}}',
        'data: {"type":"content_block_start","index":0,"content_block":{"type":"thinking","thinking":""}}',
        'data: {"type":"content_block_delta","index":0,"delta":{"type":"thinking_delta","thinking":"THINKING_LEAK"}}',
        'data: {"type":"content_block_delta","index":0,"delta":{"type":"signature_delta","signature":"SIGNATURE_LEAK"}}',
        'data: {"type":"content_block_start","index":1,"content_block":{"type":"redacted_thinking","data":"REDACTED_LEAK"}}',
        'data: {"type":"content_block_start","index":2,"content_block":{"type":"text","text":""}}',
        'data: {"type":"content_block_delta","index":2,"delta":{"type":"text_delta","text":"可见"}}',
        'data: {"type":"content_block_delta","index":2,"delta":{"type":"text_delta","text":"文本"}}',
        'data: {"type":"message_stop"}',
    ]
    result, _ = run(ANTHROPIC_MESSAGES_PROTOCOL, FakeResponse(lines=lines))
    assert result.text == "可见文本"
    for hidden in ("THINKING_LEAK", "SIGNATURE_LEAK", "REDACTED_LEAK"):
        assert hidden not in result.text

    thinking_only = FakeResponse(lines=[
        'data: {"type":"message_start","message":{"usage":{"input_tokens":1}}}',
        'data: {"type":"content_block_start","index":0,"content_block":{"type":"thinking","thinking":""}}',
        'data: {"type":"content_block_delta","index":0,"delta":{"type":"thinking_delta","thinking":"ONLY_THOUGHT"}}',
        'data: {"type":"content_block_stop","index":0}',
        'data: {"type":"message_stop"}',
    ])
    session = FakeSession([thinking_only])
    with pytest.raises(ProviderFailure) as exc_info:
        ChatGateway(session_factory=lambda: session).complete(request_for(ANTHROPIC_MESSAGES_PROTOCOL))
    assert exc_info.value.code == "empty_response"
    assert "ONLY_THOUGHT" not in str(exc_info.value)

    # allow_empty=true for OCR treats a skeleton/thinking-only stream as "".
    response_allow = FakeResponse(lines=[
        'event: message_start',
        'data: {"type":"message_start","message":{"content":[],"usage":{"input_tokens":1}}}',
        "",
        'event: message_stop',
        'data: {"type":"message_stop"}',
        "",
    ])
    result2, _ = run(
        ANTHROPIC_MESSAGES_PROTOCOL,
        response_allow,
        allow_empty=True,
        purpose="vision_ocr",
    )
    assert result2.text == ""


def test_anthropic_stream_usage_aggregates_message_start_and_delta():
    lines = anthropic_text_events(["用量"])
    result, _ = run(ANTHROPIC_MESSAGES_PROTOCOL, FakeResponse(lines=lines))
    assert result.text == "用量"
    assert result.usage == {"input_tokens": 4, "output_tokens": 3}


@pytest.mark.parametrize("protocol", [OPENAI_CHAT_PROTOCOL, ANTHROPIC_MESSAGES_PROTOCOL])
def test_stream_false_uses_json_path_and_stream_true_json_only_response_falls_back(protocol):
    if protocol == OPENAI_CHAT_PROTOCOL:
        payload = {"choices": [{"message": {"content": "JSON路径"}}], "usage": {"prompt_tokens": 1, "completion_tokens": 2}}
    else:
        payload = {"type": "message", "role": "assistant", "content": [{"type": "text", "text": "JSON路径"}], "usage": {"input_tokens": 1, "output_tokens": 2}}
    response = FakeResponse(payload=payload, explode_iter_lines=True)
    result, session = run(protocol, response, stream=False)
    assert result.text == "JSON路径"
    assert response.json_calls == 1
    assert response.closed is True
    assert session.calls[0]["stream"] is False
    assert session.calls[0]["json"]["stream"] is False

    json_only = JSONOnlyResponse(payload)
    result2, session2 = run(protocol, json_only, stream=True)
    assert result2.text == "JSON路径"
    assert result2.streamed is True
    assert session2.calls[0]["stream"] is True
    assert json_only.closed is True


# --------------------------------------------------------------------------- F-A-05: explicit UTF-8 decoding over real sockets
def _openai_sse_bytes(text: str = "你好，世界🌍") -> bytes:
    lines = [
        "data: " + json.dumps({"choices": [{"delta": {"content": text}}]}, ensure_ascii=False),
        "",
        "data: [DONE]",
        "",
    ]
    return "\n".join(lines).encode("utf-8")


def _anthropic_sse_bytes(text: str = "你好，世界🌍", thinking: str = "思考中文🌍SECRET_THOUGHT") -> bytes:
    events = [
        ("message_start", {"type": "message_start", "message": {"id": "msg_1", "type": "message", "role": "assistant", "content": [], "usage": {"input_tokens": 4}}}),
        ("content_block_start", {"type": "content_block_start", "index": 0, "content_block": {"type": "thinking", "thinking": ""}}),
        ("content_block_delta", {"type": "content_block_delta", "index": 0, "delta": {"type": "thinking_delta", "thinking": thinking}}),
        ("content_block_stop", {"type": "content_block_stop", "index": 0}),
        ("content_block_start", {"type": "content_block_start", "index": 1, "content_block": {"type": "text", "text": ""}}),
        ("content_block_delta", {"type": "content_block_delta", "index": 1, "delta": {"type": "text_delta", "text": text}}),
        ("content_block_stop", {"type": "content_block_stop", "index": 1}),
        ("message_delta", {"type": "message_delta", "delta": {"stop_reason": "end_turn"}, "usage": {"output_tokens": 3}}),
        ("message_stop", {"type": "message_stop"}),
    ]
    chunks: list[str] = []
    for name, payload in events:
        chunks.append(f"event: {name}")
        chunks.append("data: " + json.dumps(payload, ensure_ascii=False))
        chunks.append("")
    return ("\n".join(chunks) + "\n").encode("utf-8")


def _openai_json_bytes(text: str = "JSON你好🌍") -> bytes:
    return json.dumps({"choices": [{"message": {"role": "assistant", "content": text}}]}, ensure_ascii=False).encode("utf-8")


def _anthropic_json_bytes(text: str = "JSON你好🌍") -> bytes:
    return json.dumps({"type": "message", "role": "assistant", "content": [{"type": "thinking", "thinking": "hidden"}, {"type": "text", "text": text}]}, ensure_ascii=False).encode("utf-8")


class _LocalGatewayServer:
    """Tiny real HTTP server that returns fixed bytes with a chosen Content-Type.

    ``chunks`` optionally splits the body so multi-byte characters cross TCP packet
    boundaries (each chunk flushed separately with a small delay).
    """

    def __init__(self, body: bytes, content_type: str, *, chunks: list[int] | None = None) -> None:
        import http.server
        import threading

        self.calls: list[dict] = []
        outer = self

        class Handler(http.server.BaseHTTPRequestHandler):
            def log_message(self, *args):  # noqa: D401 - silence test server
                return

            def do_POST(self):
                length = int(self.headers.get("Content-Length") or 0)
                raw = self.rfile.read(length) if length else b""
                try:
                    outer.calls.append({"path": self.path, "headers": dict(self.headers), "json": json.loads(raw.decode("utf-8")), "raw": raw})
                except ValueError:
                    outer.calls.append({"path": self.path, "headers": dict(self.headers), "raw": raw})
                self.send_response(200)
                self.send_header("Content-Type", content_type)
                self.send_header("Connection", "close")
                self.end_headers()
                try:
                    if chunks:
                        start = 0
                        for size in chunks:
                            if start >= len(body):
                                break
                            piece = body[start : start + size]
                            self.wfile.write(piece)
                            self.wfile.flush()
                            start += len(piece)
                            time.sleep(0.01)
                        if start < len(body):
                            self.wfile.write(body[start:])
                            self.wfile.flush()
                    else:
                        self.wfile.write(body)
                        self.wfile.flush()
                except (BrokenPipeError, ConnectionResetError):
                    pass

        self._server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        self.port = self._server.server_address[1]
        self._thread = threading.Thread(target=self._server.serve_forever, daemon=True)

    @property
    def base_url(self) -> str:
        return f"http://127.0.0.1:{self.port}"

    def __enter__(self):
        self._thread.start()
        return self

    def __exit__(self, *exc):
        self._server.shutdown()
        self._server.server_close()
        self._thread.join(timeout=5)


def _real_request(protocol: str, base_url: str, *, stream: bool, purpose: str = "summary"):
    is_anthropic = protocol == ANTHROPIC_MESSAGES_PROTOCOL
    model = make_model(protocol)
    model.base_url = base_url
    model.api_path = "/v1/messages" if is_anthropic else "/v1/chat/completions"
    return ChatRequest(
        purpose=purpose,
        model=model,
        system="sys",
        messages=[ChatMessage(role="user", text="hello")],
        stream=stream,
        temperature=0.2,
        max_tokens=4096,
        reasoning=ReasoningPlan(
            level="off",
            wire={"thinking": {"type": "disabled"}} if is_anthropic else {},
            budget_tokens=0,
        ),
        timeout_seconds=30,
        allow_empty=(purpose == "vision_ocr"),
    )


@pytest.mark.parametrize(
    "content_type",
    ["text/event-stream", "text/event-stream; charset=iso-8859-1", "text/event-stream; charset=utf-8"],
    ids=["no_charset", "wrong_latin1_charset", "utf8_charset"],
)
@pytest.mark.parametrize("protocol", [OPENAI_CHAT_PROTOCOL, ANTHROPIC_MESSAGES_PROTOCOL], ids=["openai", "anthropic"])
def test_real_http_sse_utf8_decoded_regardless_of_charset(protocol, content_type) -> None:
    body = _openai_sse_bytes() if protocol == OPENAI_CHAT_PROTOCOL else _anthropic_sse_bytes()
    with _LocalGatewayServer(body, content_type) as server:
        gateway = ChatGateway(session_factory=requests.Session)
        result = gateway.complete(_real_request(protocol, server.base_url, stream=True))
    assert result.text == "你好，世界🌍", (protocol, content_type, result.text)
    assert "SECRET_THOUGHT" not in result.text
    assert "ä½" not in result.text and "å¥½" not in result.text
    assert len(server.calls) == 1


@pytest.mark.parametrize(
    "content_type",
    ["text/event-stream", "text/event-stream; charset=iso-8859-1"],
    ids=["no_charset", "wrong_latin1_charset"],
)
@pytest.mark.parametrize("protocol", [OPENAI_CHAT_PROTOCOL, ANTHROPIC_MESSAGES_PROTOCOL], ids=["openai", "anthropic"])
def test_real_http_sse_multibyte_split_across_packets(protocol, content_type) -> None:
    body = _openai_sse_bytes() if protocol == OPENAI_CHAT_PROTOCOL else _anthropic_sse_bytes()
    target = "你".encode("utf-8")
    cut = body.index(target) + 1  # split inside the 3-byte UTF-8 sequence
    chunks = [cut, 1, 7, 2, 11]
    with _LocalGatewayServer(body, content_type, chunks=chunks) as server:
        gateway = ChatGateway(session_factory=requests.Session)
        result = gateway.complete(_real_request(protocol, server.base_url, stream=True))
    assert result.text == "你好，世界🌍", (protocol, content_type, result.text)
    assert "SECRET_THOUGHT" not in result.text


@pytest.mark.parametrize("content_type", ["application/json; charset=iso-8859-1", "text/plain; charset=iso-8859-1", "application/json"], ids=["json_wrong_charset", "text_plain_wrong_charset", "json_plain"])
@pytest.mark.parametrize("protocol", [OPENAI_CHAT_PROTOCOL, ANTHROPIC_MESSAGES_PROTOCOL], ids=["openai", "anthropic"])
def test_real_http_non_stream_json_utf8_ignores_declared_charset(protocol, content_type) -> None:
    body = _openai_json_bytes() if protocol == OPENAI_CHAT_PROTOCOL else _anthropic_json_bytes()
    with _LocalGatewayServer(body, content_type) as server:
        gateway = ChatGateway(session_factory=requests.Session)
        result = gateway.complete(_real_request(protocol, server.base_url, stream=False))
    assert result.text == "JSON你好🌍", (protocol, content_type, result.text)


class _EncodingAwareLines:
    """Mimics requests' iter_lines: decodes str lines using the response encoding at iteration time."""

    def __init__(self, encoding: str, lines: list[str], *, wrong_default: str = "ISO-8859-1") -> None:
        self.encoding = encoding
        self.lines = lines
        self.observed_encoding_at_iteration: str | None = None

    def iter_lines(self, decode_unicode=False):
        self.observed_encoding_at_iteration = self.encoding
        if decode_unicode:
            # If the caller did not pin UTF-8, emulate requests' latin-1 mojibake path.
            effective = self.encoding or "ISO-8859-1"
            for line in self.lines:
                yield line.encode("utf-8").decode(effective, errors="replace")
        else:
            for line in self.lines:
                yield line.encode("utf-8")


@pytest.mark.parametrize("protocol", [OPENAI_CHAT_PROTOCOL, ANTHROPIC_MESSAGES_PROTOCOL], ids=["openai", "anthropic"])
def test_collect_stream_lines_pins_utf8_before_iterating(protocol) -> None:
    from app.adapters.drivers import collect_stream_lines

    lines = _openai_sse_bytes().decode("utf-8").splitlines() if protocol == OPENAI_CHAT_PROTOCOL else ["event: message_start", 'data: {"type":"message_stop"}', ""]
    response = _EncodingAwareLines("ISO-8859-1", lines)
    collected = collect_stream_lines(response)
    assert response.observed_encoding_at_iteration == "utf-8"
    assert response.encoding == "utf-8"
    assert collected == lines


def test_collect_stream_lines_bytes_str_branches_and_split_multibyte() -> None:
    from app.adapters.drivers import collect_stream_lines

    class Simple:
        def __init__(self, items):
            self.items = items

        def iter_lines(self, decode_unicode=False):
            yield from self.items

    # (1) bytes complete lines without newline terminators
    complete = [line.encode("utf-8") for line in ['data: {"a":1}', "", 'data: {"b":"你好"}', ""]]
    assert collect_stream_lines(Simple(complete)) == ['data: {"a":1}', "", 'data: {"b":"你好"}', ""]

    # (2) one bytes line split inside a multi-byte character across several chunks
    raw = 'data: {"text":"多字节跨包🌍"}'.encode("utf-8")
    cut = raw.index("多".encode("utf-8")) + 1
    split = [raw[:cut], raw[cut : cut + 1], raw[cut + 1 :]]
    assert collect_stream_lines(Simple(split)) == ['data: {"text":"多字节跨包🌍"}']

    # (3) bytes chunks carrying explicit line endings (arbitrary chunked stream)
    blob = "event: x\ndata: {\"text\":\"跨包🌍\"}\n\n".encode("utf-8")
    edge = blob.index("跨".encode("utf-8")) + 1
    assert collect_stream_lines(Simple([blob[:edge], blob[edge:]])) == ["event: x", 'data: {"text":"跨包🌍"}', ""]

    # (4) mixed bytes + str line items keeps SSE blank-line boundaries
    mixed = [b": comment", b"event: message_start", b"", "event: stop", 'data: {"ok":true}', ""]
    assert collect_stream_lines(Simple(mixed)) == [": comment", "event: message_start", "", "event: stop", 'data: {"ok":true}', ""]

    # (5) invalid UTF-8 bytes are not silently replaced
    with pytest.raises(UnicodeDecodeError):
        collect_stream_lines(Simple([b'data: {"text":"\xff\xfe"}']))


@pytest.mark.parametrize("protocol", [OPENAI_CHAT_PROTOCOL, ANTHROPIC_MESSAGES_PROTOCOL], ids=["openai", "anthropic"])
@pytest.mark.parametrize("stream", [True, False], ids=["sse", "json"])
def test_gateway_maps_invalid_utf8_bytes_to_retryable_failure(protocol, stream) -> None:
    if stream:
        bad_lines = [b'data: {"choices":[{"delta":{"content":"\xff"}}]}', b"data: [DONE]"]
        if protocol == ANTHROPIC_MESSAGES_PROTOCOL:
            bad_lines = [b'event: content_block_delta', b'data: {"type":"content_block_delta","index":0,"delta":{"type":"text_delta","text":"\xff"}}']
        response = FakeResponse(lines=bad_lines)
    else:
        class BadJsonResponse(FakeResponse):
            content = b'{"choices":[{"message":{"content":"\xff"}}]}'

            def json(self):
                raise AssertionError("driver must decode raw content bytes as UTF-8, not call response.json()")

        response = BadJsonResponse(payload={})
        if protocol == ANTHROPIC_MESSAGES_PROTOCOL:
            response.content = b'{"type":"message","content":[{"type":"text","text":"\xff"}]}'
    session = FakeSession([response])
    gateway = ChatGateway(session_factory=lambda: session)
    with pytest.raises(ProviderFailure) as exc_info:
        gateway.complete(request_for(protocol, stream=stream))
    assert exc_info.value.code == "provider_response_error" or exc_info.value.code == "non_json_response"
    assert exc_info.value.retryable is True
    assert "ÿ" not in str(exc_info.value)
