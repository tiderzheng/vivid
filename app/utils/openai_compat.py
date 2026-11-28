from __future__ import annotations

import json
from typing import Any
from urllib.parse import urlsplit, urlunsplit


def chat_completions_url(base_url: str) -> str:
    url = (base_url or "").strip()
    if not url:
        return url
    parts = urlsplit(url)
    path = parts.path.rstrip("/")
    if path.endswith("/chat/completions"):
        return urlunsplit((parts.scheme, parts.netloc, path, parts.query, parts.fragment))
    if not path or path == "/":
        path = "/v1/chat/completions"
    elif path.endswith("/v1"):
        path = path + "/chat/completions"
    else:
        return url
    return urlunsplit((parts.scheme, parts.netloc, path, parts.query, parts.fragment))


def chat_response_content(response: Any) -> str:
    iter_lines = getattr(response, "iter_lines", None)
    if callable(iter_lines):
        return chat_stream_content(iter_lines)
    try:
        payload = response.json()
    except ValueError as exc:
        raise ValueError("non-JSON response") from exc
    return chat_payload_content(payload)


def chat_stream_content(iter_lines: Any) -> str:
    pieces: list[str] = []
    raw_lines: list[str] = []
    saw_sse_data = False

    try:
        lines = iter_lines(decode_unicode=True)
    except TypeError:
        lines = iter_lines()

    for raw_line in lines:
        line = _line_text(raw_line).strip()
        if not line or line.startswith(":"):
            continue
        if line.lower().startswith("event:"):
            continue
        if line.startswith("data:"):
            saw_sse_data = True
            data = line[5:].strip()
            if data == "[DONE]":
                break
            if data:
                _append_stream_chunk(pieces, data)
            continue
        raw_lines.append(line)

    text = "".join(pieces).strip()
    if text:
        return text
    if not saw_sse_data and raw_lines:
        try:
            payload = json.loads("\n".join(raw_lines))
        except ValueError as exc:
            raise ValueError("non-JSON response") from exc
        return chat_payload_content(payload)
    raise ValueError("empty streamed response")


def chat_payload_content(payload: object) -> str:
    if not isinstance(payload, dict):
        raise ValueError(f"unexpected response shape: {_payload_snippet(payload)}")
    error = payload.get("error")
    if isinstance(error, dict):
        message = str(error.get("message") or error).strip()
        raise ValueError(f"API error: {message}")
    choices = payload.get("choices")
    if not isinstance(choices, list) or not choices:
        raise ValueError(f"no choices: {_payload_snippet(payload)}")
    first = choices[0]
    if not isinstance(first, dict):
        raise ValueError(f"invalid choices: {_payload_snippet(payload)}")
    message = first.get("message")
    if not isinstance(message, dict):
        raise ValueError(f"no message: {_payload_snippet(payload)}")
    text = _content_text(message.get("content"), preserve=False)
    if not text:
        raise ValueError("empty response")
    return text


def _append_stream_chunk(pieces: list[str], data: str) -> None:
    try:
        payload = json.loads(data)
    except ValueError as exc:
        raise ValueError(f"invalid stream chunk: {data[:300]}") from exc
    if not isinstance(payload, dict):
        return
    error = payload.get("error")
    if isinstance(error, dict):
        message = str(error.get("message") or error).strip()
        raise ValueError(f"stream error: {message}")
    choices = payload.get("choices")
    if not isinstance(choices, list):
        return
    for choice in choices:
        if not isinstance(choice, dict):
            continue
        delta = choice.get("delta")
        if isinstance(delta, dict):
            pieces.append(_content_text(delta.get("content"), preserve=True))
        message = choice.get("message")
        if isinstance(message, dict):
            pieces.append(_content_text(message.get("content"), preserve=True))
        pieces.append(_content_text(choice.get("text"), preserve=True))


def _content_text(content: object, *, preserve: bool) -> str:
    if isinstance(content, list):
        parts: list[str] = []
        for item in content:
            if isinstance(item, dict):
                value = item.get("text") or item.get("content")
            else:
                value = item
            text = str(value or "")
            if not preserve:
                text = text.strip()
            if text:
                parts.append(text)
        separator = "" if preserve else "\n"
        text = separator.join(parts)
        return text if preserve else text.strip()
    text = str(content or "")
    return text if preserve else text.strip()


def _line_text(raw_line: object) -> str:
    if isinstance(raw_line, bytes):
        return raw_line.decode("utf-8", errors="replace")
    return str(raw_line)


def _payload_snippet(payload: object) -> str:
    return str(payload)[:300]
