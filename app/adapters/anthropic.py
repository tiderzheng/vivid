from __future__ import annotations

import json
from dataclasses import dataclass
from typing import Any, Iterable, Mapping, Sequence
from urllib.parse import urlsplit, urlunsplit

import requests

from ..exceptions import VividError
from ..services.api_key_resolver import missing_api_key_message

"""Anthropic Messages protocol adapter used by the DSH ``cnki`` provider.

Implements the request/response subset Vivid needs for text and image input:
``POST <baseURL>/v1/messages`` with ``x-api-key`` + ``anthropic-version``,
top-level ``system``, text/image content blocks, and both JSON and
Server-Sent-Events responses. Only ``type == "text"`` blocks/deltas are
returned; ``thinking`` / ``redacted_thinking`` blocks are always ignored.
Reasoning is always specified explicitly in the request body
(``thinking: {"type": "disabled"}`` or an enabled budget), never left to the
provider default.
"""

ANTHROPIC_MESSAGES_PROTOCOL = "anthropic_messages"
OPENAI_CHAT_PROTOCOL = "openai_chat"
ANTHROPIC_VERSION = "2023-06-01"

REASONING_OFF = "off"
REASONING_HIGH = "high"

# DSH pi-ai maps ``high`` (and clamps ``max``) to a 16384-token thinking budget
# on the budget-based Anthropic path. Output budget sits on top of that value.
HIGH_REASONING_BUDGET_TOKENS = 16384
ANTHROPIC_DEFAULT_OUTPUT_TOKENS = 8192
ANTHROPIC_HIGH_MIN_TIMEOUT_SECONDS = 600.0

_PROTOCOL_ALIASES: dict[str, str] = {
    "": OPENAI_CHAT_PROTOCOL,
    "openai": OPENAI_CHAT_PROTOCOL,
    "openai_chat": OPENAI_CHAT_PROTOCOL,
    "openai-chat": OPENAI_CHAT_PROTOCOL,
    "openai_compatible": OPENAI_CHAT_PROTOCOL,
    "openai-compatible": OPENAI_CHAT_PROTOCOL,
    "chat_completions": OPENAI_CHAT_PROTOCOL,
    "chat-completions": OPENAI_CHAT_PROTOCOL,
    "anthropic": ANTHROPIC_MESSAGES_PROTOCOL,
    "anthropic_messages": ANTHROPIC_MESSAGES_PROTOCOL,
    "anthropic-messages": ANTHROPIC_MESSAGES_PROTOCOL,
    "messages": ANTHROPIC_MESSAGES_PROTOCOL,
}

_REASONING_ALIASES: dict[str, str] = {
    "": REASONING_OFF,
    "off": REASONING_OFF,
    "disabled": REASONING_OFF,
    "disable": REASONING_OFF,
    "none": REASONING_OFF,
    "false": REASONING_OFF,
    "high": REASONING_HIGH,
    # DSH clamps ``max`` to the same high budget on this path.
    "max": REASONING_HIGH,
}


class AnthropicMessagesError(VividError):
    """Base error for the Anthropic Messages adapter."""


class AnthropicConfigurationError(AnthropicMessagesError):
    """Invalid or missing configuration (protocol, reasoning, API key, URL)."""


class AnthropicResponseError(AnthropicMessagesError):
    """The provider returned an error event or an unusable response payload."""


def normalize_protocol(value: str | None) -> str:
    """Return the canonical protocol name; unknown values raise ValueError."""
    text = str(value or "").strip().lower()
    if text in _PROTOCOL_ALIASES:
        return _PROTOCOL_ALIASES[text]
    raise ValueError(
        f"Unsupported provider protocol: {value!r} (expected one of: "
        f"{OPENAI_CHAT_PROTOCOL}, {ANTHROPIC_MESSAGES_PROTOCOL})"
    )


def try_normalize_protocol(value: str | None, *, default: str = OPENAI_CHAT_PROTOCOL) -> str:
    """Normalize a stored protocol value, keeping unknown strings for a later clear error."""
    text = str(value or "").strip().lower()
    if not text:
        return default
    return _PROTOCOL_ALIASES.get(text, text)


def is_anthropic_protocol(value: str | None) -> bool:
    try:
        return normalize_protocol(value) == ANTHROPIC_MESSAGES_PROTOCOL
    except ValueError:
        return False


def normalize_reasoning(value: str | None) -> str:
    """Return ``off`` or ``high``; unknown reasoning levels raise ValueError."""
    text = str(value or "").strip().lower()
    if text in _REASONING_ALIASES:
        return _REASONING_ALIASES[text]
    raise ValueError(
        f"Unsupported reasoning level: {value!r} (expected 'off' or 'high'; 'max' maps to 'high')"
    )


def reasoning_budget_tokens(reasoning: str | None) -> int:
    """Thinking budget in tokens; 0 when reasoning is disabled."""
    return HIGH_REASONING_BUDGET_TOKENS if normalize_reasoning(reasoning) == REASONING_HIGH else 0


def anthropic_max_tokens(reasoning: str | None, *, output_tokens: int = ANTHROPIC_DEFAULT_OUTPUT_TOKENS) -> int:
    """Max output tokens leaving room above the thinking budget."""
    output_budget = max(1, int(output_tokens))
    return output_budget + reasoning_budget_tokens(reasoning)


def anthropic_effective_timeout(reasoning: str | None, timeout: float | int) -> float | int:
    """Ensure timeouts are generous enough when extended thinking is enabled."""
    if normalize_reasoning(reasoning) == REASONING_HIGH:
        return max(timeout, ANTHROPIC_HIGH_MIN_TIMEOUT_SECONDS)
    return timeout


def anthropic_messages_url(base_url: str) -> str:
    """Build the Messages endpoint URL from a provider base URL.

    ``https://coder.cnki.net/KCoder-Claude`` -> ``https://coder.cnki.net/KCoder-Claude/v1/messages``
    (preserving any base path), a bare host gets ``/v1/messages``, and an
    existing ``/v1/messages`` URL is returned unchanged.
    """
    url = (base_url or "").strip()
    if not url:
        return ""
    parts = urlsplit(url)
    path = parts.path.rstrip("/")
    if path.endswith("/v1/messages"):
        return urlunsplit((parts.scheme, parts.netloc, path, parts.query, parts.fragment))
    if not path or path == "/":
        path = "/v1/messages"
    elif path.endswith("/v1"):
        path = path + "/messages"
    else:
        path = path + "/v1/messages"
    return urlunsplit((parts.scheme, parts.netloc, path, parts.query, parts.fragment))


def build_anthropic_headers(
    api_key: str | None, *, anthropic_version: str = ANTHROPIC_VERSION
) -> dict[str, str]:
    headers = {
        "Content-Type": "application/json",
        "anthropic-version": anthropic_version or ANTHROPIC_VERSION,
    }
    if api_key:
        headers["x-api-key"] = api_key
    return headers


def text_block(text: str) -> dict[str, Any]:
    return {"type": "text", "text": str(text)}


def parse_image_source(image: str, media_type: str | None = None) -> tuple[str, str]:
    """Accept raw base64 or a ``data:image/...;base64,`` URL; return (media_type, base64)."""
    value = str(image or "").strip()
    if not value:
        raise ValueError("image data is empty")
    if value.startswith("data:"):
        header, separator, payload = value.partition(",")
        if not separator:
            raise ValueError("invalid image data URL")
        meta = header[len("data:") :]
        parts = meta.split(";")
        mime = (parts[0] or media_type or "image/png").strip().lower()
        if "base64" not in [part.strip().lower() for part in parts[1:]]:
            raise ValueError("image data URL must be base64 encoded")
        return mime, payload.strip()
    return (media_type or "image/png").strip().lower(), value


def anthropic_image_block(image: str, media_type: str | None = None) -> dict[str, Any]:
    mime, data = parse_image_source(image, media_type)
    return {"type": "image", "source": {"type": "base64", "media_type": mime, "data": data}}


def _system_text(system: Any) -> str:
    if system is None:
        return ""
    if isinstance(system, str):
        return system
    if isinstance(system, (list, tuple)):
        parts: list[str] = []
        for item in system:
            if isinstance(item, Mapping) and item.get("type") == "text":
                parts.append(str(item.get("text") or ""))
            elif isinstance(item, str):
                parts.append(item)
        return "\n\n".join(part for part in parts if part)
    return str(system)


def _normalize_content(content: Any) -> list[dict[str, Any]]:
    if isinstance(content, str):
        return [text_block(content)]
    if isinstance(content, (list, tuple)):
        blocks: list[dict[str, Any]] = []
        for item in content:
            if isinstance(item, Mapping):
                blocks.append(dict(item))
            elif isinstance(item, str):
                blocks.append(text_block(item))
            else:
                raise ValueError("unsupported message content item")
        return blocks
    raise ValueError("message content must be a string or a list of content blocks")


def build_anthropic_payload(
    *,
    model: str,
    system: Any = None,
    messages: Sequence[Mapping[str, Any]],
    max_tokens: int,
    temperature: float | None = None,
    reasoning: str | None = REASONING_OFF,
    stream: bool = True,
) -> dict[str, Any]:
    """Build an Anthropic Messages request body.

    ``thinking`` is always explicit so the provider default (the CNKI gateway
    thinks by default) can never leak reasoning text into callers.
    """
    level = normalize_reasoning(reasoning)
    if not str(model or "").strip():
        raise ValueError("anthropic model must be a non-empty string")
    if not isinstance(max_tokens, int) or isinstance(max_tokens, bool) or max_tokens < 1:
        raise ValueError("max_tokens must be a positive integer")
    if level == REASONING_HIGH and max_tokens <= HIGH_REASONING_BUDGET_TOKENS:
        raise ValueError(
            f"max_tokens ({max_tokens}) must be greater than the thinking budget "
            f"({HIGH_REASONING_BUDGET_TOKENS}) when reasoning='high'"
        )

    system_parts: list[str] = []
    explicit_system = _system_text(system)
    if explicit_system.strip():
        system_parts.append(explicit_system)
    converted_messages: list[dict[str, Any]] = []
    for message in messages or []:
        if not isinstance(message, Mapping):
            raise ValueError("each Anthropic message must be an object")
        role = str(message.get("role") or "").strip()
        content = message.get("content")
        if role == "system":
            system_parts.append(_system_text(content))
            continue
        if role not in {"user", "assistant"}:
            raise ValueError(f"unsupported Anthropic message role: {role!r}")
        converted_messages.append({"role": role, "content": _normalize_content(content)})
    if not converted_messages:
        raise ValueError("Anthropic request requires at least one user or assistant message")

    payload: dict[str, Any] = {
        "model": str(model).strip(),
        "max_tokens": int(max_tokens),
        "messages": converted_messages,
    }
    if system_parts:
        payload["system"] = "\n\n".join(part for part in system_parts if part)
    if level == REASONING_HIGH:
        payload["thinking"] = {"type": "enabled", "budget_tokens": HIGH_REASONING_BUDGET_TOKENS}
    else:
        payload["thinking"] = {"type": "disabled"}
    # Extended thinking only supports the default temperature; omit it when enabled.
    if temperature is not None and level != REASONING_HIGH:
        payload["temperature"] = temperature
    if stream:
        payload["stream"] = True
    return payload


def _payload_snippet(payload: Any) -> str:
    return str(payload)[:300]


def extract_anthropic_text(payload: Any, *, allow_empty: bool = False) -> str:
    """Return only text blocks from a non-streaming Anthropic response object.

    With ``allow_empty=True`` a structurally valid response that contains no
    text blocks (empty ``content``, thinking-only content, or blank text) is a
    successful empty result (``""``) instead of an error. Malformed payloads
    (non-object, missing/non-list ``content``, error objects) still raise.
    The default ``False`` keeps summary/calibration empty responses as errors.
    """
    if not isinstance(payload, Mapping):
        raise ValueError(f"unexpected response shape: {_payload_snippet(payload)}")
    if payload.get("type") == "error" or isinstance(payload.get("error"), Mapping):
        error = payload.get("error")
        message = str(error.get("message") or error).strip() if isinstance(error, Mapping) else str(error)
        raise AnthropicResponseError(f"API error: {message[:300]}")
    content = payload.get("content")
    if not isinstance(content, list):
        raise ValueError(f"no content blocks: {_payload_snippet(payload)}")
    pieces: list[str] = []
    for block in content:
        if not isinstance(block, Mapping):
            continue
        if block.get("type") != "text":
            continue  # ignores thinking, redacted_thinking, tool_use, ...
        text = block.get("text")
        if isinstance(text, str) and text:
            pieces.append(text)
    text = "".join(pieces).strip()
    if not text:
        if allow_empty:
            return ""
        raise ValueError("empty response: no text content blocks")
    return text


def _line_text(raw_line: Any) -> str:
    if isinstance(raw_line, bytes):
        return raw_line.decode("utf-8", errors="replace")
    return str(raw_line)


def _iter_sse_data(iter_lines: Any) -> Iterable[str]:
    """Yield SSE data payloads; supports standard framing and bare data lines."""
    try:
        lines = iter_lines(decode_unicode=True)
    except TypeError:
        lines = iter_lines()
    pending: list[str] = []
    for raw_line in lines:
        line = _line_text(raw_line)
        stripped = line.strip()
        if not stripped:
            if pending:
                yield "\n".join(pending)
                pending = []
            continue
        if stripped.startswith(":"):
            continue
        if stripped.lower().startswith("event:"):
            continue
        if stripped.startswith("data:"):
            data = stripped[5:].strip()
            if not data:
                continue
            if pending:
                pending.append(data)
                continue
            try:
                json.loads(data)
            except ValueError:
                pending = [data]
                continue
            yield data
            continue
        # Non-SSE line (for gateways that ignore stream=True and return plain JSON).
        yield "\x00RAW\x00" + stripped
    if pending:
        yield "\n".join(pending)


def anthropic_stream_text(iter_lines: Any, *, allow_empty: bool = False) -> str:
    """Parse Anthropic SSE events; only text block deltas become output text.

    ``allow_empty=True`` (used by OCR) treats a protocol-valid stream with no
    text content (e.g. only thinking blocks, or a message_start/message_stop
    skeleton, or an empty 200 body) as ``""``. Malformed JSON/SSE, invalid
    event objects and error events still raise regardless of this flag.
    """
    pieces: list[str] = []
    block_types: dict[int, str] = {}
    raw_lines: list[str] = []
    saw_sse_data = False

    def consume(data: str) -> None:
        nonlocal saw_sse_data
        saw_sse_data = True
        if data.strip() == "[DONE]":
            return
        try:
            event = json.loads(data)
        except ValueError as exc:
            raise ValueError(f"invalid stream chunk: {data[:300]}") from exc
        if not isinstance(event, Mapping):
            raise ValueError(f"invalid stream event: {data[:300]}")
        event_type = str(event.get("type") or "")
        if not event_type.strip():
            raise ValueError(f"invalid stream event: missing type in {data[:300]}")
        if event_type == "error" or isinstance(event.get("error"), Mapping):
            error = event.get("error")
            message = str(error.get("message") or error).strip() if isinstance(error, Mapping) else str(error)
            raise AnthropicResponseError(f"stream error: {message[:300]}")
        if event_type == "content_block_start":
            index = event.get("index")
            block = event.get("content_block")
            if isinstance(block, Mapping):
                block_type = str(block.get("type") or "")
                if isinstance(index, int) and not isinstance(index, bool):
                    block_types[index] = block_type
                if block_type == "text":
                    text = block.get("text")
                    if isinstance(text, str) and text:
                        pieces.append(text)
            return
        if event_type == "content_block_delta":
            index = event.get("index")
            delta = event.get("delta")
            if not isinstance(delta, Mapping):
                return
            delta_type = str(delta.get("type") or "")
            block_type = block_types.get(index) if isinstance(index, int) and not isinstance(index, bool) else None
            if block_type in {"thinking", "redacted_thinking"}:
                return
            if delta_type in {"thinking_delta", "signature_delta"} or "thinking" in delta:
                return
            if delta_type == "text_delta" or (not delta_type and block_type == "text"):
                text = delta.get("text")
                if isinstance(text, str) and text:
                    pieces.append(text)
            return
        # message_start / content_block_stop / message_delta / message_stop / ping: no visible text.

    for data in _iter_sse_data(iter_lines):
        if data.startswith("\x00RAW\x00"):
            raw_lines.append(data[len("\x00RAW\x00") :])
            continue
        consume(data)

    text = "".join(pieces).strip()
    if text:
        return text
    if not saw_sse_data and raw_lines:
        try:
            payload = json.loads("\n".join(raw_lines))
        except ValueError as exc:
            raise ValueError("non-JSON response") from exc
        return extract_anthropic_text(payload, allow_empty=allow_empty)
    if allow_empty:
        return ""
    raise ValueError("empty streamed response: no text content")


def anthropic_response_text(response: Any, *, allow_empty: bool = False) -> str:
    iter_lines = getattr(response, "iter_lines", None)
    if callable(iter_lines):
        return anthropic_stream_text(iter_lines, allow_empty=allow_empty)
    try:
        payload = response.json()
    except ValueError as exc:
        raise ValueError("non-JSON response") from exc
    return extract_anthropic_text(payload, allow_empty=allow_empty)


def post_anthropic_message(
    *,
    base_url: str | None = None,
    url: str | None = None,
    api_key: str | None,
    model: str,
    system: Any = None,
    messages: Sequence[Mapping[str, Any]],
    max_tokens: int | None = None,
    temperature: float | None = None,
    reasoning: str | None = REASONING_OFF,
    timeout: float | int = 60.0,
    stream: bool = True,
    session: Any | None = None,
    anthropic_version: str = ANTHROPIC_VERSION,
    api_key_env: str | None = None,
    allow_empty: bool = False,
) -> str:
    """POST one Anthropic Messages request and return only its text content."""
    key = (api_key or "").strip()
    if not key:
        raise AnthropicConfigurationError(missing_api_key_message(api_key_env or "CNKI_API_KEY"))
    level = normalize_reasoning(reasoning)
    resolved_max_tokens = anthropic_max_tokens(level) if max_tokens is None else max_tokens
    payload = build_anthropic_payload(
        model=model,
        system=system,
        messages=messages,
        max_tokens=resolved_max_tokens,
        temperature=temperature,
        reasoning=level,
        stream=stream,
    )
    target_url = url or anthropic_messages_url(base_url or "")
    if not target_url:
        raise AnthropicConfigurationError("Anthropic Messages base URL is not configured.")
    headers = build_anthropic_headers(key, anthropic_version=anthropic_version)
    post = session.post if session is not None else requests.post
    response = None
    try:
        response = post(
            target_url,
            headers=headers,
            json=payload,
            timeout=timeout,
            stream=stream,
        )
        response.raise_for_status()
        return anthropic_response_text(response, allow_empty=allow_empty)
    finally:
        close = getattr(response, "close", None) if response is not None else None
        if callable(close):
            close()


@dataclass(slots=True)
class AnthropicMessagesClient:
    """Small stateful wrapper (keeps a requests.Session) around post_anthropic_message."""

    base_url: str
    api_key: str | None
    model: str
    timeout: float = 60.0
    anthropic_version: str = ANTHROPIC_VERSION
    reasoning: str | None = REASONING_OFF
    api_key_env: str | None = None
    session: Any | None = None

    def __post_init__(self) -> None:
        self.base_url = (self.base_url or "").rstrip("/")
        self.reasoning = normalize_reasoning(self.reasoning)
        if self.session is None:
            self.session = requests.Session()

    def messages_url(self) -> str:
        return anthropic_messages_url(self.base_url)

    def headers(self) -> dict[str, str]:
        return build_anthropic_headers(self.api_key, anthropic_version=self.anthropic_version)

    def create_message(
        self,
        *,
        system: Any = None,
        messages: Sequence[Mapping[str, Any]],
        max_tokens: int | None = None,
        temperature: float | None = None,
        stream: bool = True,
        timeout: float | int | None = None,
        reasoning: str | None = None,
        allow_empty: bool = False,
    ) -> str:
        level = normalize_reasoning(self.reasoning if reasoning is None else reasoning)
        resolved_max_tokens = (
            anthropic_max_tokens(level) if max_tokens is None else max_tokens
        )
        return post_anthropic_message(
            base_url=self.base_url,
            api_key=self.api_key,
            model=self.model,
            system=system,
            messages=messages,
            max_tokens=resolved_max_tokens,
            temperature=temperature,
            reasoning=level,
            timeout=self.timeout if timeout is None else timeout,
            stream=stream,
            session=self.session,
            anthropic_version=self.anthropic_version,
            api_key_env=self.api_key_env,
            allow_empty=allow_empty,
        )
