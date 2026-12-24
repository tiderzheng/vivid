from __future__ import annotations

import json
import re
from typing import Any, Mapping

from ...exceptions import VividError
from ..anthropic import (
    ANTHROPIC_MESSAGES_PROTOCOL,
    ANTHROPIC_VERSION,
    OPENAI_CHAT_PROTOCOL,
    normalize_protocol,
)

"""Shared primitives for the two ChatGateway protocol drivers.

The gateway is the only place that dispatches on protocol; the drivers never
look at provider ids.  Everything here is provider-agnostic.
"""

_MAX_MESSAGE_CHARS = 300

_SECRET_PATTERNS: tuple[re.Pattern[str], ...] = (
    re.compile(r"(?i)bearer\s+[A-Za-z0-9._\-]+"),
    re.compile(r"sk-[A-Za-z0-9_\-]{3,}"),
    re.compile(r"(?i)(api[_-]?key|access[_-]?token|token|authorization|secret)\s*[:=]\s*[^\s,;&\"']+"),
)
_URL_QUERY_PATTERN = re.compile(r"(https?://[^\s?]+)\?[^\s]*")
_URL_USERINFO_PATTERN = re.compile(r"(https?://)[^/@\s]+@")

IMAGE_MEDIA_TYPES: frozenset[str] = frozenset({"image/png", "image/jpeg", "image/webp", "image/gif"})
_FORBIDDEN_HEADER_NAMES: frozenset[str] = frozenset(
    {
        "authorization",
        "x-api-key",
        "anthropic-version",
        "content-type",
        "content-length",
        "host",
        "cookie",
        "set-cookie",
        "proxy-authorization",
        "transfer-encoding",
        "connection",
    }
)


class ProviderFailure(VividError):
    """Unified, sanitized failure for both protocols (contract §3.5)."""

    def __init__(
        self,
        message: str,
        *,
        code: str = "provider_error",
        retryable: bool = False,
        http_status: int | None = None,
        protocol: str | None = None,
        provider_id: str | None = None,
        model_ref: str | None = None,
        subtype: str | None = None,
        details: Mapping[str, Any] | None = None,
        secrets: tuple[str | None, ...] = (),
        error_class: str | None = None,
    ) -> None:
        cleaned = sanitize_message(message, secrets=secrets)
        super().__init__(cleaned)
        self.code = str(code or "provider_error")
        self.retryable = bool(retryable)
        self.http_status = int(http_status) if http_status is not None else None
        self.protocol = protocol
        self.provider_id = provider_id
        self.model_ref = model_ref
        self.subtype = subtype
        self.details: dict[str, Any] = dict(details) if isinstance(details, Mapping) else {}
        self.message = cleaned
        self.error_class = error_class or "ProviderFailure"

    def to_record(self) -> dict[str, Any]:
        return provider_failure_to_record(self)


def sanitize_message(text: Any, *, secrets: tuple[str | None, ...] = ()) -> str:
    """Redact credentials and bound error text to a safe length (contract §3.5)."""
    value = str(text or "")
    for secret in secrets:
        if secret and len(secret) >= 3:
            value = value.replace(str(secret), "***")
    for pattern in _SECRET_PATTERNS:
        value = pattern.sub("***", value)
    value = _URL_QUERY_PATTERN.sub(r"\1?***", value)
    value = _URL_USERINFO_PATTERN.sub(r"\1***@", value)
    value = " ".join(value.split())
    if len(value) > _MAX_MESSAGE_CHARS:
        value = value[: _MAX_MESSAGE_CHARS - 1] + "…"
    return value


def provider_failure_to_record(failure: ProviderFailure) -> dict[str, Any]:
    """Secret-free record shape for provider_attempts/events (contract §8.4)."""
    record: dict[str, Any] = {
        "error_type": failure.code,
        "retryable": bool(failure.retryable),
        "message": failure.message,
    }
    if failure.http_status is not None:
        record["http_status"] = int(failure.http_status)
    if failure.protocol:
        record["protocol"] = failure.protocol
    if failure.model_ref:
        record["model_ref"] = failure.model_ref
    record["error_class"] = failure.error_class or "ProviderFailure"
    return record


# --------------------------------------------------------------------------- model accessors
# ChatGateway accepts both the W1 ``ResolvedCandidate`` shape (``api`` /
# ``credential.value`` / ``reasoning_wire``) and the contract-named
# ``ResolvedModel`` duck type (``protocol`` / ``api_key`` / ``reasoning``).
def model_attr(model: Any, name: str, default: Any = None) -> Any:
    if model is None:
        return default
    if isinstance(model, Mapping):
        return model.get(name, default)
    return getattr(model, name, default)


def resolve_protocol(model: Any) -> str:
    raw = model_attr(model, "protocol")
    if raw is None:
        raw = model_attr(model, "api")
    if raw is None:
        raw = ""
    return normalize_protocol(str(raw))


def model_is_legacy(model: Any) -> bool:
    legacy = model_attr(model, "legacy")
    if isinstance(legacy, bool):
        return legacy
    declared = model_attr(model, "declared")
    if isinstance(declared, bool):
        return not declared
    context_window = model_attr(model, "context_window")
    if context_window is not None:
        return False
    return True


def config_error_code(model: Any) -> str:
    return "provider_error" if model_is_legacy(model) else "configuration_error"


def model_provider_id(model: Any) -> str | None:
    value = model_attr(model, "provider_id")
    return str(value) if value else None


def model_ref_of(model: Any) -> str | None:
    value = model_attr(model, "model_ref")
    if value:
        return str(value)
    provider_id = model_provider_id(model)
    model_id = model_wire_model(model)
    if provider_id and model_id:
        return f"{provider_id}/{model_id}"
    return model_id or None


def model_wire_model(model: Any) -> str:
    for name in ("wire_model", "model_id", "model"):
        value = model_attr(model, name)
        if value:
            return str(value)
    return ""


def model_base_url(model: Any) -> str:
    return str(model_attr(model, "base_url", "") or "").strip()


def model_api_path(model: Any) -> str | None:
    value = model_attr(model, "api_path")
    if value is None:
        return None
    text = str(value).strip()
    return text or None


def model_api_key(model: Any) -> str:
    direct = model_attr(model, "api_key")
    if isinstance(direct, str) and direct.strip():
        return direct.strip()
    credential = model_attr(model, "credential")
    if credential is not None:
        value = model_attr(credential, "value")
        if isinstance(value, str) and value.strip():
            return value.strip()
    return ""


def model_api_key_env(model: Any) -> str | None:
    value = model_attr(model, "api_key_env")
    if value:
        return str(value)
    credential = model_attr(model, "credential")
    if credential is not None:
        env_name = model_attr(credential, "env_name")
        if env_name:
            return str(env_name)
    return None


def model_credential_error(model: Any) -> str | None:
    credential = model_attr(model, "credential")
    if credential is not None:
        error = model_attr(credential, "error")
        if error:
            return str(error)
    return None


def model_headers(model: Any) -> dict[str, str]:
    raw = model_attr(model, "headers")
    headers: dict[str, str] = {}
    if isinstance(raw, Mapping):
        for key, value in raw.items():
            headers[str(key)] = str(value)
    return headers


def compat_value(model: Any, name: str, default: Any = None) -> Any:
    compat = model_attr(model, "compat")
    if compat is None:
        return default
    if isinstance(compat, Mapping):
        return compat.get(name, default)
    value = getattr(compat, name, None)
    if value is None and name == "anthropic_version":
        return default if default is not None else ANTHROPIC_VERSION
    return default if value is None else value


def reasoning_attr(reasoning: Any, name: str, default: Any = None) -> Any:
    if reasoning is None:
        return default
    if isinstance(reasoning, Mapping):
        return reasoning.get(name, default)
    return getattr(reasoning, name, default)


def apply_extra_headers(headers: dict[str, str], model: Any) -> dict[str, str]:
    """Attach validated, non-sensitive provider headers without overriding auth."""
    for key, value in model_headers(model).items():
        if key.strip().lower() in _FORBIDDEN_HEADER_NAMES:
            continue
        if "\r" in value or "\n" in value:
            continue
        headers[key] = value
    return headers


def make_failure(
    model: Any,
    message: str,
    *,
    code: str,
    retryable: bool,
    http_status: int | None = None,
    subtype: str | None = None,
    details: Mapping[str, Any] | None = None,
    protocol: str | None = None,
    secrets: tuple[str | None, ...] = (),
    error_class: str | None = None,
) -> ProviderFailure:
    key = model_api_key(model)
    return ProviderFailure(
        message,
        code=code,
        retryable=retryable,
        http_status=http_status,
        protocol=protocol,
        provider_id=model_provider_id(model),
        model_ref=model_ref_of(model),
        subtype=subtype,
        details=details,
        secrets=(*secrets, key) if key else secrets,
        error_class=error_class,
    )


def config_failure(model: Any, message: str, *, protocol: str | None = None, code: str | None = None) -> ProviderFailure:
    return make_failure(
        model,
        message,
        code=code or config_error_code(model),
        retryable=False,
        protocol=protocol,
    )


# --------------------------------------------------------------------------- images
def normalize_image(image: Any) -> tuple[str, str]:
    """Return ``(media_type, base64)`` for ImageInput/mapping/string inputs."""
    if image is None:
        raise ValueError("image input is empty")
    media_type: str | None = None
    data: Any = None
    if isinstance(image, Mapping):
        media_type = image.get("media_type")
        data = image.get("data_base64", image.get("data"))
    elif isinstance(image, (tuple, list)) and len(image) == 2:
        media_type, data = image[0], image[1]
    else:
        direct_type = getattr(image, "media_type", None)
        direct_data = getattr(image, "data_base64", None)
        if direct_data is not None or direct_type is not None:
            media_type, data = direct_type, direct_data
        elif isinstance(image, str):
            data = image
        else:
            raise ValueError("unsupported image input")
    value = str(data or "").strip()
    if not value:
        raise ValueError("image data is empty")
    mime = str(media_type or "image/png").strip().lower() or "image/png"
    if value.startswith("data:"):
        header, separator, payload = value.partition(",")
        if not separator:
            raise ValueError("invalid image data URL")
        meta = header[len("data:") :]
        parts = meta.split(";")
        url_mime = (parts[0] or "").strip().lower()
        if "base64" not in [part.strip().lower() for part in parts[1:]]:
            raise ValueError("image data URL must be base64 encoded")
        if url_mime:
            mime = url_mime
        value = payload.strip()
        if not value:
            raise ValueError("image data is empty")
    if mime not in IMAGE_MEDIA_TYPES:
        raise ValueError(f"unsupported image media type: {mime}")
    return mime, value


# --------------------------------------------------------------------------- streaming helpers
def force_utf8_response(response: Any) -> None:
    """Pin a requests-like response to UTF-8 before reading text.

    ``requests`` falls back to ISO-8859-1 for ``text/*`` responses without a
    charset (SSE gateways commonly send ``Content-Type: text/event-stream`` with
    no charset) and honours a wrong declared charset. Setting ``encoding``
    before ``iter_lines``/``text`` makes the incremental decoder use UTF-8 for
    the actual wire bytes.  Test doubles without an ``encoding`` attribute are
    left untouched.
    """
    if hasattr(response, "encoding"):
        try:
            response.encoding = "utf-8"
        except Exception:  # noqa: BLE001 - read-only doubles are fine as-is
            pass


def response_json_payload(response: Any) -> Any:
    """Decode a JSON response body as strict UTF-8, ignoring header charset.

    Real ``requests.Response`` objects carry raw ``content`` bytes; decoding
    those directly avoids ``response.json()`` -> ``response.text`` picking
    ISO-8859-1 or a wrong declared charset.  Doubles that only expose
    ``.json()`` (or an empty ``content``) keep the legacy path.
    """
    content = getattr(response, "content", None)
    if isinstance(content, (bytes, bytearray)) and content:
        text = bytes(content).decode("utf-8", errors="strict")
        return json.loads(text)
    return response.json()


def collect_stream_lines(response: Any) -> list[str]:
    """Materialize a line or chunk based ``iter_lines`` into complete lines.

    Real ``requests.Response.iter_lines`` yields complete lines without line
    endings; test doubles sometimes yield arbitrary byte/str chunks.  Both are
    accepted, including a stream that ends without a trailing newline.

    UTF-8 handling:
      * requests-like responses are pinned to UTF-8 *before* iterating so the
        library's incremental decoder ignores a missing/wrong ``charset``;
      * bytes pieces are buffered and decoded with strict UTF-8, keeping a
        multi-byte character that is split across packets intact;
      * decoding errors raise ``UnicodeDecodeError`` (mapped by drivers to a
        retryable invalid-response failure), never silent mojibake.
    """
    iter_lines = getattr(response, "iter_lines", None)
    if not callable(iter_lines):
        return []
    force_utf8_response(response)
    try:
        iterator = iter_lines(decode_unicode=True)
    except TypeError:
        iterator = iter_lines()

    raw_items: list[Any] = list(iterator)
    if not raw_items:
        return []

    lines: list[str] = []
    text_pieces: list[str] = []
    bytes_pieces: list[bytes] = []

    def flush_text() -> None:
        nonlocal text_pieces
        if not text_pieces:
            return
        if any(("\n" in piece or "\r" in piece) for piece in text_pieces):
            lines.extend("".join(text_pieces).splitlines())
        else:
            # Pieces are complete line items (possibly empty blank lines that terminate
            # SSE events): split on "\n" rather than splitlines() so a trailing blank
            # line at a bytes/str group boundary is preserved.
            lines.extend("\n".join(text_pieces).split("\n"))
        text_pieces = []

    def flush_bytes() -> None:
        nonlocal bytes_pieces
        if not bytes_pieces:
            return
        if any((b"\n" in piece or b"\r" in piece) for piece in bytes_pieces):
            text = b"".join(bytes_pieces).decode("utf-8", errors="strict")
            lines.extend(text.splitlines())
            bytes_pieces = []
            return
        # No explicit line terminators: complete lines from a bytes line-iterator
        # usually decode individually; if any piece fails, a multi-byte character
        # was split across packets, so decode the concatenated bytes instead.
        try:
            decoded_pieces = [piece.decode("utf-8", errors="strict") for piece in bytes_pieces]
        except UnicodeDecodeError:
            decoded_pieces = None
        if decoded_pieces is not None:
            # Keep empty blank-line entries (SSE event separators) from trailing/leading b"".
            lines.extend("\n".join(decoded_pieces).split("\n"))
        else:
            blob = b"".join(bytes_pieces)
            text = blob.decode("utf-8", errors="strict")
            lines.extend(text.splitlines() if ("\n" in text or "\r" in text) else [text])
        bytes_pieces = []

    for raw in raw_items:
        if isinstance(raw, (bytes, bytearray)):
            flush_text()
            bytes_pieces.append(bytes(raw))
        else:
            flush_bytes()
            text_pieces.append(str(raw))
    flush_bytes()
    flush_text()
    return lines


def normalize_usage(raw: Any) -> dict[str, int] | None:
    if not isinstance(raw, Mapping):
        return None
    usage: dict[str, int] = {}
    input_tokens = raw.get("input_tokens", raw.get("prompt_tokens"))
    output_tokens = raw.get("output_tokens", raw.get("completion_tokens"))
    total_tokens = raw.get("total_tokens")
    if isinstance(input_tokens, int) and not isinstance(input_tokens, bool):
        usage["input_tokens"] = input_tokens
    if isinstance(output_tokens, int) and not isinstance(output_tokens, bool):
        usage["output_tokens"] = output_tokens
    if isinstance(total_tokens, int) and not isinstance(total_tokens, bool):
        usage["total_tokens"] = total_tokens
    return usage or None


def merge_usage(current: dict[str, int] | None, update: dict[str, int] | None) -> dict[str, int] | None:
    if not update:
        return current
    merged = dict(current or {})
    merged.update(update)
    return merged


# Imported at the bottom so the shared definitions above are available while
# the driver modules import them from this package.
from .anthropic_messages import AnthropicMessagesDriver  # noqa: E402
from .openai_chat import OpenAIChatDriver  # noqa: E402

__all__ = [
    "ANTHROPIC_MESSAGES_PROTOCOL",
    "OPENAI_CHAT_PROTOCOL",
    "ProviderFailure",
    "OpenAIChatDriver",
    "AnthropicMessagesDriver",
    "provider_failure_to_record",
    "force_utf8_response",
    "response_json_payload",
    "sanitize_message",
    "normalize_image",
    "collect_stream_lines",
]
