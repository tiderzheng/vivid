from __future__ import annotations

import json
from typing import Any, Mapping

from ...utils.openai_compat import chat_completions_url
from . import (
    OPENAI_CHAT_PROTOCOL,
    ProviderFailure,
    apply_extra_headers,
    collect_stream_lines,
    compat_value,
    config_failure,
    make_failure,
    merge_usage,
    model_api_key,
    model_api_key_env,
    model_api_path,
    model_base_url,
    model_credential_error,
    model_headers,
    model_is_legacy,
    model_wire_model,
    normalize_image,
    normalize_usage,
    reasoning_attr,
    response_json_payload,
)

"""OpenAI-compatible chat-completions protocol driver.

Provider-agnostic: only the wire protocol is implemented here.  It never
branches on a provider id or host name.
"""

_WIRE_KEYS = ("reasoning_effort", "thinking")
# Only these OpenAI content-part types are visible model text. Everything else
# (reasoning_content / reasoning_text / reasoning_summary / thinking / redacted_thinking /
# refusals / images / unknown future types) is ignored by whitelist: a new reasoning-ish
# vendor type name can never leak into OCR or summary text just because it is absent
# from a blacklist.
_VISIBLE_PART_TYPES = frozenset({"text", "output_text"})
# Blocks carrying any of these fields are never visible text even when their type is
# missing or looks like a legacy text part.
_HIDDEN_PART_FIELDS = frozenset(
    {
        "thinking",
        "reasoning",
        "reasoning_content",
        "reasoning_text",
        "reasoning_summary",
        "reasoning_details",
        "redacted_thinking",
        "signature",
    }
)
_MAX_SNIPPET = 300


def _is_hidden_part(item: Mapping[str, Any]) -> bool:
    """True when an OpenAI content part must never be treated as visible text."""
    for key in item:
        if not isinstance(key, str):
            continue
        lowered = key.strip().lower()
        if lowered in _HIDDEN_PART_FIELDS or lowered.startswith("reasoning") or lowered.startswith("thinking"):
            return True
    part_type = item.get("type")
    if part_type is None:
        # Legacy bare {"text": "..."} / {"content": "..."} blocks without a type are visible
        # only because no hidden field/type marker is present (checked above).
        return False
    if not isinstance(part_type, str):
        return True
    normalized = part_type.strip().lower()
    if normalized.startswith("reasoning") or normalized.startswith("thinking"):
        return True
    return normalized not in _VISIBLE_PART_TYPES


def _snippet(value: Any) -> str:
    return str(value)[:_MAX_SNIPPET]


def _is_mapping(value: Any) -> bool:
    return isinstance(value, Mapping)


class OpenAIChatDriver:
    protocol = OPENAI_CHAT_PROTOCOL

    # ------------------------------------------------------------------ request
    def build_url(self, model: Any) -> str:
        base = model_base_url(model)
        path = model_api_path(model)
        if path and (path.startswith("http://") or path.startswith("https://")):
            return path
        try:
            if path:
                if not base:
                    raise ValueError("OpenAI-compatible base URL is not configured.")
                return chat_completions_url(base.rstrip("/") + "/" + path.lstrip("/"))
            if not base:
                raise ValueError("OpenAI-compatible base URL is not configured.")
            return chat_completions_url(base)
        except ValueError as exc:
            raise config_failure(model, str(exc), protocol=self.protocol) from exc

    def build_headers(self, model: Any) -> dict[str, str]:
        headers: dict[str, str] = {"Content-Type": "application/json"}
        key = model_api_key(model)
        if key:
            headers["Authorization"] = f"Bearer {key}"
        apply_extra_headers(headers, model)
        # Fixed headers can never be overridden by provider extras.
        headers["Content-Type"] = "application/json"
        if key:
            headers["Authorization"] = f"Bearer {key}"
        if not key:
            self._raise_if_key_required(model)
        return headers

    def _raise_if_key_required(self, model: Any) -> None:
        """OpenAI providers may be local/no-auth; legacy never required a key.

        Declared providers that reference an env credential are mandatory; a
        legacy/provider-without-key request keeps the baseline behavior of
        simply omitting the Authorization header (local OpenAI-compatible
        servers commonly run without authentication).
        """
        if model_is_legacy(model):
            return
        env_name = model_api_key_env(model)
        credential_error = model_credential_error(model)
        if not env_name and not credential_error:
            return
        message = credential_error or f"API key is not configured for this provider ({env_name})."
        raise config_failure(model, message, protocol=self.protocol)

    def build_payload(self, request: Any, model: Any) -> dict[str, Any]:
        legacy = model_is_legacy(model)
        wire_model = model_wire_model(model)
        if not wire_model:
            raise config_failure(model, "OpenAI chat model must be a non-empty string.", protocol=self.protocol)
        try:
            payload: dict[str, Any] = {
                "model": wire_model,
                "messages": self._build_messages(request, model, legacy=legacy),
                "stream": bool(getattr(request, "stream", True)),
            }
            temperature = getattr(request, "temperature", None)
            if temperature is not None:
                payload["temperature"] = temperature
            if not legacy:
                request_max = getattr(request, "max_tokens", None)
                if request_max is None:
                    raise ValueError("max_tokens is required for a declared model request")
                if isinstance(request_max, bool) or not isinstance(request_max, int) or request_max < 1:
                    raise ValueError("max_tokens must be a positive integer")
                field = str(compat_value(model, "max_tokens_field", "max_tokens") or "max_tokens")
                if field not in {"max_tokens", "max_completion_tokens"}:
                    raise ValueError(f"unsupported max_tokens_field: {field!r}")
                payload[field] = int(request_max)
                wire = self._reasoning_wire(request, model)
                for key, value in wire.items():
                    if value is not None:
                        payload[key] = value
            return payload
        except ProviderFailure:
            raise
        except ValueError as exc:
            raise config_failure(model, str(exc), protocol=self.protocol) from exc

    def _build_messages(self, request: Any, model: Any, *, legacy: bool) -> list[dict[str, Any]]:
        system_parts: list[str] = []
        explicit_system = getattr(request, "system", None)
        if explicit_system is not None:
            system_parts.append(str(explicit_system))
        messages: list[dict[str, Any]] = []
        for raw_message in getattr(request, "messages", None) or []:
            role = str(getattr(raw_message, "role", "") or "").strip()
            text = getattr(raw_message, "text", None)
            images = list(getattr(raw_message, "images", None) or [])
            if role == "system":
                if images:
                    raise ValueError("system messages cannot contain images")
                if text is not None:
                    system_parts.append(str(text))
                continue
            if role not in {"user", "assistant"}:
                raise ValueError(f"unsupported OpenAI message role: {role!r}")
            if role == "assistant" and images:
                raise ValueError("images are only supported on user messages")
            if legacy:
                messages.append(self._legacy_message(role, text, images, model))
            else:
                messages.append(self._message(role, text, images, model))
        joined_system = "\n\n".join(part for part in system_parts if part)
        if not legacy and joined_system:
            system_role = str(compat_value(model, "system_role", "system") or "system")
            if system_role not in {"system", "developer"}:
                raise ValueError(f"unsupported system_role: {system_role!r}")
            messages.insert(0, {"role": system_role, "content": joined_system})
        elif legacy:
            # Legacy request shape: only include a system message when present.
            for part in system_parts:
                if part != "":
                    messages.insert(0, {"role": "system", "content": part})
                    break
        if not any(message.get("role") in {"user", "assistant"} for message in messages):
            raise ValueError("OpenAI request requires at least one user or assistant message")
        return messages

    def _legacy_message(self, role: str, text: Any, images: list[Any], model: Any) -> dict[str, Any]:
        if images:
            content: list[dict[str, Any]] = []
            if text is not None:
                content.append({"type": "text", "text": str(text)})
            content.extend(self._image_block(image, model) for image in images)
            return {"role": role, "content": content}
        if text is None:
            raise ValueError("message content must be provided")
        return {"role": role, "content": str(text)}

    def _message(self, role: str, text: Any, images: list[Any], model: Any) -> dict[str, Any]:
        if images:
            content: list[dict[str, Any]] = []
            if text is not None:
                content.append({"type": "text", "text": str(text)})
            content.extend(self._image_block(image, model) for image in images)
            return {"role": role, "content": content}
        if text is None:
            raise ValueError("message content must be provided")
        return {"role": role, "content": str(text)}

    def _image_block(self, image: Any, model: Any) -> dict[str, Any]:
        try:
            mime, data = normalize_image(image)
        except ValueError as exc:
            # Image MIME/shape problems are configuration-class but the contract
            # pins the code for invalid image inputs to provider_error.
            raise make_failure(
                model,
                str(exc),
                code="provider_error",
                retryable=False,
                protocol=self.protocol,
                subtype="invalid_image",
            ) from exc
        return {
            "type": "image_url",
            "image_url": {"url": f"data:{mime};base64,{data}"},
        }

    def _reasoning_wire(self, request: Any, model: Any) -> dict[str, Any]:
        reasoning = getattr(request, "reasoning", None)
        wire = reasoning_attr(reasoning, "wire", None)
        if wire is None:
            wire = {}
        if not isinstance(wire, Mapping):
            raise ValueError("reasoning wire must be an object")
        result: dict[str, Any] = {}
        for key, value in wire.items():
            if key not in _WIRE_KEYS:
                raise ValueError(f"unsupported OpenAI reasoning wire key: {key!r}")
            if value is None:
                continue
            if key == "reasoning_effort":
                if not isinstance(value, str):
                    raise ValueError("reasoning_effort wire value must be a string or null")
                result[key] = value
            else:
                if not isinstance(value, Mapping):
                    raise ValueError("thinking wire value must be an object")
                result[key] = dict(value)
        return result

    # ------------------------------------------------------------------ response
    def parse_response(self, response: Any, request: Any, model: Any) -> tuple[str, dict[str, int] | None]:
        stream = bool(getattr(request, "stream", True))
        allow_empty = bool(getattr(request, "allow_empty", False))
        if stream and callable(getattr(response, "iter_lines", None)):
            try:
                lines = collect_stream_lines(response)
            except UnicodeDecodeError as exc:
                raise make_failure(
                    model,
                    "streamed response is not valid UTF-8",
                    code="provider_response_error",
                    retryable=True,
                    protocol=self.protocol,
                ) from exc
            return self._parse_stream_lines(lines, model, allow_empty=allow_empty)
        return self._parse_json_response(response, model, allow_empty=allow_empty)

    def _parse_json_response(
        self, response: Any, model: Any, *, allow_empty: bool
    ) -> tuple[str, dict[str, int] | None]:
        try:
            payload = response_json_payload(response)
        except Exception as exc:  # noqa: BLE001 - classified as non_json_response
            raise make_failure(
                model,
                "non-JSON response",
                code="non_json_response",
                retryable=True,
                protocol=self.protocol,
            ) from exc
        return self._parse_payload(payload, model, allow_empty=allow_empty)

    def _parse_payload(self, payload: Any, model: Any, *, allow_empty: bool) -> tuple[str, dict[str, int] | None]:
        if not isinstance(payload, Mapping):
            raise make_failure(
                model,
                f"unexpected response shape: {_snippet(payload)}",
                code="provider_response_error",
                retryable=True,
                protocol=self.protocol,
            )
        error = payload.get("error")
        if error:
            raise make_failure(
                model,
                f"API error: {_error_text(error)}",
                code="provider_error",
                retryable=False,
                protocol=self.protocol,
            )
        usage = normalize_usage(payload.get("usage"))
        choices = payload.get("choices")
        if not isinstance(choices, list) or not choices:
            raise make_failure(
                model,
                f"no choices: {_snippet(payload)}",
                code="provider_response_error",
                retryable=True,
                protocol=self.protocol,
            )
        first = choices[0]
        if not isinstance(first, Mapping):
            raise make_failure(
                model,
                f"invalid choices: {_snippet(first)}",
                code="provider_response_error",
                retryable=True,
                protocol=self.protocol,
            )
        message = first.get("message")
        if not isinstance(message, Mapping):
            raise make_failure(
                model,
                f"no message: {_snippet(payload)}",
                code="provider_response_error",
                retryable=True,
                protocol=self.protocol,
            )
        text = _content_text(message.get("content"), preserve=False).strip()
        if not text:
            if allow_empty:
                return "", usage
            raise make_failure(
                model,
                "empty response",
                code="empty_response",
                retryable=True,
                protocol=self.protocol,
            )
        return text, usage

    def _parse_stream_lines(
        self, lines: list[str], model: Any, *, allow_empty: bool
    ) -> tuple[str, dict[str, int] | None]:
        pieces: list[str] = []
        raw_lines: list[str] = []
        saw_sse_data = False
        pending: list[str] = []
        usage: dict[str, int] | None = None
        done = False

        def consume(payload: Any) -> None:
            nonlocal usage
            chunk_usage, chunk_pieces = _consume_stream_chunk(payload, model)
            usage = merge_usage(usage, chunk_usage)
            pieces.extend(chunk_pieces)

        def flush_pending() -> None:
            nonlocal pending
            if not pending:
                return
            data = "\n".join(pending)
            pending = []
            try:
                payload = json.loads(data)
            except ValueError as exc:
                raise make_failure(
                    model,
                    f"invalid stream chunk: {data[:300]}",
                    code="invalid_json",
                    retryable=True,
                    protocol=self.protocol,
                ) from exc
            consume(payload)

        for line in lines:
            if done:
                break
            stripped = line.strip()
            if not stripped:
                flush_pending()
                continue
            if stripped.startswith(":"):
                continue
            if stripped.lower().startswith("event:"):
                continue
            if stripped.startswith("data:"):
                saw_sse_data = True
                data = stripped[5:].strip()
                if not data:
                    continue
                if pending:
                    pending.append(data)
                    continue
                if data == "[DONE]":
                    done = True
                    continue
                try:
                    payload = json.loads(data)
                except ValueError:
                    # Could be the first line of a multi-line JSON data event.
                    pending = [data]
                    continue
                consume(payload)
                continue
            raw_lines.append(stripped)
        if not done:
            flush_pending()

        text = "".join(pieces).strip()
        if text:
            return text, usage
        if not saw_sse_data and raw_lines:
            raw = "\n".join(raw_lines)
            try:
                payload = json.loads(raw)
            except ValueError as exc:
                raise make_failure(
                    model,
                    "non-JSON response",
                    code="non_json_response",
                    retryable=True,
                    protocol=self.protocol,
                ) from exc
            return self._parse_payload(payload, model, allow_empty=allow_empty)
        if allow_empty:
            return "", usage
        raise make_failure(
            model,
            "empty streamed response",
            code="empty_response",
            retryable=True,
            protocol=self.protocol,
        )


def _error_text(error: Any) -> str:
    if isinstance(error, Mapping):
        message = error.get("message")
        if message:
            return str(message)
        return str(error)
    return str(error)


def _consume_stream_chunk(payload: Any, model: Any) -> tuple[dict[str, int] | None, list[str]]:
    if not isinstance(payload, Mapping):
        raise make_failure(
            model,
            f"invalid stream chunk: {_snippet(payload)}",
            code="provider_response_error",
            retryable=True,
            protocol=OPENAI_CHAT_PROTOCOL,
        )
    error = payload.get("error")
    if error:
        raise make_failure(
            model,
            f"stream error: {_error_text(error)}",
            code="provider_error",
            retryable=False,
            protocol=OPENAI_CHAT_PROTOCOL,
        )
    usage = normalize_usage(payload.get("usage"))
    pieces: list[str] = []
    if "choices" not in payload:
        if payload.get("usage") is not None:
            return usage, pieces
        raise make_failure(
            model,
            f"invalid stream chunk: missing choices in {_snippet(payload)}",
            code="provider_response_error",
            retryable=True,
            protocol=OPENAI_CHAT_PROTOCOL,
        )
    choices = payload.get("choices")
    if not isinstance(choices, list):
        raise make_failure(
            model,
            f"invalid stream chunk: choices is not a list in {_snippet(payload)}",
            code="provider_response_error",
            retryable=True,
            protocol=OPENAI_CHAT_PROTOCOL,
        )
    for choice in choices:
        if not isinstance(choice, Mapping):
            raise make_failure(
                model,
                f"invalid stream chunk: choice is not an object in {_snippet(choice)}",
                code="provider_response_error",
                retryable=True,
                protocol=OPENAI_CHAT_PROTOCOL,
            )
        delta = choice.get("delta")
        if isinstance(delta, Mapping):
            pieces.append(_content_text(delta.get("content"), preserve=True))
        elif delta is not None:
            raise make_failure(
                model,
                f"invalid stream chunk: delta is not an object in {_snippet(delta)}",
                code="provider_response_error",
                retryable=True,
                protocol=OPENAI_CHAT_PROTOCOL,
            )
        message = choice.get("message")
        if isinstance(message, Mapping):
            pieces.append(_content_text(message.get("content"), preserve=True))
        choice_text = choice.get("text")
        if isinstance(choice_text, str):
            pieces.append(choice_text)
    return usage, pieces


def _content_text(content: Any, *, preserve: bool) -> str:
    """Extract only visible text from OpenAI content (never reasoning fields).

    Visible text is a plain string or a list whose parts are:
      * a bare string;
      * an object with type in {"text", "output_text"} and no reasoning fields;
      * a legacy object without ``type`` carrying ``text``/``content`` and no reasoning fields.
    Any other part type is hidden by whitelist (``reasoning_content``, ``reasoning_text``,
    ``reasoning_summary``, ``thinking``, ``redacted_thinking``, images, refusals, ...).
    """
    if content is None:
        return ""
    if isinstance(content, str):
        return content if preserve else content.strip()
    if isinstance(content, list):
        parts: list[str] = []
        for item in content:
            if isinstance(item, str):
                parts.append(item)
                continue
            if not isinstance(item, Mapping):
                continue
            if _is_hidden_part(item):
                continue
            text = item.get("text")
            if not isinstance(text, str):
                # Legacy content arrays sometimes used {"content": "..."} for text.
                legacy_text = item.get("content")
                text = legacy_text if isinstance(legacy_text, str) else ""
            if not text:
                continue
            parts.append(text)
        separator = "" if preserve else "\n"
        joined = separator.join(parts)
        return joined if preserve else joined.strip()
    return ""
