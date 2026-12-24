from __future__ import annotations

import copy
import json
from typing import Any, Mapping

from ..anthropic import (
    ANTHROPIC_MESSAGES_PROTOCOL,
    ANTHROPIC_VERSION,
    HIGH_REASONING_BUDGET_TOKENS,
    AnthropicResponseError,
    anthropic_messages_url,
    anthropic_stream_text,
    build_anthropic_headers,
    extract_anthropic_text,
    normalize_reasoning,
)
from ...services.api_key_resolver import missing_api_key_message
from . import (
    ProviderFailure,
    apply_extra_headers,
    collect_stream_lines,
    compat_value,
    config_error_code,
    config_failure,
    make_failure,
    merge_usage,
    model_api_key,
    model_api_key_env,
    model_api_path,
    model_base_url,
    model_credential_error,
    model_is_legacy,
    model_wire_model,
    normalize_image,
    normalize_usage,
    reasoning_attr,
    response_json_payload,
)

"""Anthropic Messages protocol driver.

Provider-agnostic: no provider id or host-name special cases.  Thinking is
always explicit on the wire (declared wire or implicit disabled); only visible
text blocks/deltas ever enter the result.
"""


def _snippet(value: Any) -> str:
    return str(value)[:300]


class AnthropicMessagesDriver:
    protocol = ANTHROPIC_MESSAGES_PROTOCOL

    # ------------------------------------------------------------------ request
    def build_url(self, model: Any) -> str:
        base = model_base_url(model)
        path = model_api_path(model)
        if path and (path.startswith("http://") or path.startswith("https://")):
            return anthropic_messages_url(path)
        try:
            if path:
                if not base:
                    raise ValueError("Anthropic Messages base URL is not configured.")
                return anthropic_messages_url(base.rstrip("/") + "/" + path.lstrip("/"))
            if not base:
                raise ValueError("Anthropic Messages base URL is not configured.")
            return anthropic_messages_url(base)
        except ValueError as exc:
            raise config_failure(model, str(exc), protocol=self.protocol) from exc

    def build_headers(self, model: Any) -> dict[str, str]:
        key = model_api_key(model)
        if not key:
            message = model_credential_error(model)
            if not message:
                env_name = model_api_key_env(model)
                if env_name:
                    message = missing_api_key_message(env_name)
                else:
                    message = "API key is not configured for this provider."
            raise config_failure(model, message, protocol=self.protocol)
        version = str(compat_value(model, "anthropic_version", ANTHROPIC_VERSION) or ANTHROPIC_VERSION)
        headers = build_anthropic_headers(key, anthropic_version=version)
        apply_extra_headers(headers, model)
        # Fixed/auth headers can never be overridden by provider extras.
        headers["Content-Type"] = "application/json"
        headers["anthropic-version"] = version
        headers["x-api-key"] = key
        return headers

    def build_payload(self, request: Any, model: Any) -> dict[str, Any]:
        legacy = model_is_legacy(model)
        wire_model = model_wire_model(model)
        if not wire_model:
            raise config_failure(model, "anthropic model must be a non-empty string", protocol=self.protocol)
        try:
            system_parts: list[str] = []
            explicit_system = getattr(request, "system", None)
            if explicit_system is not None:
                system_text = str(explicit_system)
                if system_text.strip():
                    system_parts.append(system_text)
            converted: list[dict[str, Any]] = []
            for raw_message in getattr(request, "messages", None) or []:
                role = str(getattr(raw_message, "role", "") or "").strip()
                text = getattr(raw_message, "text", None)
                images = list(getattr(raw_message, "images", None) or [])
                if role == "system":
                    if images:
                        raise ValueError("system messages cannot contain images")
                    if text is not None and str(text):
                        system_parts.append(str(text))
                    continue
                if role not in {"user", "assistant"}:
                    raise ValueError(f"unsupported Anthropic message role: {role!r}")
                if role == "assistant" and images:
                    raise ValueError("images are only supported on user messages")
                blocks: list[dict[str, Any]] = []
                if text is not None:
                    blocks.append({"type": "text", "text": str(text)})
                for image in images:
                    try:
                        mime, data = normalize_image(image)
                    except ValueError as exc:
                        raise make_failure(
                            model,
                            str(exc),
                            code="provider_error",
                            retryable=False,
                            protocol=self.protocol,
                            subtype="invalid_image",
                        ) from exc
                    blocks.append(
                        {
                            "type": "image",
                            "source": {"type": "base64", "media_type": mime, "data": data},
                        }
                    )
                if not blocks:
                    raise ValueError("message content must be provided")
                converted.append({"role": role, "content": blocks})
            if not converted:
                raise ValueError("Anthropic request requires at least one user or assistant message")

            level, wire = self._reasoning_level_and_wire(request, model, legacy=legacy)
            if wire:
                unknown = [key for key in wire if key != "thinking"]
                if unknown:
                    raise ValueError(f"unsupported Anthropic reasoning wire key: {unknown[0]!r}")
            thinking = self._thinking_for_wire(request, model, level, wire, legacy=legacy)
            thinking_type = thinking.get("type")
            budget_tokens = 0
            if thinking_type == "enabled":
                raw_budget = thinking.get("budget_tokens")
                if isinstance(raw_budget, bool) or not isinstance(raw_budget, int) or raw_budget < 1024:
                    raise ValueError("thinking.budget_tokens must be an integer >= 1024 when enabled")
                budget_tokens = int(raw_budget)
            if legacy:
                try:
                    max_tokens = _legacy_anthropic_max_tokens(level, budget_tokens)
                except ValueError:
                    raise
            else:
                raw_max = getattr(request, "max_tokens", None)
                if raw_max is None:
                    raise ValueError("max_tokens is required for a declared model request")
                if isinstance(raw_max, bool) or not isinstance(raw_max, int) or raw_max < 1:
                    raise ValueError("max_tokens must be a positive integer")
                max_tokens = int(raw_max)
                if thinking_type == "enabled" and max_tokens <= budget_tokens:
                    raise ValueError(
                        f"max_tokens ({max_tokens}) must be greater than the thinking budget ({budget_tokens}) when reasoning is enabled"
                    )
            if thinking_type == "enabled" and budget_tokens >= max_tokens:
                raise ValueError(
                    f"max_tokens ({max_tokens}) must be greater than the thinking budget ({budget_tokens}) when reasoning is enabled"
                )

            payload: dict[str, Any] = {
                "model": wire_model,
                "max_tokens": int(max_tokens),
                "messages": converted,
                "thinking": copy.deepcopy(thinking),
                "stream": bool(getattr(request, "stream", True)),
            }
            if system_parts:
                payload["system"] = "\n\n".join(part for part in system_parts if part)
            temperature = getattr(request, "temperature", None)
            # Extended thinking only accepts the default temperature.
            if temperature is not None and thinking_type != "enabled":
                payload["temperature"] = temperature
            return payload
        except ProviderFailure:
            raise
        except ValueError as exc:
            raise config_failure(model, str(exc), protocol=self.protocol) from exc

    def _reasoning_level_and_wire(
        self, request: Any, model: Any, *, legacy: bool
    ) -> tuple[str, dict[str, Any]]:
        reasoning = getattr(request, "reasoning", None)
        wire = reasoning_attr(reasoning, "wire", None)
        level = reasoning_attr(reasoning, "level", None)
        level_text = str(level or "").strip().lower()
        if level_text in {"", "none", "disabled", "disable", "false"}:
            level_text = "off"
        if not isinstance(wire, Mapping):
            wire = {}
        wire_copy = copy.deepcopy(dict(wire))
        if legacy and not wire_copy:
            # Legacy baseline: off -> disabled; high/max -> enabled 16384.
            normalized = normalize_reasoning(level_text or "off")
            if normalized == "high":
                wire_copy = {"thinking": {"type": "enabled", "budget_tokens": HIGH_REASONING_BUDGET_TOKENS}}
            else:
                wire_copy = {"thinking": {"type": "disabled"}}
        return level_text or "off", wire_copy

    def _thinking_for_wire(
        self,
        request: Any,
        model: Any,
        level: str,
        wire: dict[str, Any],
        *,
        legacy: bool,
    ) -> dict[str, Any]:
        thinking = wire.get("thinking") if isinstance(wire, Mapping) else None
        if thinking is None:
            if level == "off":
                return {"type": "disabled"}
            if legacy and level in {"high", "max"}:
                return {"type": "enabled", "budget_tokens": HIGH_REASONING_BUDGET_TOKENS}
            raise ValueError(
                f"Anthropic reasoning level {level!r} requires a thinking wire object"
            )
        if not isinstance(thinking, Mapping):
            raise ValueError("thinking wire must be an object")
        thinking_copy = copy.deepcopy(dict(thinking))
        thinking_type = str(thinking_copy.get("type") or "")
        if thinking_type not in {"disabled", "enabled"}:
            raise ValueError(f"unsupported thinking type: {thinking_type!r}")
        if level == "off" and thinking_type == "enabled":
            raise ValueError("reasoning level 'off' cannot enable thinking")
        if level != "off" and thinking_type != "enabled":
            raise ValueError(f"reasoning level {level!r} requires thinking.type='enabled'")
        if thinking_type == "enabled":
            raw_budget = thinking_copy.get("budget_tokens")
            if isinstance(raw_budget, bool) or not isinstance(raw_budget, int) or raw_budget < 1024:
                raise ValueError("thinking.budget_tokens must be an integer >= 1024 when enabled")
        else:
            thinking_copy.pop("budget_tokens", None)
        return thinking_copy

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
        except Exception as exc:  # noqa: BLE001
            raise make_failure(
                model,
                "non-JSON response",
                code="non_json_response",
                retryable=True,
                protocol=self.protocol,
            ) from exc
        try:
            text = extract_anthropic_text(payload, allow_empty=allow_empty)
        except AnthropicResponseError as exc:
            raise make_failure(
                model,
                str(exc),
                code="provider_error",
                retryable=False,
                protocol=self.protocol,
            ) from exc
        except ValueError as exc:
            raise _value_error_failure(model, exc, self.protocol) from exc
        usage = normalize_usage(payload.get("usage")) if isinstance(payload, Mapping) else None
        return text, usage

    def _parse_stream_lines(
        self, lines: list[str], model: Any, *, allow_empty: bool
    ) -> tuple[str, dict[str, int] | None]:
        try:
            text = anthropic_stream_text(lambda: iter(lines), allow_empty=allow_empty)
        except AnthropicResponseError as exc:
            raise make_failure(
                model,
                str(exc),
                code="provider_error",
                retryable=False,
                protocol=self.protocol,
            ) from exc
        except ValueError as exc:
            raise _value_error_failure(model, exc, self.protocol) from exc
        usage = _anthropic_stream_usage(lines)
        return text, usage


def _legacy_anthropic_max_tokens(level: str, budget_tokens: int) -> int:
    normalized = normalize_reasoning(level)
    if normalized == "high":
        if budget_tokens and budget_tokens != HIGH_REASONING_BUDGET_TOKENS:
            # Declared-style custom budget on a legacy request still reserves room above it.
            return max(8192 + budget_tokens, budget_tokens + 1)
        return 8192 + HIGH_REASONING_BUDGET_TOKENS
    return 8192


def _value_error_failure(model: Any, exc: ValueError, protocol: str) -> ProviderFailure:
    detail = str(exc)
    lowered = detail.lower()
    if "invalid stream chunk" in lowered or "invalid json" in lowered:
        code = "invalid_json"
    elif "non-json response" in lowered:
        code = "non_json_response"
    elif "empty" in lowered:
        code = "empty_response"
    elif "api error:" in lowered or "stream error:" in lowered:
        code = "provider_error"
    else:
        code = "provider_response_error"
    retryable = code != "provider_error"
    return make_failure(model, detail, code=code, retryable=retryable, protocol=protocol)


def _anthropic_stream_usage(lines: list[str]) -> dict[str, int] | None:
    usage: dict[str, int] | None = None
    pending: list[str] = []
    raw_lines: list[str] = []
    saw_sse_data = False

    def consume(data: str) -> None:
        nonlocal usage
        if data.strip() == "[DONE]":
            return
        try:
            event = json.loads(data)
        except ValueError:
            return
        if not isinstance(event, Mapping):
            return
        event_type = str(event.get("type") or "")
        if event_type == "message_start":
            message = event.get("message")
            if isinstance(message, Mapping):
                usage = merge_usage(usage, normalize_usage(message.get("usage")))
        elif event_type == "message_delta":
            usage = merge_usage(usage, normalize_usage(event.get("usage")))
        elif "usage" in event:
            usage = merge_usage(usage, normalize_usage(event.get("usage")))

    def flush_pending() -> None:
        nonlocal pending
        if pending:
            data = "\n".join(pending)
            pending = []
            consume(data)

    for line in lines:
        stripped = line.strip()
        if not stripped:
            flush_pending()
            continue
        if stripped.startswith(":") or stripped.lower().startswith("event:"):
            continue
        if not stripped.startswith("data:"):
            raw_lines.append(stripped)
            continue
        saw_sse_data = True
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
        consume(data)
    flush_pending()
    if usage is None and not saw_sse_data and raw_lines:
        try:
            payload = json.loads("\n".join(raw_lines))
        except ValueError:
            payload = None
        if isinstance(payload, Mapping):
            usage = normalize_usage(payload.get("usage"))
    return usage
