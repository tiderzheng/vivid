from __future__ import annotations

import copy
import json
import time
from dataclasses import dataclass, field
from typing import Any, Callable, Mapping

import requests

from ..model_config.schema import ReasoningPlan
from .anthropic import (
    ANTHROPIC_MESSAGES_PROTOCOL,
    OPENAI_CHAT_PROTOCOL,
    normalize_protocol,
)
from .drivers import (
    AnthropicMessagesDriver,
    OpenAIChatDriver,
    ProviderFailure,
    compat_value,
    config_error_code,
    config_failure,
    make_failure,
    model_attr,
    model_is_legacy,
    model_ref_of,
    provider_failure_to_record,
    resolve_protocol,
    sanitize_message,
)

"""Unified protocol gateway (contract §3).

``ChatGateway.complete`` is the only protocol dispatch point in Vivid's new
model path.  Drivers receive the same request objects and never inspect a
provider id.  All failures are raised as sanitized ``ProviderFailure`` values.
"""

# Convenience aliases matching the contract notation.
OPENAI_CHAT = OPENAI_CHAT_PROTOCOL
ANTHROPIC_MESSAGES = ANTHROPIC_MESSAGES_PROTOCOL

PURPOSES: frozenset[str] = frozenset({"summary", "calibration", "vision_ocr", "diagnostic"})
_MESSAGE_ROLES: frozenset[str] = frozenset({"system", "user", "assistant"})


@dataclass(slots=True)
class ImageInput:
    media_type: str = "image/png"
    data_base64: str = ""


@dataclass(slots=True)
class ChatMessage:
    role: str
    text: str | None = None
    images: list[ImageInput] = field(default_factory=list)


@dataclass(slots=True)
class RetryPolicy:
    """Opt-in retry policy (OCR frame loop); the default gateway never retries."""

    max_attempts: int = 2
    backoff_seconds: float = 0.25
    budget_seconds: float | None = None


@dataclass(slots=True)
class ChatRequest:
    purpose: str
    model: Any
    system: str | None = None
    messages: list[ChatMessage] = field(default_factory=list)
    stream: bool | None = None
    temperature: float | None = None
    max_tokens: int | None = None
    reasoning: Any = None
    timeout_seconds: float = 60.0
    allow_empty: bool = False
    retry_policy: RetryPolicy | None = None

    def __post_init__(self) -> None:
        if self.stream is None:
            self.stream = bool(compat_value(self.model, "stream", True)) if self.model is not None else True
        self.stream = bool(self.stream)
        # Normalize message mappings so callers may pass plain dicts too.
        normalized_messages: list[Any] = []
        for message in self.messages or []:
            if isinstance(message, Mapping):
                normalized_messages.append(
                    ChatMessage(
                        role=str(message.get("role") or ""),
                        text=message.get("text"),
                        images=list(message.get("images") or []),
                    )
                )
            else:
                normalized_messages.append(message)
        self.messages = normalized_messages
        if isinstance(self.reasoning, Mapping):
            self.reasoning = ReasoningPlan(
                level=str(self.reasoning.get("level") or "off"),
                wire=copy.deepcopy(dict(self.reasoning.get("wire") or {})),
                budget_tokens=self.reasoning.get("budget_tokens"),
            )
        elif self.reasoning is None:
            self.reasoning = _reasoning_from_model(self.model)


@dataclass(slots=True)
class ChatResponse:
    text: str
    protocol: str
    model_ref: str | None
    streamed: bool
    usage: dict[str, int] | None = None
    http_status: int = 200
    elapsed_ms: int = 0


def _wire_budget(wire: Any) -> int:
    if isinstance(wire, Mapping):
        thinking = wire.get("thinking")
        if isinstance(thinking, Mapping) and thinking.get("type") == "enabled":
            value = thinking.get("budget_tokens")
            if isinstance(value, int) and not isinstance(value, bool):
                return value
    return 0


def _reasoning_from_model(model: Any) -> ReasoningPlan:
    if model is None:
        return ReasoningPlan(level="off", wire={}, budget_tokens=0)
    try:
        protocol = resolve_protocol(model)
    except Exception:  # noqa: BLE001 - unsupported protocol is reported by complete()
        protocol = ""
    # W1 ResolvedCandidate shape.
    has_candidate_attrs = hasattr(model, "reasoning_wire") or hasattr(model, "reasoning_level")
    if has_candidate_attrs:
        level = str(getattr(model, "reasoning_level", "off") or "off")
        raw_wire = getattr(model, "reasoning_wire", None)
        wire = copy.deepcopy(dict(raw_wire)) if isinstance(raw_wire, Mapping) else {}
        budget = getattr(model, "thinking_budget_tokens", None)
        if budget is None:
            budget = _wire_budget(wire)
        if not wire and level == "off" and protocol == ANTHROPIC_MESSAGES_PROTOCOL:
            wire = {"thinking": {"type": "disabled"}}
        return ReasoningPlan(level=level, wire=wire, budget_tokens=int(budget or 0))
    # Contract-shaped ResolvedModel.reasoning (ReasoningPlan or ReasoningSpec).
    raw_reasoning = getattr(model, "reasoning", None)
    if raw_reasoning is not None:
        raw_wire = getattr(raw_reasoning, "wire", None)
        if isinstance(raw_wire, Mapping):
            level = str(getattr(raw_reasoning, "level", "off") or "off")
            budget = getattr(raw_reasoning, "budget_tokens", None)
            if budget is None:
                budget = _wire_budget(raw_wire)
            return ReasoningPlan(level=level, wire=copy.deepcopy(dict(raw_wire)), budget_tokens=budget)
        resolver = getattr(raw_reasoning, "resolve", None)
        if callable(resolver):
            try:
                plan = resolver(None, protocol or None)
            except Exception:  # noqa: BLE001
                plan = None
            if plan is not None:
                wire = getattr(plan, "wire", {}) or {}
                return ReasoningPlan(
                    level=str(getattr(plan, "level", "off") or "off"),
                    wire=copy.deepcopy(dict(wire)) if isinstance(wire, Mapping) else {},
                    budget_tokens=getattr(plan, "budget_tokens", None),
                )
    if protocol == ANTHROPIC_MESSAGES_PROTOCOL:
        return ReasoningPlan(level="off", wire={"thinking": {"type": "disabled"}}, budget_tokens=0)
    return ReasoningPlan(level="off", wire={}, budget_tokens=0)


def _response_error_detail(response: Any) -> str:
    text = getattr(response, "text", None)
    raw = ""
    if isinstance(text, str) and text.strip():
        raw = text.strip()
    else:
        json_method = getattr(response, "json", None)
        if callable(json_method):
            try:
                raw = json.dumps(json_method(), ensure_ascii=False)
            except Exception:  # noqa: BLE001
                raw = ""
    if not raw:
        return ""
    try:
        payload = json.loads(raw)
    except ValueError:
        return raw[:300]
    if isinstance(payload, Mapping):
        error = payload.get("error")
        if isinstance(error, Mapping):
            message = error.get("message") or error.get("type") or error
            return str(message)[:300]
        if error:
            return str(error)[:300]
        message = payload.get("message")
        if message:
            return str(message)[:300]
    return raw[:300]


def _http_subtype(status: int, detail: str) -> str | None:
    if status in (401, 403):
        return "invalid_api_key"
    if status == 429:
        return "rate_limited"
    if status == 404:
        return "model_not_found"
    if status in (400, 413, 422):
        lowered = detail.lower()
        markers = (
            "context_length",
            "context length",
            "maximum context",
            "too many tokens",
            "prompt is too long",
            "context window",
            "exceeds the maximum",
        )
        if any(marker in lowered for marker in markers):
            return "context_length_exceeded"
    return None


def _http_failure(status: int, response: Any, request: ChatRequest, protocol: str) -> ProviderFailure:
    detail = _response_error_detail(response)
    message = f"HTTP {status} error" + (f": {detail}" if detail else "")
    return make_failure(
        request.model,
        message,
        code="http_error",
        retryable=status in (408, 425, 429) or status >= 500,
        http_status=status,
        subtype=_http_subtype(status, detail),
        protocol=protocol,
    )


def _transport_failure(exc: BaseException, request: ChatRequest, protocol: str) -> ProviderFailure:
    model = request.model
    if isinstance(exc, (requests.Timeout, TimeoutError)):
        return make_failure(
            model,
            f"Request timed out: {exc}",
            code="timeout",
            retryable=True,
            protocol=protocol,
            error_class=type(exc).__name__,
        )
    if isinstance(exc, requests.ConnectionError):
        return make_failure(
            model,
            f"Connection error: {exc}",
            code="connection_error",
            retryable=True,
            protocol=protocol,
            error_class=type(exc).__name__,
        )
    if isinstance(
        exc,
        (
            requests.exceptions.InvalidURL,
            requests.exceptions.MissingSchema,
            requests.exceptions.InvalidSchema,
        ),
    ):
        code = "request_error" if model_is_legacy(model) else "configuration_error"
        return make_failure(
            model,
            f"Invalid request URL: {exc}",
            code=code,
            retryable=False,
            protocol=protocol,
            error_class=type(exc).__name__,
        )
    if isinstance(exc, requests.HTTPError):
        response = getattr(exc, "response", None)
        status = getattr(response, "status_code", None)
        if isinstance(status, int) and status >= 400:
            return _http_failure(status, response, request, protocol)
        return make_failure(
            model,
            f"HTTP error: {exc}",
            code="http_error",
            retryable=False,
            protocol=protocol,
            error_class=type(exc).__name__,
        )
    if isinstance(exc, requests.RequestException):
        return make_failure(
            model,
            f"Request error: {exc}",
            code="request_error",
            retryable=True,
            protocol=protocol,
            error_class=type(exc).__name__,
        )
    return make_failure(
        model,
        f"{type(exc).__name__}: {exc}",
        code="provider_error",
        retryable=False,
        protocol=protocol,
        error_class=type(exc).__name__,
    )


def _enrich_failure(failure: ProviderFailure, request: ChatRequest, protocol: str) -> ProviderFailure:
    if failure.protocol is None:
        failure.protocol = protocol
    if failure.provider_id is None:
        failure.provider_id = getattr(request.model, "provider_id", None)
    if failure.model_ref is None:
        failure.model_ref = model_ref_of(request.model)
    return failure


class ChatGateway:
    """The single protocol dispatch point for new model calls."""

    def __init__(self, *, session_factory: Callable[[], requests.Session] = requests.Session) -> None:
        self._session_factory = session_factory

    def complete(self, request: ChatRequest) -> ChatResponse:
        started = time.monotonic()
        model = getattr(request, "model", None)
        if model is None:
            raise ProviderFailure(
                "ChatRequest.model is required.",
                code="configuration_error",
                retryable=False,
            )
        try:
            protocol = resolve_protocol(model)
        except ValueError as exc:
            raise make_failure(
                model,
                str(exc),
                code=config_error_code(model),
                retryable=False,
                protocol=None,
            ) from exc
        driver = DRIVERS.get(protocol)
        if driver is None:
            raise make_failure(
                model,
                f"Unsupported provider protocol: {protocol!r}",
                code=config_error_code(model),
                retryable=False,
                protocol=protocol,
            )
        self._validate_request(request)

        try:
            url = driver.build_url(model)
            headers = driver.build_headers(model)
            payload = driver.build_payload(request, model)
        except ProviderFailure as exc:
            raise _enrich_failure(exc, request, protocol) from exc

        max_attempts, backoff_seconds, budget_seconds = _retry_settings(request.retry_policy)
        session: Any = None
        attempt = 0
        last_failure: ProviderFailure | None = None
        try:
            try:
                session = self._session_factory()
            except Exception as exc:  # noqa: BLE001
                raise _transport_failure(exc, request, protocol) from exc
            while attempt < max_attempts:
                if (
                    last_failure is not None
                    and budget_seconds is not None
                    and (time.monotonic() - started) >= budget_seconds
                ):
                    raise last_failure
                attempt += 1
                try:
                    text, usage, status = self._post_once(
                        driver, session, request, model, protocol, url, headers, payload
                    )
                    return ChatResponse(
                        text=text,
                        protocol=protocol,
                        model_ref=model_ref_of(model),
                        streamed=bool(request.stream),
                        usage=usage,
                        http_status=status,
                        elapsed_ms=int(round((time.monotonic() - started) * 1000)),
                    )
                except ProviderFailure as exc:
                    failure = _enrich_failure(exc, request, protocol)
                    last_failure = failure
                    if attempt >= max_attempts or not failure.retryable or request.retry_policy is None:
                        raise failure from exc
                    delay = backoff_seconds
                    if budget_seconds is not None:
                        remaining_budget = budget_seconds - (time.monotonic() - started)
                        if remaining_budget <= 0:
                            raise failure from exc
                        delay = min(delay, remaining_budget)
                    if delay > 0:
                        time.sleep(delay)
            if last_failure is not None:
                raise last_failure
            raise make_failure(
                model,
                "Request was not attempted.",
                code="provider_error",
                retryable=False,
                protocol=protocol,
            )
        finally:
            if session is not None:
                close = getattr(session, "close", None)
                if callable(close):
                    try:
                        close()
                    except Exception:  # noqa: BLE001
                        pass

    def _validate_request(self, request: ChatRequest) -> None:
        model = request.model
        purpose = str(getattr(request, "purpose", "") or "")
        if purpose not in PURPOSES:
            raise config_failure(
                model,
                f"Unsupported ChatRequest.purpose: {purpose!r}",
                protocol=_safe_protocol(model),
            )
        if request.allow_empty and purpose != "vision_ocr":
            raise config_failure(
                model,
                "allow_empty is only supported for vision_ocr (OCR) requests.",
                protocol=_safe_protocol(model),
            )
        timeout = getattr(request, "timeout_seconds", None)
        if isinstance(timeout, bool) or not isinstance(timeout, (int, float)) or timeout <= 0:
            raise config_failure(
                model,
                "timeout_seconds must be a positive number.",
                protocol=_safe_protocol(model),
            )
        messages = list(getattr(request, "messages", None) or [])
        if not messages:
            raise config_failure(
                model,
                "ChatRequest requires at least one user or assistant message.",
                protocol=_safe_protocol(model),
            )
        has_dialog_message = False
        for message in messages:
            role = str(getattr(message, "role", "") or "").strip()
            text = getattr(message, "text", None)
            images = list(getattr(message, "images", None) or [])
            if role not in _MESSAGE_ROLES:
                raise config_failure(
                    model,
                    f"Unsupported message role: {role!r}",
                    protocol=_safe_protocol(model),
                )
            if role == "system":
                if images:
                    raise config_failure(
                        model,
                        "system messages cannot contain images.",
                        protocol=_safe_protocol(model),
                    )
                continue
            has_dialog_message = True
            if role == "assistant" and images:
                raise config_failure(
                    model,
                    "images are only supported on user messages.",
                    protocol=_safe_protocol(model),
                )
            if purpose in {"summary", "calibration"} and images:
                raise config_failure(
                    model,
                    f"image input is not supported for purpose {purpose!r}.",
                    protocol=_safe_protocol(model),
                )
            if text is None and not images:
                raise config_failure(
                    model,
                    "message content must be provided.",
                    protocol=_safe_protocol(model),
                )
        if not has_dialog_message:
            raise config_failure(
                model,
                "ChatRequest requires at least one user or assistant message.",
                protocol=_safe_protocol(model),
            )

    def _post_once(
        self,
        driver: Any,
        session: Any,
        request: ChatRequest,
        model: Any,
        protocol: str,
        url: str,
        headers: dict[str, str],
        payload: dict[str, Any],
    ) -> tuple[str, dict[str, int] | None, int]:
        response: Any = None
        try:
            try:
                response = session.post(
                    url,
                    headers=headers,
                    json=payload,
                    timeout=request.timeout_seconds,
                    stream=bool(request.stream),
                )
            except ProviderFailure:
                raise
            except Exception as exc:  # noqa: BLE001 - mapped to ProviderFailure below
                raise _transport_failure(exc, request, protocol) from exc
            status = int(getattr(response, "status_code", 200) or 200)
            if not (200 <= status < 300):
                raise _http_failure(status, response, request, protocol)
            try:
                text, usage = driver.parse_response(response, request, model)
            except ProviderFailure as exc:
                raise _enrich_failure(exc, request, protocol) from exc
            except Exception as exc:  # noqa: BLE001 - defensive classification
                raise make_failure(
                    model,
                    f"{type(exc).__name__}: {exc}",
                    code="provider_response_error",
                    retryable=True,
                    protocol=protocol,
                    error_class=type(exc).__name__,
                ) from exc
            if not isinstance(text, str):
                text = str(text)
            return text, usage, status
        finally:
            close = getattr(response, "close", None) if response is not None else None
            if callable(close):
                try:
                    close()
                except Exception:  # noqa: BLE001
                    pass


def _safe_protocol(model: Any) -> str | None:
    try:
        return resolve_protocol(model)
    except Exception:  # noqa: BLE001
        return None


def _retry_settings(policy: Any) -> tuple[int, float, float | None]:
    if policy is None:
        return 1, 0.0, None
    if isinstance(policy, Mapping):
        max_attempts = policy.get("max_attempts", 2)
        backoff = policy.get("backoff_seconds", 0.25)
        budget = policy.get("budget_seconds")
    else:
        max_attempts = getattr(policy, "max_attempts", 2)
        backoff = getattr(policy, "backoff_seconds", 0.25)
        budget = getattr(policy, "budget_seconds", None)
    try:
        attempts = max(1, int(max_attempts))
    except (TypeError, ValueError):
        attempts = 1
    try:
        backoff_value = max(0.0, float(backoff))
    except (TypeError, ValueError):
        backoff_value = 0.0
    try:
        budget_value = float(budget) if budget is not None else None
    except (TypeError, ValueError):
        budget_value = None
    return attempts, backoff_value, budget_value


DRIVERS: dict[str, Any] = {
    OPENAI_CHAT: OpenAIChatDriver(),
    ANTHROPIC_MESSAGES: AnthropicMessagesDriver(),
}

__all__ = [
    "OPENAI_CHAT",
    "OPENAI_CHAT_PROTOCOL",
    "ANTHROPIC_MESSAGES",
    "ANTHROPIC_MESSAGES_PROTOCOL",
    "ImageInput",
    "ChatMessage",
    "ChatRequest",
    "ChatResponse",
    "RetryPolicy",
    "ReasoningPlan",
    "ChatGateway",
    "ProviderFailure",
    "DRIVERS",
    "OpenAIChatDriver",
    "AnthropicMessagesDriver",
    "provider_failure_to_record",
    "sanitize_message",
]
