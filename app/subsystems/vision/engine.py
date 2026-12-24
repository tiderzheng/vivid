from __future__ import annotations

import base64
import copy
import inspect
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import requests

from ...adapters.anthropic import (
    ANTHROPIC_MESSAGES_PROTOCOL,
    AnthropicConfigurationError,
    AnthropicResponseError,
    anthropic_image_block,
    anthropic_messages_url,
    anthropic_response_text,
    build_anthropic_headers,
    build_anthropic_payload,
    normalize_protocol,
    normalize_reasoning,
)
from ...adapters.gateway import (
    ChatGateway,
    ChatMessage,
    ChatRequest,
    ImageInput,
    ProviderFailure,
)
from ...exceptions import VividError
from ...model_config.schema import ReasoningPlan
from ...services.dependency_bootstrap import ensure_opencv_dependency
from ...services.api_key_resolver import missing_api_key_message
from ...utils.logging_utils import log_event
from ...utils.openai_compat import chat_response_content
from ...utils.text import clean_transcript
from .models import (
    DEFAULT_SUBTITLE_ROI,
    VisionConfigurationError,
    VisionRequestConfig,
)


DEFAULT_HEARTBEAT_MS = 5000
DEFAULT_MAX_ATTEMPTS = 2
DEFAULT_RETRY_BACKOFF_SECONDS = 0.25
ANTHROPIC_OCR_MAX_TOKENS = 2048
ANTHROPIC_OCR_DEFAULT_TIMEOUT = 90
DEFAULT_OCR_PROMPT = "只返回画面中的可读字幕文本。如果没有字幕，返回空字符串。"
_ORIGINAL_CHAT_GATEWAY = ChatGateway

# Compact grayscale signature used to decide whether the subtitle area changed.
# Thresholds are intentionally conservative: only near-identical signatures are
# treated as unchanged so a real subtitle change is never dropped.
SIGNATURE_SIZE = (192, 48)
SIGNATURE_MEAN_DELTA = 1.5
SIGNATURE_CELL_DELTA = 8


@dataclass(slots=True)
class VisionEntry:
    start: int
    end: int
    text: str


@dataclass(slots=True)
class InternalVisionResult:
    transcript: str
    srt_path: Path | None
    txt_path: Path | None
    entries: list[VisionEntry]
    stats: dict[str, Any] = field(default_factory=dict)


class VisionRecognitionError(VividError):
    """A single vision-model OCR call failed.

    ``retryable`` states whether the frame loop may retry the call immediately.
    ``status_code`` carries the HTTP status code for HTTP failures.
    """

    def __init__(
        self,
        message: str,
        *,
        retryable: bool = False,
        status_code: int | None = None,
        code: str | None = None,
        provider_failure: Any | None = None,
    ) -> None:
        super().__init__(message)
        self.retryable = retryable
        self.status_code = status_code
        self.code = code
        self.provider_failure = provider_failure


class OpenAIOCREngine:
    def __init__(
        self,
        endpoint: str,
        api_key: str | None,
        model: str,
        prompt: str,
        system_prompt: str | None = None,
        api_path: str = "/v1/chat/completions",
        timeout: int = 30,
    ) -> None:
        self.endpoint = (endpoint or "").rstrip("/")
        self.api_path = api_path or "/v1/chat/completions"
        self.api_key = api_key or ""
        self.model = model
        self.prompt = prompt
        self.system_prompt = system_prompt or ""
        self.timeout = max(1, int(timeout or 30))
        self.session = requests.Session()

    def _chat_url(self) -> str:
        path = (self.api_path or "").strip()
        if path.startswith("http://") or path.startswith("https://"):
            return path
        if not path:
            path = "/v1/chat/completions"
        if not self.endpoint:
            return path
        return self.endpoint + "/" + path.lstrip("/")

    def _encode_image(self, image_bgr) -> str:
        cv2 = _import_cv2()
        ok, buf = cv2.imencode(".png", image_bgr)
        if not ok:
            raise VividError("Failed to encode OCR frame.")
        return "data:image/png;base64," + base64.b64encode(buf.tobytes()).decode("ascii")

    def recognize(self, image_bgr, *, timeout: float | None = None) -> str:
        headers = {"Content-Type": "application/json"}
        if self.api_key:
            headers["Authorization"] = f"Bearer {self.api_key}"
        image_url = self._encode_image(image_bgr)
        messages: list[dict] = []
        if self.system_prompt:
            messages.append({"role": "system", "content": self.system_prompt})
        messages.append(
            {
                "role": "user",
                "content": [
                    {"type": "text", "text": self.prompt},
                    {"type": "image_url", "image_url": {"url": image_url}},
                ],
            }
        )
        call_timeout: float | int = self.timeout if timeout is None else timeout
        response = None
        try:
            response = self.session.post(
                self._chat_url(),
                headers=headers,
                json={"model": self.model, "messages": messages, "temperature": 0, "stream": True},
                timeout=call_timeout,
                stream=True,
            )
            response.raise_for_status()
            return chat_response_content(response)
        except requests.HTTPError as exc:
            status_code = getattr(getattr(exc, "response", None), "status_code", None)
            raise VisionRecognitionError(
                f"OpenAI OCR request failed: {exc}",
                retryable=_http_status_retryable(status_code),
                status_code=status_code,
            ) from exc
        except requests.RequestException as exc:
            retryable = not isinstance(
                exc,
                (
                    requests.exceptions.InvalidURL,
                    requests.exceptions.MissingSchema,
                    requests.exceptions.InvalidSchema,
                ),
            )
            raise VisionRecognitionError(
                f"OpenAI OCR request failed: {exc}",
                retryable=retryable,
            ) from exc
        except ValueError as exc:
            raise VisionRecognitionError(f"OpenAI OCR returned {exc}", retryable=True) from exc
        finally:
            close = getattr(response, "close", None) if response is not None else None
            if callable(close):
                close()


class AnthropicOCREngine:
    """OCR via the Anthropic Messages protocol (DSH cnki provider).

    Frames are sent as base64 ``image`` content blocks. Reasoning is always
    sent explicitly (``thinking: {"type": "disabled"}`` for the default
    ``off`` level) so the gateway's thinking default is never triggered and
    thinking blocks can never enter OCR text. A protocol-valid 200 response
    without any text content (no subtitle on this frame: empty content,
    thinking-only blocks, or an empty stream skeleton) returns ``""`` so the
    frame loop continues scanning; only real transport/protocol errors raise
    ``VisionRecognitionError``.
    """

    def __init__(
        self,
        endpoint: str,
        api_key: str | None,
        model: str,
        prompt: str,
        system_prompt: str | None = None,
        api_path: str = "/v1/messages",
        timeout: int = ANTHROPIC_OCR_DEFAULT_TIMEOUT,
        reasoning: str | None = "off",
        api_key_env: str | None = None,
    ) -> None:
        self.endpoint = (endpoint or "").rstrip("/")
        self.api_path = api_path or "/v1/messages"
        self.api_key = api_key or ""
        self.model = model
        self.prompt = prompt
        self.system_prompt = system_prompt or ""
        self.timeout = max(1, int(timeout or ANTHROPIC_OCR_DEFAULT_TIMEOUT))
        self.api_key_env = api_key_env
        try:
            self.reasoning = normalize_reasoning(reasoning if reasoning is not None else "off")
        except ValueError as exc:
            raise VisionRecognitionError(str(exc), retryable=False) from exc
        self.session = requests.Session()

    def _messages_url(self) -> str:
        path = (self.api_path or "").strip()
        if path.startswith("http://") or path.startswith("https://"):
            return anthropic_messages_url(path)
        if not path:
            return anthropic_messages_url(self.endpoint)
        if self.endpoint:
            return anthropic_messages_url(self.endpoint + "/" + path.lstrip("/"))
        return anthropic_messages_url(path)

    def _encode_image(self, image_bgr) -> str:
        cv2 = _import_cv2()
        ok, buf = cv2.imencode(".png", image_bgr)
        if not ok:
            raise VividError("Failed to encode OCR frame.")
        return base64.b64encode(buf.tobytes()).decode("ascii")

    def recognize(self, image_bgr, *, timeout: float | None = None) -> str:
        call_timeout: float | int = self.timeout if timeout is None else timeout
        try:
            image_data = self._encode_image(image_bgr)
            messages = [
                {
                    "role": "user",
                    "content": [
                        {"type": "text", "text": self.prompt},
                        anthropic_image_block(image_data, "image/png"),
                    ],
                }
            ]
            payload = build_anthropic_payload(
                model=self.model,
                system=self.system_prompt or None,
                messages=messages,
                max_tokens=ANTHROPIC_OCR_MAX_TOKENS,
                temperature=0,
                reasoning=self.reasoning,
                stream=True,
            )
            if not str(self.api_key or "").strip():
                raise AnthropicConfigurationError(missing_api_key_message(self.api_key_env))
            response = None
            try:
                response = self.session.post(
                    self._messages_url(),
                    headers=build_anthropic_headers(self.api_key),
                    json=payload,
                    timeout=call_timeout,
                    stream=True,
                )
                response.raise_for_status()
                # OCR: a valid empty response means "this frame has no
                # subtitle", not a recognition failure. Malformed JSON/SSE,
                # error events, HTTP errors and timeouts still raise below.
                return anthropic_response_text(response, allow_empty=True)
            finally:
                close = getattr(response, "close", None) if response is not None else None
                if callable(close):
                    close()
        except AnthropicConfigurationError as exc:
            raise VisionRecognitionError(str(exc), retryable=False) from exc
        except requests.HTTPError as exc:
            status_code = getattr(getattr(exc, "response", None), "status_code", None)
            raise VisionRecognitionError(
                f"Anthropic OCR request failed: {exc}",
                retryable=_http_status_retryable(status_code),
                status_code=status_code,
            ) from exc
        except requests.RequestException as exc:
            retryable = not isinstance(
                exc,
                (
                    requests.exceptions.InvalidURL,
                    requests.exceptions.MissingSchema,
                    requests.exceptions.InvalidSchema,
                ),
            )
            raise VisionRecognitionError(
                f"Anthropic OCR request failed: {exc}",
                retryable=retryable,
            ) from exc
        except VisionRecognitionError:
            raise
        except (ValueError, AnthropicResponseError) as exc:
            raise VisionRecognitionError(f"Anthropic OCR returned {exc}", retryable=True) from exc


AnthropicMessagesOCREngine = AnthropicOCREngine


class _ModernRequestModel:
    """Wire-shaping view of an unprofiled Anthropic OCR model.

    The baseline Anthropic OCR engine sends a fixed visible-output allowance of 2048
    tokens. With ``legacy`` request framing the Anthropic driver ignores
    ``request.max_tokens`` and hard-codes the legacy summary constants (8192/24576), so an
    unprofiled catalog model (still budgeted in legacy mode) is sent through the regular
    request framing with explicit ``max_tokens`` + reasoning plan. Everything else
    delegates to the resolved candidate.
    """

    def __init__(self, base: Any) -> None:
        object.__setattr__(self, "_base", base)
        object.__setattr__(self, "legacy", False)

    def __getattr__(self, name: str) -> Any:
        return getattr(object.__getattribute__(self, "_base"), name)


class GatewayOCREngine:
    """OCR recognizer backed by the unified ChatGateway + BudgetPlan."""

    def __init__(
        self,
        *,
        request_config: VisionRequestConfig,
        resolved_model: Any,
        budget_plan: Any,
        gateway: Any | None = None,
        session_factory: Any | None = None,
    ) -> None:
        self.request_config = request_config
        self.resolved_model = resolved_model
        self.budget_plan = budget_plan
        self.prompt = request_config.prompt or DEFAULT_OCR_PROMPT
        self.system_prompt = request_config.system_prompt or None
        self.protocol = str(
            getattr(resolved_model, "api", None)
            or getattr(resolved_model, "protocol", None)
            or request_config.protocol
            or "openai_chat"
        )
        default_timeout = (
            ANTHROPIC_OCR_DEFAULT_TIMEOUT
            if self.protocol == ANTHROPIC_MESSAGES_PROTOCOL
            else 30
        )
        raw_timeout = getattr(budget_plan, "request_timeout_seconds", None)
        if raw_timeout is None:
            raw_timeout = request_config.timeout
        if raw_timeout is None:
            raw_timeout = default_timeout
        try:
            timeout_value = float(raw_timeout)
        except (TypeError, ValueError):
            timeout_value = float(default_timeout)
        self.timeout = timeout_value if timeout_value > 0 else float(default_timeout)
        self.max_tokens = getattr(budget_plan, "request_max_tokens", None)
        # Unprofiled Anthropic models keep legacy budget semantics (mode="legacy") but the
        # baseline OCR wire is max_tokens=2048 + thinking disabled/enabled; regular request
        # framing lets us carry that constant explicitly. Unprofiled OpenAI models keep
        # legacy framing (the baseline OpenAI OCR request had no max_tokens/reasoning fields).
        self.request_model: Any = resolved_model
        self.request_reasoning: ReasoningPlan | None = None
        if self.protocol == ANTHROPIC_MESSAGES_PROTOCOL and not bool(getattr(resolved_model, "declared", True)):
            self.request_model = _ModernRequestModel(resolved_model)
            self.request_reasoning = ReasoningPlan(
                level=str(getattr(resolved_model, "reasoning_level", "off") or "off"),
                wire=copy.deepcopy(dict(getattr(resolved_model, "reasoning_wire", None) or {})),
                budget_tokens=int(getattr(resolved_model, "thinking_budget_tokens", 0) or 0),
            )
        if gateway is not None:
            self._gateway = gateway
        else:
            gateway_cls = _resolve_gateway_class()
            if session_factory is not None:
                self._gateway = gateway_cls(session_factory=session_factory)
            else:
                self._gateway = gateway_cls()

    def _encode_image(self, image_bgr) -> str:
        cv2 = _import_cv2()
        ok, buf = cv2.imencode(".png", image_bgr)
        if not ok:
            raise VividError("Failed to encode OCR frame.")
        return base64.b64encode(buf.tobytes()).decode("ascii")

    def recognize(self, image_bgr, *, timeout: float | None = None) -> str:
        call_timeout: float = self.timeout if timeout is None else float(timeout)
        if call_timeout <= 0:
            call_timeout = self.timeout
        image_data = self._encode_image(image_bgr)
        request = ChatRequest(
            purpose="vision_ocr",
            model=self.request_model,
            system=self.system_prompt,
            messages=[
                ChatMessage(
                    role="user",
                    text=self.prompt,
                    images=[ImageInput(media_type="image/png", data_base64=image_data)],
                )
            ],
            temperature=0,
            max_tokens=self.max_tokens,
            reasoning=self.request_reasoning,
            timeout_seconds=call_timeout,
            allow_empty=True,
        )
        try:
            response = self._gateway.complete(request)
        except ProviderFailure as exc:
            label = (
                "Anthropic OCR"
                if self.protocol == ANTHROPIC_MESSAGES_PROTOCOL
                else "OpenAI OCR"
            )
            code = str(getattr(exc, "code", "provider_error") or "provider_error")
            raise VisionRecognitionError(
                f"{label} failed [{code}]: {exc}",
                retryable=bool(getattr(exc, "retryable", False)),
                status_code=getattr(exc, "http_status", None),
                code=code,
                provider_failure=exc,
            ) from exc
        return str(getattr(response, "text", "") or "")


class InternalVisionEngine:
    def extract_text(
        self,
        video_path: Path,
        workdir: Path,
        timeout_seconds: int,
        request_config: VisionRequestConfig,
        *,
        recognizer: Any | None = None,
        change_gating: bool = True,
        heartbeat_ms: int = DEFAULT_HEARTBEAT_MS,
        max_attempts: int = DEFAULT_MAX_ATTEMPTS,
        retry_backoff_seconds: float = DEFAULT_RETRY_BACKOFF_SECONDS,
    ) -> InternalVisionResult:
        resolved_model = getattr(request_config, "resolved_model", None)
        budget_plan = getattr(request_config, "budget_plan", None)
        gateway_mode = bool(resolved_model is not None and budget_plan is not None)
        if getattr(request_config, "use_gateway", False) and not gateway_mode:
            raise VisionConfigurationError(
                "Vision gateway mode requires resolved_model and budget_plan.",
                code="configuration_error",
            )
        if not gateway_mode and (not request_config.api_base or not request_config.model):
            raise VividError("Internal OCR requires api_base and model.")

        cv2 = _import_cv2()
        capture = cv2.VideoCapture(str(video_path))
        if not capture.isOpened():
            raise VividError(f"Unable to open video for OCR: {video_path}")

        fps = capture.get(cv2.CAP_PROP_FPS) or 0
        total = int(capture.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
        step = max(1, int((fps or 25) * request_config.sample_ms / 1000))
        started_at = time.monotonic()
        deadline = started_at + float(timeout_seconds)
        if recognizer is None:
            if gateway_mode:
                recognizer = GatewayOCREngine(
                    request_config=request_config,
                    resolved_model=resolved_model,
                    budget_plan=budget_plan,
                )
            else:
                try:
                    protocol = normalize_protocol(getattr(request_config, "protocol", None))
                except ValueError as exc:
                    raise VisionRecognitionError(str(exc), retryable=False) from exc
                if protocol == ANTHROPIC_MESSAGES_PROTOCOL:
                    recognizer = AnthropicOCREngine(
                        endpoint=request_config.api_base,
                        api_key=request_config.api_key,
                        model=request_config.model,
                        prompt=request_config.prompt or DEFAULT_OCR_PROMPT,
                        system_prompt=request_config.system_prompt,
                        api_path=request_config.api_path or "/v1/messages",
                        timeout=request_config.timeout or ANTHROPIC_OCR_DEFAULT_TIMEOUT,
                        reasoning=getattr(request_config, "reasoning", None),
                        api_key_env=getattr(request_config, "api_key_env", None),
                    )
                else:
                    recognizer = OpenAIOCREngine(
                        endpoint=request_config.api_base,
                        api_key=request_config.api_key,
                        model=request_config.model,
                        prompt=request_config.prompt or DEFAULT_OCR_PROMPT,
                        system_prompt=request_config.system_prompt,
                        api_path=request_config.api_path or "/v1/chat/completions",
                        timeout=request_config.timeout or 30,
                    )
        if gateway_mode:
            raw_frame_timeout = getattr(request_config, "frame_timeout_seconds", None)
            if raw_frame_timeout is None:
                raw_frame_timeout = getattr(budget_plan, "request_timeout_seconds", None)
            if raw_frame_timeout is None:
                raw_frame_timeout = request_config.timeout
            if raw_frame_timeout is None:
                raw_frame_timeout = (
                    ANTHROPIC_OCR_DEFAULT_TIMEOUT
                    if str(getattr(resolved_model, "api", "") or "") == ANTHROPIC_MESSAGES_PROTOCOL
                    else 30
                )
            try:
                request_timeout = float(raw_frame_timeout)
            except (TypeError, ValueError):
                request_timeout = 30.0
            if request_timeout <= 0:
                request_timeout = 30.0
        else:
            request_timeout = float(request_config.timeout or 30)
        attempts_allowed = max(1, int(max_attempts))
        heartbeat_interval = max(0, int(heartbeat_ms or 0))
        gating_enabled = bool(change_gating)
        min_duration_ms = int(request_config.min_duration_ms or 0)
        roi_enabled = bool(getattr(request_config, "roi_enabled", True))
        roi_box = getattr(request_config, "roi_box", None) or DEFAULT_SUBTITLE_ROI
        accepts_timeout = _accepts_timeout_kwarg(_resolve_recognize_callable(recognizer))

        stats: dict[str, Any] = {
            "gating_enabled": gating_enabled,
            "heartbeat_ms": heartbeat_interval,
            "max_attempts": attempts_allowed,
            "frames_scanned": 0,
            "frames_sampled": 0,
            "ocr_calls": 0,
            "recognize_failures": 0,
            "recognize_retries": 0,
            "cache_hits": 0,
            "heartbeat_calls": 0,
            "empty_results": 0,
            "gate_bypasses": 0,
            "roi_applied": 0,
            "roi_fallbacks": 0,
            "roi_fallback_reasons": {},
            "full_frame_inputs": 0,
            "entries": 0,
            "gateway": gateway_mode,
            "model_ref": request_config.model_ref if gateway_mode else None,
        }

        frame_index = 0
        prev_text: str | None = None
        start_ms: int | None = None
        current_ms = 0
        entries: list[VisionEntry] = []
        last_sig: Any = None
        last_gate_source: str | None = None
        last_call_ms: int | None = None
        logged_roi_reasons: set[str] = set()

        try:
            while True:
                if time.monotonic() >= deadline:
                    _log_error_summary("timeout", stats, started_at, timestamp_ms=current_ms)
                    raise _ocr_error(
                        f"Internal OCR timed out after {timeout_seconds}s.",
                        stats,
                        started_at,
                        reason="timeout",
                    )
                ret, frame = capture.read()
                if not ret:
                    break
                stats["frames_scanned"] += 1
                if frame_index % step != 0:
                    frame_index += 1
                    continue
                stats["frames_sampled"] += 1
                current_ms = int((frame_index / max(1.0, fps or 25)) * 1000)

                ocr_frame, roi_applied, roi_reason = _prepare_ocr_frame(
                    frame,
                    roi_enabled=roi_enabled,
                    roi_box=roi_box,
                )
                if roi_applied:
                    stats["roi_applied"] += 1
                else:
                    stats["full_frame_inputs"] += 1
                    if roi_reason and roi_reason != "roi_disabled":
                        stats["roi_fallbacks"] += 1
                        reasons: dict[str, int] = stats["roi_fallback_reasons"]
                        reasons[roi_reason] = reasons.get(roi_reason, 0) + 1
                        if roi_reason not in logged_roi_reasons:
                            logged_roi_reasons.add(roi_reason)
                            log_event(
                                "internal_ocr_roi_fallback",
                                reason=roi_reason,
                                timestamp_ms=current_ms,
                            )

                gate_source = "roi" if roi_applied else "full"
                sig = _frame_signature(cv2, ocr_frame) if gating_enabled else None
                heartbeat_due = False
                if gating_enabled:
                    if sig is None or last_sig is None or gate_source != last_gate_source:
                        stats["gate_bypasses"] += 1
                    elif _signatures_match(last_sig, sig):
                        if (
                            heartbeat_interval > 0
                            and last_call_ms is not None
                            and current_ms - last_call_ms >= heartbeat_interval
                        ):
                            heartbeat_due = True
                        else:
                            stats["cache_hits"] += 1
                            frame_index += 1
                            continue
                if heartbeat_due:
                    stats["heartbeat_calls"] += 1

                raw_text = _recognize_frame_with_policy(
                    recognizer,
                    ocr_frame,
                    deadline=deadline,
                    request_timeout=request_timeout,
                    max_attempts=attempts_allowed,
                    retry_backoff_seconds=retry_backoff_seconds,
                    timeout_seconds=timeout_seconds,
                    timestamp_ms=current_ms,
                    stats=stats,
                    started_at=started_at,
                    accepts_timeout=accepts_timeout,
                )
                last_sig = sig
                last_gate_source = gate_source
                last_call_ms = current_ms

                text = _filter_subtitle_text(raw_text)
                if not text:
                    stats["empty_results"] += 1
                if text and prev_text is None:
                    prev_text = text
                    start_ms = current_ms
                elif text and prev_text is not None:
                    if _normalize_text(text) != _normalize_text(prev_text):
                        # Keep the original entry-timing expression so entries
                        # keep the exact legacy boundaries (including its
                        # treatment of a subtitle that first appears at 0ms).
                        entry_start = start_ms or current_ms
                        entries.append(
                            VisionEntry(
                                start=entry_start,
                                end=max(current_ms, entry_start + min_duration_ms),
                                text=prev_text,
                            )
                        )
                        prev_text = text
                        start_ms = current_ms
                elif not text and prev_text is not None:
                    entry_start = start_ms or current_ms
                    entries.append(
                        VisionEntry(
                            start=entry_start,
                            end=max(current_ms, entry_start + min_duration_ms),
                            text=prev_text,
                        )
                    )
                    prev_text = None
                    start_ms = None
                frame_index += 1
        finally:
            capture.release()

        if prev_text is not None and start_ms is not None:
            entries.append(
                VisionEntry(
                    start=start_ms,
                    end=max(current_ms, start_ms + min_duration_ms),
                    text=prev_text,
                )
            )

        stats["entries"] = len(entries)
        stats["elapsed_ms"] = _elapsed_ms(started_at)

        transcript = clean_transcript("\n".join(entry.text for entry in entries if entry.text.strip()))
        if not transcript:
            _log_error_summary("empty", stats, started_at, timestamp_ms=current_ms)
            raise _ocr_error(
                "Internal OCR completed but returned empty text.",
                stats,
                started_at,
                reason="empty",
            )

        artifacts_dir = workdir / "artifacts"
        artifacts_dir.mkdir(parents=True, exist_ok=True)
        srt_path = artifacts_dir / f"{video_path.stem}.ocr.srt"
        txt_path = artifacts_dir / f"{video_path.stem}.ocr.txt"
        _write_srt(entries, srt_path)
        txt_path.write_text(transcript, encoding="utf-8")
        return InternalVisionResult(
            transcript=transcript,
            srt_path=srt_path,
            txt_path=txt_path,
            entries=entries,
            stats=stats,
        )


def _resolve_gateway_class() -> Any:
    """Honor monkeypatches on either vision.engine.ChatGateway or gateway.ChatGateway."""
    if ChatGateway is not _ORIGINAL_CHAT_GATEWAY:
        return ChatGateway
    from ...adapters import gateway as gateway_module

    return getattr(gateway_module, "ChatGateway", ChatGateway)


def _resolve_recognize_callable(recognizer: Any) -> Any:
    recognize = getattr(recognizer, "recognize", None)
    if callable(recognize):
        return recognize
    if callable(recognizer):
        return recognizer
    return None


def _accepts_timeout_kwarg(func: Any) -> bool:
    if func is None:
        return False
    try:
        signature = inspect.signature(func)
    except (TypeError, ValueError):
        return False
    for parameter in signature.parameters.values():
        if parameter.kind is inspect.Parameter.VAR_KEYWORD:
            return True
        if parameter.name == "timeout" and parameter.kind in (
            inspect.Parameter.POSITIONAL_OR_KEYWORD,
            inspect.Parameter.KEYWORD_ONLY,
        ):
            return True
    return False


def _invoke_recognizer(
    recognizer: Any,
    frame: Any,
    *,
    remaining: float,
    request_timeout: float | None,
    accepts_timeout: bool,
) -> Any:
    recognize = _resolve_recognize_callable(recognizer)
    if recognize is None:
        raise VisionRecognitionError(
            "recognizer does not provide recognize(frame)",
            retryable=False,
        )
    if accepts_timeout:
        cap = float(request_timeout) if request_timeout and request_timeout > 0 else 30.0
        call_timeout = max(0.05, min(cap, max(0.05, remaining)))
        return recognize(frame, timeout=call_timeout)
    return recognize(frame)


def _recognize_frame_with_policy(
    recognizer: Any,
    frame: Any,
    *,
    deadline: float,
    request_timeout: float | None,
    max_attempts: int,
    retry_backoff_seconds: float,
    timeout_seconds: int,
    timestamp_ms: int,
    stats: dict[str, Any],
    started_at: float,
    accepts_timeout: bool,
) -> Any:
    attempts = 0
    last_error: Exception | None = None
    while attempts < max_attempts:
        remaining = deadline - time.monotonic()
        if remaining <= 0:
            _log_error_summary("timeout", stats, started_at, timestamp_ms=timestamp_ms)
            raise _ocr_error(
                f"Internal OCR timed out after {timeout_seconds}s.",
                stats,
                started_at,
                reason="timeout",
            )
        attempts += 1
        stats["ocr_calls"] += 1
        try:
            return _invoke_recognizer(
                recognizer,
                frame,
                remaining=remaining,
                request_timeout=request_timeout,
                accepts_timeout=accepts_timeout,
            )
        except Exception as exc:  # noqa: BLE001
            last_error = exc
            stats["recognize_failures"] += 1
            retryable = _is_retryable_recognition_error(exc)
            remaining_after = deadline - time.monotonic()
            summary = _brief_error(exc)
            if retryable and attempts < max_attempts and remaining_after > 0:
                stats["recognize_retries"] += 1
                sleep_for = min(max(0.0, float(retry_backoff_seconds)), remaining_after)
                log_event(
                    "internal_ocr_retry",
                    timestamp_ms=timestamp_ms,
                    attempt=attempts,
                    max_attempts=max_attempts,
                    error=summary,
                )
                if sleep_for > 0:
                    time.sleep(sleep_for)
                continue
            if remaining_after <= 0:
                _log_error_summary("timeout", stats, started_at, timestamp_ms=timestamp_ms, error=summary)
                raise _ocr_error(
                    f"Internal OCR timed out after {timeout_seconds}s.",
                    stats,
                    started_at,
                    reason="timeout",
                ) from exc
            message = (
                f"Internal OCR recognition failed at {timestamp_ms}ms "
                f"after {attempts} attempt(s): {summary}"
            )
            log_event(
                "internal_ocr_error",
                reason="recognition_failed",
                timestamp_ms=timestamp_ms,
                attempts=attempts,
                retryable=retryable,
                error=summary,
            )
            raise _ocr_error(message, stats, started_at, reason="recognition_failed") from exc
    summary = _brief_error(last_error)
    message = (
        f"Internal OCR recognition failed at {timestamp_ms}ms "
        f"after {attempts} attempt(s): {summary}"
    )
    raise _ocr_error(message, stats, started_at, reason="recognition_failed")


def _is_retryable_recognition_error(exc: Exception) -> bool:
    flag = getattr(exc, "retryable", None)
    if isinstance(flag, bool):
        return flag
    if isinstance(exc, (TimeoutError, ConnectionError, requests.Timeout, requests.ConnectionError)):
        return True
    if isinstance(exc, requests.HTTPError):
        status_code = getattr(getattr(exc, "response", None), "status_code", None)
        return _http_status_retryable(status_code)
    if isinstance(exc, requests.RequestException):
        return not isinstance(
            exc,
            (
                requests.exceptions.InvalidURL,
                requests.exceptions.MissingSchema,
                requests.exceptions.InvalidSchema,
            ),
        )
    return False


def _http_status_retryable(status_code: Any) -> bool:
    try:
        code = int(status_code)
    except (TypeError, ValueError):
        return False
    return code in (408, 425, 429) or code >= 500


def _brief_error(exc: BaseException | None) -> str:
    if exc is None:
        return "unknown error"
    detail = str(exc).strip()
    name = exc.__class__.__name__
    text = f"{name}: {detail}" if detail else name
    if len(text) > 300:
        text = text[:297] + "..."
    return text


def _elapsed_ms(started_at: float) -> int:
    return max(0, int(round((time.monotonic() - started_at) * 1000)))


def _ocr_error(
    message: str,
    stats: dict[str, Any],
    started_at: float,
    *,
    reason: str,
) -> VividError:
    snapshot = dict(stats)
    reasons = stats.get("roi_fallback_reasons")
    if isinstance(reasons, dict):
        snapshot["roi_fallback_reasons"] = dict(reasons)
    snapshot["elapsed_ms"] = _elapsed_ms(started_at)
    snapshot["error_reason"] = reason
    error = VividError(message)
    error.ocr_stats = snapshot  # type: ignore[attr-defined]
    return error


def _log_error_summary(
    reason: str,
    stats: dict[str, Any],
    started_at: float,
    **extra: Any,
) -> None:
    fields: dict[str, Any] = {
        "reason": reason,
        "frames_sampled": stats.get("frames_sampled", 0),
        "ocr_calls": stats.get("ocr_calls", 0),
        "cache_hits": stats.get("cache_hits", 0),
        "empty_results": stats.get("empty_results", 0),
        "recognize_failures": stats.get("recognize_failures", 0),
        "elapsed_ms": _elapsed_ms(started_at),
    }
    fields.update(extra)
    log_event("internal_ocr_error", **fields)


def _crop_subtitle_roi(
    frame: Any,
    roi_box: tuple[float, float, float, float],
) -> Any:
    if frame is None:
        raise ValueError("frame_missing")
    shape = getattr(frame, "shape", None)
    if not shape or len(shape) < 2:
        raise ValueError("frame_shape_invalid")
    height, width = int(shape[0]), int(shape[1])
    if height <= 0 or width <= 0:
        raise ValueError("frame_empty")
    try:
        x0n, y0n, x1n, y1n = (float(value) for value in roi_box)
    except (TypeError, ValueError) as exc:
        raise ValueError("roi_box_invalid") from exc
    if not (0.0 <= x0n < x1n <= 1.0 and 0.0 <= y0n < y1n <= 1.0):
        raise ValueError("roi_box_invalid")
    x0 = max(0, min(width, int(round(width * x0n))))
    x1 = max(0, min(width, int(round(width * x1n))))
    y0 = max(0, min(height, int(round(height * y0n))))
    y1 = max(0, min(height, int(round(height * y1n))))
    if x1 - x0 < 2 or y1 - y0 < 2:
        raise ValueError("roi_too_small")
    try:
        crop = frame[y0:y1, x0:x1]
    except Exception as exc:  # noqa: BLE001
        raise ValueError("roi_slice_failed") from exc
    if crop is None or getattr(crop, "size", 0) == 0:
        raise ValueError("roi_empty")
    return crop


def _prepare_ocr_frame(
    frame: Any,
    *,
    roi_enabled: bool,
    roi_box: tuple[float, float, float, float],
) -> tuple[Any, bool, str | None]:
    if not roi_enabled:
        return frame, False, "roi_disabled"
    try:
        crop = _crop_subtitle_roi(frame, roi_box)
    except Exception as exc:  # noqa: BLE001
        detail = str(exc).strip() or exc.__class__.__name__
        reason = f"roi_preprocess_failed:{detail}"
        if len(reason) > 120:
            reason = reason[:120]
        return frame, False, reason
    return crop, True, None


def _frame_signature(cv2: Any, frame: Any) -> Any:
    try:
        shape = getattr(frame, "shape", None)
        if not shape or len(shape) < 2:
            return None
        if int(shape[0]) <= 0 or int(shape[1]) <= 0:
            return None
        if len(shape) >= 3:
            channels = int(shape[2])
            if channels == 1:
                gray = frame[:, :, 0]
            elif channels == 3:
                gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
            elif channels == 4:
                gray = cv2.cvtColor(frame, cv2.COLOR_BGRA2GRAY)
            else:
                return None
        else:
            gray = frame
        resized = cv2.resize(gray, SIGNATURE_SIZE, interpolation=cv2.INTER_AREA)
        return resized.copy()
    except Exception:  # noqa: BLE001
        return _frame_signature_numpy(frame)


def _frame_signature_numpy(frame: Any) -> Any:
    try:
        import numpy as np

        array = np.asarray(frame)
        if array.ndim < 2 or array.shape[0] <= 0 or array.shape[1] <= 0:
            return None
        if array.ndim >= 3:
            channels = int(array.shape[2])
            if channels == 1:
                gray = array[:, :, 0].astype(np.float32)
            elif channels >= 3:
                gray = array[:, :, :3].astype(np.float32).mean(axis=2)
            else:
                return None
        else:
            gray = array.astype(np.float32)
        height, width = int(gray.shape[0]), int(gray.shape[1])
        rows = np.linspace(0, height - 1, SIGNATURE_SIZE[1]).round().astype(int)
        columns = np.linspace(0, width - 1, SIGNATURE_SIZE[0]).round().astype(int)
        sampled = gray[np.ix_(rows, columns)]
        return np.clip(sampled, 0, 255).astype(np.uint8)
    except Exception:  # noqa: BLE001
        return None


def _signatures_match(previous: Any, current: Any) -> bool:
    if previous is None or current is None:
        return False
    try:
        if getattr(previous, "shape", None) != getattr(current, "shape", None):
            return False
        import numpy as np

        diff = np.abs(previous.astype(np.int16) - current.astype(np.int16))
        total = int(diff.size)
        if total <= 0:
            return False
        mean_delta = float(diff.mean())
        # Any single cell whose brightness moved by more than the tolerance is
        # treated as a real change.  Real subtitle edits (even a one-character
        # or punctuation change on a high-resolution frame) touch at least one
        # cell, while codec/thermal noise on an unchanged frame stays far below
        # SIGNATURE_CELL_DELTA (observed maxima are a few levels).
        changed_cells = int((diff > SIGNATURE_CELL_DELTA).sum())
        return mean_delta <= SIGNATURE_MEAN_DELTA and changed_cells == 0
    except Exception:  # noqa: BLE001
        return False


def _import_cv2():
    try:
        ensure_opencv_dependency(raise_on_failure=True)
        import cv2  # type: ignore
    except Exception as exc:
        raise VividError("Internal OCR requires opencv-python or opencv-python-headless.") from exc
    return cv2


# Quote-like characters that carry no subtitle content when they are the only
# characters in an OCR answer (backslash is included for JSON-escaped shapes
# such as '\"\"' emitted by some gateways).
_EMPTY_QUOTE_CHARS = frozenset("\"'`“”‘’‚‛„‟〝〞＂＇「」『』‹›«»\\")


def is_placeholder_only_text(text: str) -> bool:
    """True for empty text and for literal empty-quote placeholders.

    OCR backends sometimes answer a blank frame with ``""`` or ``''`` (the two
    quote characters themselves) instead of an empty string.  Such a
    placeholder carries no subtitle content and must never become a segment or
    a transcript line (F-D-01).  Real text that merely contains quotes is not
    affected because every character must be a quote character.
    """
    compact = "".join(str(text or "").split())
    if not compact:
        return True
    return all(ch in _EMPTY_QUOTE_CHARS for ch in compact)


def _filter_subtitle_text(text: str) -> str:
    value = str(text or "").strip()
    if not value:
        return ""
    if is_placeholder_only_text(value):
        # Literal empty-quote placeholders like '\"\"' / "''" / curly-quote pairs
        # are blank-frame answers, not subtitles.
        return ""
    lowered = value.lower()
    no_subtitle_patterns = [
        "图中无",
        "没有字幕",
        "无字幕",
        "没有文字",
        "无文字",
        "没有可读",
        "无可读",
        "没有内容",
        "无内容",
        "图片中无",
        "图片中没有",
        "画面无",
        "画面中无",
        "未发现",
        "未找到",
        "不存在",
        "no subtitle",
        "no text",
        "no readable",
        "no content",
        "nothing",
        "empty",
        "图中",
        "图片中",
        "画面",
        "此图",
        "该图",
        "截图",
        "视频",
        "帧",
    ]
    for pattern in no_subtitle_patterns:
        if pattern in lowered and (len(value) <= 20 or lowered == pattern):
            return ""
    if len(value) <= 15 and any(token in lowered for token in ["字幕", "文字", "文本", "内容", "截图", "图片", "画面", "视频", "帧"]):
        return ""
    return value


def _normalize_text(text: str) -> str:
    return "".join(text.lower().split())


def _format_srt_timestamp(ms: int) -> str:
    hours = ms // 3600000
    minutes = (ms % 3600000) // 60000
    seconds = (ms % 60000) // 1000
    millis = ms % 1000
    return f"{hours:02}:{minutes:02}:{seconds:02},{millis:03}"


def _write_srt(entries: list[VisionEntry], path: Path) -> None:
    lines: list[str] = []
    for index, entry in enumerate(entries, start=1):
        lines.append(str(index))
        lines.append(
            f"{_format_srt_timestamp(entry.start)} --> {_format_srt_timestamp(entry.end)}"
        )
        lines.append(entry.text)
        lines.append("")
    path.write_text("\n".join(lines), encoding="utf-8")
