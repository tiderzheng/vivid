from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from ...exceptions import VividError


DEFAULT_SUBTITLE_ROI: tuple[float, float, float, float] = (0.0, 0.5, 1.0, 1.0)


class VisionConfigurationError(VividError):
    """Vision model selection/configuration failure with a stable code."""

    def __init__(
        self,
        message: str,
        *,
        code: str = "configuration_error",
        details: dict[str, Any] | None = None,
    ) -> None:
        super().__init__(message)
        self.code = str(code or "configuration_error")
        self.retryable = False
        self.details: dict[str, Any] = dict(details or {})


@dataclass(slots=True)
class VisionApiConfig:
    id: str
    name: str
    api_base: str
    api_path: str = "/v1/chat/completions"
    model: str = ""
    timeout: int = 30
    group: str = "default"
    note: str = ""
    prompt: str = ""
    system_prompt: str = ""
    api_key_env: str | None = None
    # Explicit wire protocol: "openai_chat" (legacy default) or "anthropic_messages".
    protocol: str = "openai_chat"
    # Reasoning level sent to Anthropic Messages providers ("off" default, or "high").
    reasoning: str | None = None


@dataclass(slots=True)
class VisionPromptItem:
    id: str
    name: str
    content: str


@dataclass(slots=True)
class VisionRequestConfig:
    api_config_id: str | None = None
    api_base: str | None = None
    api_path: str | None = None
    api_key: str | None = None
    api_key_env: str | None = None
    model: str | None = None
    timeout: int | None = None
    prompt: str | None = None
    system_prompt: str | None = None
    protocol: str = "openai_chat"
    reasoning: str | None = None
    sample_ms: int = 800
    min_duration_ms: int = 1200
    # OCR input preprocessing: focus the recognizer on the subtitle band
    # (normalized x0, y0, x1, y1).  Set roi_enabled=False to feed full frames.
    roi_enabled: bool = True
    roi_box: tuple[float, float, float, float] = DEFAULT_SUBTITLE_ROI
    # Catalog/gateway path (vivid-model-config/2).  All fields default to the
    # legacy, unprofiled OCR path so old construction stays byte-compatible.
    use_gateway: bool = False
    resolved_model: Any | None = None
    budget_plan: Any | None = None
    frame_timeout_seconds: float | int | None = None
    request_max_tokens: int | None = None
    warnings: list[str] = field(default_factory=list)
    # Original legacy view used only to keep the external Eyes payload
    # untouched when the internal OCR path is catalog-driven.
    _legacy_config: Any | None = field(default=None, repr=False, compare=False)

    @property
    def gateway_enabled(self) -> bool:
        return bool(self.resolved_model is not None and self.budget_plan is not None)

    @property
    def resolved(self) -> Any | None:
        return self.resolved_model

    @property
    def budget(self) -> Any | None:
        return self.budget_plan

    @property
    def model_ref(self) -> str | None:
        if self.resolved_model is None:
            return None
        value = getattr(self.resolved_model, "model_ref", None)
        return str(value) if value else None

    @property
    def max_tokens(self) -> int | None:
        if self.request_max_tokens is not None:
            return int(self.request_max_tokens)
        plan = self.budget_plan
        value = getattr(plan, "request_max_tokens", None) if plan is not None else None
        return int(value) if value is not None else None

    @property
    def effective_timeout_seconds(self) -> float | int | None:
        if self.frame_timeout_seconds is not None:
            return self.frame_timeout_seconds
        plan = self.budget_plan
        value = getattr(plan, "request_timeout_seconds", None) if plan is not None else None
        if value is not None:
            return value
        return self.timeout

    def to_eyes_payload(self, video_path: Path, output_path: Path) -> dict:
        source = self._legacy_config if self._legacy_config is not None else self
        payload = {
            "video_path": str(video_path),
            "sample_ms": source.sample_ms,
            "min_duration_ms": source.min_duration_ms,
            "output_path": str(output_path),
        }
        if source.api_config_id:
            payload["api_config_id"] = source.api_config_id
        if source.api_base:
            payload["api_base"] = source.api_base
        if source.api_path:
            payload["api_path"] = source.api_path
        if source.api_key:
            payload["api_key"] = source.api_key
        if source.model:
            payload["model"] = source.model
        if source.timeout:
            payload["timeout"] = source.timeout
        if source.prompt:
            payload["prompt"] = source.prompt
        if source.system_prompt:
            payload["system_prompt"] = source.system_prompt
        return payload
