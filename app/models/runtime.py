from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from ..model_config.schema import CANONICAL_REASONING_LEVELS, normalize_reasoning_level

MODEL_REF_MAX_LENGTH = 200
_PROVIDER_ID_RE = re.compile(r"^[a-z0-9][a-z0-9_-]{0,63}$")


def normalize_optional_path(value: Any) -> Path | None:
    """Coerce a path-like option to an expanded :class:`Path` or ``None``."""

    if value is None:
        return None
    if isinstance(value, Path):
        return value.expanduser()
    text = str(value).strip()
    if not text:
        return None
    return Path(text).expanduser()


def normalize_model_ref(value: Any, *, field_name: str = "model_ref") -> str | None:
    """Validate and normalise a ``provider_id/model_id`` role override.

    Empty values mean "no override" and return ``None``.  Non-empty values are
    trimmed and must use the catalog reference syntax: a lowercase provider id
    ``[a-z0-9][a-z0-9_-]{0,63}`` followed by ``/`` and a non-empty model id
    (which may itself contain ``/``); the whole reference is at most 200 chars.
    """

    if value is None:
        return None
    text = str(value).strip()
    if not text:
        return None
    if len(text) > MODEL_REF_MAX_LENGTH:
        raise ValueError(
            f"{field_name} must be at most {MODEL_REF_MAX_LENGTH} characters: {text!r}"
        )
    if "/" not in text:
        raise ValueError(
            f"{field_name} must be a model reference '<provider_id>/<model_id>': {text!r}"
        )
    provider_id, model_id = text.split("/", 1)
    if not _PROVIDER_ID_RE.fullmatch(provider_id):
        raise ValueError(
            f"{field_name} has an invalid provider id {provider_id!r}; expected "
            "'<provider_id>/<model_id>' with lowercase provider ids using [a-z0-9_-]'"
        )
    if not model_id or model_id != model_id.strip():
        raise ValueError(
            f"{field_name} must have a non-empty model id after '/': {text!r}"
        )
    return text


def normalize_reasoning_override(value: Any, *, field_name: str = "reasoning") -> str | None:
    """Normalise a per-task reasoning override to its canonical level.

    Empty/whitespace values return ``None`` (no override).  Canonical levels
    are ``off, low, medium, high, xhigh, max`` (case-insensitive); the catalog
    aliases ``none/disabled/disable/false`` map to ``off``.  ``max`` is kept as
    ``max`` here (legacy consumers perform their own ``max -> high`` mapping).
    Unknown levels raise ``ValueError`` instead of being silently coerced.
    """

    if value is None:
        return None
    text = str(value).strip()
    if not text:
        return None
    normalized = normalize_reasoning_level(text)
    if normalized is None:
        allowed = ", ".join(CANONICAL_REASONING_LEVELS)
        raise ValueError(f"{field_name} must be one of {allowed}; got {text!r}")
    return normalized


def validate_llm_max_chars(value: Any, *, field_name: str = "llm_max_chars") -> int:
    """Validate the legacy character budget: ``0`` means auto, negatives fail."""

    try:
        parsed = int(value)
    except (TypeError, ValueError) as exc:
        raise ValueError(
            f"{field_name} must be an integer >= 0 (0 means auto): {value!r}"
        ) from exc
    if parsed < 0:
        raise ValueError(f"{field_name} must be >= 0 (0 means auto): {parsed}")
    return parsed


@dataclass(slots=True)
class RuntimeOptions:
    source: str
    project_name: str | None
    data_dir: Path
    output_format: str
    whisper_model: str
    forced_platform: str | None
    ffmpeg_bin: str
    whisper_root: Path | None
    ears4_api: str
    eyes_api: str
    language: str
    transcription_preset_id: str | None
    acquisition_mode: str
    transcription_backend: str
    transcription_device: str | None
    transcription_task: str | None
    transcription_extract_audio: bool | None
    transcription_output_dir: Path | None
    transcribe_timeout: int
    ocr_timeout: int
    llm_max_chars: int
    siliconflow_api_key: str | None
    dashscope_api_key: str | None
    siliconflow_base_url: str
    dashscope_base_url: str
    siliconflow_model: str | None
    dashscope_model: str | None
    bili_script: Path | None
    douyin_script: Path | None
    vision_api_config_id: str | None
    vision_backend: str
    vision_api_base: str | None
    vision_api_path: str | None
    vision_api_key: str | None
    vision_model: str | None
    vision_timeout: int | None
    vision_prompt_id: str | None
    vision_prompt: str | None
    vision_system_prompt: str | None
    vision_sample_ms: int
    vision_min_duration_ms: int
    vision_api_configs_path: Path
    vision_prompts_path: Path
    transcription_presets_path: Path
    keep_files: bool
    bili_cookie: str | None = None
    sessdata: str | None = None
    resume_workdir: Path | None = None
    resume_stage: str | None = None
    summary_prompt_id: str | None = None
    summary_system_prompt: str | None = None
    summary_user_prompt: str | None = None
    summary_prompts_path: Path | None = None
    summary_providers_path: Path | None = None
    summary_provider_override: bool = False
    summary_provider_id: str | None = None
    summary_provider_name: str | None = None
    calibration_prompt_id: str | None = None
    calibration_system_prompt: str | None = None
    calibration_user_prompt: str | None = None
    calibration_prompts_path: Path | None = None
    # Explicit OCR provider overrides (protocol: openai_chat | anthropic_messages,
    # reasoning: off | high). None keeps the selected vision store config's values.
    vision_protocol: str | None = None
    vision_reasoning: str | None = None
    # vivid-model-config/2 role overrides (all optional; None keeps catalog /
    # legacy resolution behaviour).  Appended at the end to preserve existing
    # positional construction.
    models_config_path: Path | None = None
    summary_model_ref: str | None = None
    calibration_model_ref: str | None = None
    vision_model_ref: str | None = None
    summary_reasoning: str | None = None
    calibration_reasoning: str | None = None

    def __post_init__(self) -> None:
        self.llm_max_chars = validate_llm_max_chars(self.llm_max_chars)
        self.models_config_path = normalize_optional_path(self.models_config_path)
        self.summary_model_ref = normalize_model_ref(
            self.summary_model_ref, field_name="summary_model_ref"
        )
        self.calibration_model_ref = normalize_model_ref(
            self.calibration_model_ref, field_name="calibration_model_ref"
        )
        self.vision_model_ref = normalize_model_ref(
            self.vision_model_ref, field_name="vision_model_ref"
        )
        self.summary_reasoning = normalize_reasoning_override(
            self.summary_reasoning, field_name="summary_reasoning"
        )
        self.calibration_reasoning = normalize_reasoning_override(
            self.calibration_reasoning, field_name="calibration_reasoning"
        )
        self.vision_reasoning = normalize_reasoning_override(
            self.vision_reasoning, field_name="vision_reasoning"
        )
