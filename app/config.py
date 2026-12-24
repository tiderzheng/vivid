from __future__ import annotations

import os
import sys
from dataclasses import dataclass
from pathlib import Path

from .constants import (
    DEFAULT_DASHSCOPE_BASE,
    DEFAULT_EARS4_API,
    DEFAULT_EYES_API,
    DEFAULT_FORMAT,
    DEFAULT_MODEL,
    DEFAULT_SILICONFLOW_BASE,
)
from .models.runtime import (
    normalize_model_ref,
    normalize_optional_path,
    normalize_reasoning_override,
    validate_llm_max_chars,
)
from .services.ffmpeg_locator import resolve_ffmpeg_bin
from .services.bili_cookie_store import load_bili_cookie


@dataclass(slots=True)
class Settings:
    repo_root: Path
    tools_root: Path
    data_dir: Path
    ffmpeg_bin: str
    whisper_root: Path | None
    ears4_api: str
    eyes_api: str
    default_format: str
    default_model: str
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
    siliconflow_base_url: str
    dashscope_base_url: str
    siliconflow_model: str | None
    dashscope_model: str | None
    siliconflow_api_key: str | None
    dashscope_api_key: str | None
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
    bili_cookie: str | None = None
    sessdata: str | None = None
    summary_prompt_id: str | None = None
    summary_system_prompt: str | None = None
    summary_user_prompt: str | None = None
    summary_prompts_path: Path | None = None
    summary_providers_path: Path | None = None
    calibration_prompt_id: str | None = None
    calibration_system_prompt: str | None = None
    calibration_user_prompt: str | None = None
    calibration_prompts_path: Path | None = None
    web_max_workers: int = 1
    vision_protocol: str | None = None
    vision_reasoning: str | None = None
    models_config_path: Path | None = None
    summary_model_ref: str | None = None
    calibration_model_ref: str | None = None
    vision_model_ref: str | None = None
    summary_reasoning: str | None = None
    calibration_reasoning: str | None = None

    def __post_init__(self) -> None:
        self.llm_max_chars = validate_llm_max_chars(self.llm_max_chars)
        models_path = normalize_optional_path(self.models_config_path)
        if models_path is None:
            models_path = Path(self.repo_root).expanduser() / "configs" / "models" / "catalog.json"
        self.models_config_path = models_path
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


def load_settings() -> Settings:
    repo_root = (
        Path(sys.executable).resolve().parent
        if getattr(sys, "frozen", False)
        else Path(__file__).resolve().parents[1]
    )
    tools_root = repo_root.parent
    data_dir = Path(os.environ.get("VIVID_DATA_DIR", "data")).expanduser()
    raw_llm_max_chars = os.environ.get("VIVID_LLM_MAX_CHARS")
    if raw_llm_max_chars is None or not raw_llm_max_chars.strip():
        raw_llm_max_chars = "8000"
    whisper_root = (
        Path(os.environ["VIVID_WHISPER_ROOT"]).expanduser()
        if os.environ.get("VIVID_WHISPER_ROOT")
        else data_dir / "models"
    )
    persisted_bili_cookie = load_bili_cookie(repo_root)
    return Settings(
        repo_root=repo_root,
        tools_root=tools_root,
        data_dir=data_dir,
        ffmpeg_bin=resolve_ffmpeg_bin(
            os.environ.get("VIVID_FFMPEG_BIN"),
            repo_root=repo_root,
            tools_root=tools_root,
        ),
        whisper_root=whisper_root,
        ears4_api=os.environ.get("EARS4_API", DEFAULT_EARS4_API).rstrip("/"),
        eyes_api=os.environ.get("EYES_API", DEFAULT_EYES_API).rstrip("/"),
        default_format=os.environ.get("VIVID_DEFAULT_FORMAT", DEFAULT_FORMAT),
        default_model=os.environ.get("VIVID_DEFAULT_MODEL", DEFAULT_MODEL),
        language=os.environ.get("VIVID_LANGUAGE", "zh"),
        transcription_preset_id=os.environ.get("VIVID_TRANSCRIPTION_PRESET_ID") or None,
        acquisition_mode=os.environ.get("VIVID_ACQUISITION_MODE", "auto"),
        transcription_backend=os.environ.get("VIVID_TRANSCRIPTION_BACKEND", "auto"),
        transcription_device=os.environ.get("VIVID_TRANSCRIPTION_DEVICE") or None,
        transcription_task=os.environ.get("VIVID_TRANSCRIPTION_TASK") or None,
        transcription_extract_audio=(
            os.environ.get("VIVID_TRANSCRIPTION_EXTRACT_AUDIO", "").strip().lower() == "true"
            if os.environ.get("VIVID_TRANSCRIPTION_EXTRACT_AUDIO") is not None
            else None
        ),
        transcription_output_dir=Path(os.environ["VIVID_TRANSCRIPTION_OUTPUT_DIR"]).expanduser()
        if os.environ.get("VIVID_TRANSCRIPTION_OUTPUT_DIR")
        else None,
        transcribe_timeout=int(os.environ.get("VIVID_TRANSCRIBE_TIMEOUT", "1800")),
        ocr_timeout=int(os.environ.get("VIVID_OCR_TIMEOUT", "1800")),
        llm_max_chars=validate_llm_max_chars(raw_llm_max_chars),
        siliconflow_base_url=os.environ.get("SILICONFLOW_BASE_URL", DEFAULT_SILICONFLOW_BASE),
        dashscope_base_url=os.environ.get("DASHSCOPE_BASE_URL", DEFAULT_DASHSCOPE_BASE),
        siliconflow_model=os.environ.get("VIVID_SILICONFLOW_MODEL") or None,
        dashscope_model=os.environ.get("VIVID_DASHSCOPE_MODEL") or None,
        siliconflow_api_key=os.environ.get("SILICONFLOW_API_KEY") or None,
        dashscope_api_key=os.environ.get("DASHSCOPE_API_KEY") or None,
        bili_script=Path(
            os.environ.get(
                "VIVID_BILI_SCRIPT",
                str(repo_root / "tools" / "bilibili" / "bili23_agent_cli.py"),
            )
        ),
        douyin_script=Path(
            os.environ.get(
                "VIVID_DOUYIN_SCRIPT",
                str(repo_root / "tools" / "douyin" / "douyin.js"),
            )
        ),
        vision_api_config_id=os.environ.get("VIVID_VISION_API_CONFIG_ID") or None,
        vision_backend=os.environ.get("VIVID_VISION_BACKEND", "auto"),
        vision_api_base=os.environ.get("VIVID_VISION_API_BASE") or None,
        vision_api_path=os.environ.get("VIVID_VISION_API_PATH") or None,
        vision_api_key=os.environ.get("VIVID_VISION_API_KEY") or None,
        vision_model=os.environ.get("VIVID_VISION_MODEL") or None,
        vision_protocol=os.environ.get("VIVID_VISION_PROTOCOL") or None,
        vision_reasoning=os.environ.get("VIVID_VISION_REASONING") or None,
        vision_timeout=(
            int(os.environ["VIVID_VISION_TIMEOUT"])
            if os.environ.get("VIVID_VISION_TIMEOUT")
            else None
        ),
        vision_prompt_id=os.environ.get("VIVID_VISION_PROMPT_ID") or None,
        vision_prompt=os.environ.get("VIVID_VISION_PROMPT") or None,
        vision_system_prompt=os.environ.get("VIVID_VISION_SYSTEM_PROMPT") or None,
        vision_sample_ms=int(os.environ.get("VIVID_VISION_SAMPLE_MS", "800")),
        vision_min_duration_ms=int(os.environ.get("VIVID_VISION_MIN_DURATION_MS", "1200")),
        web_max_workers=max(1, int(os.environ.get("VIVID_WEB_MAX_WORKERS", "1"))),
        vision_api_configs_path=Path(
            os.environ.get(
                "VIVID_VISION_API_CONFIGS_FILE",
                str(repo_root / "configs" / "vision" / "api_configs.json"),
            )
        ),
        vision_prompts_path=Path(
            os.environ.get(
                "VIVID_VISION_PROMPTS_FILE",
                str(repo_root / "configs" / "vision" / "prompts.json"),
            )
        ),
        transcription_presets_path=Path(
            os.environ.get(
                "VIVID_TRANSCRIPTION_PRESETS_FILE",
                str(repo_root / "configs" / "transcription" / "presets.json"),
            )
        ),
        bili_cookie=os.environ.get("VIVID_BILI_COOKIE") or persisted_bili_cookie,
        sessdata=os.environ.get("BILI_SESSDATA") or None,
        summary_prompt_id=os.environ.get("VIVID_SUMMARY_PROMPT_ID") or None,
        summary_system_prompt=os.environ.get("VIVID_SUMMARY_SYSTEM_PROMPT") or None,
        summary_user_prompt=os.environ.get("VIVID_SUMMARY_USER_PROMPT") or None,
        summary_prompts_path=Path(
            os.environ.get(
                "VIVID_SUMMARY_PROMPTS_FILE",
                str(repo_root / "configs" / "summary" / "prompts.json"),
            )
        ),
        summary_providers_path=Path(
            os.environ.get(
                "VIVID_SUMMARY_PROVIDERS_FILE",
                str(repo_root / "configs" / "summary" / "providers.json"),
            )
        ),
        calibration_prompt_id=os.environ.get("VIVID_CALIBRATION_PROMPT_ID") or None,
        calibration_system_prompt=os.environ.get("VIVID_CALIBRATION_SYSTEM_PROMPT") or None,
        calibration_user_prompt=os.environ.get("VIVID_CALIBRATION_USER_PROMPT") or None,
        calibration_prompts_path=Path(
            os.environ.get(
                "VIVID_CALIBRATION_PROMPTS_FILE",
                str(repo_root / "configs" / "calibration" / "prompts.json"),
            )
        ),
        models_config_path=(
            normalize_optional_path(os.environ.get("VIVID_MODELS_CONFIG_FILE"))
            or repo_root / "configs" / "models" / "catalog.json"
        ),
        summary_model_ref=os.environ.get("VIVID_SUMMARY_MODEL_REF") or None,
        calibration_model_ref=os.environ.get("VIVID_CALIBRATION_MODEL_REF") or None,
        vision_model_ref=os.environ.get("VIVID_VISION_MODEL_REF") or None,
        summary_reasoning=os.environ.get("VIVID_SUMMARY_REASONING") or None,
        calibration_reasoning=os.environ.get("VIVID_CALIBRATION_REASONING") or None,
    )
