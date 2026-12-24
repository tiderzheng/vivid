from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import pytest

from app.adapters.gateway import (
    ANTHROPIC_MESSAGES_PROTOCOL,
    OPENAI_CHAT_PROTOCOL,
    ChatGateway,
    ChatRequest,
    ChatResponse,
    ProviderFailure,
)
from app.models.runtime import RuntimeOptions
from app.subsystems.vision import engine as vision_engine
from app.subsystems.vision.engine import (
    DEFAULT_OCR_PROMPT,
    GatewayOCREngine,
    InternalVisionEngine,
    VisionEntry,
    VisionRecognitionError,
)
from app.subsystems.vision.models import VisionConfigurationError, VisionRequestConfig
from app.subsystems.vision.resolver import build_vision_request_config


OPENAI_REF = "acme-openai/vision-openai"
ANTHROPIC_REF = "acme-anthropic/vision-claude"
ANTHROPIC_HIGH_REF = "acme-anthropic/vision-claude-highbudget"
OPENAI_OCR_TIMEOUT_REF = "acme-openai/openai-ocr-timeout"
OPENAI_REQUEST_TIMEOUT_REF = "acme-openai/openai-request-timeout"


def _catalog_document(selected_vision: dict[str, Any] | None = None) -> dict[str, Any]:
    return {
        "schema": "vivid-model-config/2",
        "revision": 1,
        "defaults": {},
        "selected": {"summary": None, "calibration": None, "vision": selected_vision},
        "providers": [
            {
                "id": "acme-openai",
                "api": "openai_chat",
                "base_url": "https://openai.example.test/v1",
                "api_key_env": "ACME_OPENAI_KEY",
                "compat": {
                    "max_tokens_field": "max_tokens",
                    "supports_reasoning_effort": True,
                    "stream": True,
                },
                "models": [
                    {
                        "id": "vision-openai",
                        "context_window": 32768,
                        "max_output_tokens": 4096,
                        "input_modalities": ["text", "image"],
                        "reasoning": {
                            "default": "off",
                            "levels": {
                                "low": {"wire": {"reasoning_effort": "low"}},
                                "high": {"wire": {"reasoning_effort": "high"}},
                            },
                        },
                    },
                    {
                        "id": "text-only",
                        "context_window": 8192,
                        "max_output_tokens": 1024,
                        "input_modalities": ["text"],
                    },
                    {
                        "id": "tiny-vision",
                        "context_window": 512,
                        "max_output_tokens": 100,
                        "input_modalities": ["text", "image"],
                    },
                    {
                        "id": "openai-ocr-timeout",
                        "context_window": 32768,
                        "max_output_tokens": 4096,
                        "input_modalities": ["text", "image"],
                        "timeouts": {"ocr_frame_seconds": 44},
                    },
                    {
                        "id": "openai-request-timeout",
                        "context_window": 32768,
                        "max_output_tokens": 4096,
                        "input_modalities": ["text", "image"],
                        "timeouts": {"request_seconds": 75, "ocr_frame_seconds": 44},
                    },
                ],
            },
            {
                "id": "acme-anthropic",
                "api": "anthropic_messages",
                "base_url": "https://anthropic.example.test/api/claude",
                "api_key_env": "ACME_ANTHROPIC_KEY",
                "compat": {"anthropic_version": "2023-06-01", "stream": True},
                "models": [
                    {
                        "id": "vision-claude",
                        "context_window": 100000,
                        "max_output_tokens": 8192,
                        "input_modalities": ["text", "image"],
                        "reasoning": {
                            "default": "off",
                            "levels": {
                                "off": {"wire": {"thinking": {"type": "disabled"}}},
                                "high": {
                                    "wire": {"thinking": {"type": "enabled", "budget_tokens": 16384}},
                                    "budget_tokens": 16384,
                                },
                                "max": {
                                    "wire": {"thinking": {"type": "enabled", "budget_tokens": 16384}},
                                    "budget_tokens": 16384,
                                },
                            },
                        },
                    },
                    {
                        "id": "vision-claude-highbudget",
                        "context_window": 100000,
                        "max_output_tokens": 8192,
                        "input_modalities": ["text", "image"],
                        "reasoning": {
                            "default": "off",
                            "levels": {
                                "off": {"wire": {"thinking": {"type": "disabled"}}},
                                "high": {
                                    "wire": {"thinking": {"type": "enabled", "budget_tokens": 16384}},
                                    "budget_tokens": 16384,
                                },
                                "max": {
                                    "wire": {"thinking": {"type": "enabled", "budget_tokens": 16384}},
                                    "budget_tokens": 16384,
                                },
                            },
                        },
                        "timeouts": {"request_seconds": 75, "ocr_frame_seconds": 44},
                    },
                    {
                        "id": "text-only-claude",
                        "context_window": 8192,
                        "max_output_tokens": 1024,
                        "input_modalities": ["text"],
                    },
                    {
                        "id": "tiny-claude",
                        "context_window": 512,
                        "max_output_tokens": 100,
                        "input_modalities": ["text", "image"],
                    },
                ],
            },
            {
                "id": "legacy-openai",
                "api": "openai_chat",
                "base_url": "https://legacy-openai.example.test/v1",
                "api_key_env": "LEGACY_OPENAI_KEY",
                "models": [{"id": "legacy-vl"}],
            },
            {
                "id": "legacy-anthropic",
                "api": "anthropic_messages",
                "base_url": "https://legacy-anthropic.example.test/base",
                "api_key_env": "LEGACY_ANTHROPIC_KEY",
                "models": [{"id": "legacy-claude"}],
            },
        ],
    }


def _write_catalog(tmp_path: Path, selected_vision: dict[str, Any] | None = None) -> Path:
    path = tmp_path / "catalog.json"
    path.write_text(json.dumps(_catalog_document(selected_vision), ensure_ascii=False), encoding="utf-8")
    return path


def _write_legacy_vision_store(
    tmp_path: Path,
    *,
    timeout: int | None = None,
    api_base: str = "https://old-legacy.example.test/anthropic",
    api_path: str = "/v1/messages",
    model: str = "old-legacy-model",
    prompt: str | None = "读字幕",
    system_prompt: str | None = "ocr-system",
    api_key_env: str = "OLD_KEY",
    protocol: str = "anthropic_messages",
) -> tuple[Path, Path]:
    api_configs = tmp_path / "legacy-api-configs.json"
    prompts = tmp_path / "legacy-prompts.json"
    item: dict[str, Any] = {
        "id": "legacy-ocr",
        "name": "Legacy OCR",
        "api_base": api_base,
        "api_path": api_path,
        "model": model,
        "api_key_env": api_key_env,
        "protocol": protocol,
        "reasoning": "off",
    }
    if timeout is not None:
        item["timeout"] = timeout
    if prompt is not None:
        item["prompt"] = prompt
    if system_prompt is not None:
        item["system_prompt"] = system_prompt
    api_configs.write_text(
        json.dumps({"items": [item], "selected_id": "legacy-ocr"}, ensure_ascii=False), encoding="utf-8"
    )
    prompts.write_text(
        json.dumps([{"id": "ocr", "name": "OCR", "content": "prompt-from-store"}], ensure_ascii=False),
        encoding="utf-8",
    )
    return api_configs, prompts


def _options(tmp_path: Path, **overrides: Any) -> RuntimeOptions:
    defaults: dict[str, Any] = dict(
        source="test",
        project_name=None,
        data_dir=tmp_path,
        output_format="both",
        whisper_model="base",
        forced_platform=None,
        ffmpeg_bin="ffmpeg",
        whisper_root=None,
        ears4_api="http://localhost",
        eyes_api="http://localhost",
        language="zh",
        transcription_preset_id=None,
        acquisition_mode="auto",
        transcription_backend="auto",
        transcription_device=None,
        transcription_task=None,
        transcription_extract_audio=None,
        transcription_output_dir=None,
        transcribe_timeout=1800,
        ocr_timeout=1800,
        llm_max_chars=8000,
        siliconflow_api_key=None,
        dashscope_api_key=None,
        siliconflow_base_url="http://localhost",
        dashscope_base_url="http://localhost",
        siliconflow_model=None,
        dashscope_model=None,
        bili_script=None,
        douyin_script=None,
        vision_api_config_id=None,
        vision_backend="auto",
        vision_api_base=None,
        vision_api_path=None,
        vision_api_key=None,
        vision_model=None,
        vision_timeout=None,
        vision_prompt_id=None,
        vision_prompt=None,
        vision_system_prompt=None,
        vision_sample_ms=100,
        vision_min_duration_ms=120,
        vision_api_configs_path=tmp_path / "missing-api-configs.json",
        vision_prompts_path=tmp_path / "missing-prompts.json",
        transcription_presets_path=tmp_path / "presets.json",
        keep_files=True,
    )
    defaults.update(overrides)
    return RuntimeOptions(**defaults)


@pytest.fixture(autouse=True)
def _isolate_env(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    for name in (
        "ACME_OPENAI_KEY",
        "ACME_ANTHROPIC_KEY",
        "OLD_KEY",
        "CNKI_API_KEY",
        "SILICONFLOW_API_KEY",
        "DASHSCOPE_API_KEY",
        "OCR_API_KEY",
        "LEGACY_OPENAI_KEY",
        "LEGACY_ANTHROPIC_KEY",
    ):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setenv("ACME_OPENAI_KEY", "sk-openai-env-secret")
    monkeypatch.setenv("ACME_ANTHROPIC_KEY", "sk-anthropic-env-secret")
    monkeypatch.setenv("OLD_KEY", "old-legacy-secret")
    monkeypatch.setenv("DSH_HOME", str(tmp_path / "dsh-home"))
    yield


class FakeGateway:
    def __init__(self, results: list[Any]) -> None:
        self.results = list(results)
        self.requests: list[ChatRequest] = []

    def complete(self, request: ChatRequest) -> ChatResponse:
        self.requests.append(request)
        item = self.results.pop(0) if len(self.results) > 1 else self.results[0]
        if isinstance(item, BaseException):
            raise item
        protocol = str(getattr(request.model, "api", None) or getattr(request.model, "protocol", "") or "")
        if isinstance(item, ChatResponse):
            return item
        return ChatResponse(
            text=str(item),
            protocol=protocol,
            model_ref=getattr(request.model, "model_ref", None),
            streamed=bool(getattr(request, "stream", True)),
        )


class FakeHTTPResponse:
    def __init__(self, *, status_code: int = 200, lines: list[str] | None = None, payload: Any = None) -> None:
        self.status_code = status_code
        self.lines = list(lines or [])
        self.payload = payload
        self.text = json.dumps(payload, ensure_ascii=False) if payload is not None else ""
        self.closed = False
        self.json_calls = 0

    def iter_lines(self, decode_unicode: bool = False):
        del decode_unicode
        yield from self.lines

    def json(self) -> Any:
        self.json_calls += 1
        return self.payload

    def close(self) -> None:
        self.closed = True


class FakeHTTPSession:
    def __init__(self, responses: list[Any], *, exc: BaseException | None = None) -> None:
        self.responses = list(responses)
        self.exc = exc
        self.calls: list[dict[str, Any]] = []
        self.closed = False

    def post(self, url: str, **kwargs: Any) -> Any:
        self.calls.append({"url": url, **kwargs})
        if self.exc is not None:
            raise self.exc
        if len(self.responses) > 1:
            return self.responses.pop(0)
        return self.responses[0]

    def close(self) -> None:
        self.closed = True


class FakeCapture:
    def __init__(self, frames: list[np.ndarray], fps: float = 10.0) -> None:
        self.frames = list(frames)
        self.fps = float(fps)
        self.index = 0
        self.released = False

    def isOpened(self) -> bool:
        return True

    def get(self, prop: int) -> float:
        if prop == cv2.CAP_PROP_FPS:
            return self.fps
        if prop == cv2.CAP_PROP_FRAME_COUNT:
            return float(len(self.frames))
        return 0.0

    def read(self):
        if self.index >= len(self.frames):
            return False, None
        frame = self.frames[self.index]
        self.index += 1
        return True, frame

    def release(self) -> None:
        self.released = True


def _frames(*values: int) -> list[np.ndarray]:
    return [np.full((64, 96, 3), value, dtype=np.uint8) for value in values]


def _run_engine(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    config: VisionRequestConfig,
    frames: list[np.ndarray],
    *,
    timeout_seconds: float = 300,
    **kwargs: Any,
):
    capture = FakeCapture(frames)
    monkeypatch.setattr(cv2, "VideoCapture", lambda _path: capture)
    workdir = tmp_path / "work"
    result = InternalVisionEngine().extract_text(
        tmp_path / "clip.mp4",
        workdir,
        timeout_seconds,
        config,
        **kwargs,
    )
    return result, capture, workdir


def _openai_sse(text_parts: list[str]) -> list[str]:
    lines: list[str] = []
    for part in text_parts:
        lines.append("data: " + json.dumps({"choices": [{"delta": {"content": part}}]}, ensure_ascii=False))
        lines.append("")
    lines += ["data: [DONE]", ""]
    return lines


def _anthropic_sse(text_parts: list[str], *, thinking: bool = True) -> list[str]:
    lines: list[str] = []
    lines += [
        "event: message_start",
        'data: {"type":"message_start","message":{"id":"msg_1","role":"assistant","content":[],"usage":{"input_tokens":12}}}',
        "",
    ]
    if thinking:
        lines += [
            "event: content_block_start",
            'data: {"type":"content_block_start","index":0,"content_block":{"type":"thinking","thinking":""}}',
            "",
            "event: content_block_delta",
            'data: {"type":"content_block_delta","index":0,"delta":{"type":"thinking_delta","thinking":"THINKING_MUST_NOT_LEAK"}}',
            "",
            "event: content_block_delta",
            'data: {"type":"content_block_delta","index":0,"delta":{"type":"signature_delta","signature":"SIG_MUST_NOT_LEAK"}}',
            "",
            "event: content_block_start",
            'data: {"type":"content_block_start","index":1,"content_block":{"type":"redacted_thinking","data":"REDACTED_MUST_NOT_LEAK"}}',
            "",
        ]
        text_index = 2
    else:
        text_index = 0
    lines += [
        "event: content_block_start",
        json.dumps({"type": "content_block_start", "index": text_index, "content_block": {"type": "text", "text": ""}}),
        "",
    ]
    lines[-2] = "data: " + lines[-2]
    for part in text_parts:
        lines += [
            "event: content_block_delta",
            "data: "
            + json.dumps(
                {"type": "content_block_delta", "index": text_index, "delta": {"type": "text_delta", "text": part}},
                ensure_ascii=False,
            ),
            "",
        ]
    lines += [
        "event: message_delta",
        'data: {"type":"message_delta","delta":{"stop_reason":"end_turn"},"usage":{"output_tokens":5}}',
        "",
        "event: message_stop",
        'data: {"type":"message_stop"}',
        "",
    ]
    return lines


# --------------------------------------------------------------------------- resolver: catalog selection / budgets


def test_resolver_catalog_selection_openai_declared_produces_resolved_model_and_budget(tmp_path):
    catalog = _write_catalog(tmp_path, {"model": OPENAI_REF, "reasoning": "off"})
    options = _options(tmp_path, models_config_path=catalog)

    config = build_vision_request_config(options)

    assert config.use_gateway is True
    assert config.gateway_enabled is True
    assert config.resolved is not None and config.resolved is config.resolved_model
    assert config.budget is config.budget_plan
    assert config.model_ref == OPENAI_REF
    assert config.resolved_model.model_ref == OPENAI_REF
    assert config.resolved_model.api == OPENAI_CHAT_PROTOCOL
    assert config.resolved_model.declared is True
    assert config.budget_plan.mode == "declared"
    assert config.budget_plan.role == "vision_ocr"
    assert config.budget_plan.protocol == OPENAI_CHAT_PROTOCOL
    assert config.budget_plan.visible_output_tokens == 2048  # capped by defaults.vision_max_output_tokens
    assert config.budget_plan.thinking_budget_tokens == 0
    assert config.budget_plan.request_max_tokens == 2048
    assert config.budget_plan.image_tokens == 2048
    assert config.budget_plan.request_timeout_seconds == 30
    assert config.budget_plan.input_token_budget > 0
    assert config.request_max_tokens == 2048
    assert config.max_tokens == 2048
    assert config.frame_timeout_seconds == 30
    assert config.effective_timeout_seconds == 30
    assert config.model == "vision-openai"
    assert config.api_base == "https://openai.example.test/v1"
    assert config.api_path is None
    assert config.protocol == OPENAI_CHAT_PROTOCOL
    assert config.reasoning == "off"
    assert config.api_key == "sk-openai-env-secret"
    assert config.api_key_env == "ACME_OPENAI_KEY"
    assert config.api_config_id is None
    assert config.prompt is None and config.system_prompt is None
    assert config.sample_ms == 100 and config.min_duration_ms == 120
    assert config.roi_enabled is True
    assert config.roi_box == (0.0, 0.5, 1.0, 1.0)
    assert config.warnings == []
    assert "sk-openai-env-secret" not in repr(config.budget_plan)

    # External Eyes payload keeps the legacy field set only (no catalog takeover).
    payload = config.to_eyes_payload(tmp_path / "v.mp4", tmp_path / "out.srt")
    assert payload == {
        "video_path": str(tmp_path / "v.mp4"),
        "sample_ms": 100,
        "min_duration_ms": 120,
        "output_path": str(tmp_path / "out.srt"),
    }


def test_resolver_catalog_selection_anthropic_preserves_prompt_timeout_and_eyes_payload(tmp_path):
    api_configs, prompts = _write_legacy_vision_store(tmp_path, timeout=90)
    catalog = _write_catalog(tmp_path, {"model": ANTHROPIC_REF, "reasoning": "off"})
    options = _options(
        tmp_path,
        models_config_path=catalog,
        vision_api_config_id="legacy-ocr",
        vision_api_configs_path=api_configs,
        vision_prompts_path=prompts,
    )

    config = build_vision_request_config(options)

    assert config.use_gateway is True
    assert config.resolved_model.model_ref == ANTHROPIC_REF
    assert config.budget_plan.mode == "declared"
    assert config.budget_plan.protocol == ANTHROPIC_MESSAGES_PROTOCOL
    assert config.budget_plan.visible_output_tokens == 2048
    assert config.budget_plan.thinking_budget_tokens == 0
    assert config.budget_plan.request_max_tokens == 2048
    assert config.budget_plan.request_timeout_seconds == 90  # legacy VisionRequestConfig.timeout wins
    assert config.budget_plan.image_tokens == 2048
    assert config.api_config_id == "legacy-ocr"
    assert config.api_base == "https://anthropic.example.test/api/claude"
    assert config.api_path is None
    assert config.model == "vision-claude"
    assert config.protocol == ANTHROPIC_MESSAGES_PROTOCOL
    assert config.reasoning == "off"
    assert config.api_key == "sk-anthropic-env-secret"
    assert config.api_key_env == "ACME_ANTHROPIC_KEY"
    assert config.timeout == 90
    assert config.prompt == "读字幕"
    assert config.system_prompt == "ocr-system"
    assert config.request_max_tokens == 2048
    assert config.frame_timeout_seconds == 90
    assert config.effective_timeout_seconds == 90
    assert config.resolved_model.reasoning_wire == {"thinking": {"type": "disabled"}}

    # Eyes gets the legacy view, not the catalog provider/model/key.
    eyes = config.to_eyes_payload(tmp_path / "v.mp4", tmp_path / "out.srt")
    assert eyes["api_config_id"] == "legacy-ocr"
    assert eyes["api_base"] == "https://old-legacy.example.test/anthropic"
    assert eyes["api_path"] == "/v1/messages"
    assert eyes["model"] == "old-legacy-model"
    assert eyes["timeout"] == 90
    assert eyes["prompt"] == "读字幕"
    assert eyes["system_prompt"] == "ocr-system"
    assert eyes["api_key"] == "old-legacy-secret"
    assert "anthropic.example.test" not in json.dumps(eyes)
    assert "acme-anthropic" not in json.dumps(eyes)


def test_resolver_anthropic_high_reasoning_requires_budget_and_affects_max_tokens_and_timeout(tmp_path):
    catalog = _write_catalog(tmp_path, {"model": ANTHROPIC_HIGH_REF, "reasoning": "off"})
    options = _options(
        tmp_path,
        models_config_path=catalog,
        vision_reasoning="high",
    )

    config = build_vision_request_config(options)

    assert config.resolved_model.model_ref == ANTHROPIC_HIGH_REF
    assert config.reasoning == "high"
    assert config.resolved_model.reasoning_level == "high"
    assert config.resolved_model.reasoning_wire == {
        "thinking": {"type": "enabled", "budget_tokens": 16384}
    }
    assert config.budget_plan.reasoning_level == "high"
    assert config.budget_plan.visible_output_tokens == 2048
    assert config.budget_plan.thinking_budget_tokens == 16384
    assert config.budget_plan.request_max_tokens == 2048 + 16384
    assert config.request_max_tokens == 18432
    # Non-off reasoning enforces the reasoning floor (default 600s) over the model's 75s.
    assert config.budget_plan.request_timeout_seconds == 600
    assert config.frame_timeout_seconds == 600

    options_max = _options(tmp_path, models_config_path=catalog, vision_reasoning="max")
    config_max = build_vision_request_config(options_max)
    assert config_max.reasoning == "max"
    assert config_max.budget_plan.request_max_tokens == 2048 + 16384
    assert config_max.resolved_model.reasoning_wire["thinking"]["budget_tokens"] == 16384


def test_resolver_openai_high_reasoning_wire_and_no_thinking_budget(tmp_path):
    catalog = _write_catalog(tmp_path, {"model": OPENAI_REF, "reasoning": "off"})
    options = _options(tmp_path, models_config_path=catalog, vision_reasoning="high")

    config = build_vision_request_config(options)

    assert config.reasoning == "high"
    assert config.resolved_model.reasoning_level == "high"
    assert config.resolved_model.reasoning_wire == {"reasoning_effort": "high"}
    assert config.budget_plan.reasoning_level == "high"
    assert config.budget_plan.thinking_budget_tokens == 0
    assert config.budget_plan.request_max_tokens == 2048
    assert config.request_max_tokens == 2048


def test_resolver_model_timeout_priority_override_and_defaults(tmp_path):
    catalog = _write_catalog(tmp_path, {"model": ANTHROPIC_REF, "reasoning": "off"})

    ocr_only = build_vision_request_config(
        _options(tmp_path, models_config_path=catalog, vision_model_ref=OPENAI_OCR_TIMEOUT_REF)
    )
    assert ocr_only.resolved_model.model_ref == OPENAI_OCR_TIMEOUT_REF
    assert ocr_only.budget_plan.request_timeout_seconds == 44
    assert ocr_only.frame_timeout_seconds == 44

    request_wins = build_vision_request_config(
        _options(tmp_path, models_config_path=catalog, vision_model_ref=OPENAI_REQUEST_TIMEOUT_REF)
    )
    assert request_wins.budget_plan.request_timeout_seconds == 75

    api_configs, prompts = _write_legacy_vision_store(tmp_path, timeout=88)
    explicit_vision_timeout = build_vision_request_config(
        _options(
            tmp_path,
            models_config_path=catalog,
            vision_model_ref=OPENAI_REQUEST_TIMEOUT_REF,
            vision_api_config_id="legacy-ocr",
            vision_api_configs_path=api_configs,
            vision_prompts_path=prompts,
            vision_timeout=88,
        )
    )
    assert explicit_vision_timeout.timeout == 88
    assert explicit_vision_timeout.budget_plan.request_timeout_seconds == 88
    assert explicit_vision_timeout.frame_timeout_seconds == 88

    default_anthropic = build_vision_request_config(
        _options(tmp_path, models_config_path=catalog, vision_model_ref=ANTHROPIC_REF)
    )
    assert default_anthropic.budget_plan.request_timeout_seconds == 90  # protocol default without old timeout
    default_openai = build_vision_request_config(
        _options(tmp_path, models_config_path=catalog, vision_model_ref=OPENAI_REF)
    )
    assert default_openai.budget_plan.request_timeout_seconds == 30


def test_resolver_vision_model_ref_is_strict_and_overrides_selection_and_legacy_fields(tmp_path):
    api_configs, prompts = _write_legacy_vision_store(tmp_path, timeout=90)
    catalog = _write_catalog(tmp_path, {"model": ANTHROPIC_REF, "reasoning": "high"})
    options = _options(
        tmp_path,
        models_config_path=catalog,
        vision_model_ref=OPENAI_REF,
        vision_reasoning="low",
        vision_api_config_id="legacy-ocr",
        vision_api_configs_path=api_configs,
        vision_prompts_path=prompts,
        # Priority 1 ignores conflicting legacy override fields.
        vision_api_base="https://conflicting.example.test",
        vision_model="some-other-model",
        vision_protocol="anthropic_messages",
    )

    config = build_vision_request_config(options)
    assert config.use_gateway is True
    assert config.resolved_model.model_ref == OPENAI_REF
    assert config.model == "vision-openai"
    assert config.protocol == OPENAI_CHAT_PROTOCOL
    assert config.reasoning == "low"
    assert config.resolved_model.reasoning_wire == {"reasoning_effort": "low"}
    assert config.budget_plan.request_max_tokens == 2048
    assert config.prompt == "读字幕" and config.system_prompt == "ocr-system"
    assert "legacy_override_shadowed_catalog_selection" not in config.warnings

    with pytest.raises(VisionConfigurationError) as missing:
        build_vision_request_config(
            _options(tmp_path, models_config_path=catalog, vision_model_ref="acme-openai/no-such-model")
        )
    assert missing.value.code == "unknown_model"
    assert missing.value.retryable is False
    assert "acme-openai/no-such-model" in str(missing.value)
    assert any(error.get("code") == "unknown_model" for error in missing.value.details["errors"])

    # Explicit ref requires a catalog file at all.
    with pytest.raises(VisionConfigurationError) as no_catalog:
        build_vision_request_config(
            _options(tmp_path, models_config_path=tmp_path / "not-there.json", vision_model_ref=OPENAI_REF)
        )
    assert no_catalog.value.code == "catalog_not_configured"
    assert OPENAI_REF in str(no_catalog.value)


@pytest.mark.parametrize("ref", ["acme-openai/text-only", "acme-anthropic/text-only-claude"])
def test_resolver_declared_vision_requires_image_modality(tmp_path, ref):
    catalog = _write_catalog(tmp_path, {"model": ref, "reasoning": "off"})
    with pytest.raises(VisionConfigurationError) as exc_info:
        build_vision_request_config(_options(tmp_path, models_config_path=catalog))
    error = exc_info.value
    assert error.code == "capability_unsupported"
    assert error.retryable is False
    assert "image" in str(error)
    assert ref in str(error)
    assert error.details["model_ref"] == ref
    assert any(item.get("code") == "capability_unsupported" for item in error.details["errors"])

    # Explicit ref gets the same strict capability failure.
    with pytest.raises(VisionConfigurationError) as explicit_info:
        build_vision_request_config(
            _options(
                tmp_path,
                models_config_path=_write_catalog(tmp_path, {"model": ANTHROPIC_REF, "reasoning": "off"}),
                vision_model_ref=ref,
            )
        )
    assert explicit_info.value.code == "capability_unsupported"


@pytest.mark.parametrize(
    "ref,level",
    [
        (OPENAI_REF, "medium"),
        (ANTHROPIC_REF, "medium"),
    ],
)
def test_resolver_reasoning_level_unsupported_is_clear(tmp_path, ref, level):
    catalog = _write_catalog(tmp_path, {"model": ref, "reasoning": "off"})
    options = _options(tmp_path, models_config_path=catalog, vision_reasoning=level)
    with pytest.raises(VisionConfigurationError) as exc_info:
        build_vision_request_config(options)
    error = exc_info.value
    assert error.code == "reasoning_level_unsupported"
    assert error.retryable is False
    assert ref in str(error)
    details = error.details
    assert details["model_ref"] == ref
    assert "available_levels" in details


@pytest.mark.parametrize("ref", ["acme-openai/tiny-vision", "acme-anthropic/tiny-claude"])
def test_resolver_context_budget_exhausted_is_clear(tmp_path, ref):
    catalog = _write_catalog(tmp_path, {"model": ref, "reasoning": "off"})
    with pytest.raises(VisionConfigurationError) as exc_info:
        build_vision_request_config(_options(tmp_path, models_config_path=catalog))
    error = exc_info.value
    assert error.code == "context_budget_exhausted"
    assert error.retryable is False
    assert "Context budget exhausted" in str(error)
    details = error.details
    assert details["model_ref"] == ref
    assert details["context_window"] == 512
    assert details["image_tokens"] == 2048
    assert details["min_input_tokens"] == 128
    assert details["input_token_budget"] < details["min_input_tokens"]
    assert details["request_max_tokens"] == 100
    assert any(item.get("code") == "context_budget_exhausted" for item in details["errors"])


def test_resolver_legacy_override_matching_and_conflicts(tmp_path):
    api_configs, prompts = _write_legacy_vision_store(tmp_path, timeout=77)

    def build(**overrides: Any) -> VisionRequestConfig:
        catalog = _write_catalog(tmp_path, {"model": ANTHROPIC_REF, "reasoning": "off"})
        return build_vision_request_config(
            _options(
                tmp_path,
                models_config_path=catalog,
                vision_api_config_id="legacy-ocr",
                vision_api_configs_path=api_configs,
                vision_prompts_path=prompts,
                **overrides,
            )
        )

    # Matching / semantically equivalent explicit legacy overrides use the catalog.
    matched = build(
        vision_api_base="https://anthropic.example.test/api/claude",
        vision_api_path="/v1/messages",
        vision_model="vision-claude",
        vision_protocol="anthropic",
    )
    assert matched.use_gateway is True
    assert matched.resolved_model.model_ref == ANTHROPIC_REF
    assert "legacy_override_shadowed_catalog_selection" not in matched.warnings

    conflict_cases = [
        {"vision_api_base": "https://different.example.test/api/claude"},
        {"vision_model": "some-other-model"},
        {"vision_protocol": "openai_chat"},
        {"vision_api_path": "/different/path"},
    ]
    for overrides in conflict_cases:
        legacy = build(**overrides)
        assert legacy.use_gateway is False
        assert legacy.resolved_model is None and legacy.budget_plan is None
        assert legacy.gateway_enabled is False
        assert "legacy_override_shadowed_catalog_selection" in legacy.warnings
        assert legacy.api_config_id == "legacy-ocr"
        assert legacy.timeout == 77
        assert legacy.prompt == "读字幕"
        # legacy override values remain in force
        if "vision_api_base" in overrides:
            assert legacy.api_base == overrides["vision_api_base"]
        else:
            assert legacy.api_base == "https://old-legacy.example.test/anthropic"
        if "vision_model" in overrides:
            assert legacy.model == overrides["vision_model"]
        else:
            assert legacy.model == "old-legacy-model"
        if "vision_protocol" in overrides:
            assert legacy.protocol == "openai_chat"
        else:
            assert legacy.protocol == ANTHROPIC_MESSAGES_PROTOCOL
        if "vision_api_path" in overrides:
            assert legacy.api_path == overrides["vision_api_path"]
        else:
            assert legacy.api_path == "/v1/messages"


def test_resolver_no_catalog_or_no_selection_or_missing_file_stays_legacy(tmp_path):
    api_configs, prompts = _write_legacy_vision_store(tmp_path, timeout=66)

    base = _options(
        tmp_path,
        vision_api_config_id="legacy-ocr",
        vision_api_configs_path=api_configs,
        vision_prompts_path=prompts,
    )
    no_catalog = build_vision_request_config(base)
    assert no_catalog.use_gateway is False
    assert no_catalog.gateway_enabled is False
    assert no_catalog.resolved_model is None and no_catalog.budget_plan is None
    assert no_catalog.api_base == "https://old-legacy.example.test/anthropic"
    assert no_catalog.model == "old-legacy-model"
    assert no_catalog.timeout == 66
    assert no_catalog.warnings == []

    catalog_no_vision = _write_catalog(tmp_path, None)
    no_selection = build_vision_request_config(
        _options(
            tmp_path,
            models_config_path=catalog_no_vision,
            vision_api_config_id="legacy-ocr",
            vision_api_configs_path=api_configs,
            vision_prompts_path=prompts,
        )
    )
    assert no_selection.use_gateway is False
    assert no_selection.api_base == "https://old-legacy.example.test/anthropic"
    assert no_selection.resolved_model is None

    missing_file = build_vision_request_config(
        _options(
            tmp_path,
            models_config_path=tmp_path / "missing-catalog.json",
            vision_api_config_id="legacy-ocr",
            vision_api_configs_path=api_configs,
            vision_prompts_path=prompts,
        )
    )
    assert missing_file.use_gateway is False
    assert missing_file.api_base == "https://old-legacy.example.test/anthropic"
    assert "catalog_not_configured" in missing_file.warnings


def test_resolver_bad_catalog_is_visible_error_not_silent_legacy(tmp_path):
    bad_json = tmp_path / "bad-catalog.json"
    bad_json.write_text("{not valid json", encoding="utf-8")
    with pytest.raises(VisionConfigurationError) as parse_info:
        build_vision_request_config(_options(tmp_path, models_config_path=bad_json))
    assert parse_info.value.code == "model_config_parse_error"
    assert parse_info.value.retryable is False
    assert "Invalid models catalog" in str(parse_info.value)

    wrong_schema = tmp_path / "wrong-schema.json"
    wrong_schema.write_text(json.dumps({"schema": "other/1", "providers": []}), encoding="utf-8")
    with pytest.raises(VisionConfigurationError) as schema_info:
        build_vision_request_config(_options(tmp_path, models_config_path=wrong_schema))
    assert schema_info.value.code == "model_config_unsupported_schema"


def test_resolver_missing_credential_warns_but_resolves_and_engine_fails_clearly_without_post(tmp_path, monkeypatch):
    monkeypatch.delenv("ACME_OPENAI_KEY", raising=False)
    catalog = _write_catalog(tmp_path, {"model": OPENAI_REF, "reasoning": "off"})
    options = _options(tmp_path, models_config_path=catalog)
    config = build_vision_request_config(options)
    assert config.use_gateway is True
    assert config.api_key is None
    assert "credential_missing" in config.warnings
    assert config.resolved_model.credential.configured is False

    session = FakeHTTPSession([])
    real_gateway = ChatGateway(session_factory=lambda: session)
    monkeypatch.setattr(vision_engine, "ChatGateway", lambda: real_gateway)
    capture = FakeCapture(_frames(60))
    monkeypatch.setattr(cv2, "VideoCapture", lambda _path: capture)
    with pytest.raises(vision_engine.VividError) as exc_info:
        InternalVisionEngine().extract_text(
            tmp_path / "clip.mp4", tmp_path / "work", 60, config
        )
    message = str(exc_info.value)
    assert "Internal OCR recognition failed" in message
    assert "configuration_error" in message
    assert "ACME_OPENAI_KEY" in message
    assert "sk-openai-env-secret" not in message
    stats = exc_info.value.ocr_stats  # type: ignore[attr-defined]
    assert stats["error_reason"] == "recognition_failed"
    assert stats["ocr_calls"] == 1
    assert stats["recognize_retries"] == 0
    assert session.calls == []
    assert capture.released is True


def test_resolver_llm_max_chars_zero_auto_keeps_vision_budget(tmp_path):
    catalog = _write_catalog(tmp_path, {"model": ANTHROPIC_REF, "reasoning": "off"})
    options = _options(tmp_path, models_config_path=catalog, llm_max_chars=0)
    config = build_vision_request_config(options)
    assert config.use_gateway is True
    assert config.budget_plan.mode == "declared"
    assert config.budget_plan.llm_max_chars_setting == 0
    assert config.budget_plan.request_max_tokens == 2048
    assert config.budget_plan.request_timeout_seconds == 90
    assert config.budget_plan.effective_char_budget == config.budget_plan.input_token_budget
    assert config.budget_plan.effective_char_budget > 8000


# --------------------------------------------------------------------------- engine + real gateway parity


def _gateway_config(tmp_path: Path, ref: str, **options_overrides: Any) -> VisionRequestConfig:
    catalog = _write_catalog(tmp_path, {"model": ref, "reasoning": "off"})
    return build_vision_request_config(
        _options(tmp_path, models_config_path=catalog, **options_overrides)
    )


def test_engine_openai_declared_uses_gateway_wire_budget_timeout_and_preserves_stats(tmp_path, monkeypatch):
    config = _gateway_config(tmp_path, OPENAI_REF)
    response = FakeHTTPResponse(lines=_openai_sse(["第一句。"]))
    session = FakeHTTPSession([response])
    real_gateway = ChatGateway(session_factory=lambda: session)
    monkeypatch.setattr(vision_engine, "ChatGateway", lambda: real_gateway)

    frames = _frames(20, 20)  # first sampled frame + cached duplicate
    result, capture, workdir = _run_engine(tmp_path, monkeypatch, config, frames)

    assert result.transcript == "第一句。"
    assert len(session.calls) == 1
    call = session.calls[0]
    assert call["url"] == "https://openai.example.test/v1/chat/completions"
    assert call["headers"]["Authorization"] == "Bearer sk-openai-env-secret"
    assert call["stream"] is True
    assert call["timeout"] == pytest.approx(30.0)
    body = call["json"]
    assert body["model"] == "vision-openai"
    assert body["temperature"] == 0
    assert body["stream"] is True
    assert body["max_tokens"] == 2048
    assert "reasoning_effort" not in body and "thinking" not in body
    assert "system" not in body
    assert len(body["messages"]) == 1
    message = body["messages"][0]
    assert message["role"] == "user"
    assert message["content"][0] == {"type": "text", "text": DEFAULT_OCR_PROMPT}
    assert message["content"][1]["type"] == "image_url"
    assert message["content"][1]["image_url"]["url"].startswith("data:image/png;base64,")
    assert response.closed is True
    assert session.closed is True

    assert result.stats["gateway"] is True
    assert result.stats["model_ref"] == OPENAI_REF
    assert result.stats["ocr_calls"] == 1
    assert result.stats["cache_hits"] == 1
    assert result.stats["roi_applied"] == 2
    assert result.stats["entries"] == 1
    assert "sk-openai-env-secret" not in repr(result.stats)
    assert capture.released is True
    assert result.srt_path is not None and result.srt_path.exists()
    assert "第一句。" in result.srt_path.read_text(encoding="utf-8")


def test_engine_anthropic_declared_uses_gateway_wire_budget_timeout_and_no_thinking_leak(tmp_path, monkeypatch):
    api_configs, prompts = _write_legacy_vision_store(tmp_path, timeout=90)
    catalog = _write_catalog(tmp_path, {"model": ANTHROPIC_REF, "reasoning": "off"})
    config = build_vision_request_config(
        _options(
            tmp_path,
            models_config_path=catalog,
            vision_api_config_id="legacy-ocr",
            vision_api_configs_path=api_configs,
            vision_prompts_path=prompts,
        )
    )
    response = FakeHTTPResponse(lines=_anthropic_sse(["第一段对白。", "第二段对白。"]))
    session = FakeHTTPSession([response])
    real_gateway = ChatGateway(session_factory=lambda: session)
    monkeypatch.setattr(vision_engine, "ChatGateway", lambda: real_gateway)

    result, capture, _ = _run_engine(tmp_path, monkeypatch, config, _frames(30))

    assert result.transcript == "第一段对白。第二段对白。"
    assert "THINKING_MUST_NOT_LEAK" not in result.transcript
    assert "REDACTED_MUST_NOT_LEAK" not in result.transcript
    assert "SIG_MUST_NOT_LEAK" not in result.transcript
    call = session.calls[0]
    assert call["url"] == "https://anthropic.example.test/api/claude/v1/messages"
    assert call["headers"]["x-api-key"] == "sk-anthropic-env-secret"
    assert call["headers"]["anthropic-version"] == "2023-06-01"
    assert call["stream"] is True
    assert call["timeout"] == pytest.approx(90.0)
    body = call["json"]
    assert body["model"] == "vision-claude"
    assert body["system"] == "ocr-system"
    assert body["max_tokens"] == 2048
    assert body["thinking"] == {"type": "disabled"}
    assert body["temperature"] == 0
    assert body["stream"] is True
    content = body["messages"][0]["content"]
    assert content[0] == {"type": "text", "text": "读字幕"}
    assert content[1]["type"] == "image"
    assert content[1]["source"]["type"] == "base64"
    assert content[1]["source"]["media_type"] == "image/png"
    assert content[1]["source"]["data"] and not content[1]["source"]["data"].startswith("data:")
    assert result.stats["gateway"] is True
    assert result.stats["model_ref"] == ANTHROPIC_REF
    assert result.stats["ocr_calls"] == 1
    assert result.stats["roi_applied"] == 1
    assert response.closed is True
    assert capture.released is True
    assert result.entries == [VisionEntry(start=0, end=120, text="第一段对白。第二段对白。")]


def test_engine_anthropic_high_reasoning_wire_budget_and_timeout(tmp_path, monkeypatch):
    config = _gateway_config(tmp_path, ANTHROPIC_HIGH_REF, vision_reasoning="high")
    response = FakeHTTPResponse(lines=_anthropic_sse(["高推理对白。"]))
    session = FakeHTTPSession([response])
    monkeypatch.setattr(
        vision_engine,
        "ChatGateway",
        lambda: ChatGateway(session_factory=lambda: session),
    )

    result, _, _ = _run_engine(tmp_path, monkeypatch, config, _frames(25), timeout_seconds=700)

    assert result.transcript == "高推理对白。"
    body = session.calls[0]["json"]
    assert body["thinking"] == {"type": "enabled", "budget_tokens": 16384}
    assert body["max_tokens"] == 2048 + 16384
    assert "temperature" not in body
    assert session.calls[0]["timeout"] == pytest.approx(600.0)
    assert result.stats["model_ref"] == ANTHROPIC_HIGH_REF


def test_engine_openai_high_reasoning_effort_wire_and_timeout(tmp_path, monkeypatch):
    config = _gateway_config(tmp_path, OPENAI_REF, vision_reasoning="high")
    response = FakeHTTPResponse(lines=_openai_sse(["高推理对白。"]))
    session = FakeHTTPSession([response])
    monkeypatch.setattr(
        vision_engine,
        "ChatGateway",
        lambda: ChatGateway(session_factory=lambda: session),
    )

    result, _, _ = _run_engine(tmp_path, monkeypatch, config, _frames(25), timeout_seconds=700)

    assert result.transcript == "高推理对白。"
    body = session.calls[0]["json"]
    assert body["reasoning_effort"] == "high"
    assert body["max_tokens"] == 2048
    assert "thinking" not in body
    assert session.calls[0]["timeout"] == pytest.approx(600.0)


@pytest.mark.parametrize("ref", [OPENAI_REF, ANTHROPIC_REF])
def test_engine_empty_first_frame_allow_empty_then_later_subtitle_both_protocols(tmp_path, monkeypatch, ref):
    config = _gateway_config(tmp_path, ref)
    fake_gateway = FakeGateway(["", "第二句对白。"])
    monkeypatch.setattr(vision_engine, "ChatGateway", lambda: fake_gateway)

    result, capture, _ = _run_engine(
        tmp_path,
        monkeypatch,
        config,
        _frames(20, 80),
        max_attempts=2,
        retry_backoff_seconds=0.0,
    )

    assert result.transcript == "第二句对白。"
    assert len(fake_gateway.requests) == 2
    for request in fake_gateway.requests:
        assert request.purpose == "vision_ocr"
        assert request.allow_empty is True
        assert request.temperature == 0
        assert request.max_tokens == config.budget_plan.request_max_tokens == 2048
        assert request.timeout_seconds == pytest.approx(30.0 if ref == OPENAI_REF else 90.0)
        assert request.model is config.resolved_model
        assert request.messages[0].text == DEFAULT_OCR_PROMPT
        assert request.messages[0].images[0].media_type == "image/png"
        assert request.messages[0].images[0].data_base64
    assert result.stats["empty_results"] == 1
    assert result.stats["ocr_calls"] == 2
    assert result.stats["cache_hits"] == 0
    assert result.stats["roi_applied"] == 2
    assert result.entries == [VisionEntry(start=100, end=220, text="第二句对白。")]
    assert result.stats["gateway"] is True
    assert capture.released is True


@pytest.mark.parametrize("ref", [OPENAI_REF, ANTHROPIC_REF])
def test_engine_gateway_retries_retryable_failure_and_surfaces_non_retryable(tmp_path, monkeypatch, ref):
    config = _gateway_config(tmp_path, ref)
    protocol = OPENAI_CHAT_PROTOCOL if ref == OPENAI_REF else ANTHROPIC_MESSAGES_PROTOCOL
    failure = ProviderFailure(
        "HTTP 503 error: overloaded",
        code="http_error",
        retryable=True,
        http_status=503,
        protocol=protocol,
        provider_id=ref.split("/")[0],
        model_ref=ref,
    )
    fake_gateway = FakeGateway([failure, "重试成功。"])
    monkeypatch.setattr(vision_engine, "ChatGateway", lambda: fake_gateway)
    result, _, _ = _run_engine(
        tmp_path,
        monkeypatch,
        config,
        _frames(40),
        max_attempts=2,
        retry_backoff_seconds=0.0,
    )
    assert result.transcript == "重试成功。"
    assert len(fake_gateway.requests) == 2
    assert result.stats["ocr_calls"] == 2
    assert result.stats["recognize_failures"] == 1
    assert result.stats["recognize_retries"] == 1
    assert result.stats["recognize_failures"] == 1

    fatal = ProviderFailure(
        "capability is not supported",
        code="configuration_error",
        retryable=False,
        protocol=protocol,
        provider_id=ref.split("/")[0],
        model_ref=ref,
    )
    fatal_gateway = FakeGateway([fatal])
    monkeypatch.setattr(vision_engine, "ChatGateway", lambda: fatal_gateway)
    with pytest.raises(vision_engine.VividError) as exc_info:
        _run_engine(
            tmp_path,
            monkeypatch,
            config,
            _frames(40),
            max_attempts=3,
            retry_backoff_seconds=0.0,
        )
    message = str(exc_info.value)
    assert "configuration_error" in message
    assert "capability is not supported" in message
    stats = exc_info.value.ocr_stats  # type: ignore[attr-defined]
    assert stats["error_reason"] == "recognition_failed"
    assert stats["ocr_calls"] == 1
    assert stats["recognize_retries"] == 0
    assert len(fatal_gateway.requests) == 1


@pytest.mark.parametrize("ref", [OPENAI_REF, ANTHROPIC_REF])
def test_engine_gateway_mode_preserves_roi_gating_and_entries(tmp_path, monkeypatch, ref):
    config = _gateway_config(tmp_path, ref)
    fake_gateway = FakeGateway(["", "第一句。", "第二句。"])
    monkeypatch.setattr(vision_engine, "ChatGateway", lambda: fake_gateway)
    result, _, _ = _run_engine(tmp_path, monkeypatch, config, _frames(5, 20, 20, 70, 70))

    assert result.transcript == "第一句。\n第二句。"
    assert [entry.text for entry in result.entries] == ["第一句。", "第二句。"]
    assert result.entries == [
        VisionEntry(start=100, end=300, text="第一句。"),
        VisionEntry(start=300, end=420, text="第二句。"),
    ]
    assert len(fake_gateway.requests) == 3
    assert result.stats["frames_sampled"] == 5
    assert result.stats["ocr_calls"] == 3
    assert result.stats["cache_hits"] == 2
    assert result.stats["roi_applied"] == 5
    assert result.stats["gateway"] is True


def test_gateway_ocr_engine_direct_error_and_request_contract(tmp_path):
    catalog = _write_catalog(tmp_path, {"model": OPENAI_REF, "reasoning": "off"})
    config = build_vision_request_config(_options(tmp_path, models_config_path=catalog))
    failure = ProviderFailure(
        "HTTP 429 error: rate limited",
        code="http_error",
        retryable=True,
        http_status=429,
        subtype="rate_limited",
        protocol=OPENAI_CHAT_PROTOCOL,
        provider_id="acme-openai",
        model_ref=OPENAI_REF,
    )
    fake_gateway = FakeGateway([failure])
    recognizer = GatewayOCREngine(
        request_config=config,
        resolved_model=config.resolved_model,
        budget_plan=config.budget_plan,
        gateway=fake_gateway,
    )
    frame = _frames(55)[0]
    with pytest.raises(VisionRecognitionError) as exc_info:
        recognizer.recognize(frame, timeout=12.5)
    error = exc_info.value
    assert error.retryable is True
    assert error.status_code == 429
    assert error.code == "http_error"
    assert error.provider_failure is failure
    assert "OpenAI OCR failed [http_error]" in str(error)
    assert "rate limited" in str(error)
    request = fake_gateway.requests[0]
    assert isinstance(request, ChatRequest)
    assert request.timeout_seconds == 12.5
    assert request.allow_empty is True
    assert request.purpose == "vision_ocr"
    assert request.model is config.resolved_model
    assert request.messages[0].images[0].data_base64
    image_bytes = __import__("base64").b64decode(request.messages[0].images[0].data_base64)
    assert image_bytes.startswith(b"\x89PNG\r\n\x1a\n")
