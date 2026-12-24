import json

from app.models.runtime import RuntimeOptions
from app.subsystems.vision import (
    DEFAULT_SUBTITLE_ROI,
    VisionRequestConfig,
    build_vision_request_config,
)


def test_build_vision_request_config(tmp_path):
    api_configs_path = tmp_path / "api_configs.json"
    prompts_path = tmp_path / "prompts.json"
    api_configs_path.write_text(
        json.dumps(
            {
                "items": [
                    {
                        "id": "cfg-1",
                        "name": "cfg",
                        "api_base": "http://localhost:1234",
                        "api_path": "/v1/chat/completions",
                        "model": "file-model",
                        "timeout": 15,
                        "prompt": "file-prompt",
                        "system_prompt": "file-system",
                    }
                ],
                "selected_id": "cfg-1",
            },
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )
    prompts_path.write_text(
        json.dumps(
            [
                {"id": "strict", "name": "严格", "content": "strict-prompt"},
            ],
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )
    options = RuntimeOptions(
        source="https://example.com/video",
        project_name="vision",
        data_dir=tmp_path,
        output_format="both",
        whisper_model="base",
        forced_platform=None,
        ffmpeg_bin="ffmpeg",
        whisper_root=None,
        ears4_api="http://127.0.0.1:7860",
        eyes_api="http://127.0.0.1:9531",
        language="zh",
        transcription_preset_id=None,
        acquisition_mode="auto",
        transcription_backend="auto",
        transcription_device=None,
        transcription_task=None,
        transcription_extract_audio=None,
        transcription_output_dir=None,
        transcribe_timeout=30,
        ocr_timeout=30,
        llm_max_chars=8000,
        siliconflow_api_key=None,
        dashscope_api_key=None,
        siliconflow_base_url="https://example.com/sf",
        dashscope_base_url="https://example.com/ds",
        siliconflow_model="model-a",
        dashscope_model="model-b",
        bili_script=tmp_path / "bili.py",
        douyin_script=tmp_path / "douyin.js",
        vision_api_config_id="cfg-1",
        vision_backend="auto",
        vision_api_base=None,
        vision_api_path=None,
        vision_api_key="k",
        vision_model=None,
        vision_timeout=None,
        vision_prompt_id="strict",
        vision_prompt=None,
        vision_system_prompt=None,
        vision_sample_ms=900,
        vision_min_duration_ms=1300,
        vision_api_configs_path=api_configs_path,
        vision_prompts_path=prompts_path,
        transcription_presets_path=tmp_path / "presets.json",
        keep_files=True,
    )
    resolved = build_vision_request_config(options)
    assert resolved.api_config_id == "cfg-1"
    assert resolved.api_base == "http://localhost:1234"
    assert resolved.model == "file-model"
    assert resolved.prompt == "strict-prompt"
    assert resolved.sample_ms == 900
    assert resolved.min_duration_ms == 1300
    assert resolved.roi_enabled is True
    assert resolved.roi_box == DEFAULT_SUBTITLE_ROI


def test_vision_request_config_roi_defaults_and_overrides():
    default = VisionRequestConfig(api_base="http://offline.invalid", model="m")
    assert default.roi_enabled is True
    assert default.roi_box == (0.0, 0.5, 1.0, 1.0)
    assert default.sample_ms == 800
    assert default.min_duration_ms == 1200

    custom = VisionRequestConfig(
        api_base="http://offline.invalid",
        model="m",
        roi_enabled=False,
        roi_box=(0.0, 0.0, 1.0, 0.4),
    )
    assert custom.roi_enabled is False
    assert custom.roi_box == (0.0, 0.0, 1.0, 0.4)


def test_eyes_payload_shape_remains_unchanged(tmp_path):
    config = VisionRequestConfig(
        api_config_id="cfg",
        api_base="http://offline.invalid/v1",
        api_path="/v1/chat/completions",
        api_key="k",
        model="m",
        timeout=11,
        prompt="p",
        system_prompt="s",
        sample_ms=700,
        min_duration_ms=1200,
    )
    payload = config.to_eyes_payload(tmp_path / "video.mp4", tmp_path / "out.json")
    assert payload == {
        "video_path": str(tmp_path / "video.mp4"),
        "sample_ms": 700,
        "min_duration_ms": 1200,
        "output_path": str(tmp_path / "out.json"),
        "api_config_id": "cfg",
        "api_base": "http://offline.invalid/v1",
        "api_path": "/v1/chat/completions",
        "api_key": "k",
        "model": "m",
        "timeout": 11,
        "prompt": "p",
        "system_prompt": "s",
    }
    assert "roi_enabled" not in payload
    assert "roi_box" not in payload


def test_vision_request_config_gateway_properties_and_legacy_eyes_view(tmp_path):
    from types import SimpleNamespace

    resolved = SimpleNamespace(model_ref="acme/vision-model")
    budget = SimpleNamespace(
        mode="declared",
        request_max_tokens=4321,
        request_timeout_seconds=55,
        visible_output_tokens=2048,
    )
    legacy = VisionRequestConfig(
        api_config_id="old-ocr",
        api_base="https://old.example.test/v1",
        api_path="/v1/chat/completions",
        api_key="old-key",
        model="old-model",
        timeout=77,
        prompt="old-prompt",
        system_prompt="old-system",
        sample_ms=333,
        min_duration_ms=444,
    )
    modern = VisionRequestConfig(
        api_config_id="old-ocr",
        api_base="https://new.example.test",
        api_path="/v1/messages",
        api_key="new-key",
        model="new-model",
        timeout=99,
        prompt="new-prompt",
        system_prompt="new-system",
        protocol="anthropic_messages",
        reasoning="off",
        use_gateway=True,
        resolved_model=resolved,
        budget_plan=budget,
        frame_timeout_seconds=55,
        request_max_tokens=4321,
        _legacy_config=legacy,
    )
    assert modern.gateway_enabled is True
    assert modern.resolved is resolved
    assert modern.budget is budget
    assert modern.model_ref == "acme/vision-model"
    assert modern.max_tokens == 4321
    assert modern.effective_timeout_seconds == 55

    modern_no_frame = VisionRequestConfig(
        use_gateway=True,
        resolved_model=resolved,
        budget_plan=budget,
    )
    assert modern_no_frame.effective_timeout_seconds == 55
    assert modern_no_frame.model_ref == "acme/vision-model"

    plain = VisionRequestConfig(timeout=17)
    assert plain.gateway_enabled is False
    assert plain.effective_timeout_seconds == 17
    assert plain.max_tokens is None
    assert plain.model_ref is None

    # Eyes payload uses the preserved legacy view and never catalog values.
    payload = modern.to_eyes_payload(tmp_path / "v.mp4", tmp_path / "out.srt")
    assert payload == {
        "video_path": str(tmp_path / "v.mp4"),
        "sample_ms": 333,
        "min_duration_ms": 444,
        "output_path": str(tmp_path / "out.srt"),
        "api_config_id": "old-ocr",
        "api_base": "https://old.example.test/v1",
        "api_path": "/v1/chat/completions",
        "api_key": "old-key",
        "model": "old-model",
        "timeout": 77,
        "prompt": "old-prompt",
        "system_prompt": "old-system",
    }
