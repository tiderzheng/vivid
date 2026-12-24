from __future__ import annotations

import json
from pathlib import Path

import pytest

from app.models.runtime import RuntimeOptions
from app.subsystems.summary import build_summary_prompt_config
from app.subsystems.summary.resolver import build_summary_provider_configs


def test_build_summary_prompt_config_from_store(tmp_path):
    prompts_path = tmp_path / "summary-prompts.json"
    prompts_path.write_text(
        json.dumps(
            {
                "selected_id": "brief",
                "items": [
                    {
                        "id": "brief",
                        "name": "简洁",
                        "system_prompt": "system-brief",
                        "user_prompt_template": "brief:\n{transcript}",
                    }
                ],
            },
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )
    options = RuntimeOptions(
        source="https://example.com/video",
        project_name="summary",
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
        vision_sample_ms=900,
        vision_min_duration_ms=1300,
        vision_api_configs_path=tmp_path / "api-configs.json",
        vision_prompts_path=tmp_path / "vision-prompts.json",
        transcription_presets_path=tmp_path / "presets.json",
        keep_files=True,
        summary_prompts_path=prompts_path,
    )

    resolved = build_summary_prompt_config(options)

    assert resolved.prompt_id == "brief"
    assert resolved.system_prompt == "system-brief"
    assert resolved.user_prompt_template == "brief:\n{transcript}"


def test_build_summary_prompt_config_prefers_runtime_overrides(tmp_path):
    prompts_path = tmp_path / "summary-prompts.json"
    prompts_path.write_text(
        json.dumps(
            {
                "selected_id": "brief",
                "items": [
                    {
                        "id": "brief",
                        "name": "简洁",
                        "system_prompt": "system-brief",
                        "user_prompt_template": "brief:\n{transcript}",
                    }
                ],
            },
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )
    options = RuntimeOptions(
        source="https://example.com/video",
        project_name="summary",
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
        vision_sample_ms=900,
        vision_min_duration_ms=1300,
        vision_api_configs_path=tmp_path / "api-configs.json",
        vision_prompts_path=tmp_path / "vision-prompts.json",
        transcription_presets_path=tmp_path / "presets.json",
        keep_files=True,
        summary_prompt_id="brief",
        summary_system_prompt="runtime-system",
        summary_user_prompt="runtime:\n{transcript}",
        summary_prompts_path=prompts_path,
    )

    resolved = build_summary_prompt_config(options)

    assert resolved.prompt_id == "brief"
    assert resolved.system_prompt == "runtime-system"
    assert resolved.user_prompt_template == "runtime:\n{transcript}"


def test_build_summary_provider_configs_from_store(tmp_path, monkeypatch):
    prompts_path = tmp_path / "summary-prompts.json"
    prompts_path.write_text('{"selected_id":"default","items":[]}', encoding="utf-8")
    providers_path = tmp_path / "summary-providers.json"
    providers_path.write_text(
        json.dumps(
            {
                "selected_id": "custom",
                "items": [
                    {
                        "id": "custom",
                        "name": "Custom OpenAI",
                        "base_url": "https://example.com/v1/chat/completions",
                        "model": "gpt-4.1-mini",
                        "api_key_env": "CUSTOM_API_KEY",
                    }
                ],
            },
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )
    monkeypatch.setenv("CUSTOM_API_KEY", "sk-custom")
    options = RuntimeOptions(
        source="https://example.com/video",
        project_name="summary",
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
        vision_sample_ms=900,
        vision_min_duration_ms=1300,
        vision_api_configs_path=tmp_path / "api-configs.json",
        vision_prompts_path=tmp_path / "vision-prompts.json",
        transcription_presets_path=tmp_path / "presets.json",
        keep_files=True,
        summary_prompts_path=prompts_path,
        summary_providers_path=providers_path,
    )

    resolved = build_summary_provider_configs(options)

    assert len(resolved) == 1
    assert resolved[0].provider_id == "custom"
    assert resolved[0].provider_name == "Custom OpenAI"
    assert resolved[0].base_url == "https://example.com/v1/chat/completions"
    assert resolved[0].model == "gpt-4.1-mini"
    assert resolved[0].api_key == "sk-custom"


def test_build_summary_provider_configs_falls_back_to_legacy_settings(tmp_path):
    options = RuntimeOptions(
        source="https://example.com/video",
        project_name="summary",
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
        siliconflow_api_key="sk-sf",
        dashscope_api_key="sk-ds",
        siliconflow_base_url="https://example.com/sf",
        dashscope_base_url="https://example.com/ds",
        siliconflow_model="model-a",
        dashscope_model="model-b",
        bili_script=tmp_path / "bili.py",
        douyin_script=tmp_path / "douyin.js",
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
        vision_sample_ms=900,
        vision_min_duration_ms=1300,
        vision_api_configs_path=tmp_path / "api-configs.json",
        vision_prompts_path=tmp_path / "vision-prompts.json",
        transcription_presets_path=tmp_path / "presets.json",
        keep_files=True,
    )

    resolved = build_summary_provider_configs(options)

    assert [item.provider_id for item in resolved] == ["siliconflow", "dashscope"]
    assert resolved[0].api_key == "sk-sf"
    assert resolved[1].api_key == "sk-ds"


def test_build_summary_provider_configs_respects_store_order_without_override(tmp_path, monkeypatch):
    providers_path = tmp_path / "summary-providers.json"
    providers_path.write_text(
        json.dumps(
            {
                "selected_id": "custom",
                "items": [
                    {
                        "id": "custom",
                        "name": "Custom OpenAI",
                        "base_url": "https://custom.example.com/v1/chat/completions",
                        "model": "custom-model",
                        "api_key_env": "CUSTOM_API_KEY",
                    },
                    {
                        "id": "siliconflow",
                        "name": "SiliconFlow",
                        "base_url": "https://store.example.com/v1/chat/completions",
                        "model": "store-model",
                        "api_key_env": "SILICONFLOW_API_KEY",
                    }
                ],
            },
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )
    monkeypatch.setenv("CUSTOM_API_KEY", "sk-custom")
    monkeypatch.setenv("SILICONFLOW_API_KEY", "sk-store")
    options = RuntimeOptions(
        source="https://example.com/video",
        project_name="summary",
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
        siliconflow_api_key="sk-runtime",
        dashscope_api_key=None,
        siliconflow_base_url="https://runtime.example.com/v1/chat/completions",
        dashscope_base_url="https://example.com/ds",
        siliconflow_model="runtime-model",
        dashscope_model="model-b",
        bili_script=tmp_path / "bili.py",
        douyin_script=tmp_path / "douyin.js",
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
        vision_sample_ms=900,
        vision_min_duration_ms=1300,
        vision_api_configs_path=tmp_path / "api-configs.json",
        vision_prompts_path=tmp_path / "vision-prompts.json",
        transcription_presets_path=tmp_path / "presets.json",
        keep_files=True,
        summary_providers_path=providers_path,
    )

    resolved = build_summary_provider_configs(options)

    assert [item.provider_id for item in resolved] == ["custom", "siliconflow"]
    assert resolved[0].base_url == "https://custom.example.com/v1/chat/completions"
    assert resolved[0].model == "custom-model"
    assert resolved[0].api_key == "sk-custom"
    assert resolved[1].base_url == "https://runtime.example.com/v1/chat/completions"
    assert resolved[1].model == "runtime-model"
    assert resolved[1].api_key == "sk-runtime"


@pytest.mark.parametrize("provider_id", ["siliconflow", "dashscope"])
@pytest.mark.parametrize("with_active_provider", [False, True])
def test_build_summary_provider_configs_respects_disabled_providers_with_runtime_key(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, provider_id: str, with_active_provider: bool,
) -> None:
    providers_path = tmp_path / "summary-providers.json"
    providers_path.write_text(
        json.dumps(
            {
                "items": [
                    {
                        "id": provider_id,
                        "name": "SiliconFlow",
                        "base_url": "https://store.example.com/v1/chat/completions",
                        "model": "store-model",
                        "api_key_env": f"{provider_id.upper()}_API_KEY",
                        "enabled": False,
                    }
                ] + ([{
                    "id": "custom",
                    "name": "Custom OpenAI",
                    "base_url": "https://custom.example.com/v1/chat/completions",
                    "model": "custom-model",
                    "api_key_env": "CUSTOM_API_KEY",
                }] if with_active_provider else []),
            },
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )
    monkeypatch.setenv("CUSTOM_API_KEY", "sk-custom")
    options = RuntimeOptions(
        source="https://example.com/video",
        project_name="summary",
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
        siliconflow_api_key="sk-runtime" if provider_id == "siliconflow" else None,
        dashscope_api_key="sk-runtime" if provider_id == "dashscope" else None,
        siliconflow_base_url="https://runtime.example.com/v1/chat/completions",
        dashscope_base_url="https://example.com/ds",
        siliconflow_model="runtime-model",
        dashscope_model="model-b",
        bili_script=tmp_path / "bili.py",
        douyin_script=tmp_path / "douyin.js",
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
        vision_sample_ms=900,
        vision_min_duration_ms=1300,
        vision_api_configs_path=tmp_path / "api-configs.json",
        vision_prompts_path=tmp_path / "vision-prompts.json",
        transcription_presets_path=tmp_path / "presets.json",
        keep_files=True,
        summary_providers_path=providers_path,
    )

    resolved = build_summary_provider_configs(options)

    assert [item.provider_id for item in resolved] == (["custom"] if with_active_provider else [])


def test_build_summary_provider_configs_uses_store_model_for_runtime_siliconflow_key(tmp_path, monkeypatch):
    providers_path = tmp_path / "summary-providers.json"
    providers_path.write_text(
        json.dumps(
            {
                "items": [
                    {
                        "id": "siliconflow",
                        "name": "SiliconFlow",
                        "base_url": "https://store.example.com/v1/chat/completions",
                        "model": "store-model",
                        "api_key_env": "SILICONFLOW_API_KEY",
                    }
                ],
            },
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )
    monkeypatch.setenv("SILICONFLOW_API_KEY", "sk-store")
    options = RuntimeOptions(
        source="https://example.com/video",
        project_name="summary",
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
        siliconflow_api_key="sk-runtime",
        dashscope_api_key=None,
        siliconflow_base_url="https://api.siliconflow.cn/v1/chat/completions",
        dashscope_base_url="https://example.com/ds",
        siliconflow_model=None,
        dashscope_model="model-b",
        bili_script=tmp_path / "bili.py",
        douyin_script=tmp_path / "douyin.js",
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
        vision_sample_ms=900,
        vision_min_duration_ms=1300,
        vision_api_configs_path=tmp_path / "api-configs.json",
        vision_prompts_path=tmp_path / "vision-prompts.json",
        transcription_presets_path=tmp_path / "presets.json",
        keep_files=True,
        summary_providers_path=providers_path,
    )

    resolved = build_summary_provider_configs(options)

    assert len(resolved) == 1
    assert resolved[0].provider_id == "siliconflow"
    assert resolved[0].base_url == "https://store.example.com/v1/chat/completions"
    assert resolved[0].model == "store-model"
    assert resolved[0].api_key == "sk-runtime"


def test_build_summary_provider_configs_keeps_key_only_override_on_store_provider(tmp_path, monkeypatch):
    providers_path = tmp_path / "summary-providers.json"
    providers_path.write_text(
        json.dumps(
            {
                "items": [
                    {
                        "id": "siliconflow",
                        "name": "SiliconFlow",
                        "base_url": "https://store.example.com/v1/chat/completions",
                        "model": "store-model",
                        "api_key_env": "SILICONFLOW_API_KEY",
                    }
                ],
            },
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )
    monkeypatch.delenv("SILICONFLOW_API_KEY", raising=False)
    options = RuntimeOptions(
        source="https://example.com/video",
        project_name="summary",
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
        siliconflow_api_key="sk-runtime",
        dashscope_api_key=None,
        siliconflow_base_url="https://api.siliconflow.cn/v1/chat/completions",
        dashscope_base_url="https://example.com/ds",
        siliconflow_model=None,
        dashscope_model="model-b",
        bili_script=tmp_path / "bili.py",
        douyin_script=tmp_path / "douyin.js",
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
        vision_sample_ms=900,
        vision_min_duration_ms=1300,
        vision_api_configs_path=tmp_path / "api-configs.json",
        vision_prompts_path=tmp_path / "vision-prompts.json",
        transcription_presets_path=tmp_path / "presets.json",
        keep_files=True,
        summary_providers_path=providers_path,
        summary_provider_override=False,
    )

    resolved = build_summary_provider_configs(options)

    assert len(resolved) == 1
    assert resolved[0].provider_id == "siliconflow"
    assert resolved[0].base_url == "https://store.example.com/v1/chat/completions"
    assert resolved[0].model == "store-model"
    assert resolved[0].api_key == "sk-runtime"


def test_build_summary_provider_configs_uses_web_override_as_only_provider(tmp_path, monkeypatch):
    providers_path = tmp_path / "summary-providers.json"
    providers_path.write_text(
        json.dumps(
            {
                "items": [
                    {
                        "id": "siliconflow",
                        "name": "SiliconFlow",
                        "base_url": "https://store.example.com/v1/chat/completions",
                        "model": "store-model",
                        "api_key_env": "SILICONFLOW_API_KEY",
                    }
                ],
            },
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )
    monkeypatch.setenv("SILICONFLOW_API_KEY", "sk-store")
    options = RuntimeOptions(
        source="https://example.com/video",
        project_name="summary",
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
        siliconflow_api_key="sk-runtime",
        dashscope_api_key=None,
        siliconflow_base_url="https://runtime.example.com/v1/chat/completions",
        dashscope_base_url="https://example.com/ds",
        siliconflow_model="runtime-model",
        dashscope_model="model-b",
        bili_script=tmp_path / "bili.py",
        douyin_script=tmp_path / "douyin.js",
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
        vision_sample_ms=900,
        vision_min_duration_ms=1300,
        vision_api_configs_path=tmp_path / "api-configs.json",
        vision_prompts_path=tmp_path / "vision-prompts.json",
        transcription_presets_path=tmp_path / "presets.json",
        keep_files=True,
        summary_providers_path=providers_path,
        summary_provider_override=True,
    )

    resolved = build_summary_provider_configs(options)

    assert [item.provider_id for item in resolved] == ["web-summary"]
    assert resolved[0].base_url == "https://runtime.example.com/v1/chat/completions"
    assert resolved[0].model == "runtime-model"
    assert resolved[0].api_key == "sk-runtime"


def test_build_summary_provider_configs_web_override_uses_matching_env_key(tmp_path, monkeypatch):
    providers_path = tmp_path / "summary-providers.json"
    providers_path.write_text(
        json.dumps(
            {
                "items": [
                    {
                        "id": "siliconflow",
                        "name": "SiliconFlow",
                        "base_url": "https://store.example.com/v1/chat/completions",
                        "model": "store-model",
                        "api_key_env": "SILICONFLOW_API_KEY",
                    }
                ],
            },
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )
    monkeypatch.setenv("SILICONFLOW_API_KEY", "sk-store")
    options = RuntimeOptions(
        source="https://example.com/video",
        project_name="summary",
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
        siliconflow_base_url="https://store.example.com/v1/chat/completions",
        dashscope_base_url="https://example.com/ds",
        siliconflow_model="store-model",
        dashscope_model="model-b",
        bili_script=tmp_path / "bili.py",
        douyin_script=tmp_path / "douyin.js",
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
        vision_sample_ms=900,
        vision_min_duration_ms=1300,
        vision_api_configs_path=tmp_path / "api-configs.json",
        vision_prompts_path=tmp_path / "vision-prompts.json",
        transcription_presets_path=tmp_path / "presets.json",
        keep_files=True,
        summary_providers_path=providers_path,
        summary_provider_override=True,
    )

    resolved = build_summary_provider_configs(options)

    assert [item.provider_id for item in resolved] == ["web-summary"]
    assert resolved[0].api_key == "sk-store"


def test_build_summary_provider_configs_preserves_managed_provider_identity(tmp_path):
    options = RuntimeOptions(
        source="https://example.com/video",
        project_name="summary",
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
        siliconflow_api_key="sk-openai",
        dashscope_api_key=None,
        siliconflow_base_url="https://api.openai.com/v1/chat/completions",
        dashscope_base_url="https://example.com/ds",
        siliconflow_model="gpt-demo",
        dashscope_model="model-b",
        bili_script=tmp_path / "bili.py",
        douyin_script=tmp_path / "douyin.js",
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
        vision_sample_ms=900,
        vision_min_duration_ms=1300,
        vision_api_configs_path=tmp_path / "api-configs.json",
        vision_prompts_path=tmp_path / "vision-prompts.json",
        transcription_presets_path=tmp_path / "presets.json",
        keep_files=True,
        summary_provider_override=True,
        summary_provider_id="openai",
        summary_provider_name="OpenAI",
    )

    resolved = build_summary_provider_configs(options)

    assert [item.provider_id for item in resolved] == ["openai"]
    assert resolved[0].provider_name == "OpenAI"
    assert resolved[0].base_url == "https://api.openai.com/v1/chat/completions"
    assert resolved[0].model == "gpt-demo"
    assert resolved[0].api_key == "sk-openai"


# --------------------------------------------------------------------------
# summarize_transcript integration with resolved prompts/providers (t5)
# --------------------------------------------------------------------------

_SUMMARY_JSON = {
    "title": "最终标题",
    "overview": "完整概览",
    "core_points": ["观点1", "观点2", "观点3"],
    "controversies": ["争议1"],
    "action_suggestions": ["建议1", "建议2", "建议3"],
    "playful_comment": "俏皮点评",
}
_FINAL_SYSTEM = "resolver-runtime-system"
_FINAL_TEMPLATE = "RESOLVE:\n{transcript}"
_FINAL_PREFIX = "RESOLVE:\n"


class _Resp:
    def __init__(self, content: str) -> None:
        self.status_code = 200
        self.text = content
        self._content = content

    def raise_for_status(self) -> None:
        return None

    def json(self) -> dict:
        return {"choices": [{"message": {"content": self._content}}]}

    def close(self) -> None:
        return None


def _resolver_options(tmp_path, **overrides):
    defaults = dict(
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
        siliconflow_api_key="test-key",
        dashscope_api_key=None,
        siliconflow_base_url="https://api.example.com",
        dashscope_base_url="https://api.example.com",
        siliconflow_model="test-model",
        dashscope_model="test-model",
        bili_script=tmp_path / "bili.py",
        douyin_script=tmp_path / "douyin.js",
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
        vision_sample_ms=900,
        vision_min_duration_ms=1300,
        vision_api_configs_path=tmp_path / "api-configs.json",
        vision_prompts_path=tmp_path / "vision-prompts.json",
        transcription_presets_path=tmp_path / "presets.json",
        keep_files=True,
    )
    defaults.update(overrides)
    return RuntimeOptions(**defaults)


def test_summarize_transcript_uses_resolved_prompt_and_provider_and_reports_degradation(tmp_path, monkeypatch):
    import requests

    from app.pipeline.summarization import summarize_transcript

    calls: list[dict] = []

    def fake_post(url, **kwargs):
        payload = kwargs["json"]
        calls.append({"url": url, "messages": payload["messages"], "model": payload["model"]})
        return _Resp(json.dumps(_SUMMARY_JSON, ensure_ascii=False))

    monkeypatch.setattr(requests, "post", fake_post)
    options = _resolver_options(
        tmp_path,
        summary_system_prompt=_FINAL_SYSTEM,
        summary_user_prompt=_FINAL_TEMPLATE,
    )
    events: list[tuple] = []

    result = summarize_transcript(
        options,
        "这里是逐字稿。",
        event_callback=lambda stage, message, data=None: events.append((stage, message, data)),
    )

    assert len(calls) == 1
    assert calls[0]["messages"][0]["content"] == _FINAL_SYSTEM
    assert calls[0]["messages"][1]["content"] == _FINAL_PREFIX + "这里是逐字稿。"
    assert calls[0]["model"] == "test-model"
    assert calls[0]["url"] == "https://api.example.com/v1/chat/completions"
    assert result.provider == "SiliconFlow test-model"
    assert result.title == "最终标题"
    assert result.degradation.strategy == "single_pass"
    assert result.degradation.degraded is False
    assert result.to_payload()["degradation"]["coverage"]["complete"] is True
    completed = [event for event in events if event[0] == "summary_provider_completed"]
    assert completed[-1][2]["provider"] == "SiliconFlow test-model"
    assert completed[-1][2]["degradation"]["provider_fallback"] is False
    assert "summary_fallback_used" not in [event[0] for event in events]


def test_summarize_transcript_provider_failure_is_rule_based_fallback_in_events(tmp_path, monkeypatch):
    import requests

    from app.pipeline.summarization import summarize_transcript

    def fake_post(url, **kwargs):
        raise requests.ConnectionError("endpoint unreachable using Bearer sk-test-key")

    monkeypatch.setattr(requests, "post", fake_post)
    options = _resolver_options(
        tmp_path,
        summary_system_prompt=_FINAL_SYSTEM,
        summary_user_prompt=_FINAL_TEMPLATE,
    )
    events: list[tuple] = []

    result = summarize_transcript(
        options,
        "这里是逐字稿。只有两句话。",
        event_callback=lambda stage, message, data=None: events.append((stage, message, data)),
    )

    assert result.provider == "rule-based fallback"
    assert result.degradation.provider_fallback is True
    assert result.degradation.degraded is True
    assert result.degradation.strategy == "rule_based_fallback"
    assert [reason.code for reason in result.degradation.reasons] == ["summary_provider_failed"]
    stages = [event[0] for event in events]
    assert "summary_provider_failed" in stages
    assert "summary_fallback_used" in stages
    assert "summary_degraded" in stages
    fallback = [event for event in events if event[0] == "summary_fallback_used"][-1][2]
    assert fallback["provider"] == "rule-based fallback"
    assert fallback["provider_attempts"][0]["error_type"] == "connection_error"
    assert "sk-test-key" not in str(fallback)
    completed = [event for event in events if event[0] == "summary_provider_completed"][-1][2]
    assert completed["provider"] == "rule-based fallback"
    assert completed["degradation"]["provider_fallback"] is True


def test_summarize_transcript_long_input_uses_resolved_prompt_for_final_reduce(tmp_path, monkeypatch):
    import requests

    from app.pipeline.summarization import summarize_transcript

    calls: list[dict] = []

    def fake_post(url, **kwargs):
        payload = kwargs["json"]
        system = payload["messages"][0]["content"]
        user = payload["messages"][1]["content"]
        calls.append({"system": system, "user": user})
        if system == _FINAL_SYSTEM:
            content = json.dumps(_SUMMARY_JSON, ensure_ascii=False)
        else:
            content = "NOTE"
        return _Resp(content)

    monkeypatch.setattr(requests, "post", fake_post)
    transcript = "\n\n".join(f"第{index}段。" + ("长文内容用于验证分层摘要。" * 12) for index in range(1, 13))
    options = _resolver_options(
        tmp_path,
        llm_max_chars=150,
        summary_system_prompt=_FINAL_SYSTEM,
        summary_user_prompt=_FINAL_TEMPLATE,
    )

    result = summarize_transcript(options, transcript)

    final_calls = [call for call in calls if call["system"] == _FINAL_SYSTEM]
    assert len(final_calls) == 1
    assert final_calls[0]["user"].startswith(_FINAL_PREFIX)
    assert len(final_calls[0]["user"][len(_FINAL_PREFIX):]) <= 150
    assert len(calls) > len(final_calls), "map calls used a separate chunk prompt"
    assert result.provider == "SiliconFlow test-model"
    assert result.degradation.strategy == "hierarchical"
    assert result.degradation.degraded is False
    assert result.degradation.coverage.complete is True
    assert result.degradation.coverage.chunks_total == len(calls) - len(final_calls)
    assert result.degradation.coverage.input_chars == len(transcript)
    assert result.degradation.coverage.covered_chars == len(transcript)
