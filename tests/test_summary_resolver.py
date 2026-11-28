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
