from __future__ import annotations

from dataclasses import fields
from pathlib import Path

import pytest

from app.config import Settings, load_settings
from app.models.runtime import (
    RuntimeOptions,
    normalize_model_ref,
    normalize_reasoning_override,
    validate_llm_max_chars,
)
from app.runtime_factory import build_runtime_options

_NEW_FIELDS = (
    "models_config_path",
    "summary_model_ref",
    "calibration_model_ref",
    "vision_model_ref",
    "summary_reasoning",
    "calibration_reasoning",
)

_OVERRIDE_ENV = (
    "VIVID_MODELS_CONFIG_FILE",
    "VIVID_SUMMARY_MODEL_REF",
    "VIVID_CALIBRATION_MODEL_REF",
    "VIVID_VISION_MODEL_REF",
    "VIVID_SUMMARY_REASONING",
    "VIVID_CALIBRATION_REASONING",
    "VIVID_VISION_REASONING",
    "VIVID_LLM_MAX_CHARS",
)


def _clear_override_env(monkeypatch) -> None:
    for name in _OVERRIDE_ENV:
        monkeypatch.delenv(name, raising=False)


def _legacy_settings(tmp_path: Path, **overrides) -> Settings:
    """Settings built with the pre-v2 constructor fields only."""
    values = dict(
        repo_root=tmp_path,
        tools_root=tmp_path,
        data_dir=tmp_path / "data",
        ffmpeg_bin="ffmpeg",
        whisper_root=None,
        ears4_api="http://127.0.0.1:7860",
        eyes_api="http://127.0.0.1:9531",
        default_format="both",
        default_model="large-v3-turbo",
        language="zh",
        transcription_preset_id=None,
        acquisition_mode="auto",
        transcription_backend="internal",
        transcription_device=None,
        transcription_task=None,
        transcription_extract_audio=True,
        transcription_output_dir=None,
        transcribe_timeout=1800,
        ocr_timeout=600,
        llm_max_chars=8000,
        siliconflow_base_url="https://example.com/sf",
        dashscope_base_url="https://example.com/ds",
        siliconflow_model="model-a",
        dashscope_model="model-b",
        siliconflow_api_key=None,
        dashscope_api_key=None,
        bili_script=tmp_path / "bili.py",
        douyin_script=tmp_path / "douyin.js",
        vision_api_config_id=None,
        vision_backend="internal",
        vision_api_base=None,
        vision_api_path=None,
        vision_api_key=None,
        vision_model=None,
        vision_timeout=60,
        vision_prompt_id=None,
        vision_prompt=None,
        vision_system_prompt=None,
        vision_sample_ms=800,
        vision_min_duration_ms=1200,
        vision_api_configs_path=tmp_path / "configs" / "vision" / "api_configs.json",
        vision_prompts_path=tmp_path / "configs" / "vision" / "prompts.json",
        transcription_presets_path=tmp_path / "configs" / "transcription" / "presets.json",
        bili_cookie=None,
        sessdata=None,
    )
    values.update(overrides)
    return Settings(**values)


def _legacy_runtime_kwargs(tmp_path: Path, **overrides) -> dict:
    """RuntimeOptions kwargs using only the pre-v2 constructor fields."""
    values = {
        "source": "https://example.com/video",
        "project_name": "case",
        "data_dir": tmp_path,
        "output_format": "both",
        "whisper_model": "base",
        "forced_platform": "generic",
        "ffmpeg_bin": "ffmpeg",
        "whisper_root": None,
        "ears4_api": "http://127.0.0.1:7860",
        "eyes_api": "http://127.0.0.1:9531",
        "language": "zh",
        "transcription_preset_id": None,
        "acquisition_mode": "auto",
        "transcription_backend": "auto",
        "transcription_device": None,
        "transcription_task": None,
        "transcription_extract_audio": None,
        "transcription_output_dir": None,
        "transcribe_timeout": 30,
        "ocr_timeout": 30,
        "llm_max_chars": 8000,
        "siliconflow_api_key": None,
        "dashscope_api_key": None,
        "siliconflow_base_url": "https://example.com/sf",
        "dashscope_base_url": "https://example.com/ds",
        "siliconflow_model": "model-a",
        "dashscope_model": "model-b",
        "bili_script": tmp_path / "bili.py",
        "douyin_script": tmp_path / "douyin.js",
        "vision_api_config_id": None,
        "vision_backend": "auto",
        "vision_api_base": None,
        "vision_api_path": None,
        "vision_api_key": None,
        "vision_model": None,
        "vision_timeout": None,
        "vision_prompt_id": None,
        "vision_prompt": None,
        "vision_system_prompt": None,
        "vision_sample_ms": 800,
        "vision_min_duration_ms": 1200,
        "vision_api_configs_path": tmp_path / "api_configs.json",
        "vision_prompts_path": tmp_path / "prompts.json",
        "transcription_presets_path": tmp_path / "presets.json",
        "keep_files": True,
    }
    values.update(overrides)
    return values


def _set_settings_overrides(settings: Settings, tmp_path: Path) -> None:
    settings.models_config_path = tmp_path / "settings-catalog.json"
    settings.summary_model_ref = "cnki/deepseek"
    settings.calibration_model_ref = "siliconflow/deepseek-ai/DeepSeek-V4-Flash"
    settings.vision_model_ref = "cnki/deepseek"
    settings.summary_reasoning = "high"
    settings.calibration_reasoning = "medium"
    settings.vision_reasoning = "low"
    settings.llm_max_chars = 4096


def test_legacy_settings_and_runtime_options_defaults(tmp_path):
    settings = _legacy_settings(tmp_path)

    assert settings.llm_max_chars == 8000
    assert settings.models_config_path == tmp_path / "configs" / "models" / "catalog.json"
    for name in _NEW_FIELDS[1:]:
        assert getattr(settings, name) is None
    assert settings.vision_reasoning is None
    assert [field.name for field in fields(Settings)][-len(_NEW_FIELDS):] == list(_NEW_FIELDS)

    options = RuntimeOptions(**_legacy_runtime_kwargs(tmp_path))

    assert options.llm_max_chars == 8000
    for name in _NEW_FIELDS:
        assert getattr(options, name) is None
    assert options.vision_reasoning is None
    assert [field.name for field in fields(RuntimeOptions)][-len(_NEW_FIELDS):] == list(_NEW_FIELDS)


def test_load_settings_reads_model_override_env(tmp_path, monkeypatch):
    _clear_override_env(monkeypatch)
    models_file = tmp_path / "custom-catalog.json"
    monkeypatch.setenv("VIVID_MODELS_CONFIG_FILE", str(models_file))
    monkeypatch.setenv("VIVID_SUMMARY_MODEL_REF", "  cnki/deepseek  ")
    monkeypatch.setenv("VIVID_CALIBRATION_MODEL_REF", "siliconflow/deepseek-ai/DeepSeek-V4-Flash")
    monkeypatch.setenv("VIVID_VISION_MODEL_REF", "cnki/deepseek")
    monkeypatch.setenv("VIVID_SUMMARY_REASONING", "HIGH")
    monkeypatch.setenv("VIVID_CALIBRATION_REASONING", "none")
    monkeypatch.setenv("VIVID_VISION_REASONING", "disabled")
    monkeypatch.setenv("VIVID_LLM_MAX_CHARS", "0")

    settings = load_settings()

    assert settings.models_config_path == models_file
    assert settings.summary_model_ref == "cnki/deepseek"
    assert settings.calibration_model_ref == "siliconflow/deepseek-ai/DeepSeek-V4-Flash"
    assert settings.vision_model_ref == "cnki/deepseek"
    assert settings.summary_reasoning == "high"
    assert settings.calibration_reasoning == "off"
    assert settings.vision_reasoning == "off"
    assert settings.llm_max_chars == 0


def test_load_settings_empty_model_override_env_uses_defaults(monkeypatch):
    _clear_override_env(monkeypatch)
    for name in _OVERRIDE_ENV:
        monkeypatch.setenv(name, "   ")

    settings = load_settings()

    assert settings.models_config_path == settings.repo_root / "configs" / "models" / "catalog.json"
    for name in _NEW_FIELDS[1:]:
        assert getattr(settings, name) is None
    assert settings.vision_reasoning is None
    assert settings.llm_max_chars == 8000


@pytest.mark.parametrize("raw", ["-1", "-8000", "abc", "1.5x"])
def test_load_settings_rejects_negative_or_non_integer_llm_max_chars(monkeypatch, raw):
    _clear_override_env(monkeypatch)
    monkeypatch.setenv("VIVID_LLM_MAX_CHARS", raw)

    with pytest.raises(ValueError, match="VIVID_LLM_MAX_CHARS|llm_max_chars"):
        load_settings()


@pytest.mark.parametrize(
    ("env_name", "bad_value"),
    [
        ("VIVID_SUMMARY_REASONING", "extreme"),
        ("VIVID_CALIBRATION_REASONING", "auto"),
        ("VIVID_VISION_REASONING", "turbo"),
        ("VIVID_SUMMARY_MODEL_REF", "cnki"),
        ("VIVID_CALIBRATION_MODEL_REF", "CNKI/deepseek"),
        ("VIVID_VISION_MODEL_REF", "cnki/"),
        ("VIVID_SUMMARY_MODEL_REF", "a" * 65 + "/model"),
        ("VIVID_CALIBRATION_MODEL_REF", "p/" + "m" * 199),
        ("VIVID_VISION_MODEL_REF", "cnki /deepseek"),
    ],
)
def test_load_settings_rejects_invalid_model_override_env(monkeypatch, env_name, bad_value):
    _clear_override_env(monkeypatch)
    monkeypatch.setenv(env_name, bad_value)

    with pytest.raises(ValueError):
        load_settings()


def test_factory_inherits_settings_overrides(tmp_path):
    settings = _legacy_settings(tmp_path)
    _set_settings_overrides(settings, tmp_path)

    options = build_runtime_options(settings, {"source": "https://example.com/video"})

    assert options.models_config_path == tmp_path / "settings-catalog.json"
    assert options.summary_model_ref == "cnki/deepseek"
    assert options.calibration_model_ref == "siliconflow/deepseek-ai/DeepSeek-V4-Flash"
    assert options.vision_model_ref == "cnki/deepseek"
    assert options.summary_reasoning == "high"
    assert options.calibration_reasoning == "medium"
    assert options.vision_reasoning == "low"
    assert options.llm_max_chars == 4096


def test_factory_values_override_settings_and_normalize(tmp_path):
    settings = _legacy_settings(tmp_path)
    _set_settings_overrides(settings, tmp_path)
    values_path = tmp_path / "values-catalog.json"
    ignored_path = tmp_path / "ignored-models-file.json"

    options = build_runtime_options(
        settings,
        {
            "source": "https://example.com/video",
            "models_config_path": str(values_path),
            "models_file": str(ignored_path),
            "summary_model_ref": "  siliconflow/deepseek-ai/DeepSeek-V4-Flash  ",
            "calibration_model_ref": "cnki/deepseek",
            "vision_model_ref": "cnki/deepseek",
            "summary_reasoning": " HIGH ",
            "calibration_reasoning": "none",
            "vision_reasoning": "Disabled",
            "llm_max_chars": "0",
        },
    )

    assert options.models_config_path == values_path
    assert options.summary_model_ref == "siliconflow/deepseek-ai/DeepSeek-V4-Flash"
    assert options.calibration_model_ref == "cnki/deepseek"
    assert options.vision_model_ref == "cnki/deepseek"
    assert options.summary_reasoning == "high"
    assert options.calibration_reasoning == "off"
    assert options.vision_reasoning == "off"
    assert options.llm_max_chars == 0


def test_factory_models_file_alias_and_precedence(tmp_path):
    settings = _legacy_settings(tmp_path)
    canonical = tmp_path / "canonical.json"
    alias = tmp_path / "alias.json"

    alias_options = build_runtime_options(
        settings,
        {"source": "https://example.com/video", "models_file": str(alias)},
    )
    assert alias_options.models_config_path == alias
    assert alias_options.models_config_path == alias.expanduser()

    canonical_options = build_runtime_options(
        settings,
        {
            "source": "https://example.com/video",
            "models_config_path": str(canonical),
            "models_file": str(alias),
        },
    )
    assert canonical_options.models_config_path == canonical

    empty_canonical_options = build_runtime_options(
        settings,
        {
            "source": "https://example.com/video",
            "models_config_path": "   ",
            "models_file": str(alias),
        },
    )
    assert empty_canonical_options.models_config_path == alias


def test_factory_empty_values_fall_back_to_settings(tmp_path):
    settings = _legacy_settings(tmp_path)
    _set_settings_overrides(settings, tmp_path)

    options = build_runtime_options(
        settings,
        {
            "source": "https://example.com/video",
            "models_config_path": "",
            "models_file": "   ",
            "summary_model_ref": "",
            "calibration_model_ref": "  ",
            "vision_model_ref": None,
            "summary_reasoning": "",
            "calibration_reasoning": "   ",
            "vision_reasoning": None,
            "llm_max_chars": "",
        },
    )

    assert options.models_config_path == tmp_path / "settings-catalog.json"
    assert options.summary_model_ref == "cnki/deepseek"
    assert options.calibration_model_ref == "siliconflow/deepseek-ai/DeepSeek-V4-Flash"
    assert options.vision_model_ref == "cnki/deepseek"
    assert options.summary_reasoning == "high"
    assert options.calibration_reasoning == "medium"
    assert options.vision_reasoning == "low"
    assert options.llm_max_chars == 4096


@pytest.mark.parametrize(
    ("field_name", "bad_value"),
    [
        ("summary_model_ref", "cnki"),
        ("calibration_model_ref", "cnki/"),
        ("vision_model_ref", "CNKI/deepseek"),
        ("summary_model_ref", "bad provider/deepseek"),
        ("calibration_model_ref", "p/" + "m" * 199),
        ("summary_reasoning", "extreme"),
        ("calibration_reasoning", "auto"),
        ("vision_reasoning", "turbo"),
    ],
)
def test_factory_rejects_invalid_overrides(tmp_path, field_name, bad_value):
    settings = _legacy_settings(tmp_path)

    with pytest.raises(ValueError, match=field_name):
        build_runtime_options(
            settings,
            {"source": "https://example.com/video", field_name: bad_value},
        )


def test_factory_rejects_invalid_values_mutated_into_settings(tmp_path):
    settings = _legacy_settings(tmp_path)
    settings.summary_reasoning = "extreme"
    with pytest.raises(ValueError, match="summary_reasoning"):
        build_runtime_options(settings, {"source": "https://example.com/video"})

    settings = _legacy_settings(tmp_path)
    settings.vision_model_ref = "not-a-ref"
    with pytest.raises(ValueError, match="vision_model_ref"):
        build_runtime_options(settings, {"source": "https://example.com/video"})


def test_factory_llm_max_chars_zero_auto_and_negative_rejection(tmp_path):
    settings = _legacy_settings(tmp_path)

    assert build_runtime_options(
        settings, {"source": "https://example.com/video"}
    ).llm_max_chars == 8000
    assert build_runtime_options(
        settings, {"source": "https://example.com/video", "llm_max_chars": 0}
    ).llm_max_chars == 0
    assert build_runtime_options(
        settings, {"source": "https://example.com/video", "llm_max_chars": "0"}
    ).llm_max_chars == 0

    for bad in (-1, "-1", -8000, "-8000"):
        with pytest.raises(ValueError, match="llm_max_chars"):
            build_runtime_options(
                settings, {"source": "https://example.com/video", "llm_max_chars": bad}
            )

    settings.llm_max_chars = -1
    with pytest.raises(ValueError, match="llm_max_chars"):
        build_runtime_options(settings, {"source": "https://example.com/video"})
    # An explicit valid task value overrides even a mutated invalid default.
    assert build_runtime_options(
        settings, {"source": "https://example.com/video", "llm_max_chars": 0}
    ).llm_max_chars == 0


def test_factory_legacy_values_still_work(tmp_path):
    settings = _legacy_settings(tmp_path)

    options = build_runtime_options(
        settings,
        {
            "source": "https://example.com/video",
            "summary_api_base": "https://legacy.example.com/v1/chat/completions",
            "summary_model": "legacy-model",
            "vision_protocol": "openai_chat",
            "vision_reasoning": "high",
            "llm_max_chars": 2000,
        },
    )

    assert options.summary_provider_override is True
    assert options.siliconflow_base_url == "https://legacy.example.com/v1/chat/completions"
    assert options.siliconflow_model == "legacy-model"
    assert options.vision_protocol == "openai_chat"
    assert options.vision_reasoning == "high"
    assert options.llm_max_chars == 2000
    assert options.models_config_path == tmp_path / "configs" / "models" / "catalog.json"
    assert options.summary_model_ref is None
    assert options.calibration_model_ref is None
    assert options.vision_model_ref is None
    assert options.summary_reasoning is None
    assert options.calibration_reasoning is None


def test_direct_dataclass_construction_validates_and_normalizes(tmp_path):
    options = RuntimeOptions(
        **_legacy_runtime_kwargs(
            tmp_path,
            llm_max_chars=0,
            summary_model_ref="  cnki/deepseek  ",
            calibration_model_ref="siliconflow/deepseek-ai/DeepSeek-V4-Flash",
            vision_model_ref="cnki/deepseek",
            summary_reasoning="HIGH",
            calibration_reasoning="false",
            vision_reasoning="max",
            models_config_path=str(tmp_path / "direct.json"),
        )
    )
    assert options.llm_max_chars == 0
    assert options.summary_model_ref == "cnki/deepseek"
    assert options.calibration_model_ref == "siliconflow/deepseek-ai/DeepSeek-V4-Flash"
    assert options.vision_model_ref == "cnki/deepseek"
    assert options.summary_reasoning == "high"
    assert options.calibration_reasoning == "off"
    assert options.vision_reasoning == "max"
    assert options.models_config_path == tmp_path / "direct.json"

    with pytest.raises(ValueError, match="llm_max_chars"):
        RuntimeOptions(**_legacy_runtime_kwargs(tmp_path, llm_max_chars=-1))
    with pytest.raises(ValueError, match="summary_model_ref"):
        RuntimeOptions(**_legacy_runtime_kwargs(tmp_path, summary_model_ref="invalid"))
    with pytest.raises(ValueError, match="vision_reasoning"):
        RuntimeOptions(**_legacy_runtime_kwargs(tmp_path, vision_reasoning="turbo"))

    settings = _legacy_settings(tmp_path)
    assert settings.models_config_path == tmp_path / "configs" / "models" / "catalog.json"
    with pytest.raises(ValueError, match="llm_max_chars"):
        _legacy_settings(tmp_path, llm_max_chars=-1)
    with pytest.raises(ValueError, match="summary_reasoning"):
        _legacy_settings(tmp_path, summary_reasoning="extreme")


@pytest.mark.parametrize(
    ("raw", "expected"),
    [
        (None, None),
        ("", None),
        ("   ", None),
        ("off", "off"),
        ("none", "off"),
        ("disabled", "off"),
        ("disable", "off"),
        ("false", "off"),
        ("off", "off"),
        ("LOW", "low"),
        ("medium", "medium"),
        (" High ", "high"),
        ("xhigh", "xhigh"),
        ("max", "max"),
    ],
)
def test_normalize_reasoning_override_levels(raw, expected):
    assert normalize_reasoning_override(raw) == expected


def test_normalize_helpers_validation_and_path_expansion(tmp_path):
    assert normalize_model_ref(None) is None
    assert normalize_model_ref("  ") is None
    assert normalize_model_ref("  cnki/deepseek  ") == "cnki/deepseek"
    assert normalize_model_ref("siliconflow/deepseek-ai/DeepSeek-V4-Flash") == (
        "siliconflow/deepseek-ai/DeepSeek-V4-Flash"
    )
    for bad in ("cnki", "cnki/", "/deepseek", "CNKI/deepseek", "cnki /deepseek", "p/" + "m" * 199, "a" * 65 + "/model"):
        with pytest.raises(ValueError):
            normalize_model_ref(bad)
    assert validate_llm_max_chars(0) == 0
    assert validate_llm_max_chars("0") == 0
    assert validate_llm_max_chars("8000") == 8000
    for bad_llm in (-1, "-1", "abc", None):
        with pytest.raises(ValueError):
            validate_llm_max_chars(bad_llm)
    expanded = build_runtime_options(
        _legacy_settings(tmp_path),
        {"source": "https://example.com/video", "models_file": "~/catalog.json"},
    )
    assert expanded.models_config_path == Path("~/catalog.json").expanduser()
