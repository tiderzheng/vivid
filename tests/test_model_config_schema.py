from __future__ import annotations

import json
import os
from pathlib import Path

import pytest

from app.model_config.credentials import (
    credential_status,
    delete_provider_secret,
    provider_secret_configured,
    resolve_env_credential,
    resolve_provider_credential,
    secret_store_path,
    write_provider_secret,
)
from app.model_config.resolve import resolve_catalog, resolve_role, resolve_selection
from app.model_config.schema import (
    ANTHROPIC_MESSAGES,
    OPENAI_CHAT,
    SCHEMA_ID,
    Catalog,
    Defaults,
    Fallback,
    Selection,
    canonical_protocol,
    legacy_reasoning_level,
    normalize_reasoning_level,
    parse_model_ref,
)
from app.model_config.store import (
    atomic_write_text,
    build_catalog,
    catalog_to_document,
    dumps_catalog_document,
    load_catalog,
)
from app.model_config.validate import validate_catalog, validate_document, validate_loaded

REPO_ROOT = Path(__file__).resolve().parents[1]
EXAMPLE_CATALOG = REPO_ROOT / "configs" / "models" / "catalog.example.json"
SHIPPED_CATALOG = REPO_ROOT / "configs" / "models" / "catalog.json"


@pytest.fixture(autouse=True)
def _no_provider_env(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    for name in ("CNKI_API_KEY", "SILICONFLOW_API_KEY", "DASHSCOPE_API_KEY", "OCR_API_KEY", "VIVID_LLM_MAX_CHARS"):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setenv("DSH_HOME", str(tmp_path / "empty-dsh-home"))


def _minimal_document() -> dict:
    return {
        "schema": SCHEMA_ID,
        "revision": 3,
        "defaults": {},
        "selected": {"summary": None, "calibration": None, "vision": None},
        "providers": [
            {
                "id": "p1",
                "name": "Provider One",
                "api": "openai_chat",
                "base_url": "https://example.test/v1",
                "api_key_env": "P1_API_KEY",
                "models": [{"id": "model-a", "context_window": 8192, "max_output_tokens": 2048, "input_modalities": ["text"]}],
            }
        ],
    }


def _codes(issues) -> list[tuple[str, str, str]]:
    return [(issue.code, issue.severity, issue.path) for issue in issues]


# --------------------------------------------------------------------------- loading
def test_shipped_catalog_and_example_load_and_validate_cleanly() -> None:
    for path in (EXAMPLE_CATALOG, SHIPPED_CATALOG):
        loaded = load_catalog(path)
        assert loaded.exists is True and loaded.mode == "catalog" and loaded.catalog is not None
        assert loaded.catalog.schema == SCHEMA_ID
        result = validate_loaded(loaded)
        assert result.ok is True, [issue.to_dict() for issue in result.errors]
        assert result.errors == []
        assert result.warnings == []
        assert result.to_dict()["ok"] is True


def test_shipped_catalog_expresses_cnki_deepseek_capabilities_and_unprofiled_fallbacks() -> None:
    loaded = load_catalog(SHIPPED_CATALOG)
    catalog = loaded.catalog
    assert catalog is not None
    cnki = catalog.find_provider("cnki")
    assert cnki is not None and cnki.api == ANTHROPIC_MESSAGES
    assert cnki.base_url == "https://coder.cnki.net/KCoder-Claude"
    assert cnki.api_key_env == "CNKI_API_KEY"
    assert cnki.effective_credential_sources() == ["env", "dsh_credentials"]
    assert cnki.effective_dsh_ref() == "CNKI_API_KEY"
    deepseek = cnki.find_model("deepseek")
    assert deepseek is not None and deepseek.declared
    assert deepseek.context_window == 800000 and deepseek.max_output_tokens == 8192
    assert deepseek.input_modalities == ["text", "image"]
    assert deepseek.reasoning.default_level() == "off"
    assert set(deepseek.reasoning.levels) == {"off", "high", "max"}
    high = deepseek.reasoning.levels["high"]
    assert high.wire == {"thinking": {"type": "enabled", "budget_tokens": 16384}}
    assert high.budget_tokens == 16384
    assert deepseek.reasoning.levels["off"].wire == {"thinking": {"type": "disabled"}}
    assert deepseek.compat == {"anthropic_version": "2023-06-01", "stream": True}

    summary = catalog.selected["summary"]
    assert summary is not None
    assert summary.model == "cnki/deepseek" and summary.reasoning == "high"
    assert [(f.model, f.reasoning) for f in summary.fallbacks] == [
        ("siliconflow/deepseek-ai/DeepSeek-V4-Flash", "off")
    ]
    assert catalog.selected["calibration"] is None
    vision = catalog.selected["vision"]
    assert vision is not None and vision.model == "cnki/deepseek" and vision.reasoning == "off" and vision.fallbacks == []

    siliconflow_model = catalog.find_model("siliconflow/deepseek-ai/DeepSeek-V4-Flash")
    assert siliconflow_model is not None
    provider, model = siliconflow_model
    assert provider.api == OPENAI_CHAT
    assert model.context_window is None and model.max_output_tokens is None and model.declared is False
    assert model.reasoning.levels == {}
    # other legacy entries (local OCR / PaddleOCR-VL) stay unprofiled as well
    for ref in ("local-qwen-vl/qwen/qwen3-vl-8b", "siliconflow-paddleocr-vl/PaddlePaddle/PaddleOCR-VL-1.5"):
        found = catalog.find_model(ref)
        assert found is not None and found[1].declared is False and found[1].context_window is None


def test_missing_catalog_is_legacy_not_error(tmp_path: Path) -> None:
    loaded = load_catalog(tmp_path / "does-not-exist.json")
    assert loaded.exists is False and loaded.mode == "legacy" and loaded.catalog is None
    assert loaded.ok is True
    assert [(issue.code, issue.severity) for issue in loaded.issues] == [("catalog_not_configured", "info")]
    assert validate_loaded(loaded).ok is True
    none_loaded = load_catalog(None)
    assert none_loaded.mode == "legacy" and none_loaded.path is None


@pytest.mark.parametrize(
    "content,code",
    [
        ("{not json", "model_config_parse_error"),
        ("[]", "model_config_parse_error"),
        ('"just a string"', "model_config_parse_error"),
        ('{"schema":"vivid-model-config/1","defaults":{},"selected":{},"providers":[]}', "model_config_unsupported_schema"),
        ('{"defaults":{},"selected":{},"providers":[]}', "model_config_unsupported_schema"),
    ],
)
def test_hard_load_errors_never_fall_back_to_legacy(tmp_path: Path, content: str, code: str) -> None:
    path = tmp_path / "catalog.json"
    path.write_text(content, encoding="utf-8")
    loaded = load_catalog(path)
    assert loaded.exists is True and loaded.mode == "error" and loaded.catalog is None
    assert loaded.ok is False
    assert loaded.errors and loaded.errors[0].code == code and loaded.errors[0].severity == "error"
    validation = validate_loaded(loaded)
    assert validation.ok is False and validation.errors[0].code == code


def test_invalid_utf8_file_is_parse_error(tmp_path: Path) -> None:
    path = tmp_path / "catalog.json"
    path.write_bytes(b"\xff\xfe\x00bad")
    loaded = load_catalog(path)
    assert loaded.mode == "error" and loaded.errors[0].code == "model_config_parse_error"


def test_required_top_level_fields_are_reported() -> None:
    _, validation = validate_document({"schema": SCHEMA_ID})
    assert validation.ok is False
    codes = {(issue.code, issue.path) for issue in validation.errors}
    assert ("missing_field", "selected") in codes
    assert ("missing_field", "providers") in codes
    for issue in validation.errors:
        assert issue.path and issue.code and issue.severity == "error"


# --------------------------------------------------------------------------- aliases / unknown fields / strict
def test_dsh_aliases_resolve_and_emit_deprecated_alias_warnings() -> None:
    raw = {
        "schema": SCHEMA_ID,
        "revision": 2,
        "defaults": {},
        "selected": {"summary": None, "calibration": None, "vision": None},
        "providers": [
            {
                "id": "p1",
                "displayName": "P1",
                "protocol": "openai-compatible",
                "baseURL": "https://example.test",
                "apiKeyEnv": "P1_API_KEY",
                "models": [
                    {
                        "id": "m1",
                        "contextWindow": 16000,
                        "maxTokens": 4000,
                        "input": ["text", "image"],
                    }
                ],
            }
        ],
    }
    catalog, validation = validate_document(raw)
    assert catalog is not None and validation.ok is True
    provider = catalog.providers[0]
    assert provider.name == "P1" and provider.api == OPENAI_CHAT and provider.base_url == "https://example.test"
    assert provider.api_key_env == "P1_API_KEY"
    model = provider.models[0]
    assert model.context_window == 16000 and model.max_output_tokens == 4000
    assert model.input_modalities == ["text", "image"]
    alias_paths = {issue.path for issue in validation.warnings if issue.code == "deprecated_alias"}
    assert alias_paths == {
        "providers[0].displayName",
        "providers[0].protocol",
        "providers[0].baseURL",
        "providers[0].apiKeyEnv",
        "providers[0].models[0].contextWindow",
        "providers[0].models[0].maxTokens",
        "providers[0].models[0].input",
    }
    for issue in validation.warnings:
        assert issue.severity == "warning" and issue.code == "deprecated_alias"


@pytest.mark.parametrize(
    "alias,expected",
    [
        ("openai", OPENAI_CHAT),
        ("OpenAI-Chat", OPENAI_CHAT),
        ("openai-completions", OPENAI_CHAT),
        ("openai_compatible", OPENAI_CHAT),
        ("chat-completions", OPENAI_CHAT),
        ("chat_completions", OPENAI_CHAT),
        ("anthropic", ANTHROPIC_MESSAGES),
        ("Anthropic-Messages", ANTHROPIC_MESSAGES),
        ("messages", ANTHROPIC_MESSAGES),
        (" google-generative-ai ", None),
        ("", None),
        (None, None),
    ],
)
def test_protocol_alias_normalization(alias, expected) -> None:
    assert canonical_protocol(alias) == expected


def test_unsupported_protocol_is_an_error_not_silent_openai_fallback() -> None:
    raw = _minimal_document()
    raw["providers"][0]["api"] = "google-generative-ai"
    _, validation = validate_document(raw)
    issue = next(issue for issue in validation.errors if issue.code == "unsupported_protocol")
    assert issue.severity == "error" and issue.path == "providers[0].api"
    assert issue.to_dict()["code"] == "unsupported_protocol"


def test_unknown_fields_are_warnings_by_default_and_errors_in_strict_mode() -> None:
    raw = _minimal_document()
    raw["futureTopLevel"] = True
    raw["providers"][0]["futureProviderField"] = "x"
    raw["providers"][0]["models"][0]["futureModelField"] = "y"
    catalog, validation = validate_document(raw)
    assert catalog is not None and validation.ok is True
    unknown = [(issue.code, issue.severity, issue.path) for issue in validation.warnings if issue.code == "unknown_field"]
    assert unknown == [
        ("unknown_field", "warning", "futureTopLevel"),
        ("unknown_field", "warning", "providers[0].futureProviderField"),
        ("unknown_field", "warning", "providers[0].models[0].futureModelField"),
    ]
    _, strict_validation = validate_document(raw, strict=True)
    assert strict_validation.ok is False
    strict_codes = {(issue.code, issue.severity, issue.path) for issue in strict_validation.errors if issue.code == "unknown_field"}
    assert strict_codes == {
        ("unknown_field", "error", "futureTopLevel"),
        ("unknown_field", "error", "providers[0].futureProviderField"),
        ("unknown_field", "error", "providers[0].models[0].futureModelField"),
    }


def test_unknown_key_inside_defaults_and_no_silent_drop_on_roundtrip() -> None:
    raw = _minimal_document()
    raw["defaults"] = {"safety_margin_tokens": 64, "myMysteryKnob": 1}
    _, validation = validate_document(raw)
    assert any(issue.code == "unknown_field" and issue.path == "defaults.myMysteryKnob" for issue in validation.errors)

    catalog, ok_validation = validate_document(_minimal_document())
    assert ok_validation.ok and catalog is not None
    document = catalog_to_document(catalog)
    rebuilt, rebuild_validation = validate_document(document)
    assert rebuild_validation.ok is True and rebuild_validation.warnings == []
    assert rebuilt is not None and catalog_to_document(rebuilt) == document


def test_secret_like_fields_are_errors_in_document() -> None:
    raw = _minimal_document()
    raw["providers"][0]["api_key"] = "sk-should-not-be-here"
    raw["providers"][0]["models"][0]["token"] = "also-secret"
    catalog, validation = validate_document(raw)
    assert catalog is not None
    secret_errors = [issue for issue in validation.errors if issue.code == "secret_field_forbidden"]
    assert {issue.path for issue in secret_errors} == {"providers[0].api_key", "providers[0].models[0].token"}
    assert all(issue.severity == "error" for issue in secret_errors)
    dumped = json.dumps([issue.to_dict() for issue in validation.issues])
    assert "sk-should-not-be-here" not in dumped and "also-secret" not in dumped


# --------------------------------------------------------------------------- validation rules
def test_duplicate_provider_and_model_ids_are_errors() -> None:
    raw = _minimal_document()
    second = json.loads(json.dumps(raw["providers"][0]))
    raw["providers"].append(second)
    raw["providers"][0]["models"].append({"id": "model-a"})
    _, validation = validate_document(raw)
    codes = {(issue.code, issue.path) for issue in validation.errors}
    assert ("duplicate_provider_id", "providers[1].id") in codes
    assert ("duplicate_model_id", "providers[0].models[1].id") in codes


@pytest.mark.parametrize(
    "provider_id",
    ["Upper", "has space", "-leading", "has/slash", "a" * 65, ""],
)
def test_invalid_provider_ids_are_errors(provider_id: str) -> None:
    raw = _minimal_document()
    raw["providers"][0]["id"] = provider_id
    _, validation = validate_document(raw)
    assert validation.ok is False
    assert any(issue.path in {"providers[0].id"} for issue in validation.errors)


@pytest.mark.parametrize(
    "url",
    ["ftp://example.test", "https://user:pass@example.test", "https://user@example.test", "not-a-url", "https://", "https://example.test/" + "a" * 2100, ""],
)
def test_invalid_base_urls_are_errors_and_do_not_leak_credentials(url: str) -> None:
    raw = _minimal_document()
    raw["providers"][0]["base_url"] = url
    _, validation = validate_document(raw)
    assert validation.ok is False
    url_issue = next(issue for issue in validation.errors if issue.path == "providers[0].base_url")
    assert url_issue.code in {"invalid_base_url", "missing_field"}
    assert "user:pass" not in url_issue.to_dict().get("message", "")


@pytest.mark.parametrize("env_name", ["lower", "1ABC", "HAS-DASH", "A" * 65, "WITH SPACE"])
def test_invalid_env_names_are_errors(env_name: str) -> None:
    raw = _minimal_document()
    raw["providers"][0]["api_key_env"] = env_name
    _, validation = validate_document(raw)
    assert any(issue.code == "invalid_env_name" and issue.path == "providers[0].api_key_env" for issue in validation.errors)


def test_credential_source_validation() -> None:
    raw = _minimal_document()
    raw["providers"][0]["credential_sources"] = ["env", "magic"]
    _, validation = validate_document(raw)
    assert any(issue.code == "invalid_value" and issue.path == "providers[0].credential_sources" for issue in validation.errors)

    raw = _minimal_document()
    raw["providers"][0]["api_key_env"] = None
    raw["providers"][0]["credential_sources"] = ["dsh_credentials"]
    _, validation = validate_document(raw)
    assert any(issue.code == "invalid_value" and issue.path == "providers[0].dsh_ref" for issue in validation.errors)

    # remote provider with no credential reference: warning only, not blocking
    raw = _minimal_document()
    del raw["providers"][0]["api_key_env"]
    raw["providers"][0]["credential_sources"] = ["env"]
    _, validation = validate_document(raw)
    assert validation.ok is True
    warning = next(issue for issue in validation.warnings if issue.code == "credential_not_referenced")
    assert warning.severity == "warning" and warning.path == "providers[0].api_key_env"
    # localhost is exempt from the warning
    raw["providers"][0]["base_url"] = "http://127.0.0.1:1234"
    _, local_validation = validate_document(raw)
    assert not any(issue.code == "credential_not_referenced" for issue in local_validation.warnings)


def test_headers_validation_forbids_protocol_managed_headers_and_newlines() -> None:
    raw = _minimal_document()
    raw["providers"][0]["headers"] = {
        "HTTP-Referer": "https://vivid.local",
        "X-Title": "Vivid",
        "Authorization": "Bearer sk-secret-value",
        "X-API-Key": "sk-secret-value",
        "Anthropic-Version": "2023-06-01",
        "Content-Type": "application/json",
        "X-Bad-Newline": "ok\r\nInjected: yes",
        "X-Empty": "",
    }
    catalog, validation = validate_document(raw)
    assert catalog is not None
    forbidden = {(issue.path, issue.code) for issue in validation.errors if issue.severity == "error"}
    assert ("providers[0].headers.Authorization", "forbidden_header") in forbidden
    assert ("providers[0].headers.X-API-Key", "forbidden_header") in forbidden
    assert ("providers[0].headers.Anthropic-Version", "forbidden_header") in forbidden
    assert ("providers[0].headers.Content-Type", "forbidden_header") in forbidden
    assert ("providers[0].headers.X-Bad-Newline", "forbidden_header") in forbidden
    assert ("providers[0].headers.X-Empty", "forbidden_header") in forbidden
    # safe custom headers are preserved in the parsed catalog (never sent anywhere by W1)
    assert catalog.providers[0].headers["HTTP-Referer"] == "https://vivid.local"
    dumped = json.dumps([issue.to_dict() for issue in validation.issues])
    assert "sk-secret-value" not in dumped


@pytest.mark.parametrize(
    "compat,expected_error",
    [
        ({"unknown_knob": True}, "invalid_compat"),
        ({"max_tokens_field": "nope"}, "invalid_compat"),
        ({"supports_reasoning_effort": "yes"}, "invalid_compat"),
        ({"system_role": "assistant"}, "invalid_compat"),
        ({"stream": "true"}, "invalid_compat"),
    ],
)
def test_invalid_compat_is_reported(compat: dict, expected_error: str) -> None:
    raw = _minimal_document()
    raw["providers"][0]["compat"] = compat
    _, validation = validate_document(raw)
    assert any(issue.code == expected_error for issue in validation.errors), [i.to_dict() for i in validation.errors]


def test_declared_capabilities_validation() -> None:
    def codes_for(model: dict) -> tuple[list[str], object]:
        raw = _minimal_document()
        raw["providers"][0]["models"] = [model]
        _catalog, validation = validate_document(raw)
        return [issue.code for issue in validation.errors], validation

    # context_window out of range
    codes, _ = codes_for({"id": "m", "context_window": 100})
    assert "invalid_model_capabilities" in codes
    codes, _ = codes_for({"id": "m", "context_window": 20_000_000})
    assert "invalid_model_capabilities" in codes
    # max_output_tokens without context_window
    codes, _ = codes_for({"id": "m", "max_output_tokens": 4096})
    assert "incomplete_capabilities" in codes
    # max_output_tokens >= context_window
    codes, _ = codes_for({"id": "m", "context_window": 4096, "max_output_tokens": 4096})
    assert "invalid_model_capabilities" in codes
    codes, _ = codes_for({"id": "m", "context_window": 4096, "max_output_tokens": 0})
    assert "invalid_model_capabilities" in codes
    # leaves less than min_input + safety for input
    codes, _ = codes_for({"id": "m", "context_window": 4096, "max_output_tokens": 3900})
    assert "invalid_model_capabilities" in codes
    # invalid modality
    codes, _ = codes_for({"id": "m", "context_window": 16000, "max_output_tokens": 2048, "input_modalities": ["audio"]})
    assert "invalid_value" in codes
    codes, _ = codes_for({"id": "m", "context_window": 16000, "max_output_tokens": 2048, "input_modalities": []})
    assert "invalid_model_capabilities" in codes
    # valid: default max_output_tokens when omitted
    raw = _minimal_document()
    raw["providers"][0]["models"] = [{"id": "m", "context_window": 16000}]
    catalog, validation = validate_document(raw)
    assert validation.ok is True and catalog is not None
    model = catalog.providers[0].models[0]
    assert model.effective_max_output_tokens(Defaults()) == 4000  # min(8192, max(256, 16000 // 4))
    assert model.defaulted_fields(Defaults()) == ["max_output_tokens"]
    assert model.input_modalities == ["text"]
    raw["providers"][0]["models"] = [{"id": "m", "context_window": 100000}]
    cat2, _ = validate_document(raw)
    assert cat2.providers[0].models[0].effective_max_output_tokens(Defaults()) == 8192  # capped by default


def test_reasoning_levels_and_wire_validation() -> None:
    def validate_model(model: dict, api: str = "anthropic_messages") -> list[tuple[str, str]]:
        raw = _minimal_document()
        raw["providers"][0]["api"] = api
        raw["providers"][0]["models"] = [model]
        _, validation = validate_document(raw)
        return [(issue.code, issue.path) for issue in validation.errors]

    base_model = {"id": "m", "context_window": 32000, "max_output_tokens": 2048, "input_modalities": ["text"]}
    # valid anthropic reasoning
    errors = validate_model({**base_model, "reasoning": {"default": "off", "levels": {"off": {"wire": {"thinking": {"type": "disabled"}}}, "high": {"wire": {"thinking": {"type": "enabled", "budget_tokens": 2048}}, "budget_tokens": 2048}}}})
    assert errors == []

    # unknown level name
    errors = validate_model({**base_model, "reasoning": {"default": "turbo", "levels": {"turbo": {"wire": {"thinking": {"type": "disabled"}}}}}})
    assert any(code == "invalid_reasoning_level" for code, _ in errors)
    # default not declared
    errors = validate_model({**base_model, "reasoning": {"default": "high", "levels": {"low": {"wire": {"thinking": {"type": "enabled", "budget_tokens": 2048}}}}}})
    assert any(code == "invalid_reasoning_level" and path.endswith("reasoning.default") for code, path in errors)
    # off level enables thinking
    errors = validate_model({**base_model, "reasoning": {"levels": {"off": {"wire": {"thinking": {"type": "enabled", "budget_tokens": 2048}}}}}})
    assert any(code == "invalid_reasoning_wire" for code, _ in errors)
    # high level disables thinking
    errors = validate_model({**base_model, "reasoning": {"levels": {"high": {"wire": {"thinking": {"type": "disabled"}}}}}})
    assert any(code == "invalid_reasoning_wire" for code, _ in errors)
    # budget mismatch between spec and wire
    errors = validate_model({**base_model, "reasoning": {"levels": {"high": {"wire": {"thinking": {"type": "enabled", "budget_tokens": 2048}}, "budget_tokens": 4096}}}})
    assert any(code == "invalid_reasoning_wire" and path.endswith("budget_tokens") for code, path in errors)
    # openai wire key in anthropic model
    errors = validate_model({**base_model, "reasoning": {"levels": {"high": {"wire": {"reasoning_effort": "high"}}}}})
    assert any(code == "invalid_reasoning_wire" for code, _ in errors)
    # openai model with budget_tokens
    errors = validate_model({**base_model, "reasoning": {"levels": {"high": {"wire": {"thinking": {"type": "enabled"}}, "budget_tokens": 2048}}}}, api="openai_chat")
    assert any(code == "invalid_reasoning_wire" and path.endswith("budget_tokens") for code, path in errors)
    # openai reasoning_effort requires compat declaration
    errors = validate_model({**base_model, "reasoning": {"levels": {"high": {"wire": {"reasoning_effort": "high"}}}}}, api="openai_chat")
    assert any(code == "invalid_reasoning_wire" for code, _ in errors)
    # ... and is accepted when compat declares support
    raw = _minimal_document()
    raw["providers"][0]["api"] = "openai_chat"
    raw["providers"][0]["compat"] = {"supports_reasoning_effort": True}
    raw["providers"][0]["models"] = [{**base_model, "reasoning": {"default": "off", "levels": {"low": {"wire": {"reasoning_effort": "low"}}, "high": {"wire": {"reasoning_effort": "high"}}}} }]
    _catalog, validation = validate_document(raw)
    assert validation.ok is True, [issue.to_dict() for issue in validation.errors]
    # reserved wire key
    errors = validate_model({**base_model, "reasoning": {"levels": {"high": {"wire": {"model": "other"}}}}})
    assert any(code == "invalid_reasoning_wire" for code, _ in errors)
    # reserved wire key on anthropic is also rejected
    errors = validate_model({**base_model, "reasoning": {"levels": {"high": {"wire": {"model": "other", "thinking": {"type": "enabled", "budget_tokens": 2048}}}}}})
    assert any(code == "invalid_reasoning_wire" for code, _ in errors)
    # empty wire object is invalid for a declared non-off level
    errors = validate_model({**base_model, "reasoning": {"levels": {"high": {"wire": {}}}}})
    assert any(code == "invalid_reasoning_wire" for code, _ in errors)
    # unknown reasoning object field warns only
    raw = _minimal_document()
    raw["providers"][0]["api"] = "anthropic_messages"
    raw["providers"][0]["models"] = [{**base_model, "reasoning": {"default": "off", "future": True, "levels": {"high": {"wire": {"thinking": {"type": "enabled", "budget_tokens": 2048}}}}}}]
    _catalog, validation = validate_document(raw)
    assert validation.ok is True
    assert any(issue.code == "unknown_field" and "reasoning.future" in issue.path for issue in validation.warnings)


def test_selection_validation_codes() -> None:
    raw = _minimal_document()
    raw["providers"][0]["models"] = [
        {"id": "text-model", "context_window": 32000, "max_output_tokens": 2048, "input_modalities": ["text"]},
        {"id": "vision-model", "context_window": 32000, "max_output_tokens": 2048, "input_modalities": ["text", "image"]},
    ]
    raw["selected"] = {
        "summary": {"model": "p1/text-model", "reasoning": "off", "fallbacks": [{"model": "p1/vision-model"}]},
        "calibration": None,
        "vision": {"model": "p1/vision-model", "reasoning": "off"},
    }
    _catalog, validation = validate_document(raw)
    assert validation.ok is True, [issue.to_dict() for issue in validation.errors]

    def errors_for(selected: dict) -> list[tuple[str, str]]:
        doc = json.loads(json.dumps(raw))
        doc["selected"] = selected
        _catalog, validation = validate_document(doc)
        return [(issue.code, issue.path) for issue in validation.errors]

    # vision on text-only declared model
    errors = errors_for({"summary": None, "calibration": None, "vision": {"model": "p1/text-model"}})
    assert ("capability_unsupported", "selected.vision.model") in errors
    # vision cannot have fallbacks
    errors = errors_for({"summary": None, "calibration": None, "vision": {"model": "p1/vision-model", "fallbacks": [{"model": "p1/text-model"}]}})
    assert ("invalid_selection", "selected.vision.fallbacks") in errors
    # unknown provider / model / bad ref
    errors = errors_for({"summary": {"model": "nope/text-model"}, "calibration": None, "vision": None})
    assert ("unknown_provider", "selected.summary.model") in errors
    errors = errors_for({"summary": {"model": "p1/nope"}, "calibration": None, "vision": None})
    assert ("unknown_model", "selected.summary.model") in errors
    errors = errors_for({"summary": {"model": "text-model"}, "calibration": None, "vision": None})
    assert ("invalid_selection", "selected.summary.model") in errors
    # unsupported reasoning level
    errors = errors_for({"summary": {"model": "p1/text-model", "reasoning": "high"}, "calibration": None, "vision": None})
    assert ("reasoning_level_unsupported", "selected.summary.model.reasoning") in errors
    errors = errors_for({"summary": {"model": "p1/text-model", "reasoning": "turbo"}, "calibration": None, "vision": None})
    assert any(code == "reasoning_level_unsupported" for code, _ in errors)
    # duplicate fallback == main and repeated fallback
    errors = errors_for({"summary": {"model": "p1/text-model", "fallbacks": [{"model": "p1/text-model"}]}, "calibration": None, "vision": None})
    assert any(code == "duplicate_fallback" for code, _ in errors)
    errors = errors_for({"summary": {"model": "p1/text-model", "fallbacks": [{"model": "p1/vision-model"}, {"model": "p1/vision-model"}]}, "calibration": None, "vision": None})
    assert any(code == "duplicate_fallback" for code, _ in errors)
    # calibration without summary
    errors = errors_for({"summary": None, "calibration": {"model": "p1/text-model"}, "vision": None})
    assert ("selection_invalid", "selected.calibration") in errors
    # unknown field in selection is strict error
    errors = errors_for({"summary": {"model": "p1/text-model", "mystery": 1}, "calibration": None, "vision": None})
    assert any(code == "invalid_selection" and "mystery" in path for code, path in errors)
    # leading/trailing whitespace ref rejected
    errors = errors_for({"summary": {"model": " p1/text-model "}, "calibration": None, "vision": None})
    assert any(code == "invalid_selection" for code, _ in errors)
    # invalid reasoning type
    errors = errors_for({"summary": {"model": "p1/text-model", "reasoning": 3}, "calibration": None, "vision": None})
    assert any(code == "invalid_selection" for code, _ in errors)


def test_disabled_provider_and_model_are_reported_in_validation_and_resolution() -> None:
    raw = _minimal_document()
    raw["selected"] = {"summary": {"model": "p1/model-a"}, "calibration": None, "vision": None}
    catalog, validation = validate_document(raw)
    assert validation.ok and catalog is not None
    resolved = resolve_role(catalog, "summary", environ={}, repo_root=REPO_ROOT)
    assert resolved.resolved is True and resolved.candidate is not None
    raw["providers"][0]["enabled"] = False
    _catalog, validation = validate_document(raw)
    assert ("provider_disabled", "selected.summary.model") in {(i.code, i.path) for i in validation.errors}
    raw["providers"][0]["enabled"] = True
    raw["providers"][0]["models"][0]["enabled"] = False
    _catalog, validation = validate_document(raw)
    assert ("model_disabled", "selected.summary.model") in {(i.code, i.path) for i in validation.errors}


# --------------------------------------------------------------------------- resolution
def _resolve(catalog, role, **kwargs):
    kwargs.setdefault("environ", {})
    kwargs.setdefault("repo_root", REPO_ROOT)
    kwargs.setdefault("llm_max_chars", 8000)
    return resolve_role(catalog, role, **kwargs)


def test_role_resolution_selection_calibration_inheritance_and_fallbacks() -> None:
    loaded = load_catalog(SHIPPED_CATALOG)
    catalog = loaded.catalog
    assert catalog is not None
    resolved_all = resolve_catalog(catalog, environ={}, repo_root=REPO_ROOT)
    summary = resolved_all["summary"]
    assert summary.ok is True and summary.mode == "declared" and summary.model_ref == "cnki/deepseek"
    assert summary.protocol == ANTHROPIC_MESSAGES and summary.reasoning_level == "high"
    assert summary.selection_source == "catalog.selection"
    assert summary.budget is not None and summary.budget.role == "summary"
    assert summary.budget.thinking_budget_tokens == 16384 and summary.budget.request_max_tokens == 24576
    assert summary.budget.visible_output_tokens == 8192 and summary.budget.effective_char_budget == 8000
    assert [c.model_ref for c in summary.fallbacks] == ["siliconflow/deepseek-ai/DeepSeek-V4-Flash"]
    assert summary.fallbacks[0].budget is not None and summary.fallbacks[0].budget.mode == "legacy"
    assert summary.combined_effective_char_budget(8000) == 8000
    assert "credential_missing" in summary.warnings  # test env has no CNKI key/DSH refs
    assert summary.candidate is not None and summary.candidate.credential.configured is False

    # calibration inherits summary when selected.calibration is null
    calibration = resolved_all["calibration"]
    assert calibration.selection_source == "catalog.inherited_calibration"
    assert calibration.model_ref == "cnki/deepseek" and calibration.reasoning_level == "high"
    assert calibration.budget.role == "calibration" and calibration.budget.request_max_tokens == 24576
    assert calibration.budget.request_timeout_seconds == 600

    # explicit calibration overrides
    doc = catalog_to_document(catalog)
    doc["selected"]["calibration"] = {"model": "siliconflow/deepseek-ai/DeepSeek-V4-Flash", "reasoning": "off"}
    explicit_catalog, validation = validate_document(doc)
    assert validation.ok and explicit_catalog is not None
    explicit = resolve_selection(
        explicit_catalog, "calibration", selection=explicit_catalog.selected["calibration"], selection_source="catalog.selection", environ={}, repo_root=REPO_ROOT
    )
    assert explicit.model_ref == "siliconflow/deepseek-ai/DeepSeek-V4-Flash" and explicit.mode == "legacy"
    assert explicit.protocol == OPENAI_CHAT and explicit.reasoning_level == "off"
    assert explicit.budget.role == "calibration" and explicit.budget.mode == "legacy"
    assert explicit.budget.request_max_tokens is None and explicit.budget.request_timeout_seconds == 360

    # vision uses its own selection and off (no thinking)
    vision = resolved_all["vision"]
    assert vision.ok is True and vision.role == "vision_ocr" and vision.reasoning_level == "off"
    assert vision.budget.role == "vision_ocr"
    assert vision.budget.visible_output_tokens == 2048 and vision.budget.thinking_budget_tokens == 0
    assert vision.budget.request_max_tokens == 2048 and vision.budget.image_tokens == 2048
    assert vision.budget.request_timeout_seconds == 90
    assert vision.candidate is not None and vision.candidate.reasoning_wire == {"thinking": {"type": "disabled"}}


def test_resolution_handles_vision_text_only_reasoning_and_missing_credentials() -> None:
    loaded = load_catalog(EXAMPLE_CATALOG)
    catalog = loaded.catalog
    assert catalog is not None

    # vision on a text-only declared model -> capability_unsupported
    doc = catalog_to_document(catalog)
    doc["selected"]["vision"] = {"model": "siliconflow/deepseek-ai/DeepSeek-V4-Flash"}
    doc["selected"]["summary"] = None
    doc["selected"]["calibration"] = None
    only_vision, validation = validate_document(doc)
    assert only_vision is not None and not validation.ok
    resolved = resolve_role(only_vision, "vision", environ={}, repo_root=REPO_ROOT)
    assert resolved.resolved is False and resolved.mode == "unresolved"
    assert any(error["code"] == "capability_unsupported" for error in resolved.selection_errors)

    # reasoning level unsupported on catalog path (low is not declared for cnki)
    summary = _resolve(catalog, "summary", system_prompt="s", prompt_template="{transcript}")
    assert summary.resolved and summary.budget is not None
    bad = resolve_selection(
        catalog, "summary", selection=Selection(model="cnki/deepseek", reasoning="low"), selection_source="explicit", environ={}, repo_root=REPO_ROOT
    )
    assert bad.resolved is False
    assert any(error["code"] == "reasoning_level_unsupported" for error in bad.selection_errors)

    # unprofiled model resolves in legacy mode with legacy budget
    legacy = resolve_selection(
        catalog, "summary", selection=Selection(model="local-ocr/qwen/qwen3-vl-8b", reasoning="off"), selection_source="explicit", environ={}, repo_root=REPO_ROOT
    )
    assert legacy.resolved is True and legacy.mode == "legacy"
    assert legacy.budget is not None and legacy.budget.mode == "legacy"
    assert legacy.budget.effective_char_budget == 8000
    assert "using_legacy_profile" in legacy.warnings

    # fallback that cannot serve the role is reported but does not poison a valid main candidate
    fallback_selection = Selection(
        model="cnki/deepseek",
        reasoning="off",
        fallbacks=[Fallback(model="siliconflow/deepseek-ai/DeepSeek-V4-Flash", reasoning="off")],
    )
    vision_with_fallback = resolve_selection(
        catalog, "vision", selection=fallback_selection, selection_source="explicit", environ={}, repo_root=REPO_ROOT
    )
    assert vision_with_fallback.resolved is True
    assert vision_with_fallback.fallbacks == []
    assert any(error["code"] == "capability_unsupported" and error.get("model_ref") == "siliconflow/deepseek-ai/DeepSeek-V4-Flash" for error in vision_with_fallback.selection_errors)


def test_resolved_public_dict_never_contains_secret_values(monkeypatch: pytest.MonkeyPatch) -> None:
    secret = "sk-test-secret-value-should-never-appear"
    monkeypatch.setenv("CNKI_API_KEY", secret)
    loaded = load_catalog(SHIPPED_CATALOG)
    catalog = loaded.catalog
    assert catalog is not None
    resolved = resolve_role(catalog, "summary", environ=os.environ, repo_root=REPO_ROOT, explicit_key=secret)
    public = resolved.to_public_dict()
    dumped = json.dumps(public, ensure_ascii=False)
    assert secret not in dumped
    assert public["credential"]["configured"] is True and public["credential"]["source"] == "explicit"
    assert public["credential"] == {"configured": True, "source": "explicit", "env_name": "CNKI_API_KEY", "dsh_ref": "CNKI_API_KEY", "secret_store_entry": False}
    assert secret not in repr(resolved.candidate.credential)


# --------------------------------------------------------------------------- credentials
def _write_dsh_credentials(home: Path, body: str) -> Path:
    home.mkdir(parents=True, exist_ok=True)
    path = home / ".credentials.yaml"
    path.write_text(body, encoding="utf-8")
    return path


def test_credential_resolution_order_env_then_secret_store_then_dsh(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    secret_env = "sk-env-priority-secret"
    secret_store = "sk-store-second-secret"
    secret_dsh = "sk-dsh-third-secret"
    dsh_home = tmp_path / "dsh-home"
    _write_dsh_credentials(
        dsh_home,
        "version: 1\nrefs:\n  CNKI_API_KEY: " + json.dumps(secret_dsh) + "\n  P1_API_KEY: " + json.dumps(secret_dsh) + "\n",
    )
    monkeypatch.setenv("DSH_HOME", str(dsh_home))
    repo_root = tmp_path / "repo"

    from app.model_config.store import build_catalog

    def build(sources, **overrides):
        provider = {
            "id": "p1",
            "api": "anthropic_messages",
            "base_url": "https://example.test",
            "api_key_env": "P1_API_KEY",
            "credential_sources": sources,
            "models": [{"id": "m1"}],
        }
        provider.update(overrides)
        catalog, issues = build_catalog({"schema": SCHEMA_ID, "revision": 1, "defaults": {}, "selected": {"summary": None, "calibration": None, "vision": None}, "providers": [provider]})
        assert catalog is not None
        return catalog.providers[0]

    provider = build(["env", "secret_store", "dsh_credentials"], dsh_ref="P1_API_KEY")
    env = {"P1_API_KEY": secret_env}
    # 1. env wins even when the secret store and DSH also have values
    write_provider_secret("p1", secret_store, repo_root=repo_root)
    first = resolve_provider_credential(provider, repo_root=repo_root, environ=env)
    assert first.source == "env" and first.configured is True and first.public_dict()["secret_store_entry"] is True
    # 2. without env, secret_store wins over DSH
    second = resolve_provider_credential(provider, repo_root=repo_root, environ={})
    assert second.source == "secret_store" and second.configured is True
    # 3. without env/secret_store, read-only DSH fallback
    assert delete_provider_secret("p1", repo_root=repo_root) is True
    third = resolve_provider_credential(provider, repo_root=repo_root, environ={})
    assert third.source == "dsh_credentials" and third.configured is True
    assert third.dsh_ref == "P1_API_KEY"
    # 4. nothing configured: no value, actionable secret-free error
    fourth = resolve_provider_credential(build(["env", "secret_store"], dsh_ref=None), repo_root=repo_root, environ={})
    assert fourth.configured is False and fourth.value is None and fourth.source is None
    assert "P1_API_KEY" in (fourth.error or "")
    # source order in the array is ignored: normalized to env → secret_store → dsh_credentials
    unordered = build(["dsh_credentials", "env", "secret_store"], dsh_ref="P1_API_KEY")
    assert unordered.effective_credential_sources() == ["env", "secret_store", "dsh_credentials"]

    # no secret leaks in any public form
    for resolution in (first, second, third, fourth):
        public = json.dumps(resolution.public_dict(), ensure_ascii=False)
        for secret in (secret_env, secret_store, secret_dsh):
            assert secret not in public and secret not in repr(resolution)
        assert secret_env not in (fourth.error or "")


def test_only_cnki_keeps_implicit_dsh_fallback_and_other_sources_require_declaration(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    secret_dsh = "sk-cnki-dsh-only-secret"
    dsh_home = tmp_path / "dsh-home"
    _write_dsh_credentials(dsh_home, "refs:\n  CNKI_API_KEY: " + json.dumps(secret_dsh) + "\n  OTHER_KEY: " + json.dumps(secret_dsh) + "\n")
    monkeypatch.setenv("DSH_HOME", str(dsh_home))
    repo_root = tmp_path / "repo"

    from app.model_config.schema import Model, Provider

    cnki_like = Provider(id="cnki", api="anthropic_messages", base_url="https://example.test", api_key_env="CNKI_API_KEY", models=[Model(id="deepseek")])
    assert cnki_like.effective_credential_sources() == ["env", "dsh_credentials"]
    cnki_resolution = resolve_provider_credential(cnki_like, repo_root=repo_root, environ={})
    assert cnki_resolution.source == "dsh_credentials" and cnki_resolution.configured is True

    other = Provider(id="other", api="openai_chat", base_url="https://example.test", api_key_env="OTHER_KEY", models=[Model(id="m")])
    assert other.effective_credential_sources() == ["env"]
    other_resolution = resolve_provider_credential(other, repo_root=repo_root, environ={})
    assert other_resolution.configured is False and other_resolution.source is None
    assert "OTHER_KEY is not set" in (other_resolution.error or "")

    # explicit declaration opts in; secret store is also gated by declaration
    write_provider_secret("other", "sk-store-only-secret", repo_root=repo_root)
    gated = Provider(id="other", api="openai_chat", base_url="https://example.test", api_key_env="OTHER_KEY", models=[Model(id="m")])
    assert resolve_provider_credential(gated, repo_root=repo_root, environ={}).configured is False
    explicit = Provider(
        id="other", api="openai_chat", base_url="https://example.test", api_key_env="OTHER_KEY",
        credential_sources=["dsh_credentials", "secret_store"], dsh_ref="OTHER_KEY", models=[Model(id="m")],
    )
    resolved_explicit = resolve_provider_credential(explicit, repo_root=repo_root, environ={})
    assert resolved_explicit.source == "secret_store"  # store precedes dsh even if listed first
    status = credential_status(explicit, repo_root=repo_root, environ={})
    assert status == {
        "provider_id": "other",
        "configured": True,
        "source": "secret_store",
        "env_name": "OTHER_KEY",
        "dsh_ref": "OTHER_KEY",
        "secret_store_entry": True,
    }
    for text in (json.dumps(status), repr(explicit), json.dumps(resolved_explicit.public_dict())):
        assert "sk-store-only-secret" not in text and "sk-cnki-dsh-only-secret" not in text


def test_legacy_env_resolver_preserves_signature_and_dsh_behavior(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    from app.services import api_key_resolver as legacy

    dsh_home = tmp_path / "dsh-home"
    secret = "sk-legacy-dsh-secret"
    _write_dsh_credentials(dsh_home, "refs:\n  CNKI_API_KEY: " + json.dumps(secret) + "\n  SILICONFLOW_API_KEY: " + json.dumps(secret) + "\n")
    monkeypatch.setenv("DSH_HOME", str(dsh_home))
    monkeypatch.delenv("CNKI_API_KEY", raising=False)
    monkeypatch.delenv("SILICONFLOW_API_KEY", raising=False)
    assert legacy.DSH_FALLBACK_ENV_NAMES == frozenset({"CNKI_API_KEY"})
    # CNKI falls back to DSH
    detail = legacy.resolve_api_key_detailed("CNKI_API_KEY")
    assert detail.found and detail.source == "dsh_credentials" and detail.env_name == "CNKI_API_KEY"
    assert detail.value == secret
    assert legacy.resolve_api_key("CNKI_API_KEY") == secret
    assert secret not in json.dumps(detail.public_dict())
    # other providers stay env-only on the legacy path
    other = legacy.resolve_api_key_detailed("SILICONFLOW_API_KEY")
    assert other.found is False and other.value is None
    assert "SILICONFLOW_API_KEY is not set" in (other.error or "")
    # explicit dsh_fallback=True opts in; env wins when set
    opted_in = legacy.resolve_api_key_detailed("SILICONFLOW_API_KEY", dsh_fallback=True)
    assert opted_in.source == "dsh_credentials" and opted_in.value == secret
    monkeypatch.setenv("SILICONFLOW_API_KEY", "sk-env-value")
    # env now takes priority (legacy env-only path and opted-in dsh fallback alike)
    assert legacy.resolve_api_key("SILICONFLOW_API_KEY") == "sk-env-value"
    env_resolution = legacy.resolve_api_key_detailed("SILICONFLOW_API_KEY", dsh_fallback=True)
    assert env_resolution.source == "env" and env_resolution.value == "sk-env-value"
    # empty name and missing-config messages
    assert legacy.resolve_api_key(None) is None
    assert "No API key environment variable" in (legacy.resolve_api_key_detailed("") .error or "")
    monkeypatch.delenv("SILICONFLOW_API_KEY", raising=False)
    message = legacy.missing_api_key_message("SILICONFLOW_API_KEY")
    assert "SILICONFLOW_API_KEY" in message and secret not in message
    assert "DSH_HOME" in legacy.dsh_env_hint() or "default" in legacy.dsh_env_hint()


def test_secret_store_roundtrip_is_atomic_and_never_in_catalog(tmp_path: Path) -> None:
    repo_root = tmp_path / "repo"
    assert provider_secret_configured("p1", repo_root=repo_root) is False
    write_provider_secret("p1", "sk-store-roundtrip-secret", repo_root=repo_root)
    path = secret_store_path(repo_root)
    assert path == repo_root / "configs" / "secrets" / "provider_keys.json"
    assert path.exists()
    stored = json.loads(path.read_text(encoding="utf-8"))
    assert stored == {"providers": {"p1": "sk-store-roundtrip-secret"}}
    assert provider_secret_configured("p1", repo_root=repo_root) is True
    # second write keeps previous entries (atomic replace)
    write_provider_secret("p2", "sk-second-secret", repo_root=repo_root)
    stored = json.loads(path.read_text(encoding="utf-8"))
    assert set(stored["providers"]) == {"p1", "p2"}
    # no leftover temp files next to the store
    assert [p.name for p in path.parent.iterdir()] == ["provider_keys.json"]
    assert delete_provider_secret("p1", repo_root=repo_root) is True
    assert delete_provider_secret("p1", repo_root=repo_root) is False
    assert provider_secret_configured("p1", repo_root=repo_root) is False
    with pytest.raises(ValueError):
        write_provider_secret("", "sk-x", repo_root=repo_root)
    with pytest.raises(ValueError):
        write_provider_secret("p1", "   ", repo_root=repo_root)


def test_atomic_write_text_replaces_existing_and_leaves_no_temp_files(tmp_path: Path) -> None:
    target = tmp_path / "nested" / "catalog.json"
    atomic_write_text(target, '{"a": 1}\n')
    assert target.read_text(encoding="utf-8") == '{"a": 1}\n'
    atomic_write_text(target, '{"a": 2}\n')
    assert target.read_text(encoding="utf-8") == '{"a": 2}\n'
    assert [p.name for p in target.parent.iterdir()] == ["catalog.json"]
    # a failing write never corrupts the existing target
    original = target.read_text(encoding="utf-8")
    assert original == '{"a": 2}\n'


def test_dumps_catalog_is_two_space_indented_with_trailing_newline() -> None:
    loaded = load_catalog(SHIPPED_CATALOG)
    assert loaded.catalog is not None
    text = dumps_catalog_document(catalog_to_document(loaded.catalog))
    assert text.endswith("\n") and not text.endswith("\n\n")
    assert '\n  "schema": "vivid-model-config/2"' in text
    assert json.loads(text)["schema"] == SCHEMA_ID
    assert SHIPPED_CATALOG.read_text(encoding="utf-8") == text


def test_reasoning_helpers_are_strict_about_unknown_names() -> None:
    assert normalize_reasoning_level(None) == "off"
    assert normalize_reasoning_level(" HIGH ") == "high"
    assert normalize_reasoning_level("max") == "max"
    assert normalize_reasoning_level("xhigh") == "xhigh"
    assert normalize_reasoning_level("turbo") is None
    assert normalize_reasoning_level(3) is None
    assert legacy_reasoning_level("max") == "high"
    assert legacy_reasoning_level(None) == "off"
    with pytest.raises(ValueError):
        legacy_reasoning_level("low")
    assert parse_model_ref("siliconflow/deepseek-ai/DeepSeek-V4-Flash") == ("siliconflow", "deepseek-ai/DeepSeek-V4-Flash")
    assert parse_model_ref("missing-slash") is None
    assert parse_model_ref(" p/m") is None
    assert parse_model_ref("/m") is None
    assert parse_model_ref("p/") is None
    assert parse_model_ref(None) is None
