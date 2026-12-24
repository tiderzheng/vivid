from __future__ import annotations

import copy
import json
from pathlib import Path
from typing import Any

import pytest
from fastapi.testclient import TestClient

from app import web_models
from app.config import Settings
from app.runtime_factory import build_runtime_options
from app.web import (
    _collect_base_request_values,
    _jsonable_worker_value,
    _public_request,
    _worker_settings_payload,
    _worker_values_payload,
    app,
)
from app.web_worker import _settings_from_payload

SCHEMA = "vivid-model-config/2"


def make_settings(tmp_path: Path) -> Settings:
    settings = Settings(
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
        siliconflow_base_url="https://api.siliconflow.cn/v1/chat/completions",
        dashscope_base_url="https://dashscope.aliyuncs.com/compatible-mode/v1/chat/completions",
        siliconflow_model=None,
        dashscope_model="model-b",
        siliconflow_api_key=None,
        dashscope_api_key=None,
        bili_script=tmp_path / "bili.py",
        douyin_script=tmp_path / "douyin.js",
        vision_api_config_id="cfg-1",
        vision_backend="internal",
        vision_api_base=None,
        vision_api_path=None,
        vision_api_key=None,
        vision_model=None,
        vision_timeout=60,
        vision_prompt_id="default",
        vision_prompt=None,
        vision_system_prompt=None,
        vision_sample_ms=1000,
        vision_min_duration_ms=1200,
        vision_api_configs_path=tmp_path / "configs" / "vision" / "api_configs.json",
        vision_prompts_path=tmp_path / "configs" / "vision" / "prompts.json",
        transcription_presets_path=tmp_path / "configs" / "transcription" / "presets.json",
        summary_providers_path=tmp_path / "configs" / "summary" / "providers.json",
        summary_prompts_path=tmp_path / "configs" / "summary" / "prompts.json",
        summary_prompt_id=None,
    )
    settings.data_dir.mkdir(parents=True, exist_ok=True)
    return settings


def base_catalog() -> dict[str, Any]:
    return {
        "schema": SCHEMA,
        "revision": 3,
        "defaults": {},
        "selected": {
            "summary": {"model": "alpha/deepseek", "reasoning": "high"},
            "calibration": None,
            "vision": {"model": "alpha/deepseek", "reasoning": "off"},
        },
        "providers": [
            {
                "id": "alpha",
                "name": "Alpha",
                "api": "anthropic_messages",
                "base_url": "https://alpha.example.test",
                "api_key_env": "ALPHA_API_KEY",
                "models": [
                    {
                        "id": "deepseek",
                        "context_window": 64000,
                        "max_output_tokens": 4096,
                        "input_modalities": ["text", "image"],
                        "reasoning": {
                            "default": "off",
                            "levels": {
                                "off": {"wire": {"thinking": {"type": "disabled"}}},
                                "high": {"wire": {"thinking": {"type": "enabled", "budget_tokens": 2048}}, "budget_tokens": 2048},
                            },
                        },
                    },
                    {
                        "id": "textonly",
                        "context_window": 32000,
                        "max_output_tokens": 2048,
                        "input_modalities": ["text"],
                        "reasoning": {
                            "default": "off",
                            "levels": {"off": {"wire": {"thinking": {"type": "disabled"}}}, "high": {"wire": {"thinking": {"type": "enabled", "budget_tokens": 1024}}, "budget_tokens": 1024}},
                        },
                    },
                ],
            },
            {
                "id": "beta",
                "name": "Beta",
                "api": "openai_chat",
                "base_url": "https://beta.example.test/v1",
                "api_key_env": "BETA_API_KEY",
                "credential_sources": ["env", "secret_store"],
                "compat": {"supports_reasoning_effort": True},
                "models": [
                    {
                        "id": "fast",
                        "context_window": 32000,
                        "max_output_tokens": 2048,
                        "input_modalities": ["text", "image"],
                        "reasoning": {
                            "default": "off",
                            "levels": {"low": {"wire": {"reasoning_effort": "low"}}, "high": {"wire": {"reasoning_effort": "high"}}},
                        },
                    },
                    {"id": "plain"},
                ],
            },
        ],
    }


@pytest.fixture(autouse=True)
def _isolate_env(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    for name in ("ALPHA_API_KEY", "BETA_API_KEY", "CNKI_API_KEY", "SILICONFLOW_API_KEY", "DASHSCOPE_API_KEY", "OCR_API_KEY", "VIVID_LLM_MAX_CHARS"):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setenv("DSH_HOME", str(tmp_path / "empty-dsh-home"))


@pytest.fixture
def api(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    settings = make_settings(tmp_path)
    catalog_path = tmp_path / "configs" / "models" / "catalog.json"
    catalog_path.parent.mkdir(parents=True, exist_ok=True)
    catalog_path.write_text(json.dumps(base_catalog(), ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    settings.models_config_path = catalog_path
    monkeypatch.setattr(web_models, "load_settings", lambda: settings)
    monkeypatch.setattr("app.web.load_settings", lambda: settings)
    client = TestClient(app)
    return client, settings, catalog_path


def _error(response) -> dict[str, Any]:
    payload = response.json()
    assert payload["ok"] is False
    return payload["error"]


# --------------------------------------------------------------------------- GET catalog
def test_get_catalog_shape_resolved_budgets_and_no_secrets(api) -> None:
    client, settings, catalog_path = api
    response = client.get("/api/models/catalog")
    assert response.status_code == 200
    payload = response.json()
    assert payload["ok"] is True
    assert payload["schema"] == SCHEMA and payload["mode"] == "catalog" and payload["exists"] is True
    assert payload["revision"] == 3
    assert payload["path"].endswith("catalog.json")
    assert set(payload["defaults"]) == {"max_output_tokens", "safety_margin_tokens", "min_input_tokens", "image_tokens", "vision_max_output_tokens", "reasoning_floor_seconds"}
    providers = {p["id"]: p for p in payload["providers"]}
    assert set(providers) == {"alpha", "beta"}
    alpha = providers["alpha"]
    assert alpha["api"] == "anthropic_messages" and alpha["credential_sources"] == ["env"]
    assert alpha["credential"]["configured"] is False and alpha["credential"]["source"] is None
    assert alpha["credential"]["env_name"] == "ALPHA_API_KEY"
    deepseek = next(m for m in alpha["models"] if m["id"] == "deepseek")
    assert deepseek["model_ref"] == "alpha/deepseek" and deepseek["profile"] == "declared"
    assert deepseek["context_window"] == 64000 and deepseek["max_output_tokens"] == 4096
    assert deepseek["input_modalities"] == ["text", "image"]
    assert deepseek["reasoning"]["available_levels"] == ["off", "high"]
    assert deepseek["reasoning"]["levels"]["high"]["wire"] == {"thinking": {"type": "enabled", "budget_tokens": 2048}}
    beta = providers["beta"]
    plain = next(m for m in beta["models"] if m["id"] == "plain")
    assert plain["profile"] == "unprofiled" and plain.get("context_window") is None
    assert plain["max_output_tokens"] is None and plain["reasoning"]["levels"] == {}

    selected = payload["selected"]
    assert selected["summary"]["model"] == "alpha/deepseek" and selected["summary"]["reasoning"] == "high"
    assert selected["summary"]["provider_id"] == "alpha" and selected["summary"]["model_id"] == "deepseek"
    assert selected["vision"]["model"] == "alpha/deepseek"
    assert selected["calibration"] is None

    resolved = payload["resolved"]
    assert set(resolved) == {"summary", "calibration", "vision"}
    summary = resolved["summary"]
    assert summary["mode"] == "declared" and summary["protocol"] == "anthropic_messages"
    assert summary["model_ref"] == "alpha/deepseek" and summary["reasoning_level"] == "high"
    assert summary["selection_source"] == "catalog.selection"
    plan = summary["budget"]
    assert plan["mode"] == "declared" and plan["context_window"] == 64000
    assert plan["visible_output_tokens"] == 4096 and plan["thinking_budget_tokens"] == 2048
    assert plan["request_max_tokens"] == 6144
    assert plan["input_token_budget"] == 64000 - 6144 - 256 - plan["prompt_overhead_tokens"]
    assert plan["effective_char_budget"] == 8000 and plan["map_note_cap_chars"] == 3989
    assert plan["request_timeout_seconds"] == 600
    assert summary["credential"]["configured"] is False
    assert summary["warnings"] == ["credential_missing"]
    calibration = resolved["calibration"]
    assert calibration["role"] == "calibration" and calibration["selection_source"] == "catalog.inherited_calibration"
    assert calibration["model_ref"] == "alpha/deepseek" and calibration["reasoning_level"] == "high"
    assert calibration["budget"]["request_timeout_seconds"] == 600
    vision = resolved["vision"]
    assert vision["role"] == "vision_ocr" and vision["reasoning_level"] == "off"
    assert vision["reasoning"]["wire"] == {"thinking": {"type": "disabled"}}
    assert vision["budget"]["visible_output_tokens"] == 2048 and vision["budget"]["thinking_budget_tokens"] == 0
    assert vision["budget"]["image_tokens"] == 2048 and vision["budget"]["request_timeout_seconds"] == 90
    assert payload["validation"] == {"ok": True, "errors": [], "warnings": []}
    assert "sk-" not in response.text


def test_get_catalog_provider_and_role_filters(api) -> None:
    client, settings, _ = api
    by_provider = client.get("/api/models/catalog?provider=beta").json()
    assert by_provider["ok"] is True and [p["id"] for p in by_provider["providers"]] == ["beta"]
    assert set(by_provider["resolved"]) == {"summary", "calibration", "vision"}
    by_role = client.get("/api/models/catalog?role=vision").json()
    assert [p["id"] for p in by_role["providers"]] == ["alpha"]
    refs = [m["model_ref"] for p in by_role["providers"] for m in p["models"]]
    assert refs == ["alpha/deepseek"]
    assert set(by_role["resolved"]) == {"summary", "calibration", "vision"}
    unknown_provider = client.get("/api/models/catalog?provider=nope").json()
    assert unknown_provider["ok"] is True and unknown_provider["providers"] == []
    bad_role = client.get("/api/models/catalog?role=translator")
    assert bad_role.status_code == 400 and _error(bad_role)["code"] == "invalid_argument"


def test_get_catalog_env_credential_status_without_exposing_value(api, monkeypatch) -> None:
    client, settings, _ = api
    secret = "sk-env-alpha-secret-never-shown"
    monkeypatch.setenv("ALPHA_API_KEY", secret)
    response = client.get("/api/models/catalog")
    assert response.status_code == 200
    payload = response.json()
    alpha = next(p for p in payload["providers"] if p["id"] == "alpha")
    assert alpha["credential"] == {"configured": True, "source": "env", "env_name": "ALPHA_API_KEY", "dsh_ref": None, "secret_store_entry": False}
    assert payload["resolved"]["summary"]["credential"]["configured"] is True
    assert payload["resolved"]["summary"]["credential"]["source"] == "env"
    assert payload["resolved"]["summary"]["warnings"] == []
    assert secret not in response.text


def test_get_catalog_legacy_mode_when_file_missing(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    settings = make_settings(tmp_path)
    settings.models_config_path = tmp_path / "configs" / "models" / "missing.json"
    monkeypatch.setattr(web_models, "load_settings", lambda: settings)
    client = TestClient(app)
    response = client.get("/api/models/catalog")
    assert response.status_code == 200
    payload = response.json()
    assert payload["ok"] is True and payload["mode"] == "legacy" and payload["exists"] is False
    assert payload["providers"] == [] and payload["revision"] == 0
    assert set(payload["resolved"]) == {"summary", "calibration", "vision"}
    assert payload["validation"]["ok"] is True
    assert [w["code"] for w in payload["validation"]["warnings"]] == ["catalog_not_configured"]


def test_get_catalog_broken_file_is_error_mode_not_legacy(api) -> None:
    client, settings, catalog_path = api
    catalog_path.write_text("{broken", encoding="utf-8")
    payload = client.get("/api/models/catalog").json()
    assert payload["ok"] is True and payload["mode"] == "error"
    assert payload["validation"]["ok"] is False
    assert payload["validation"]["errors"][0]["code"] == "model_config_parse_error"


# --------------------------------------------------------------------------- validate
def test_validate_endpoint_returns_issues_with_http_200_and_preview(api) -> None:
    client, settings, _ = api
    doc = base_catalog()
    ok_response = client.post("/api/models/catalog/validate", json={"catalog": doc})
    assert ok_response.status_code == 200
    ok_payload = ok_response.json()
    assert ok_payload["ok"] is True
    assert ok_payload["validation"] == {"ok": True, "errors": [], "warnings": []}
    preview_resolved = ok_payload["preview"]["resolved"]
    assert preview_resolved["summary"]["model_ref"] == "alpha/deepseek"
    assert preview_resolved["summary"]["budget"]["mode"] == "declared"

    bad = copy.deepcopy(doc)
    bad["providers"][0]["models"][0]["context_window"] = 100
    bad["future_top"] = True
    response = client.post("/api/models/catalog/validate", json={"catalog": bad})
    assert response.status_code == 200
    payload = response.json()
    assert payload["ok"] is False
    codes = {(issue["code"], issue["severity"]) for issue in payload["validation"]["errors"]}
    assert ("invalid_model_capabilities", "error") in codes
    assert any(w["code"] == "unknown_field" and w["path"] == "future_top" for w in payload["validation"]["warnings"])
    for issue in payload["validation"]["errors"] + payload["validation"]["warnings"]:
        assert set(issue) >= {"code", "severity", "path", "message"}

    strict = client.post("/api/models/catalog/validate", json={"catalog": bad, "strict": True}).json()
    assert strict["ok"] is False
    assert any(e["code"] == "unknown_field" and e["severity"] == "error" for e in strict["validation"]["errors"])

    unsupported = copy.deepcopy(doc)
    unsupported["providers"][0]["api"] = "google-generative-ai"
    payload = client.post("/api/models/catalog/validate", json={"catalog": unsupported}).json()
    assert payload["ok"] is False
    assert any(e["code"] == "unsupported_protocol" for e in payload["validation"]["errors"])

    secret_doc = copy.deepcopy(doc)
    secret_doc["providers"][0]["api_key"] = "sk-validate-secret-should-not-echo"
    secret_response = client.post("/api/models/catalog/validate", json={"catalog": secret_doc})
    assert secret_response.json()["ok"] is False
    assert any(e["code"] == "secret_field_forbidden" for e in secret_response.json()["validation"]["errors"])
    assert "sk-validate-secret-should-not-echo" not in secret_response.text


def test_validate_endpoint_request_errors(api) -> None:
    client, settings, _ = api
    missing = client.post("/api/models/catalog/validate", json={})
    assert missing.status_code == 400 and _error(missing)["code"] == "invalid_request"
    not_object = client.post("/api/models/catalog/validate", json={"catalog": ["nope"]})
    assert not_object.status_code == 400
    bad_json = client.post("/api/models/catalog/validate", content="{not json", headers={"content-type": "application/json"})
    assert bad_json.status_code == 400 and _error(bad_json)["code"] == "invalid_request"
    wrong_shape = client.post("/api/models/catalog/validate", json=[1, 2, 3])
    assert wrong_shape.status_code == 400


# --------------------------------------------------------------------------- PUT catalog
def test_put_catalog_optimistic_revision_strict_and_atomic(api) -> None:
    client, settings, catalog_path = api
    doc = base_catalog()
    doc["providers"][0]["name"] = "Alpha Renamed"
    response = client.put("/api/models/catalog", json={"catalog": doc, "expected_revision": 3})
    assert response.status_code == 200, response.text
    payload = response.json()
    assert payload["ok"] is True and payload["revision"] == 4
    assert payload["validation"]["ok"] is True
    assert payload["catalog"]["revision"] == 4 and payload["catalog"]["mode"] == "catalog"
    on_disk = json.loads(catalog_path.read_text(encoding="utf-8"))
    assert on_disk["revision"] == 4
    assert on_disk["providers"][0]["name"] == "Alpha Renamed"
    assert sorted(p.name for p in catalog_path.parent.iterdir()) == ["catalog.json"]

    # stale revision via If-Match -> 409 conflict with current_revision details; file unchanged
    before = catalog_path.read_bytes()
    stale = client.put("/api/models/catalog", json={"catalog": doc}, headers={"If-Match": '"3"'})
    assert stale.status_code == 409
    error = _error(stale)
    assert error["code"] == "model_config_revision_conflict"
    assert error["details"] == {"expected_revision": 3, "current_revision": 4}
    assert catalog_path.read_bytes() == before
    # body / header mismatch
    mismatch = client.put("/api/models/catalog", json={"catalog": doc, "expected_revision": 4}, headers={"If-Match": '"3"'})
    assert mismatch.status_code == 400 and _error(mismatch)["code"] == "invalid_request"
    # header succeeds with current revision
    ok_header = client.put("/api/models/catalog", json={"catalog": doc}, headers={"If-Match": '"4"'})
    assert ok_header.status_code == 200 and ok_header.json()["revision"] == 5

    # strict unknown field -> 400 model_config_invalid with issues; file unchanged
    before = catalog_path.read_bytes()
    unknown = copy.deepcopy(doc)
    unknown["providers"][0]["future_field"] = True
    rejected = client.put("/api/models/catalog", json={"catalog": unknown, "expected_revision": 5})
    assert rejected.status_code == 400
    error = _error(rejected)
    assert error["code"] == "model_config_invalid"
    assert any(issue["code"] == "unknown_field" for issue in error["details"]["issues"])
    assert catalog_path.read_bytes() == before

    # secret field rejected and never echoed
    with_secret = copy.deepcopy(doc)
    with_secret["providers"][0]["api_key"] = "sk-put-secret-never-echo"
    rejected = client.put("/api/models/catalog", json={"catalog": with_secret, "expected_revision": 5})
    assert rejected.status_code == 400
    assert _error(rejected)["code"] == "secret_field_forbidden"
    assert "sk-put-secret-never-echo" not in rejected.text
    assert "sk-" not in rejected.text
    assert catalog_path.read_bytes() == before
    # malformed body
    bad = client.put("/api/models/catalog", content="not json", headers={"content-type": "application/json"})
    assert bad.status_code == 400


def test_put_catalog_accepts_bare_document_and_reports_semantic_errors(api) -> None:
    client, settings, catalog_path = api
    doc = base_catalog()
    # bare document without wrapper is accepted (expected revision optional)
    response = client.put("/api/models/catalog", json=doc)
    assert response.status_code == 200 and response.json()["revision"] == 4
    invalid = base_catalog()
    invalid["selected"]["vision"] = {"model": "alpha/textonly"}  # text-only declared model for vision
    rejected = client.put("/api/models/catalog", json=invalid)
    assert rejected.status_code == 400
    issues = _error(rejected)["details"]["issues"]
    assert any(issue["code"] == "capability_unsupported" for issue in issues)
    assert json.loads(catalog_path.read_text(encoding="utf-8"))["revision"] == 4


# --------------------------------------------------------------------------- selection / resolved
def test_selection_endpoint_and_resolved(api) -> None:
    client, settings, catalog_path = api
    response = client.post(
        "/api/models/selection",
        json={"role": "summary", "selection": {"model": "beta/fast", "reasoning": "high", "fallbacks": [{"model": "alpha/deepseek", "reasoning": "off"}]}, "expected_revision": 3},
    )
    assert response.status_code == 200, response.text
    payload = response.json()
    assert payload["ok"] is True and payload["revision"] == 4
    assert payload["selected"]["model"] == "beta/fast" and payload["selected"]["reasoning"] == "high"
    assert payload["resolved"]["protocol"] == "openai_chat" and payload["resolved"]["reasoning_level"] == "high"
    assert payload["resolved"]["reasoning"]["wire"] == {"reasoning_effort": "high"}
    assert payload["resolved"]["budget"]["request_max_tokens"] == 2048
    assert payload["resolved"]["budget"]["thinking_budget_tokens"] == 0
    on_disk = json.loads(catalog_path.read_text(encoding="utf-8"))
    assert on_disk["revision"] == 4 and on_disk["selected"]["summary"]["model"] == "beta/fast"
    # calibration inherits the new summary
    resolved_cal = client.get("/api/models/resolved/calibration").json()
    assert resolved_cal["ok"] is True and resolved_cal["role"] == "calibration"
    assert resolved_cal["model_ref"] == "beta/fast"
    assert resolved_cal["selection_source"] == "catalog.inherited_calibration"

    # resolved/{role}: summary
    summary = client.get("/api/models/resolved/summary")
    assert summary.status_code == 200
    summary_payload = summary.json()
    assert summary_payload["role"] == "summary" and summary_payload["mode"] == "declared"
    assert summary_payload["protocol"] == "openai_chat" and summary_payload["reasoning_level"] == "high"
    assert summary_payload["selection_source"] == "catalog.selection"
    assert summary_payload["capabilities"]["context_window"] == 32000
    assert summary_payload["capabilities"]["max_output_tokens"] == 2048
    assert summary_payload["capabilities"]["available_levels"] == ["off", "low", "high"]
    assert summary_payload["credential"]["configured"] is False
    assert summary_payload["budget"]["effective_char_budget"] == 8000
    # resolved vision
    vision = client.get("/api/models/resolved/vision").json()
    assert vision["role"] == "vision" and vision["model_ref"] == "alpha/deepseek"
    assert vision["reasoning_level"] == "off" and vision["capabilities"]["available_levels"] == ["off", "high"]
    assert vision["budget"]["request_timeout_seconds"] == 90
    # unknown/bad roles
    bad_role = client.get("/api/models/resolved/translator")
    assert bad_role.status_code == 400
    # stale revision -> 409
    stale = client.post("/api/models/selection", json={"role": "summary", "selection": {"model": "alpha/deepseek"}, "expected_revision": 3})
    assert stale.status_code == 409 and _error(stale)["code"] == "model_config_revision_conflict"


def test_selection_endpoint_rejects_invalid_and_clears(api) -> None:
    client, settings, catalog_path = api
    invalid = client.post("/api/models/selection", json={"role": "vision", "selection": {"model": "alpha/textonly"}})
    assert invalid.status_code == 400
    error = _error(invalid)
    assert error["code"] == "model_config_invalid"
    assert any(issue["code"] == "capability_unsupported" for issue in error["details"]["issues"])
    unknown = client.post("/api/models/selection", json={"role": "summary", "selection": {"model": "alpha/nope"}})
    assert unknown.status_code == 400
    assert any(issue["code"] == "unknown_model" for issue in _error(unknown)["details"]["issues"])
    bad_role = client.post("/api/models/selection", json={"role": "translator", "selection": None})
    assert bad_role.status_code == 400 and _error(bad_role)["code"] == "invalid_request"
    missing_selection = client.post("/api/models/selection", json={"role": "summary"})
    assert missing_selection.status_code == 400
    assert json.loads(catalog_path.read_text(encoding="utf-8"))["revision"] == 3

    cleared = client.post("/api/models/selection", json={"role": "vision", "selection": None, "expected_revision": 3})
    assert cleared.status_code == 200, cleared.text
    payload = cleared.json()
    assert payload["ok"] is True and payload["revision"] == 4 and payload["selected"] is None
    assert payload["resolved"] is None
    # vision cleared -> resolved/vision is 404 no_model_selected
    gone = client.get("/api/models/resolved/vision")
    assert gone.status_code == 404 and _error(gone)["code"] == "no_model_selected"
    # clearing summary also clears explicit calibration and leaves summary unresolvable
    explicit = client.post("/api/models/selection", json={"role": "calibration", "selection": {"model": "alpha/deepseek", "reasoning": "high"}, "expected_revision": 4})
    assert explicit.status_code == 200
    summary_cleared = client.post("/api/models/selection", json={"role": "summary", "selection": None, "expected_revision": 5})
    assert summary_cleared.status_code == 200 and summary_cleared.json()["selected"] is None
    on_disk = json.loads(catalog_path.read_text(encoding="utf-8"))
    assert on_disk["selected"]["summary"] is None and on_disk["selected"]["calibration"] is None
    gone = client.get("/api/models/resolved/summary")
    assert gone.status_code == 404 and _error(gone)["code"] == "no_model_selected"


# --------------------------------------------------------------------------- credentials / secret store
def test_credential_status_endpoint_and_secret_store_put_delete(api, monkeypatch) -> None:
    client, settings, catalog_path = api
    status = client.get("/api/models/providers/alpha/credential-status")
    assert status.status_code == 200
    assert status.json() == {
        "ok": True,
        "provider_id": "alpha",
        "configured": False,
        "source": None,
        "env_name": "ALPHA_API_KEY",
        "dsh_ref": None,
        "secret_store_entry": False,
        "error": "ALPHA_API_KEY is not set. Set the ALPHA_API_KEY environment variable.",
    }
    unknown = client.get("/api/models/providers/nope/credential-status")
    assert unknown.status_code == 404 and _error(unknown)["code"] == "unknown_provider"

    secret = "sk-web-secret-store-value-never-echoed"
    put = client.put("/api/models/providers/beta/secret", json={"api_key": secret})
    assert put.status_code == 200, put.text
    assert put.json() == {
        "ok": True,
        "provider_id": "beta",
        "configured": True,
        "source": "secret_store",
        "env_name": "BETA_API_KEY",
        "dsh_ref": None,
        "secret_store_entry": True,
    }
    assert secret not in put.text
    store_file = settings.repo_root / "configs" / "secrets" / "provider_keys.json"
    assert store_file.exists() and secret in store_file.read_text(encoding="utf-8")
    assert secret not in catalog_path.read_text(encoding="utf-8")
    status = client.get("/api/models/providers/beta/credential-status").json()
    assert status["ok"] is True and status["provider_id"] == "beta"
    assert status["configured"] is True and status["source"] == "secret_store" and status["secret_store_entry"] is True
    assert "error" not in status
    assert secret not in json.dumps(status)
    catalog = client.get("/api/models/catalog").json()
    beta = next(p for p in catalog["providers"] if p["id"] == "beta")
    assert beta["credential"]["configured"] is True and beta["credential"]["source"] == "secret_store"
    assert secret not in json.dumps(catalog)

    # env wins over secret_store when present, but secret_store_entry stays true
    monkeypatch.setenv("BETA_API_KEY", "sk-env-value")
    env_status = client.get("/api/models/providers/beta/credential-status").json()
    assert env_status["source"] == "env" and env_status["configured"] is True and env_status["secret_store_entry"] is True
    assert "sk-env-value" not in json.dumps(env_status)
    monkeypatch.delenv("BETA_API_KEY", raising=False)

    # provider without secret_store in credential_sources refuses secret writes
    refused = client.put("/api/models/providers/alpha/secret", json={"api_key": secret})
    assert refused.status_code == 400 and _error(refused)["code"] == "secret_store_not_enabled"
    assert secret not in refused.text
    empty = client.put("/api/models/providers/beta/secret", json={"api_key": "   "})
    assert empty.status_code == 400
    unknown_put = client.put("/api/models/providers/nope/secret", json={"api_key": secret})
    assert unknown_put.status_code == 404 and secret not in unknown_put.text

    deleted = client.delete("/api/models/providers/beta/secret")
    assert deleted.status_code == 200
    deleted_payload = deleted.json()
    assert deleted_payload["ok"] is True and deleted_payload["removed"] is True
    assert deleted_payload["provider_id"] == "beta"
    assert deleted_payload["configured"] is False and deleted_payload["source"] is None
    assert secret not in deleted.text
    after = client.get("/api/models/providers/beta/credential-status").json()
    assert after["configured"] is False and after["secret_store_entry"] is False
    again = client.delete("/api/models/providers/beta/secret")
    assert again.status_code == 200 and again.json()["removed"] is False
    unknown_delete = client.delete("/api/models/providers/nope/secret")
    assert unknown_delete.status_code == 404


# --------------------------------------------------------------------------- diagnostics
def test_diagnostics_endpoint_shapes_and_secret_handling(api, monkeypatch) -> None:
    client, settings, _ = api
    captured: dict[str, Any] = {}

    def fake_test(settings_arg, purpose, *, model_ref=None, reasoning=None, timeout_seconds=None, api_key=None, **kwargs):
        captured.update(
            {
                "purpose": purpose,
                "model_ref": model_ref,
                "reasoning": reasoning,
                "timeout_seconds": timeout_seconds,
                "api_key": api_key,
                "same_settings": settings_arg is settings,
            }
        )
        if model_ref == "busy/model":
            return {"ok": False, "purpose": "summary", "probe": "text", "error": {"code": "diagnostic_busy", "message": "busy", "retryable": True, "http_status": None, "protocol": None}}
        if model_ref == "fail/model":
            return {
                "ok": False,
                "purpose": purpose,
                "probe": "image" if purpose == "vision" else "text",
                "model_ref": "alpha/deepseek",
                "protocol": "anthropic_messages",
                "reasoning": reasoning,
                "latency_ms": 12,
                "text_preview": None,
                "usage": None,
                "error": {"code": "http_error", "message": "HTTP 401 error: invalid key", "retryable": False, "http_status": 401, "protocol": "anthropic_messages"},
            }
        return {
            "ok": True,
            "purpose": purpose,
            "role": "vision_ocr" if purpose == "vision" else "summary",
            "model_ref": model_ref or "alpha/deepseek",
            "protocol": "anthropic_messages",
            "reasoning": reasoning or "high",
            "latency_ms": 123,
            "text_preview": "OK",
            "usage": None,
            "probe": "image" if purpose == "vision" else "text",
        }

    monkeypatch.setattr(web_models, "models_test_payload", fake_test)
    ok = client.post("/api/models/diagnostics", json={"purpose": "summary", "reasoning": "high"})
    assert ok.status_code == 200
    payload = ok.json()
    assert payload["ok"] is True and payload["purpose"] == "summary" and payload["model_ref"] == "alpha/deepseek"
    assert payload["protocol"] == "anthropic_messages" and payload["reasoning"] == "high"
    assert payload["latency_ms"] == 123 and payload["text_preview"] == "OK" and payload["probe"] == "text"
    assert captured == {"purpose": "summary", "model_ref": None, "reasoning": "high", "timeout_seconds": None, "api_key": None, "same_settings": True}

    vision = client.post("/api/models/test", json={"purpose": "vision", "model_ref": "alpha/deepseek", "timeout_seconds": 5})
    assert vision.status_code == 200
    assert vision.json()["probe"] == "image" and captured["purpose"] == "vision" and captured["timeout_seconds"] == 5

    # api_key is write-only: passed through in memory, never echoed in the response
    secret = "sk-diagnostic-ephemeral-key"
    with_key = client.post("/api/models/diagnostics", json={"purpose": "summary", "api_key": secret})
    assert with_key.status_code == 200 and captured["api_key"] == secret
    assert secret not in with_key.text

    # provider failures are HTTP 200 with ok:false + structured error
    failed = client.post("/api/models/diagnostics", json={"purpose": "vision", "model_ref": "fail/model"})
    assert failed.status_code == 200
    failed_payload = failed.json()
    assert failed_payload["ok"] is False
    assert failed_payload["error"] == {"code": "http_error", "message": "HTTP 401 error: invalid key", "retryable": False, "http_status": 401, "protocol": "anthropic_messages"}
    assert "sk-" not in failed.text

    busy = client.post("/api/models/diagnostics", json={"purpose": "summary", "model_ref": "busy/model"})
    assert busy.status_code == 429
    assert _error(busy)["code"] == "diagnostic_busy"

    invalid_purpose = client.post("/api/models/diagnostics", json={"purpose": "transcribe"})
    assert invalid_purpose.status_code == 400 and _error(invalid_purpose)["code"] == "invalid_request"
    bad_timeout = client.post("/api/models/diagnostics", json={"purpose": "summary", "timeout_seconds": 999})
    assert bad_timeout.status_code == 400
    bad_json = client.post("/api/models/diagnostics", content="not-json", headers={"content-type": "application/json"})
    assert bad_json.status_code == 400


def test_old_diagnostics_endpoints_use_selected_catalog_protocol_through_gateway(api, monkeypatch) -> None:
    client, settings, _ = api
    calls: list[dict[str, Any]] = []

    def fake_test(settings_arg, purpose, **kwargs):
        calls.append({"purpose": purpose, **kwargs})
        return {
            "ok": True,
            "purpose": purpose,
            "role": "vision_ocr" if purpose == "vision" else "summary",
            "model_ref": "alpha/deepseek",
            "protocol": "anthropic_messages",
            "reasoning": "high" if purpose == "summary" else "off",
            "latency_ms": 55,
            "text_preview": "OK",
            "usage": None,
            "probe": "image" if purpose == "vision" else "text",
        }

    monkeypatch.setattr("app.agent.service.models_test_payload", fake_test)

    def forbidden_legacy(**kwargs):
        raise AssertionError("legacy OpenAI-only diagnostics must not be used when the catalog selected model applies")

    monkeypatch.setattr("app.web._diagnose_openai_chat", forbidden_legacy)
    response = client.post("/api/diagnostics/summary-openai", data={})
    assert response.status_code == 200
    payload = response.json()
    assert payload["ok"] is True
    assert payload["protocol"] == "anthropic_messages" and payload["model_ref"] == "alpha/deepseek"
    assert payload["latency_ms"] == 55 and payload["text_preview"] == "OK" and payload["elapsed_ms"] == 55
    assert payload["status_code"] == 200
    assert payload["deprecated"] is True and payload["use"] == "/api/models/diagnostics"
    assert calls and calls[-1]["purpose"] == "summary"

    vision = client.post("/api/diagnostics/vision-openai", data={})
    assert vision.status_code == 200
    v_payload = vision.json()
    assert v_payload["ok"] is True and v_payload["protocol"] == "anthropic_messages"
    assert v_payload["message"] == "OK" and v_payload["deprecated"] is True
    assert calls[-1]["purpose"] == "vision"

    # A gateway failure maps into the old shape with ok:false + additive error fields
    monkeypatch.setattr(
        "app.agent.service.models_test_payload",
        lambda settings_arg, purpose, **kwargs: {"ok": False, "latency_ms": 9, "protocol": "anthropic_messages", "model_ref": "alpha/deepseek", "error": {"code": "http_error", "message": "HTTP 401 error: bad key", "retryable": False, "http_status": 401}},
    )
    failed = client.post("/api/diagnostics/summary-openai", data={})
    assert failed.status_code == 200
    f_payload = failed.json()
    assert f_payload["ok"] is False and f_payload["status_code"] == 401
    assert f_payload["message"] == "HTTP 401 error: bad key"
    assert f_payload["protocol"] == "anthropic_messages"


# --------------------------------------------------------------------------- old preferences bridges / bootstrap
def test_old_preferences_endpoints_bridge_to_catalog_selection(api) -> None:
    client, settings, catalog_path = api
    response = client.post(
        "/api/preferences/summary-openai",
        data={"summary_provider_id": "beta", "summary_provider_name": "Beta", "summary_api_base": "https://beta.example.test/v1", "summary_model": "fast", "summary_api_key": "sk-legacy-form-secret"},
    )
    assert response.status_code == 200
    payload = response.json()
    assert payload["ok"] is True and payload["summary_model"] == "fast"
    assert payload["catalog_bridge"] == "updated"
    assert payload["model_ref"] == "beta/fast"
    assert payload["revision"] == 4
    assert "sk-legacy-form-secret" not in json.dumps(payload.get("catalog", {}))
    on_disk = json.loads(catalog_path.read_text(encoding="utf-8"))
    assert on_disk["revision"] == 4 and on_disk["selected"]["summary"]["model"] == "beta/fast"
    assert "sk-legacy-form-secret" not in catalog_path.read_text(encoding="utf-8")

    # unmatched legacy provider keeps the catalog untouched
    unmatched = client.post(
        "/api/preferences/summary-openai",
        data={"summary_provider_id": "other", "summary_api_base": "https://unknown.example.test/v1/chat/completions", "summary_model": "mystery-model"},
    )
    assert unmatched.status_code == 200
    assert unmatched.json()["catalog_bridge"] == "unmatched"
    assert json.loads(catalog_path.read_text(encoding="utf-8"))["revision"] == 4

    # vision legacy default bridges too
    vision = client.post(
        "/api/preferences/vision-openai",
        data={"vision_api_base": "https://alpha.example.test", "vision_model": "deepseek", "vision_api_path": "/v1/messages"},
    )
    assert vision.status_code == 200
    assert vision.json()["catalog_bridge"] == "updated"
    assert vision.json()["model_ref"] == "alpha/deepseek"
    on_disk = json.loads(catalog_path.read_text(encoding="utf-8"))
    assert on_disk["revision"] == 5 and on_disk["selected"]["vision"]["model"] == "alpha/deepseek"


def test_old_preferences_bridge_absent_catalog_is_noop(tmp_path: Path, monkeypatch) -> None:
    settings = make_settings(tmp_path)
    settings.models_config_path = tmp_path / "configs" / "models" / "missing.json"
    monkeypatch.setattr("app.web.load_settings", lambda: settings)
    client = TestClient(app)
    response = client.post(
        "/api/preferences/summary-openai",
        data={"summary_provider_id": "manual", "summary_api_base": "https://x.example.test/v1/chat/completions", "summary_model": "m"},
    )
    assert response.status_code == 200 and response.json()["ok"] is True
    assert response.json()["catalog_bridge"] == "not_configured"


def test_bootstrap_includes_models_summary_additively(api) -> None:
    client, settings, _ = api
    response = client.get("/api/bootstrap")
    assert response.status_code == 200
    payload = response.json()
    assert payload["ok"] is True
    for key in ("defaults", "options", "dependencies", "stats", "jobs"):
        assert key in payload
    assert "models_summary" in payload
    summary = payload["models_summary"]
    assert summary["validation_ok"] is True
    assert summary["selected"]["summary"] == "alpha/deepseek@high"
    assert summary["selected"]["vision"] == "alpha/deepseek@off"
    assert payload["options"]["model_reasoning_levels"] == ["off", "low", "medium", "high", "xhigh", "max"]
    assert isinstance(payload["options"]["models_summary"], dict)
    assert "sk-" not in response.text


# --------------------------------------------------------------------------- form payload → worker → runtime → resolver
def test_new_form_values_reach_runtime_options_and_resolver(api) -> None:
    client, settings, catalog_path = api

    class Form(dict):
        pass

    form = Form(
        {
            "source": "fake://ok",
            "summary_model_ref": "alpha/textonly",
            "calibration_model_ref": "beta/fast",
            "vision_model_ref": "alpha/deepseek",
            "summary_reasoning": "high",
            "calibration_reasoning": "low",
            "vision_reasoning": "off",
            "llm_max_chars": "0",
            "vision_backend": "internal",
            "vision_timeout": "30",
        }
    )
    values = _collect_base_request_values(form, settings)
    assert values["summary_model_ref"] == "alpha/textonly"
    assert values["calibration_model_ref"] == "beta/fast"
    assert values["vision_model_ref"] == "alpha/deepseek"
    assert values["summary_reasoning"] == "high"
    assert values["calibration_reasoning"] == "low"
    assert values["vision_reasoning"] == "off"
    assert values["llm_max_chars"] == "0"

    public = _public_request(values)
    for key in ("summary_model_ref", "calibration_model_ref", "vision_model_ref", "summary_reasoning", "calibration_reasoning", "vision_reasoning", "llm_max_chars"):
        assert public[key] == values[key]
    # secrets never leak into public request values
    assert "summary_api_key" not in public and "vision_api_key" not in public

    # worker settings payload carries the catalog path; the worker reconstructs Settings/options
    settings_payload = _jsonable_worker_value(_worker_settings_payload(settings))
    assert Path(settings_payload["models_config_path"]) == catalog_path
    worker_values = _jsonable_worker_value(_worker_values_payload({**values, "source": "fake://ok"}))
    assert worker_values["summary_model_ref"] == "alpha/textonly"
    assert worker_values["llm_max_chars"] == "0"
    worker_settings = _settings_from_payload(json.loads(json.dumps(settings_payload)))
    assert worker_settings.models_config_path == catalog_path

    options = build_runtime_options(worker_settings, json.loads(json.dumps(worker_values)))
    assert options.models_config_path == catalog_path
    assert options.summary_model_ref == "alpha/textonly" and options.calibration_model_ref == "beta/fast"
    assert options.vision_model_ref == "alpha/deepseek"
    assert options.summary_reasoning == "high" and options.calibration_reasoning == "low" and options.vision_reasoning == "off"
    assert options.llm_max_chars == 0

    # The summary resolver consumes the model_ref override and returns a declared candidate + BudgetPlan
    from app.subsystems.summary.resolver import resolve_summary_models

    candidates = resolve_summary_models(options, role="summary")
    assert len(candidates) >= 1
    first = candidates[0]
    assert first.model_ref == "alpha/textonly"
    assert first.api == "anthropic_messages"
    assert first.budget is not None and first.budget.mode == "declared"
    assert first.budget.reasoning_level == "high" and first.budget.context_window == 32000
    assert first.budget.thinking_budget_tokens == 1024
    assert first.budget.request_max_tokens == 2048 + 1024

    calibration = resolve_summary_models(options, role="calibration")
    assert calibration[0].model_ref == "beta/fast" and calibration[0].budget.protocol == "openai_chat"


def test_web_models_endpoint_errors_are_uniform_and_do_not_leak_internals(api, monkeypatch) -> None:
    client, settings, _ = api

    def boom(*args, **kwargs):
        raise RuntimeError("internal detail sk-super-secret /path/to/private")

    monkeypatch.setattr(web_models, "models_catalog_payload", boom)
    response = client.get("/api/models/catalog")
    assert response.status_code == 500
    error = _error(response)
    assert error["code"] == "internal_error"
    assert "sk-super-secret" not in response.text and "/path/to/private" not in response.text
    assert "Traceback" not in response.text


# =========================================================================== F-A-16: real uvicorn + real sockets
class _RealServers:
    """Real uvicorn server running the app against a temp catalog and local fake upstream."""

    def __init__(self, tmp_path: Path, catalog: dict, *, api_key_env: str | None = None, api_key_value: str | None = None, monkeypatch: pytest.MonkeyPatch | None = None, profiles: bool = False) -> None:
        import os
        import socket
        import threading
        import time

        import uvicorn

        self.tmp_path = tmp_path
        self.settings = make_settings(tmp_path)
        catalog_path = tmp_path / "configs" / "models" / "catalog.json"
        catalog_path.parent.mkdir(parents=True, exist_ok=True)
        catalog_path.write_text(json.dumps(catalog, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        self.settings.models_config_path = catalog_path
        self.catalog_path = catalog_path
        self.api_key_env = api_key_env
        self.api_key_value = api_key_value
        self.monkeypatch = monkeypatch
        self._stop = threading.Event()
        self._socket = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        self._socket.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        self._socket.bind(("127.0.0.1", 0))
        self._socket.listen(64)
        self.port = self._socket.getsockname()[1]
        self.base_url = f"http://127.0.0.1:{self.port}"
        from app.config import load_settings as real_load_settings

        # app.web and app.web_models each call load_settings(); patch the shared function used by both.
        import app.web as web_module

        monkeypatch.setattr(web_module, "load_settings", lambda: self.settings)
        monkeypatch.setattr(web_models, "load_settings", lambda: self.settings)
        monkeypatch.delenv("SILICONFLOW_API_KEY", raising=False)
        monkeypatch.delenv("DASHSCOPE_API_KEY", raising=False)
        monkeypatch.delenv("VIVID_AGENT_DB", raising=False)
        if api_key_env:
            self._previous = os.environ.get(api_key_env)
            os.environ[api_key_env] = api_key_value or ""
        config = uvicorn.Config(app, host="127.0.0.1", port=self.port, log_level="warning", lifespan="off")
        self.server = uvicorn.Server(config)
        self._thread = threading.Thread(target=self.server.run, kwargs={"sockets": [self._socket]}, daemon=True)

    def __enter__(self):
        import time

        self._thread.start()
        deadline = time.time() + 20
        while time.time() < deadline:
            if getattr(self.server, "started", False):
                return self
            time.sleep(0.02)
        raise AssertionError("uvicorn test server did not start")

    def __exit__(self, *exc):
        import os

        self.server.should_exit = True
        self._thread.join(timeout=10)
        try:
            self._socket.close()
        except OSError:
            pass
        if self.api_key_env:
            previous = getattr(self, "_previous", None)
            if previous is None:
                os.environ.pop(self.api_key_env, None)
            else:
                os.environ[self.api_key_env] = previous


class _Upstream:
    """Local fake model gateway: records every request and replies per route."""

    def __init__(self, handler=None) -> None:
        import http.server
        import threading

        self.calls: list[dict[str, Any]] = []
        self.lock = threading.Lock()
        outer = self

        class Handler(http.server.BaseHTTPRequestHandler):
            protocol_version = "HTTP/1.1"

            def log_message(self, *args):
                return

            def _record(self):
                length = int(self.headers.get("Content-Length") or 0)
                raw = self.rfile.read(length) if length else b""
                try:
                    body = json.loads(raw.decode("utf-8"))
                except ValueError:
                    body = None
                entry = {"method": self.command, "path": self.path, "headers": {k.lower(): v for k, v in self.headers.items()}, "body": body, "raw": raw}
                with outer.lock:
                    outer.calls.append(entry)
                return entry

            def do_POST(self):
                entry = self._record()
                if handler is not None:
                    status, payload = handler(entry)
                else:
                    status, payload = 200, {"ok": True}
                data = json.dumps(payload, ensure_ascii=False).encode("utf-8")
                self.send_response(status)
                self.send_header("Content-Type", "application/json; charset=utf-8")
                self.send_header("Content-Length", str(len(data)))
                self.send_header("Connection", "close")
                self.end_headers()
                self.wfile.write(data)

        self._server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        self.port = self._server.server_address[1]
        self._thread = threading.Thread(target=self._server.serve_forever, daemon=True)

    @property
    def base_url(self) -> str:
        return f"http://127.0.0.1:{self.port}"

    def __enter__(self):
        self._thread.start()
        return self

    def __exit__(self, *exc):
        self._server.shutdown()
        self._server.server_close()
        self._thread.join(timeout=5)


def _anthropic_ok(text: str = "OK") -> tuple[int, dict]:
    return 200, {"type": "message", "role": "assistant", "content": [{"type": "text", "text": text}], "usage": {"input_tokens": 3, "output_tokens": 1}}


def _openai_ok(text: str = "OK") -> tuple[int, dict]:
    return 200, {"choices": [{"message": {"role": "assistant", "content": text}}], "usage": {"prompt_tokens": 3, "completion_tokens": 1, "total_tokens": 4}}


def _catalog_with(base_url: str, *, api: str, provider_id: str = "gate", env: str = "GATE_KEY", model_id: str = "probe-model", reasoning: str = "off") -> dict:
    model_doc: dict[str, Any] = {
        "id": model_id,
        "context_window": 64000,
        "max_output_tokens": 4096,
        "input_modalities": ["text", "image"],
    }
    if api == "anthropic_messages":
        model_doc["reasoning"] = {"default": "off", "levels": {"off": {"wire": {"thinking": {"type": "disabled"}}}}}
    # OpenAI: omit declared reasoning levels entirely (implicit off, empty-ish wire) so model is valid.
    return {
        "schema": SCHEMA,
        "revision": 3,
        "defaults": {},
        "selected": {
            "summary": {"model": f"{provider_id}/{model_id}", "reasoning": reasoning},
            "calibration": None,
            "vision": {"model": f"{provider_id}/{model_id}", "reasoning": "off"},
        },
        "providers": [
            {
                "id": provider_id,
                "name": "Gate",
                "api": api,
                "base_url": base_url,
                "api_key_env": env,
                "models": [model_doc],
            }
        ],
    }


def test_real_uvicorn_diagnostics_concurrent_second_request_gets_429_and_single_upstream_call(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    import threading
    import time

    import requests

    started = threading.Event()
    release = threading.Event()
    upstream_calls: list[dict] = []

    def slow_handler(entry):
        upstream_calls.append(entry)
        started.set()
        assert release.wait(timeout=15)
        return _openai_ok("SLOW_OK")

    with _Upstream(slow_handler) as upstream:
        catalog = _catalog_with(upstream.base_url, api="openai_chat", env="GATE_KEY", model_id="slow-model")
        with _RealServers(tmp_path, catalog, api_key_env="GATE_KEY", api_key_value="sk-real-uvicorn-secret", monkeypatch=monkeypatch) as app_server:
            results: dict[str, Any] = {}

            def first():
                try:
                    response = requests.post(f"{app_server.base_url}/api/models/diagnostics", json={"purpose": "summary"}, timeout=30)
                    results["first"] = {"status": response.status_code, "json": response.json(), "elapsed": time.perf_counter() - t0}
                except Exception as exc:  # noqa: BLE001
                    results["first_error"] = f"{type(exc).__name__}: {exc}"

            t0 = time.perf_counter()
            thread = threading.Thread(target=first)
            thread.start()
            assert started.wait(timeout=15), "first diagnostic never reached the upstream"
            # second concurrent request while the first is blocked in the upstream
            t1 = time.perf_counter()
            second = requests.post(f"{app_server.base_url}/api/models/diagnostics", json={"purpose": "summary"}, timeout=10)
            second_elapsed = time.perf_counter() - t1
            second_payload = second.json()
            release.set()
            thread.join(timeout=20)
            results.setdefault("second_status", second.status_code)
            assert second.status_code == 429, second.text
            assert second_payload["ok"] is False and second_payload["error"]["code"] == "diagnostic_busy"
            assert second_payload["error"]["retryable"] is True
            assert second_elapsed < 0.8, f"second request blocked {second_elapsed:.3f}s (event loop not offloaded?)"
            assert "first" in results, results
            assert results["first"]["status"] == 200
            assert results["first"]["json"]["ok"] is True
            assert results["first"]["json"]["text_preview"] == "SLOW_OK"
            assert results["first"]["json"]["protocol"] == "openai_chat"
            assert results["first"]["json"]["model_ref"] == "gate/slow-model"
            assert len(upstream_calls) == 1, f"upstream saw {len(upstream_calls)} calls"
            sent = upstream_calls[0]
            assert sent["path"] == "/v1/chat/completions"
            assert sent["headers"]["authorization"] == "Bearer sk-real-uvicorn-secret"
            assert sent["body"]["model"] == "slow-model"
            assert sent["body"]["max_tokens"] == 4096
            assert "sk-real-uvicorn-secret" not in json.dumps(results["first"]["json"])
            assert "sk-real-uvicorn-secret" not in second.text
            # after the first completes the lock is released: a new diagnostic is accepted again
            third = requests.post(f"{app_server.base_url}/api/models/diagnostics", json={"purpose": "summary"}, timeout=15)
            assert third.status_code == 200 and third.json()["ok"] is True
            assert len(upstream_calls) == 2


def test_real_uvicorn_anthropic_selected_empty_form_uses_anthropic_wire(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    import requests

    with _Upstream(lambda entry: _anthropic_ok("OK")) as upstream:
        catalog = _catalog_with(upstream.base_url, api="anthropic_messages", env="GATE_KEY", model_id="an-deepseek", reasoning="off")
        with _RealServers(tmp_path, catalog, api_key_env="GATE_KEY", api_key_value="sk-an-secret", monkeypatch=monkeypatch) as app_server:
            base = app_server.base_url
            # 1) empty form -> catalog selection -> gateway -> Anthropic wire
            response = requests.post(f"{base}/api/diagnostics/summary-openai", data={}, timeout=20)
            assert response.status_code == 200, response.text
            payload = response.json()
            assert payload["ok"] is True and payload["protocol"] == "anthropic_messages"
            assert payload["model_ref"] == "gate/an-deepseek" and payload["text_preview"] == "OK"
            assert payload["deprecated"] is True
            assert payload["diagnostic_path"] != "legacy_openai_form"
            call = upstream.calls[-1]
            assert call["path"] == "/v1/messages"
            assert call["headers"]["x-api-key"] == "sk-an-secret"
            assert call["headers"]["anthropic-version"] == "2023-06-01"
            assert "authorization" not in call["headers"]
            assert call["body"]["model"] == "an-deepseek"
            assert call["body"]["thinking"] == {"type": "disabled"}
            assert call["body"]["max_tokens"] == 4096
            assert call["body"]["stream"] is True
            assert all(m["role"] in {"user", "assistant"} for m in call["body"]["messages"])
            # 2) new endpoint with same selected Anthropic model
            response = requests.post(f"{base}/api/models/diagnostics", json={"purpose": "summary"}, timeout=20)
            assert response.status_code == 200 and response.json()["ok"] is True
            assert response.json()["protocol"] == "anthropic_messages"
            assert "sk-an-secret" not in response.text
            assert upstream.calls[-1]["path"] == "/v1/messages"
            # 3) vision empty form -> Anthropic vision request with an image block
            vision = requests.post(f"{base}/api/diagnostics/vision-openai", data={}, timeout=20)
            assert vision.status_code == 200, vision.text
            v_payload = vision.json()
            assert v_payload["ok"] is True and v_payload["protocol"] == "anthropic_messages"
            assert v_payload["model_ref"] == "gate/an-deepseek"
            v_call = upstream.calls[-1]
            assert v_call["path"] == "/v1/messages"
            assert v_call["headers"]["x-api-key"] == "sk-an-secret"
            assert v_call["body"]["thinking"] == {"type": "disabled"}
            assert v_call["body"]["max_tokens"] == 2048
            content = v_call["body"]["messages"][0]["content"]
            assert any(block.get("type") == "image" and block["source"]["type"] == "base64" for block in content)
            assert any(block.get("type") == "text" for block in content)


def test_real_uvicorn_openai_selected_empty_form_uses_openai_wire(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    import requests

    with _Upstream(lambda entry: _openai_ok("OK")) as upstream:
        catalog = _catalog_with(upstream.base_url, api="openai_chat", env="GATE_KEY", model_id="oa-model")
        with _RealServers(tmp_path, catalog, api_key_env="GATE_KEY", api_key_value="sk-oa-secret", monkeypatch=monkeypatch) as app_server:
            base = app_server.base_url
            response = requests.post(f"{base}/api/diagnostics/summary-openai", data={}, timeout=20)
            assert response.status_code == 200, response.text
            payload = response.json()
            assert payload["ok"] is True and payload["protocol"] == "openai_chat"
            assert payload["model_ref"] == "gate/oa-model"
            call = upstream.calls[-1]
            assert call["path"] == "/v1/chat/completions"
            assert call["headers"]["authorization"] == "Bearer sk-oa-secret"
            assert "x-api-key" not in call["headers"]
            assert call["body"]["model"] == "oa-model"
            assert call["body"]["max_tokens"] == 4096
            assert call["body"]["stream"] is True
            assert call["body"]["messages"][0]["role"] in {"system", "user", "assistant"}
            # vision empty form (OpenAI selected)
            vision = requests.post(f"{base}/api/diagnostics/vision-openai", data={}, timeout=20)
            assert vision.status_code == 200, vision.text
            assert vision.json()["ok"] is True and vision.json()["protocol"] == "openai_chat"
            v_call = upstream.calls[-1]
            assert v_call["path"] == "/v1/chat/completions"
            assert v_call["body"]["model"] == "oa-model"
            assert v_call["body"]["max_tokens"] == 2048
            first_content = v_call["body"]["messages"][0]["content"]
            assert any(block.get("type") == "image_url" and block["image_url"]["url"].startswith("data:image/png;base64,") for block in first_content)


def test_real_uvicorn_explicit_legacy_form_is_pure_legacy_openai_even_when_anthropic_selected(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    import requests

    with _Upstream(lambda entry: _openai_ok("OK")) as upstream:
        # Catalog selects an Anthropic model at a different endpoint/model; an explicit legacy form
        # must be sent to the FORM endpoint in the legacy OpenAI shape with the FORM key.
        catalog = _catalog_with("https://catalog-anthropic.invalid", api="anthropic_messages", env="GATE_KEY", model_id="an-deepseek", reasoning="high")
        with _RealServers(tmp_path, catalog, api_key_env="GATE_KEY", api_key_value="sk-catalog-secret", monkeypatch=monkeypatch) as app_server:
            base = app_server.base_url
            form = {"summary_api_base": upstream.base_url + "/v1/chat/completions", "summary_model": "legacy-form-model", "summary_api_key": "sk-form-only-secret"}
            response = requests.post(f"{base}/api/diagnostics/summary-openai", data=form, timeout=20)
            assert response.status_code == 200, response.text
            payload = response.json()
            assert payload["ok"] is True
            assert payload["diagnostic_path"] == "legacy_openai_form"
            assert payload["protocol"] == "openai_chat"
            call = upstream.calls[-1]
            assert call["path"] == "/v1/chat/completions"
            assert call["headers"]["authorization"] == "Bearer sk-form-only-secret"
            assert "x-api-key" not in call["headers"]
            assert "anthropic-version" not in call["headers"]
            assert call["body"]["model"] == "legacy-form-model"
            assert call["body"]["messages"][0]["role"] == "system"
            assert call["body"]["messages"][1]["role"] == "user"
            assert "thinking" not in call["body"]
            assert "sk-catalog-secret" not in response.text and "sk-form-only-secret" not in response.text
            assert payload["model_ref"] is None


def test_real_uvicorn_explicit_legacy_vision_form_is_pure_legacy_and_url_not_duplicated(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    import requests

    with _Upstream(lambda entry: _openai_ok("OK")) as upstream:
        catalog = _catalog_with("https://catalog-anthropic.invalid", api="anthropic_messages", env="GATE_KEY", model_id="an-deepseek", reasoning="off")
        with _RealServers(tmp_path, catalog, api_key_env="GATE_KEY", api_key_value="sk-catalog-secret", monkeypatch=monkeypatch) as app_server:
            base = app_server.base_url
            for base_suffix, path in [
                (upstream.base_url, "/v1/chat/completions"),
                (upstream.base_url + "/v1", "/v1/chat/completions"),
                (upstream.base_url + "/v1/chat/completions", "/v1/chat/completions"),
            ]:
                before = len(upstream.calls)
                form = {"vision_api_base": base_suffix, "vision_api_path": path, "vision_model": "legacy-vision-model", "vision_api_key": "sk-vision-form-secret", "vision_timeout": "9"}
                response = requests.post(f"{base}/api/diagnostics/vision-openai", data=form, timeout=20)
                assert response.status_code == 200, response.text
                payload = response.json()
                assert payload["ok"] is True, payload
                assert payload["diagnostic_path"] == "legacy_openai_form"
                assert payload["protocol"] == "openai_chat"
                assert len(upstream.calls) == before + 1
                call = upstream.calls[-1]
                assert call["path"] == "/v1/chat/completions", (base_suffix, call["path"])
                assert "/v1/v1/" not in call["path"] and not call["path"].endswith("/chat/completions/chat/completions")
                assert call["headers"]["authorization"] == "Bearer sk-vision-form-secret"
                assert call["body"]["model"] == "legacy-vision-model"
                content = call["body"]["messages"][0]["content"]
                assert content[0]["type"] == "text" and content[1]["type"] == "image_url"
                assert content[1]["image_url"]["url"].startswith("data:image/png;base64,")
                assert "thinking" not in call["body"]
                assert "sk-catalog-secret" not in response.text and "sk-vision-form-secret" not in response.text


def test_real_uvicorn_no_catalog_keeps_legacy_openai_diagnostics(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    import requests

    with _Upstream(lambda entry: _openai_ok("OK")) as upstream:
        settings = make_settings(tmp_path)
        settings.models_config_path = tmp_path / "configs" / "models" / "missing.json"
        import app.web as web_module

        monkeypatch.setattr(web_module, "load_settings", lambda: settings)
        monkeypatch.setattr(web_models, "load_settings", lambda: settings)
        old = tmp_path / "configs" / "vision" / "api_configs.json"
        old.parent.mkdir(parents=True, exist_ok=True)
        old.write_text(json.dumps({"items": [{"id": "cfg-1", "name": "cfg", "api_base": upstream.base_url, "api_path": "/v1/chat/completions", "model": "legacy-default-model", "timeout": 12, "api_key_env": "LEGACY_VIS_KEY"}], "selected_id": "cfg-1"}), encoding="utf-8")
        monkeypatch.setenv("LEGACY_VIS_KEY", "sk-legacy-default-secret")
        import os, socket, threading, time, uvicorn
        sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        sock.bind(("127.0.0.1", 0))
        sock.listen(32)
        port = sock.getsockname()[1]
        config = uvicorn.Config(app, host="127.0.0.1", port=port, log_level="warning", lifespan="off")
        server = uvicorn.Server(config)
        thread = threading.Thread(target=server.run, kwargs={"sockets": [sock]}, daemon=True)
        thread.start()
        try:
            deadline = time.time() + 20
            while time.time() < deadline and not getattr(server, "started", False):
                time.sleep(0.02)
            base = f"http://127.0.0.1:{port}"
            # no catalog: explicit legacy summary form stays on the legacy OpenAI-compatible path
            response = requests.post(
                f"{base}/api/diagnostics/summary-openai",
                data={"summary_api_base": upstream.base_url + "/v1/chat/completions", "summary_model": "legacy-summary-model", "summary_api_key": "sk-legacy-saved"},
                timeout=20,
            )
            assert response.status_code == 200, response.text
            payload = response.json()
            assert payload["ok"] is True and payload["diagnostic_path"] == "legacy_openai_form"
            assert payload["protocol"] == "openai_chat"
            call = upstream.calls[-1]
            assert call["path"] == "/v1/chat/completions"
            assert call["headers"]["authorization"] == "Bearer sk-legacy-saved"
            assert call["body"]["model"] == "legacy-summary-model"
            assert call["body"]["messages"][1]["content"] == "Reply with OK only."
            assert payload["model_ref"] is None
            # no catalog: an empty summary form has no catalog selection to use -> legacy default store/env path
            # (this Settings has no summary store/env configured, so the legacy endpoint reports the same 400 as before)
            empty = requests.post(f"{base}/api/diagnostics/summary-openai", data={}, timeout=20)
            assert empty.status_code == 400 and "summary_model is required" in empty.text
            # no catalog: vision empty form uses the legacy vision store config + env key
            vision = requests.post(f"{base}/api/diagnostics/vision-openai", data={}, timeout=20)
            assert vision.status_code == 200, vision.text
            v_payload = vision.json()
            assert v_payload["ok"] is True and v_payload["diagnostic_path"] == "legacy_openai_default"
            v_call = upstream.calls[-1]
            assert v_call["path"] == "/v1/chat/completions"
            assert v_call["body"]["model"] == "legacy-default-model"
            assert v_call["headers"]["authorization"] == "Bearer sk-legacy-default-secret"
            # the new diagnostics endpoint reports no catalog model selected
            new = requests.post(f"{base}/api/models/diagnostics", json={"purpose": "summary"}, timeout=20)
            assert new.status_code == 200 and new.json()["ok"] is False
            assert new.json()["error"]["code"] == "no_model_selected"
        finally:
            server.should_exit = True
            thread.join(timeout=10)
            sock.close()
