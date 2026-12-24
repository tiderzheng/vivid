from __future__ import annotations

import copy
import json
from pathlib import Path

import pytest

from app.model_config.migrate import (
    DEFAULT_CATALOG,
    KNOWN_MODEL_PROFILES,
    MigrationError,
    build_catalog_document,
    migrate_legacy,
    resolve_inputs,
)
from app.model_config.store import atomic_write_text, load_catalog
from app.model_config.validate import validate_document, validate_loaded

REPO_ROOT = Path(__file__).resolve().parents[1]
LEGACY_SUMMARY_REL = Path("configs") / "summary" / "providers.json"
LEGACY_VISION_REL = Path("configs") / "vision" / "api_configs.json"
LEGACY_PREFS_REL = Path("configs") / "web_ui" / "preferences.json"


def _write_json(path: Path, payload) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return path


def _legacy_files(root: Path, *, prefs: dict | None = None) -> dict[str, Path]:
    summary = _write_json(
        root / LEGACY_SUMMARY_REL,
        {
            "selected_id": "cnki",
            "items": [
                {"id": "cnki", "name": "CNKI", "base_url": "https://coder.cnki.net/KCoder-Claude", "model": "deepseek", "api_key_env": "CNKI_API_KEY", "enabled": True, "protocol": "anthropic_messages", "reasoning": "high"},
                {"id": "siliconflow", "name": "SiliconFlow", "base_url": "https://api.siliconflow.cn/v1/chat/completions", "model": "deepseek-ai/DeepSeek-V4-Flash", "api_key_env": "SILICONFLOW_API_KEY", "enabled": True},
                {"id": "disabled-one", "name": "Disabled", "base_url": "https://disabled.example.test/v1", "model": "old-model", "api_key_env": "DISABLED_API_KEY", "enabled": False},
            ],
        },
    )
    vision = _write_json(
        root / LEGACY_VISION_REL,
        {
            "selected_id": "cnki-deepseek",
            "items": [
                {"id": "cnki-deepseek", "name": "CNKI deepseek OCR", "api_base": "https://coder.cnki.net/KCoder-Claude", "api_path": "/v1/messages", "model": "deepseek", "timeout": 90, "prompt": "只返回字幕。", "system_prompt": "", "api_key_env": "CNKI_API_KEY", "protocol": "anthropic_messages", "reasoning": "off"},
                {"id": "local-ocr", "name": "Local OCR", "api_base": "http://localhost:1234", "api_path": "/v1/chat/completions", "model": "qwen/qwen3-vl-8b", "timeout": 30, "prompt": "识别文字", "api_key_env": "OCR_API_KEY"},
            ],
        },
    )
    if prefs is None:
        prefs = {
            "default_output_dir": "./data",
            "default_summary_openai": {
                "summary_provider_id": "cnki",
                "summary_provider_name": "CNKI",
                "summary_api_base": "https://coder.cnki.net/KCoder-Claude",
                "summary_model": "deepseek",
                "summary_api_key": "sk-legacy-pref-secret-DO-NOT-COPY",
            },
            "summary_providers": [
                {"id": "web-only", "name": "Web Only", "base_url": "https://web.example.test/v1/chat/completions", "model": "web-model", "enabled": True, "has_api_key": True, "api_key": "sk-web-legacy-secret-DO-NOT-COPY"},
            ],
            "selected_summary_provider_id": "cnki",
        }
    prefs_path = _write_json(root / LEGACY_PREFS_REL, prefs)
    return {"summary": summary, "vision": vision, "prefs": prefs_path}


def _digests(files: dict[str, Path]) -> dict[str, bytes]:
    return {name: path.read_bytes() for name, path in files.items()}


# --------------------------------------------------------------------------- dry-run / apply
def test_dry_run_is_default_and_writes_nothing(tmp_path: Path) -> None:
    files = _legacy_files(tmp_path)
    before = _digests(files)
    result = migrate_legacy(tmp_path)
    assert result.apply is False and result.written is False
    assert not (tmp_path / DEFAULT_CATALOG).exists()
    assert not (tmp_path / "configs" / "models").exists()
    assert _digests(files) == before
    assert result.validation_ok is True and result.validation_errors == []
    document = result.document
    assert document["schema"] == "vivid-model-config/2" and document["revision"] == 1
    assert [p["id"] for p in document["providers"]] == ["cnki", "siliconflow", "disabled-one", "local-ocr"]
    assert document["selected"]["summary"]["model"] == "cnki/deepseek"
    # Default migration stays unprofiled but carries the legacy reasoning in the selection
    # (F-A-19R2: CONTRACT §5.5 step 2/3 — unprofiled resolve maps high with legacy constants).
    assert document["selected"]["summary"]["reasoning"] == "high"
    assert not any("Selection reasoning" in note for note in result.notes)
    assert document["selected"]["summary"]["fallbacks"] == [{"model": "siliconflow/deepseek-ai/DeepSeek-V4-Flash", "reasoning": "off"}]
    assert document["selected"]["calibration"] is None
    assert document["selected"]["vision"] == {"model": "cnki/deepseek", "reasoning": "off"}
    # every default-migrated model is unprofiled (only id/name; no capability fields)
    for provider_doc in document["providers"]:
        for model_doc in provider_doc["models"]:
            assert set(model_doc) <= {"id", "name"}, (provider_doc["id"], model_doc)
    # known profiles are suggestions only, not written
    suggestion_refs = [item["model_ref"] for item in result.suggested_profiles]
    assert suggestion_refs == ["cnki/deepseek"]
    suggestion = result.suggested_profiles[0]
    assert suggestion["profile"]["context_window"] == 800000 and suggestion["profile"]["max_output_tokens"] == 8192
    assert suggestion["profile"]["input_modalities"] == ["text", "image"]
    assert set(suggestion["profile"]["reasoning"]["levels"]) == {"off", "high", "max"}
    assert result.summary_dict()["suggested_profiles"] == result.suggested_profiles
    assert any("Suggested capability profile" in note for note in result.notes)
    assert any("unprofiled" in note for note in result.notes)
    dumped = json.dumps(document, ensure_ascii=False)
    # plaintext legacy secrets are never copied and never echoed
    assert "sk-legacy-pref-secret-DO-NOT-COPY" not in dumped
    assert "sk-web-legacy-secret-DO-NOT-COPY" not in dumped
    assert "api_key" not in dumped.replace("api_key_env", "")
    assert result.dropped_secret_fields and all("api_key" in item for item in result.dropped_secret_fields)
    summary = result.summary_dict()
    assert "sk-" not in json.dumps(summary, ensure_ascii=False)
    assert summary["validation"]["ok"] is True
    assert summary["selected"] == {"summary": "cnki/deepseek", "calibration": None, "vision": "cnki/deepseek"}


def test_dry_run_report_shows_plaintext_key_was_dropped_without_value(tmp_path: Path) -> None:
    files = _legacy_files(tmp_path)
    result = migrate_legacy(tmp_path)
    assert any("api_key" in field for field in result.dropped_secret_fields)
    payload = json.dumps(result.summary_dict(), ensure_ascii=False)
    assert "sk-legacy" not in payload and "sk-web" not in payload
    # legacy files stay readable/original after dry-run
    assert json.loads(files["prefs"].read_text(encoding="utf-8"))["summary_providers"][0]["api_key"] == "sk-web-legacy-secret-DO-NOT-COPY"


def test_apply_writes_valid_catalog_and_leaves_legacy_files_untouched(tmp_path: Path) -> None:
    files = _legacy_files(tmp_path)
    before = _digests(files)
    result = migrate_legacy(tmp_path, apply=True)
    target = tmp_path / DEFAULT_CATALOG
    assert result.apply is True and result.written is True
    assert target.exists() and result.backup_path is None
    assert _digests(files) == before  # legacy files are never modified
    text = target.read_text(encoding="utf-8")
    assert text.endswith("\n") and not text.endswith("\n\n")
    assert '\n  "schema": "vivid-model-config/2"' in text
    loaded = load_catalog(target)
    assert loaded.mode == "catalog" and loaded.ok and loaded.catalog is not None
    validation = validate_loaded(loaded)
    assert validation.ok is True and validation.warnings == []
    parsed = json.loads(text)
    assert parsed == result.document
    assert "sk-" not in text
    # temp files cleaned up
    assert sorted(p.name for p in target.parent.iterdir()) == ["catalog.json"]


def test_apply_refuses_to_overwrite_without_flag_and_preserves_existing(tmp_path: Path) -> None:
    _legacy_files(tmp_path)
    target = tmp_path / DEFAULT_CATALOG
    atomic_write_text(target, '{"schema": "vivid-model-config/2", "revision": 7, "sentinel": true}\n')
    sentinel_before = target.read_bytes()
    with pytest.raises(MigrationError) as exc_info:
        migrate_legacy(tmp_path, apply=True)
    assert exc_info.value.code == "catalog_exists"
    assert target.read_bytes() == sentinel_before
    assert [p.name for p in target.parent.iterdir()] == ["catalog.json"]
    # dry-run never raises for an existing target
    dry = migrate_legacy(tmp_path, apply=False)
    assert dry.written is False and target.read_bytes() == sentinel_before


def test_apply_overwrite_backs_up_existing_catalog_first(tmp_path: Path) -> None:
    _legacy_files(tmp_path)
    target = tmp_path / DEFAULT_CATALOG
    atomic_write_text(target, '{"old": true}\n')
    before = target.read_bytes()
    result = migrate_legacy(tmp_path, apply=True, overwrite=True)
    assert result.written is True and result.backup_path is not None
    backup = Path(result.backup_path)
    assert backup.parent == target.parent and backup.name.startswith("catalog.json.bak-")
    assert backup.read_bytes() == before
    assert json.loads(target.read_text(encoding="utf-8"))["schema"] == "vivid-model-config/2"
    # a second overwrite makes a distinct backup name (no clobbering)
    second = migrate_legacy(tmp_path, apply=True, overwrite=True)
    assert second.backup_path != result.backup_path
    assert Path(result.backup_path).read_bytes() == before
    assert Path(second.backup_path).read_bytes() == target.read_bytes()


def test_generated_document_validates_and_revision_is_fresh_one(tmp_path: Path) -> None:
    _legacy_files(tmp_path)
    result = migrate_legacy(tmp_path)
    catalog, validation = validate_document(result.document)
    assert catalog is not None and validation.ok and validation.errors == []
    assert catalog.revision == 1


# --------------------------------------------------------------------------- mapping rules
def test_default_migration_keeps_all_models_unprofiled_and_only_suggests_known_profile(tmp_path: Path) -> None:
    _legacy_files(tmp_path)
    result = migrate_legacy(tmp_path)
    document = result.document
    providers = {p["id"]: p for p in document["providers"]}

    cnki = providers["cnki"]
    assert cnki["api"] == "anthropic_messages"
    assert cnki["api_key_env"] == "CNKI_API_KEY"
    assert cnki["credential_sources"] == ["env", "dsh_credentials"] and cnki["dsh_ref"] == "CNKI_API_KEY"
    model = cnki["models"][0]
    assert model == {"id": "deepseek"}  # no context_window/max_output_tokens/modalities/reasoning/compat by default
    assert ("coder.cnki.net", "deepseek") in KNOWN_MODEL_PROFILES  # known, but suggestion-only

    siliconflow = providers["siliconflow"]
    sf_model = siliconflow["models"][0]
    assert sf_model == {"id": "deepseek-ai/DeepSeek-V4-Flash"}
    assert siliconflow["api"] == "openai_chat" and siliconflow["api_key_env"] == "SILICONFLOW_API_KEY"
    assert "credential_sources" not in siliconflow
    local = providers["local-ocr"]
    assert local["api"] == "openai_chat" and local["base_url"] == "http://localhost:1234" and local["api_path"] == "/v1/chat/completions"
    assert local["models"][0] == {"id": "qwen/qwen3-vl-8b"}

    # suggestions are report-only data: they never leak into the generated document
    dumped = json.dumps(document, ensure_ascii=False)
    assert "context_window" not in dumped and "reasoning" not in json.dumps({p["id"]: p["models"] for p in document["providers"]}, ensure_ascii=False)
    assert [s["model_ref"] for s in result.suggested_profiles] == ["cnki/deepseek"]
    payload = result.summary_dict()
    assert payload["suggested_profiles"][0]["profile"]["context_window"] == 800000
    assert payload["validation"]["ok"] is True


def test_explicit_profiles_table_confirms_known_cnki_capabilities(tmp_path: Path) -> None:
    _legacy_files(tmp_path)
    profiles = {"cnki/deepseek": copy.deepcopy(KNOWN_MODEL_PROFILES[("coder.cnki.net", "deepseek")])}
    result = migrate_legacy(tmp_path, profiles=profiles)
    assert result.validation_ok is True, result.validation_errors
    providers = {p["id"]: p for p in result.document["providers"]}
    cnki = providers["cnki"]
    model = cnki["models"][0]
    assert model["id"] == "deepseek"
    assert model["context_window"] == 800000 and model["max_output_tokens"] == 8192
    assert model["input_modalities"] == ["text", "image"]
    assert model["reasoning"]["default"] == "off"
    assert set(model["reasoning"]["levels"]) == {"off", "high", "max"}
    assert model["reasoning"]["levels"]["high"]["wire"] == {"thinking": {"type": "enabled", "budget_tokens": 16384}}
    assert model["compat"] == {"anthropic_version": "2023-06-01", "stream": True}
    # declared model now accepts (and keeps) the carried legacy reasoning
    assert result.document["selected"]["summary"]["reasoning"] == "high"
    assert result.document["selected"]["vision"] == {"model": "cnki/deepseek", "reasoning": "off"}
    # other models remain unprofiled; cnki is no longer listed as a suggestion
    assert providers["siliconflow"]["models"][0] == {"id": "deepseek-ai/DeepSeek-V4-Flash"}
    assert result.suggested_profiles == []
    # persisted form is valid and declares the confirmed capabilities
    applied = migrate_legacy(tmp_path, apply=True, profiles=profiles)
    assert applied.written is True
    loaded = load_catalog(tmp_path / DEFAULT_CATALOG)
    assert loaded.ok and loaded.catalog is not None
    provider, stored = loaded.catalog.find_model("cnki/deepseek")
    assert stored.declared and stored.context_window == 800000 and stored.max_output_tokens == 8192
    assert loaded.catalog.selected["summary"].reasoning == "high"


def test_prompt_group_note_timeout_stay_out_of_catalog(tmp_path: Path) -> None:
    _legacy_files(tmp_path)
    document = migrate_legacy(tmp_path).document
    dumped = json.dumps(document, ensure_ascii=False)
    assert "只返回字幕" not in dumped and "识别文字" not in dumped
    assert '"group"' not in dumped and '"note"' not in dumped and '"timeout"' not in dumped
    notes = migrate_legacy(tmp_path).notes
    assert any("prompt" in note.lower() for note in notes)


def test_disabled_provider_is_not_a_fallback_and_selection_keeps_legacy_reasoning(tmp_path: Path) -> None:
    _legacy_files(tmp_path)
    document = migrate_legacy(tmp_path).document
    refs = [f["model"] for f in document["selected"]["summary"].get("fallbacks", [])]
    assert refs == ["siliconflow/deepseek-ai/DeepSeek-V4-Flash"]
    assert all("disabled-one" not in ref for ref in refs)
    # unprofiled default keeps the legacy reasoning on the selection (valid under legacy semantics)
    assert document["selected"]["summary"]["reasoning"] == "high"
    assert document["selected"]["vision"]["reasoning"] == "off"
    assert not any("Selection reasoning" in note for note in migrate_legacy(tmp_path).notes)


def test_vision_and_summary_with_same_endpoint_model_share_a_provider(tmp_path: Path) -> None:
    _legacy_files(tmp_path)
    result = migrate_legacy(tmp_path)
    document = result.document
    assert [p["id"] for p in document["providers"]].count("cnki") == 1
    assert document["selected"]["vision"]["model"] == "cnki/deepseek"
    assert document["selected"]["summary"]["model"] == "cnki/deepseek"
    assert any("reused" in note for note in result.notes)


def test_selected_summary_comes_from_preferences_when_store_selection_differs(tmp_path: Path) -> None:
    prefs = {
        "selected_summary_provider_id": "siliconflow",
        "default_summary_openai": {"summary_provider_id": "siliconflow", "summary_provider_name": "SiliconFlow", "summary_api_base": "https://api.siliconflow.cn/v1/chat/completions", "summary_model": "deepseek-ai/DeepSeek-V4-Flash"},
    }
    _legacy_files(tmp_path, prefs=prefs)
    result = migrate_legacy(tmp_path)
    document = result.document
    summary = document["selected"]["summary"]
    assert summary["model"] == "siliconflow/deepseek-ai/DeepSeek-V4-Flash"
    assert summary.get("reasoning") in (None, "off")  # legacy item had no reasoning; omitted or "off"
    assert [f["model"] for f in summary["fallbacks"]] == ["cnki/deepseek"]
    # cnki fallback is unprofiled: it carries its legacy reasoning high (legacy semantics)
    assert summary["fallbacks"][0]["reasoning"] == "high"
    assert not any("Selection reasoning" in note for note in result.notes)


def test_preferences_default_summary_override_not_in_store_creates_unprofiled_provider(tmp_path: Path) -> None:
    prefs = {
        "default_summary_openai": {
            "summary_provider_id": "custom-gw",
            "summary_provider_name": "Custom GW",
            "summary_api_base": "https://gw.example.test/v1",
            "summary_model": "custom-model-x",
            "summary_api_key": "sk-another-secret-not-copied",
        }
    }
    _legacy_files(tmp_path, prefs=prefs)
    result = migrate_legacy(tmp_path)
    document = result.document
    ref = document["selected"]["summary"]["model"]
    assert ref == "custom-gw/custom-model-x"
    provider = next(p for p in document["providers"] if p["id"] == "custom-gw")
    assert provider["base_url"] == "https://gw.example.test/v1"
    assert "api_key_env" not in provider and "context_window" not in provider["models"][0]
    assert "sk-another-secret-not-copied" not in json.dumps(document, ensure_ascii=False)
    assert result.validation_ok is True


def test_selection_follows_store_selected_id_when_preferences_missing(tmp_path: Path) -> None:
    files = _legacy_files(tmp_path)
    files["prefs"].unlink()
    summary_path = files["summary"]
    raw = json.loads(summary_path.read_text(encoding="utf-8"))
    raw["selected_id"] = "siliconflow"
    _write_json(summary_path, raw)
    result = migrate_legacy(tmp_path)
    assert result.document["selected"]["summary"]["model"] == "siliconflow/deepseek-ai/DeepSeek-V4-Flash"
    assert result.document["selected"]["summary"].get("reasoning") in (None, "off")
    # prefs absent is handled gracefully and reported
    assert result.apply is False and result.validation_ok is True


def test_missing_all_legacy_files_generates_empty_valid_skeleton(tmp_path: Path) -> None:
    result = migrate_legacy(tmp_path)
    assert result.validation_ok is True
    document = result.document
    assert document["providers"] == []
    assert document["selected"] == {"summary": None, "calibration": None, "vision": None}
    assert any("empty catalog skeleton" in note for note in result.notes)


def test_malformed_legacy_files_are_ignored_gracefully(tmp_path: Path) -> None:
    for rel, content in ((LEGACY_SUMMARY_REL, "{broken"), (LEGACY_VISION_REL, "[]"), (LEGACY_PREFS_REL, "not json")):
        path = tmp_path / rel
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(content, encoding="utf-8")
    result = migrate_legacy(tmp_path)
    assert result.validation_ok is True and result.document["providers"] == []


def test_profiles_override_table_can_declare_capabilities(tmp_path: Path) -> None:
    _legacy_files(tmp_path)
    profiles = {
        "siliconflow/deepseek-ai/DeepSeek-V4-Flash": {
            "context_window": 65536,
            "max_output_tokens": 4096,
            "input_modalities": ["text"],
            "reasoning": {"default": "off", "levels": {"high": {"wire": {"reasoning_effort": "high"}}}},
            "compat": {"supports_reasoning_effort": True},
        }
    }
    from app.model_config.validate import validate_catalog

    result = migrate_legacy(tmp_path, profiles=profiles)
    assert result.validation_ok is True, result.validation_errors
    sf = next(p for p in result.document["providers"] if p["id"] == "siliconflow")["models"][0]
    assert sf["context_window"] == 65536 and sf["max_output_tokens"] == 4096
    assert sf["reasoning"]["levels"]["high"]["wire"] == {"reasoning_effort": "high"}
    assert sf["compat"] == {"supports_reasoning_effort": True}
    # cnki was NOT in the explicit profiles table, so it stays unprofiled and only suggested
    cnki = next(p for p in result.document["providers"] if p["id"] == "cnki")["models"][0]
    assert cnki == {"id": "deepseek"}
    assert [s["model_ref"] for s in result.suggested_profiles] == ["cnki/deepseek"]
    # cnki was not in the explicit profiles table, so it stays unprofiled and the selection keeps
    # the legacy reasoning=high (legacy semantics); the declared siliconflow override does not
    # leak reasoning_effort into cnki.
    assert result.document["selected"]["summary"]["reasoning"] == "high"
    assert "reasoning_effort" not in json.dumps(cnki)
    assert not any("Selection reasoning" in note for note in result.notes)
    # applying with profiles validates cleanly
    applied = migrate_legacy(tmp_path, apply=True, profiles=profiles)
    assert applied.written is True


def test_invalid_profiles_override_blocks_apply(tmp_path: Path) -> None:
    _legacy_files(tmp_path)
    profiles = {"siliconflow/deepseek-ai/DeepSeek-V4-Flash": {"context_window": 100}}
    result = migrate_legacy(tmp_path, apply=True, profiles=profiles)
    assert result.written is False and result.validation_ok is False
    assert not (tmp_path / DEFAULT_CATALOG).exists()
    assert any(error["code"] == "invalid_model_capabilities" for error in result.validation_errors)


def test_remote_plain_http_provider_without_credential_warns_only_if_no_reference(tmp_path: Path) -> None:
    _legacy_files(tmp_path)
    document, _notes, _dropped, _suggested = build_catalog_document(resolve_inputs(tmp_path))
    assert all(p.get("api_key_env") for p in document["providers"])
    catalog, validation = validate_document(document)
    assert catalog is not None and validation.ok
    assert validation.warnings == []


# --------------------------------------------------------------------------- real repository configs (read-only)
def _secret_like_keys(value, path: str = "$") -> list[str]:
    found: list[str] = []
    if isinstance(value, dict):
        for key, item in value.items():
            key_text = str(key)
            lowered = key_text.lower()
            if lowered == "api_key" or ("api_key" in lowered and lowered != "api_key_env") or lowered in {"token", "secret", "password", "authorization"}:
                found.append(f"{path}.{key_text}")
            found.extend(_secret_like_keys(item, f"{path}.{key_text}"))
    elif isinstance(value, list):
        for index, item in enumerate(value):
            found.extend(_secret_like_keys(item, f"{path}[{index}]"))
    return found


def test_real_repo_dry_run_is_unprofiled_with_suggestions_and_keeps_legacy_files_intact() -> None:
    legacy_paths = [REPO_ROOT / LEGACY_SUMMARY_REL, REPO_ROOT / LEGACY_VISION_REL, REPO_ROOT / LEGACY_PREFS_REL]
    before = {str(p): (p.read_bytes() if p.exists() else None) for p in legacy_paths}
    result = migrate_legacy(REPO_ROOT)
    assert result.written is False and result.validation_ok is True, result.validation_errors
    after = {str(p): (p.read_bytes() if p.exists() else None) for p in legacy_paths}
    assert before == after
    shipped = json.loads((REPO_ROOT / DEFAULT_CATALOG).read_text(encoding="utf-8"))
    # F-A-19: default migration output is unprofiled; the shipped catalog.json is a separately
    # confirmed configuration (cnki declared) and must NOT be overwritten/regenerated by default.
    assert result.document != shipped
    for provider_doc in result.document["providers"]:
        for model_doc in provider_doc["models"]:
            assert set(model_doc) <= {"id", "name"}, (provider_doc["id"], model_doc)
    # default unprofiled migration carries the legacy summary/calibration reasoning high
    assert result.document["selected"]["summary"]["reasoning"] == "high"
    assert result.document["selected"]["vision"] == {"model": "cnki/deepseek", "reasoning": "off"}
    assert not any("Selection reasoning" in note for note in result.notes)
    suggestion_refs = [s["model_ref"] for s in result.suggested_profiles]
    assert suggestion_refs == ["cnki/deepseek"]
    assert result.suggested_profiles[0]["profile"]["context_window"] == 800000
    # shipped catalog remains the explicit confirmed configuration with declared CNKI capabilities
    shipped_cnki = next(m for p in shipped["providers"] if p["id"] == "cnki" for m in p["models"] if m["id"] == "deepseek")
    assert shipped_cnki["context_window"] == 800000 and shipped_cnki["max_output_tokens"] == 8192
    # the generated preview document contains no literal-secret field (only api_key_env-style references)
    assert _secret_like_keys(result.document) == []
    assert _secret_like_keys(result.summary_dict()) == []
    # credentials remain references only; CNKI keeps the baseline read-only DSH fallback declaration
    cnki = next(p for p in result.document["providers"] if p["id"] == "cnki")
    assert cnki["api_key_env"] == "CNKI_API_KEY" and cnki["dsh_ref"] == "CNKI_API_KEY"
    assert cnki["credential_sources"] == ["env", "dsh_credentials"]


def test_real_repo_catalog_expresses_current_behavioral_selection() -> None:
    loaded = load_catalog(REPO_ROOT / DEFAULT_CATALOG)
    catalog = loaded.catalog
    assert catalog is not None
    summary = catalog.selected["summary"]
    assert summary is not None and summary.model == "cnki/deepseek" and summary.reasoning == "high"
    assert [f.model for f in summary.fallbacks] == ["siliconflow/deepseek-ai/DeepSeek-V4-Flash"]
    vision = catalog.selected["vision"]
    assert vision is not None and vision.model == "cnki/deepseek" and vision.reasoning == "off"
    provider, model = catalog.find_model("cnki/deepseek")
    assert provider.api == "anthropic_messages" and model.declared
    assert model.context_window == 800000 and model.max_output_tokens == 8192
    assert model.input_modalities == ["text", "image"]
    assert model.reasoning.levels["high"].wire["thinking"] == {"type": "enabled", "budget_tokens": 16384}
    assert model.reasoning.levels["max"].budget_tokens == 16384
    sf_provider, sf_model = catalog.find_model("siliconflow/deepseek-ai/DeepSeek-V4-Flash")
    assert sf_provider.api == "openai_chat" and sf_model.declared is False
    assert sf_model.context_window is None
    # all unprofiled entries resolve in legacy budget mode
    assert {p.id for p in catalog.providers} == {"cnki", "siliconflow", "local-qwen-vl", "siliconflow-paddleocr-vl"}


def test_resolve_inputs_paths_are_repo_relative_by_default(tmp_path: Path) -> None:
    inputs = resolve_inputs(tmp_path)
    assert inputs.summary_providers_path == tmp_path / LEGACY_SUMMARY_REL
    assert inputs.vision_configs_path == tmp_path / LEGACY_VISION_REL
    assert inputs.preferences_path == tmp_path / LEGACY_PREFS_REL
    assert inputs.target_path == tmp_path / DEFAULT_CATALOG
    custom = resolve_inputs(tmp_path, target_path=tmp_path / "x.json")
    assert custom.target_path == tmp_path / "x.json"
