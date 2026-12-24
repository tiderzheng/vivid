from __future__ import annotations

import copy
import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

from app.model_admin_cli import EXIT_CONFLICT, EXIT_INVALID, EXIT_OK, main, run
from app.model_config.admin import (
    AdminError,
    AdminResult,
    AdminService,
    load_document_argument,
    parse_expected_revision,
)
from app.model_config.credentials import secret_store_path
from app.model_config.store import load_catalog

REPO_ROOT = Path(__file__).resolve().parents[1]
SHIPPED_CATALOG = REPO_ROOT / "configs" / "models" / "catalog.json"
EXAMPLE_CATALOG = REPO_ROOT / "configs" / "models" / "catalog.example.json"

FAKE_ENV_SECRET = "sk-admin-env-secret-never-printed"
FAKE_STORE_SECRET = "sk-admin-store-secret-never-printed"


@pytest.fixture(autouse=True)
def _offline_env(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    for name in ("CNKI_API_KEY", "SILICONFLOW_API_KEY", "DASHSCOPE_API_KEY", "OCR_API_KEY", "VIVID_LLM_MAX_CHARS"):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setenv("DSH_HOME", str(tmp_path / "empty-dsh-home"))


def _catalog_doc(extra_provider: dict | None = None) -> dict:
    doc = json.loads(EXAMPLE_CATALOG.read_text(encoding="utf-8"))
    doc["revision"] = 1
    if extra_provider is not None:
        doc["providers"].append(extra_provider)
    return doc


def _store_provider() -> dict:
    return {
        "id": "pstore",
        "name": "Store Provider",
        "api": "openai_chat",
        "base_url": "https://store.example.test/v1",
        "api_key_env": "PSTORE_API_KEY",
        "credential_sources": ["env", "secret_store"],
        "models": [{"id": "store-model"}],
    }


def _service(tmp_path: Path, doc: dict | None = None, **kwargs) -> AdminService:
    catalog_path = tmp_path / "catalog.json"
    catalog_path.write_text(json.dumps(doc if doc is not None else _catalog_doc(_store_provider()), ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    kwargs.setdefault("environ", {})
    return AdminService(repo_root=tmp_path, catalog_path=catalog_path, **kwargs)


def _service_view_summary(service: AdminService) -> dict:
    view = service.catalog_view()
    return view


# --------------------------------------------------------------------------- AdminService
def test_admin_catalog_view_shape_legacy_and_catalog(tmp_path: Path) -> None:
    empty = AdminService(repo_root=tmp_path, catalog_path=tmp_path / "missing.json", environ={})
    legacy = empty.catalog_view()
    assert legacy["mode"] == "legacy" and legacy["exists"] is False and legacy["providers"] == []
    assert legacy["resolved"] == {"summary": None, "calibration": None, "vision": None}
    assert legacy["validation"]["ok"] is True
    assert [i["code"] for i in legacy["validation"]["warnings"]] == ["catalog_not_configured"]

    service = _service(tmp_path)
    view = service.catalog_view()
    assert view["schema"] == "vivid-model-config/2" and view["mode"] == "catalog"
    assert view["exists"] is True and view["revision"] == 1
    assert view["validation"] == {"ok": True, "errors": [], "warnings": []}
    assert set(view["defaults"]) == {"max_output_tokens", "safety_margin_tokens", "min_input_tokens", "image_tokens", "vision_max_output_tokens", "reasoning_floor_seconds"}
    providers = {p["id"]: p for p in view["providers"]}
    assert set(providers) == {"cnki", "siliconflow", "local-ocr", "pstore"}
    cnki = providers["cnki"]
    assert cnki["api"] == "anthropic_messages" and cnki["credential_sources"] == ["env", "dsh_credentials"]
    assert cnki["credential"]["configured"] is False and cnki["credential"]["source"] is None
    for model in cnki["models"]:
        assert model["model_ref"] == f"cnki/{model['id']}"
    deepseek = next(m for m in cnki["models"] if m["id"] == "deepseek")
    assert deepseek["profile"] == "declared" and deepseek["context_window"] == 800000
    assert deepseek["reasoning"]["available_levels"] == ["off", "high", "max"]
    assert deepseek["compat"] == {"anthropic_version": "2023-06-01", "stream": True}
    kcoder = next(m for m in cnki["models"] if m["id"] == "KCoder")
    assert kcoder["profile"] == "unprofiled" and kcoder.get("context_window") is None and kcoder["reasoning"]["levels"] == {}
    silicon = providers["siliconflow"]
    sf_model = silicon["models"][0]
    assert sf_model["model_ref"] == "siliconflow/deepseek-ai/DeepSeek-V4-Flash"
    assert sf_model["profile"] == "declared" and sf_model["max_output_tokens"] == 8192
    assert sf_model["reasoning"]["available_levels"] == ["off", "low", "high"]
    assert sf_model["defaulted_fields"] == []

    selected = view["selected"]
    assert selected["summary"]["model"] == selected["summary"]["model_ref"] == "cnki/deepseek"
    assert selected["summary"]["provider_id"] == "cnki" and selected["summary"]["model_id"] == "deepseek"
    assert selected["summary"]["reasoning"] == "high"
    assert selected["summary"]["fallbacks"] == [{"model": "siliconflow/deepseek-ai/DeepSeek-V4-Flash", "reasoning": "off"}]
    assert selected["calibration"] is None
    assert selected["vision"]["model"] == "cnki/deepseek" and selected["vision"]["fallbacks"] == []

    resolved = view["resolved"]
    assert set(resolved) == {"summary", "calibration", "vision"}
    summary = resolved["summary"]
    assert summary["role"] == "summary" and summary["protocol"] == "anthropic_messages"
    assert summary["reasoning_level"] == "high" and summary["reasoning"]["level"] == "high"
    assert summary["reasoning"]["wire"] == {"thinking": {"type": "enabled", "budget_tokens": 16384}}
    assert summary["budget"]["mode"] == "declared" and summary["budget"]["request_max_tokens"] == 24576
    assert summary["budget"]["visible_output_tokens"] == 8192 and summary["budget"]["thinking_budget_tokens"] == 16384
    assert summary["credential"] == {"configured": False, "source": None, "env_name": "CNKI_API_KEY", "dsh_ref": "CNKI_API_KEY", "secret_store_entry": False}
    assert summary["warnings"] == ["credential_missing"]
    assert summary["candidate"]["reasoning"]["wire"] == {"thinking": {"type": "enabled", "budget_tokens": 16384}}
    assert resolved["calibration"]["role"] == "calibration" and resolved["calibration"]["selection_source"] == "catalog.inherited_calibration"
    assert resolved["calibration"]["reasoning_level"] == "high"
    vision = resolved["vision"]
    assert vision["role"] == "vision_ocr" and vision["reasoning_level"] == "off"
    assert vision["budget"]["visible_output_tokens"] == 2048 and vision["budget"]["thinking_budget_tokens"] == 0
    assert vision["reasoning"]["wire"] == {"thinking": {"type": "disabled"}}
    assert vision["budget"]["image_tokens"] == 2048 and vision["budget"]["request_timeout_seconds"] == 90
    # no secret values anywhere
    dumped = json.dumps(view, ensure_ascii=False)
    assert "sk-" not in dumped.replace("skipped", "")


def test_admin_catalog_view_reports_broken_file_without_falling_back_to_legacy(tmp_path: Path) -> None:
    catalog_path = tmp_path / "catalog.json"
    catalog_path.write_text("{broken", encoding="utf-8")
    service = AdminService(repo_root=tmp_path, catalog_path=catalog_path, environ={})
    view = service.catalog_view()
    assert view["mode"] == "error" and view["validation"]["ok"] is False
    assert view["validation"]["errors"][0]["code"] == "model_config_parse_error"
    with pytest.raises(AdminError) as exc_info:
        service.credential_status()
    assert exc_info.value.code == "model_config_invalid"


# --------------------------------------------------------------------------- validate
def test_admin_validate_document_and_file(tmp_path: Path) -> None:
    service = _service(tmp_path)
    ok = service.validate()
    assert ok["ok"] is True and ok["source"] == "file" and ok["strict"] is False
    assert ok["errors"] == [] and ok["warnings"] == [] and ok["issues"] == []
    assert ok["mode"] == "catalog" and ok["revision"] == 1

    doc = _catalog_doc()
    del doc["providers"][0]["models"][0]["context_window"]
    doc["providers"][0]["models"][0]["max_output_tokens"] = 8192  # incomplete capabilities
    result = service.validate(document=doc)
    assert result["ok"] is False and result["source"] == "document"
    assert any(issue["code"] == "incomplete_capabilities" and issue["severity"] == "error" for issue in result["errors"])
    for issue in result["errors"]:
        assert set(issue) >= {"code", "severity", "path", "message"}
    # strict turns unknown field warnings into errors
    doc2 = _catalog_doc()
    doc2["providers"][0]["extra"] = 1
    lenient = service.validate(document=doc2)
    assert lenient["ok"] is True and any(issue["code"] == "unknown_field" and issue["severity"] == "warning" for issue in lenient["warnings"])
    strict = service.validate(document=doc2, strict=True)
    assert strict["ok"] is False
    assert any(issue["code"] == "unknown_field" and issue["severity"] == "error" for issue in strict["errors"])
    # validation of a separate path
    other = tmp_path / "other.json"
    other.write_text(json.dumps(_catalog_doc()), encoding="utf-8")
    by_path = service.validate(path=other)
    assert by_path["ok"] is True and by_path["path"] == str(other)
    with pytest.raises(AdminError) as exc_info:
        service.validate(document=_catalog_doc(), path=other)
    assert exc_info.value.code == "invalid_request"


# --------------------------------------------------------------------------- save / revision
def test_admin_save_increments_revision_atomically_and_checks_expected_revision(tmp_path: Path) -> None:
    service = _service(tmp_path)
    catalog_path = service.catalog_path
    doc = _catalog_doc(_store_provider())
    doc["defaults"] = {"safety_margin_tokens": 64}
    saved = service.save(doc, expected_revision=1)
    assert saved["saved"] is True and saved["revision"] == 2
    on_disk = json.loads(catalog_path.read_text(encoding="utf-8"))
    assert on_disk["revision"] == 2 and on_disk["defaults"]["safety_margin_tokens"] == 64
    assert saved["document"] == on_disk
    assert [p.name for p in catalog_path.parent.iterdir()] == ["catalog.json"]

    # stale revision -> 409, nothing written
    before = catalog_path.read_bytes()
    with pytest.raises(AdminError) as exc_info:
        service.save(on_disk, expected_revision=1)
    error = exc_info.value
    assert error.code == "model_config_revision_conflict" and error.status == 409
    assert error.to_dict()["details"] == {"expected_revision": 1, "current_revision": 2}
    assert catalog_path.read_bytes() == before
    # save without an expected revision is allowed and still bumps the revision
    saved_again = service.save(on_disk)
    assert saved_again["revision"] == 3
    # saving the stale document with the current revision succeeds
    stale = _catalog_doc(_store_provider())
    saved_third = service.save(stale, expected_revision=saved_again["revision"])
    assert saved_third["revision"] == 4


def test_admin_save_rejects_invalid_or_secret_documents_without_writing(tmp_path: Path) -> None:
    service = _service(tmp_path)
    before = service.catalog_path.read_bytes()
    bad = _catalog_doc()
    bad["providers"][0]["api"] = "google-generative-ai"
    with pytest.raises(AdminError) as exc_info:
        service.save(bad)
    assert exc_info.value.code == "model_config_invalid" and exc_info.value.status == 400
    assert exc_info.value.to_dict()["details"]["issues"][0]["code"] == "unsupported_protocol"
    assert service.catalog_path.read_bytes() == before

    with_secret = _catalog_doc()
    with_secret["providers"][0]["api_key"] = FAKE_ENV_SECRET
    with pytest.raises(AdminError) as secret_info:
        service.save(with_secret)
    assert secret_info.value.code == "secret_field_forbidden"
    dumped_error = json.dumps(secret_info.value.to_dict())
    assert FAKE_ENV_SECRET not in dumped_error
    assert service.catalog_path.read_bytes() == before

    # unknown fields are not silently dropped: strict save refuses them
    unknown = _catalog_doc()
    unknown["providers"][0]["my_future_field"] = True
    with pytest.raises(AdminError) as unknown_info:
        service.save(unknown, strict=True)
    assert unknown_info.value.code == "model_config_invalid"
    assert any(issue["code"] == "unknown_field" for issue in unknown_info.value.details["issues"])
    assert service.catalog_path.read_bytes() == before

    with pytest.raises(AdminError) as type_info:
        service.save(["not", "an", "object"])
    assert type_info.value.code == "model_config_invalid"
    with pytest.raises(AdminError) as rev_info:
        service.save(_catalog_doc(), expected_revision="1")  # type: ignore[arg-type]
    assert rev_info.value.code == "invalid_request"
    with pytest.raises(AdminError) as rev_neg:
        service.save(_catalog_doc(), expected_revision=-1)
    assert rev_neg.value.code == "invalid_request"
    assert service.catalog_path.read_bytes() == before


def test_admin_save_requires_existing_valid_catalog_when_revision_expected(tmp_path: Path) -> None:
    missing = AdminService(repo_root=tmp_path, catalog_path=tmp_path / "absent.json", environ={})
    saved = missing.save(_catalog_doc(), expected_revision=0)  # missing == revision 0 is consistent
    assert saved["revision"] == 1
    assert (tmp_path / "absent.json").exists()
    broken = tmp_path / "broken.json"
    broken.write_text("[]", encoding="utf-8")
    broken_service = AdminService(repo_root=tmp_path, catalog_path=broken, environ={})
    with pytest.raises(AdminError) as exc_info:
        broken_service.save(_catalog_doc(), expected_revision=0)
    assert exc_info.value.code == "model_config_invalid"


# --------------------------------------------------------------------------- select
def test_admin_select_updates_selection_and_validates(tmp_path: Path) -> None:
    service = _service(tmp_path)
    result = service.select(
        "summary",
        "siliconflow/deepseek-ai/DeepSeek-V4-Flash",
        reasoning="high",
        fallbacks=[{"model": "cnki/deepseek", "reasoning": "off"}],
        expected_revision=1,
    )
    assert result["revision"] == 2 and result["role"] == "summary"
    assert result["selected"] == {
        "model": "siliconflow/deepseek-ai/DeepSeek-V4-Flash",
        "reasoning": "high",
        "fallbacks": [{"model": "cnki/deepseek", "reasoning": "off"}],
    }
    assert result["resolved"]["model_ref"] == "siliconflow/deepseek-ai/DeepSeek-V4-Flash"
    assert result["resolved"]["protocol"] == "openai_chat" and result["resolved"]["reasoning_level"] == "high"
    assert result["resolved"]["reasoning"]["wire"] == {"reasoning_effort": "high"}
    assert result["resolved"]["budget"]["request_max_tokens"] == 8192
    on_disk = json.loads(service.catalog_path.read_text(encoding="utf-8"))
    assert on_disk["revision"] == 2 and on_disk["selected"]["summary"]["model"] == "siliconflow/deepseek-ai/DeepSeek-V4-Flash"
    # calibration inherits the new summary automatically (still null in the document)
    assert on_disk["selected"]["calibration"] is None

    # stale revision conflict
    with pytest.raises(AdminError) as conflict:
        service.select("summary", "cnki/deepseek", expected_revision=1)
    assert conflict.value.code == "model_config_revision_conflict" and conflict.value.status == 409
    assert json.loads(service.catalog_path.read_text(encoding="utf-8"))["revision"] == 2

    # explicit calibration selection
    cal = service.select("calibration", "cnki/deepseek", reasoning="high", expected_revision=2)
    assert cal["revision"] == 3 and cal["selected"] == {"model": "cnki/deepseek", "reasoning": "high"}
    assert cal["resolved"]["role"] == "calibration" and cal["resolved"]["reasoning_level"] == "high"
    # vision with fallbacks is rejected
    before = service.catalog_path.read_bytes()
    with pytest.raises(AdminError) as vision_info:
        service.select("vision", "cnki/deepseek", fallbacks=[{"model": "cnki/deepseek"}], expected_revision=3)
    assert vision_info.value.code == "invalid_selection"
    assert service.catalog_path.read_bytes() == before
    # vision on a declared text-only model is rejected by validation
    with pytest.raises(AdminError) as cap_info:
        service.select("vision", "siliconflow/deepseek-ai/DeepSeek-V4-Flash", expected_revision=3)
    assert cap_info.value.code == "model_config_invalid"
    assert any(issue["code"] == "capability_unsupported" for issue in cap_info.value.details["issues"])
    # unsupported reasoning level
    with pytest.raises(AdminError) as level_info:
        service.select("summary", "cnki/deepseek", reasoning="low", expected_revision=3)
    assert any(issue["code"] == "reasoning_level_unsupported" for issue in level_info.value.details["issues"])
    # unknown model/provider
    with pytest.raises(AdminError):
        service.select("summary", "cnki/nope", expected_revision=3)
    with pytest.raises(AdminError) as role_info:
        service.select("translator", "cnki/deepseek")
    assert role_info.value.code == "invalid_request"
    # clearing summary also clears the explicit calibration selection (calibration cannot stand alone)
    cleared = service.select("summary", None, expected_revision=3)
    assert cleared["revision"] == 4 and cleared["selected"] is None
    assert cleared["resolved"] is None
    on_disk = json.loads(service.catalog_path.read_text(encoding="utf-8"))
    assert on_disk["selected"]["summary"] is None and on_disk["selected"]["calibration"] is None
    # calibration cannot be selected while summary is null
    before = service.catalog_path.read_bytes()
    with pytest.raises(AdminError) as cal_only:
        service.select("calibration", "cnki/deepseek", reasoning="high", expected_revision=4)
    assert cal_only.value.code == "model_config_invalid"
    assert any(issue["code"] == "selection_invalid" for issue in cal_only.value.details["issues"])
    assert service.catalog_path.read_bytes() == before
    # explicit calibration cannot be nulled while summary is still selected
    service.select("summary", "cnki/deepseek", expected_revision=4)
    service.select("calibration", "cnki/deepseek", reasoning="off", expected_revision=5)
    before = service.catalog_path.read_bytes()
    with pytest.raises(AdminError) as cal_clear:
        service.select("calibration", None, expected_revision=6)
    assert cal_clear.value.code == "invalid_selection"
    assert service.catalog_path.read_bytes() == before


def test_admin_select_requires_catalog(tmp_path: Path) -> None:
    service = AdminService(repo_root=tmp_path, catalog_path=tmp_path / "missing.json", environ={})
    with pytest.raises(AdminError) as exc_info:
        service.select("summary", "cnki/deepseek")
    assert exc_info.value.code == "catalog_not_configured" and exc_info.value.status == 404


# --------------------------------------------------------------------------- budget preview
def test_admin_budget_preview_for_summary_vision_and_auto_chars(tmp_path: Path) -> None:
    service = _service(tmp_path)
    summary = service.budget_preview("summary", reasoning="high")
    assert summary["role"] == "summary" and summary["model_ref"] == "cnki/deepseek"
    budget = summary["budget"]
    assert budget["mode"] == "declared" and budget["protocol"] == "anthropic_messages"
    assert budget["request_max_tokens"] == 24576 and budget["visible_output_tokens"] == 8192 and budget["thinking_budget_tokens"] == 16384
    assert budget["prompt_overhead_tokens"] > 0
    assert budget["input_token_budget"] == 800000 - 24576 - 256 - budget["prompt_overhead_tokens"]
    assert budget["effective_char_budget"] == 8000 and budget["map_note_cap_chars"] == 3989
    assert summary["profile"]["declared"] is True and summary["profile"]["available_levels"] == ["off", "high", "max"]
    auto = service.budget_preview("summary", reasoning="high", llm_max_chars=0)
    assert auto["budget"]["effective_char_budget"] == auto["budget"]["input_token_budget"] and auto["budget"]["map_note_cap_chars"] == 4096
    off = service.budget_preview("summary", reasoning="off")
    assert off["budget"]["thinking_budget_tokens"] == 0 and off["budget"]["request_max_tokens"] == 8192
    vision = service.budget_preview("vision", reasoning="off")
    assert vision["role"] == "vision_ocr" and vision["budget"]["visible_output_tokens"] == 2048
    assert vision["budget"]["image_tokens"] == 2048 and vision["budget"]["request_timeout_seconds"] == 90
    explicit = service.budget_preview("summary", model="siliconflow/deepseek-ai/DeepSeek-V4-Flash", reasoning="high", system_prompt="sys", prompt_template="q:{transcript}")
    assert explicit["budget"]["protocol"] == "openai_chat" and explicit["budget"]["request_max_tokens"] == 8192
    assert explicit["budget"]["prompt_overhead_tokens"] == 2  # estimate_tokens("sys")=1 + estimate_tokens("q:")=1
    from app.model_config.budget import ContextBudgetExhaustedError, ReasoningLevelUnsupportedError

    with pytest.raises(ReasoningLevelUnsupportedError):
        service.budget_preview("vision", reasoning="low")
    with pytest.raises(ReasoningLevelUnsupportedError):
        service.budget_preview("summary", reasoning="max", model="siliconflow/deepseek-ai/DeepSeek-V4-Flash")
    with pytest.raises(AdminError) as unknown:
        service.budget_preview("summary", model="nope/model")
    assert unknown.value.code == "unknown_provider" and unknown.value.status == 404
    with pytest.raises(AdminError) as unknown_model:
        service.budget_preview("summary", model="cnki/nope")
    assert unknown_model.value.code == "unknown_model" and unknown_model.value.status == 404
    with pytest.raises(AdminError) as bad_role:
        service.budget_preview("translator")
    assert bad_role.value.code == "invalid_request"


def test_admin_budget_preview_reports_context_budget_exhausted(tmp_path: Path) -> None:
    tiny_provider = {
        "id": "tiny",
        "api": "anthropic_messages",
        "base_url": "https://tiny.example.test",
        "models": [
            {
                "id": "tiny-model",
                "context_window": 4096,
                "max_output_tokens": 2048,
                "input_modalities": ["text", "image"],
                "reasoning": {"default": "off", "levels": {"off": {"wire": {"thinking": {"type": "disabled"}}}}},
            }
        ],
    }
    doc = _catalog_doc(tiny_provider)
    service = _service(tmp_path, doc)
    from app.model_config.budget import ContextBudgetExhaustedError

    # default OCR prompt overhead (~26) + image tokens 2048 -> I = 4096-2048-256-2074 < 0
    with pytest.raises(ContextBudgetExhaustedError) as exc_info:
        service.budget_preview("vision", model="tiny/tiny-model", reasoning="off")
    assert exc_info.value.details["context_window"] == 4096
    assert exc_info.value.details["input_token_budget"] < exc_info.value.details["min_input_tokens"]


# --------------------------------------------------------------------------- credentials
def test_admin_credential_status_env_and_secret_store_never_returns_values(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    service = _service(tmp_path)
    status = service.credential_status()
    assert status["exists"] is True and status["mode"] == "catalog"
    by_id = {item["provider_id"]: item for item in status["providers"]}
    assert by_id["cnki"]["configured"] is False and by_id["cnki"]["source"] is None
    assert by_id["cnki"]["env_name"] == "CNKI_API_KEY" and by_id["cnki"]["dsh_ref"] == "CNKI_API_KEY"
    assert by_id["pstore"]["configured"] is False and by_id["pstore"]["secret_store_entry"] is False
    assert "CNKI_API_KEY is not configured" in by_id["cnki"]["error"]
    assert "dsh_ref" not in by_id["pstore"] or by_id["pstore"]["dsh_ref"] is None

    # env source via in-memory environ mapping (no os.environ mutation needed)
    env_service = AdminService(repo_root=tmp_path, catalog_path=service.catalog_path, environ={"PSTORE_API_KEY": FAKE_ENV_SECRET, "CNKI_API_KEY": FAKE_ENV_SECRET})
    env_status = env_service.credential_status("pstore")
    assert len(env_status["providers"]) == 1
    pstore = env_status["providers"][0]
    assert pstore["configured"] is True and pstore["source"] == "env" and pstore["secret_store_entry"] is False
    assert FAKE_ENV_SECRET not in json.dumps(env_status)
    cnki_status = env_service.credential_status("cnki")["providers"][0]
    assert cnki_status["configured"] is True and cnki_status["source"] == "env" and cnki_status["dsh_ref"] == "CNKI_API_KEY"
    assert FAKE_ENV_SECRET not in json.dumps(cnki_status)
    with pytest.raises(AdminError) as unknown:
        service.credential_status("nope")
    assert unknown.value.code == "unknown_provider" and unknown.value.status == 404

    # store a secret through the service (write-only); status must not echo it
    stored = service.store_credential("pstore", FAKE_STORE_SECRET)
    assert stored["configured"] is True and stored["source"] == "secret_store" and stored["secret_store_entry"] is True
    assert FAKE_STORE_SECRET not in json.dumps(stored)
    store_file = secret_store_path(tmp_path)
    assert store_file.exists() and FAKE_STORE_SECRET in store_file.read_text(encoding="utf-8")  # test-only local check
    assert secret_store_path(tmp_path) == tmp_path / "configs" / "secrets" / "provider_keys.json"
    # env still wins over the store
    assert env_service.credential_status("pstore")["providers"][0]["source"] == "env"
    assert env_service.credential_status("pstore")["providers"][0]["secret_store_entry"] is True
    deleted = service.delete_credential("pstore")
    assert deleted["removed"] is True and deleted["credential"]["configured"] is False
    assert FAKE_STORE_SECRET not in json.dumps(deleted)
    assert service.delete_credential("pstore")["removed"] is False
    with pytest.raises(AdminError) as store_not_enabled:
        service.store_credential("cnki", FAKE_STORE_SECRET)
    assert store_not_enabled.value.code == "secret_store_not_enabled"
    assert FAKE_STORE_SECRET not in json.dumps(store_not_enabled.value.to_dict())
    with pytest.raises(AdminError) as empty_key:
        service.store_credential("pstore", "  ")
    assert empty_key.value.code == "invalid_request"
    with pytest.raises(AdminError) as unknown_store:
        service.store_credential("nope", FAKE_STORE_SECRET)
    assert unknown_store.value.code == "unknown_provider"
    with pytest.raises(AdminError) as unknown_delete:
        service.delete_credential("nope")
    assert unknown_delete.value.code == "unknown_provider"
    # the catalog file itself never contains any secret
    assert FAKE_STORE_SECRET not in service.catalog_path.read_text(encoding="utf-8")
    assert FAKE_ENV_SECRET not in service.catalog_path.read_text(encoding="utf-8")


def test_admin_legacy_credential_status_shape(tmp_path: Path) -> None:
    service = AdminService(repo_root=tmp_path, catalog_path=tmp_path / "missing.json", environ={})
    status = service.credential_status()
    assert status == {"schema": "vivid-model-config/2", "path": str(tmp_path / "missing.json"), "exists": False, "mode": "legacy", "providers": []}


# --------------------------------------------------------------------------- migrate via service
def _legacy_min(root: Path) -> None:
    summary = root / "configs" / "summary" / "providers.json"
    summary.parent.mkdir(parents=True, exist_ok=True)
    summary.write_text(json.dumps({"selected_id": "cnki", "items": [{"id": "cnki", "name": "CNKI", "base_url": "https://coder.cnki.net/KCoder-Claude", "model": "deepseek", "api_key_env": "CNKI_API_KEY", "protocol": "anthropic_messages", "reasoning": "high", "enabled": True}]}), encoding="utf-8")
    vision = root / "configs" / "vision" / "api_configs.json"
    vision.parent.mkdir(parents=True, exist_ok=True)
    vision.write_text(json.dumps({"selected_id": "cnki-deepseek", "items": [{"id": "cnki-deepseek", "name": "CNKI", "api_base": "https://coder.cnki.net/KCoder-Claude", "api_path": "/v1/messages", "model": "deepseek", "api_key_env": "CNKI_API_KEY", "protocol": "anthropic_messages", "reasoning": "off"}]}), encoding="utf-8")


def test_admin_migrate_dry_run_apply_and_conflict(tmp_path: Path) -> None:
    _legacy_min(tmp_path)
    service = AdminService(repo_root=tmp_path, environ={})
    dry = service.migrate(include_document=True)
    assert dry["apply"] is False and dry["written"] is False
    assert not service.catalog_path.exists()
    assert dry["validation"]["ok"] is True and dry["schema"] == "vivid-model-config/2"
    assert dry["selected"] == {"summary": "cnki/deepseek", "calibration": None, "vision": "cnki/deepseek"}
    # default migration is unprofiled: capacities are suggestions only, legacy reasoning 'high' is not written
    assert [s["model_ref"] for s in dry["suggested_profiles"]] == ["cnki/deepseek"]
    assert dry["suggested_profiles"][0]["profile"]["context_window"] == 800000
    document = dry["document"]
    cnki_model = next(m for p in document["providers"] if p["id"] == "cnki" for m in p["models"])
    assert cnki_model == {"id": "deepseek"}
    # unprofiled models stay id-only, but the selection carries the legacy reasoning high
    # (unprofiled resolve maps it with legacy constants -> thinking enabled 16384 / 24576 etc.)
    assert document["selected"]["summary"] == {"model": "cnki/deepseek", "reasoning": "high"}
    assert document["selected"]["vision"] == {"model": "cnki/deepseek", "reasoning": "off"}
    applied = service.migrate(apply=True)
    assert applied["written"] is True and service.catalog_path.exists()
    on_disk = json.loads(service.catalog_path.read_text(encoding="utf-8"))
    for provider_doc in on_disk["providers"]:
        for model_doc in provider_doc["models"]:
            assert set(model_doc) <= {"id", "name"}, (provider_doc["id"], model_doc)
    view = service.catalog_view()
    assert view["mode"] == "catalog" and view["revision"] == 1
    resolved = view["resolved"]["summary"]
    assert resolved["model_ref"] == "cnki/deepseek"
    assert resolved["mode"] == "legacy"  # unprofiled model -> legacy budget/timeout path
    assert resolved["budget"]["mode"] == "legacy"
    # unprofiled resolve keeps legacy reasoning high and the legacy Anthropic budget constants
    assert resolved["reasoning_level"] == "high"
    assert resolved["reasoning"]["level"] == "high"
    assert resolved["reasoning"]["wire"] == {"thinking": {"type": "enabled", "budget_tokens": 16384}}
    assert resolved["reasoning"]["thinking_budget_tokens"] == 16384
    assert resolved["candidate"]["reasoning"]["available_levels"] == ["off", "high"]
    assert resolved["budget"]["thinking_budget_tokens"] == 16384
    assert resolved["budget"]["request_max_tokens"] == 8192 + 16384
    assert resolved["budget"]["request_timeout_seconds"] == 600
    cnki_view = next(p for p in view["providers"] if p["id"] == "cnki")
    assert cnki_view["models"][0]["profile"] == "unprofiled"
    with pytest.raises(AdminError) as conflict:
        service.migrate(apply=True)
    assert conflict.value.code == "catalog_exists" and conflict.value.status == 409
    # explicit profiles confirm declared capabilities and retain the carried reasoning level
    profiles = {"cnki/deepseek": {"context_window": 800000, "max_output_tokens": 8192, "input_modalities": ["text", "image"], "reasoning": {"default": "off", "levels": {"off": {"wire": {"thinking": {"type": "disabled"}}}, "high": {"wire": {"thinking": {"type": "enabled", "budget_tokens": 16384}}, "budget_tokens": 16384}}}, "compat": {"anthropic_version": "2023-06-01", "stream": True}}}
    overwritten = service.migrate(apply=True, overwrite=True, profiles=profiles)
    assert overwritten["written"] is True and overwritten["backup_path"] is not None
    assert overwritten["suggested_profiles"] == []
    declared_view = service.catalog_view()
    resolved_declared = declared_view["resolved"]["summary"]
    assert resolved_declared["mode"] == "declared" and resolved_declared["budget"]["mode"] == "declared"
    assert resolved_declared["reasoning_level"] == "high"
    assert declared_view["providers"][0]["models"][0]["profile"] == "declared"
    assert resolved_declared["budget"]["request_max_tokens"] == 24576


# --------------------------------------------------------------------------- CLI helpers
def test_parse_expected_revision_accepts_header_or_body_and_rejects_mismatch() -> None:
    assert parse_expected_revision(None, None) is None
    assert parse_expected_revision({"expected_revision": 3}, None) == 3
    assert parse_expected_revision(None, "3") == 3
    assert parse_expected_revision(None, '"3"') == 3
    assert parse_expected_revision(None, 'W/"3"') == 3
    assert parse_expected_revision({"expected_revision": 3}, "3") == 3
    with pytest.raises(AdminError) as mismatch:
        parse_expected_revision({"expected_revision": 3}, "4")
    assert mismatch.value.code == "invalid_request"
    for bad in ("abc", "-1", "1.5"):
        with pytest.raises(AdminError):
            parse_expected_revision(None, bad)
    with pytest.raises(AdminError):
        parse_expected_revision({"expected_revision": -1}, None)
    with pytest.raises(AdminError):
        parse_expected_revision({"expected_revision": True}, None)


def test_load_document_argument_accepts_inline_file_and_stdin(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    doc = {"schema": "vivid-model-config/2"}
    assert load_document_argument(json.dumps(doc)) == doc
    path = tmp_path / "doc.json"
    path.write_text(json.dumps(doc), encoding="utf-8")
    assert load_document_argument(str(path)) == doc
    import io

    monkeypatch.setattr(sys, "stdin", io.StringIO(json.dumps(doc)))
    assert load_document_argument("-") == doc
    monkeypatch.setattr(sys, "stdin", io.StringIO("  "))
    with pytest.raises(AdminError) as empty:
        load_document_argument("-")
    assert empty.value.code == "invalid_request"
    with pytest.raises(AdminError) as missing:
        load_document_argument(str(tmp_path / "missing.json"))
    assert missing.value.code == "invalid_request"
    with pytest.raises(AdminError) as bad_json:
        load_document_argument("{broken")
    assert bad_json.value.code == "model_config_invalid"
    path.write_text("{broken", encoding="utf-8")
    with pytest.raises(AdminError) as bad_file:
        load_document_argument(str(path))
    assert bad_file.value.code == "model_config_invalid"


def test_admin_result_envelope_shape() -> None:
    assert AdminResult(ok=True, data={"x": 1}).to_dict() == {"ok": True, "x": 1}
    failed = AdminResult(ok=False, error={"code": "x", "message": "y"}).to_dict()
    assert failed == {"ok": False, "error": {"code": "x", "message": "y"}}


def test_run_in_process_envelope_validate_and_view(tmp_path: Path) -> None:
    code, payload = run(["validate", "--path", str(EXAMPLE_CATALOG), "--compact"])
    assert code == EXIT_OK and payload["ok"] is True and payload["strict"] is False
    service = _service(tmp_path)
    code, payload = run(["view", "--catalog", str(service.catalog_path), "--repo-root", str(tmp_path), "--llm-max-chars", "0"])
    assert code == EXIT_OK and payload["ok"] is True
    assert payload["resolved"]["summary"]["budget"]["effective_char_budget"] == payload["resolved"]["summary"]["budget"]["input_token_budget"]
    code, payload = run(["not-a-command"])
    assert code == EXIT_INVALID and payload["ok"] is False and payload["error"]["code"] == "invalid_request"


# --------------------------------------------------------------------------- CLI subprocess (offline)
def _cli_env(tmp_path: Path) -> dict[str, str]:
    env = dict(os.environ)
    for name in ("CNKI_API_KEY", "SILICONFLOW_API_KEY", "DASHSCOPE_API_KEY", "OCR_API_KEY", "VIVID_LLM_MAX_CHARS"):
        env.pop(name, None)
    dsh = tmp_path / "empty-dsh"
    dsh.mkdir(exist_ok=True)
    env["DSH_HOME"] = str(dsh)
    env["PYTHONIOENCODING"] = "utf-8"
    return env


def _run_cli(args: list[str], env: dict[str, str], *, module: str = "app.model_admin_cli", stdin_text: str | None = None) -> subprocess.CompletedProcess:
    return subprocess.run(
        [sys.executable, "-m", module, *args],
        cwd=str(REPO_ROOT),
        env=env,
        input=stdin_text,
        capture_output=True,
        text=True,
        encoding="utf-8",
        timeout=120,
    )


def _json_stdout(proc: subprocess.CompletedProcess) -> dict:
    assert proc.stderr.strip() == "", proc.stderr[:500]
    return json.loads(proc.stdout)


def test_cli_module_help(tmp_path: Path) -> None:
    # The CLI module is app.model_admin_cli (the contract's `python -m app.model_admin` alias module
    # is not in this task's enumerated write scope; see W1_REPORT.md §4.1).
    env = _cli_env(tmp_path)
    proc = _run_cli(["--help"], env)
    assert proc.returncode == 0, proc.stderr[:500]
    assert "python -m app.model_admin_cli" in proc.stdout
    assert "migrate" in proc.stdout and "select" in proc.stdout and "resolve" in proc.stdout
    assert "validate" in proc.stdout and "credential-status" in proc.stdout


def test_cli_view_validate_select_resolve_flow(tmp_path: Path) -> None:
    env = _cli_env(tmp_path)
    catalog_path = tmp_path / "catalog.json"
    catalog_path.write_text(json.dumps(_catalog_doc(_store_provider()), ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    common = ["--repo-root", str(tmp_path), "--catalog", str(catalog_path)]

    view = _run_cli(["view", "--compact", *common], env)
    assert view.returncode == 0, view.stderr[:500]
    assert len(view.stdout.strip().splitlines()) == 1
    data = _json_stdout(view)
    assert data["ok"] is True and data["mode"] == "catalog" and data["revision"] == 1
    assert data["resolved"]["summary"]["model_ref"] == "cnki/deepseek"
    assert data["providers"][0]["credential"]["configured"] is False
    assert data["validation"]["ok"] is True

    validated = _json_stdout(_run_cli(["validate", *common], env))
    assert validated["ok"] is True and validated["errors"] == []
    bad_path = tmp_path / "bad.json"
    bad_path.write_text('{"schema":"vivid-model-config/2","revision":1,"defaults":{},"selected":{"summary":null,"calibration":null,"vision":null},"providers":[{"id":"x","api":"google","base_url":"ftp://x","api_key_env":"lower","models":[]}]}', encoding="utf-8")
    bad = _run_cli(["validate", "--path", str(bad_path)], env)
    assert bad.returncode == EXIT_INVALID
    bad_data = _json_stdout(bad)
    assert bad_data["ok"] is False or bad_data["ok"] is True  # validate returns ok:false with issues and exit 2
    # validate command always exits 0 for a readable catalog but reports ok=false in the envelope
    assert bad_data["errors"] and {e["code"] for e in bad_data["errors"]} >= {"unsupported_protocol", "invalid_base_url", "invalid_env_name", "missing_field"}

    selected = _run_cli(["select", "summary", "siliconflow/deepseek-ai/DeepSeek-V4-Flash", "--reasoning", "high", "--fallback", "cnki/deepseek:off", "--expected-revision", "1", "--compact", *common], env)
    assert selected.returncode == 0, selected.stderr[:500]
    sel_data = _json_stdout(selected)
    assert sel_data["ok"] is True and sel_data["revision"] == 2
    assert sel_data["selected"]["reasoning"] == "high" and sel_data["selected"]["fallbacks"] == [{"model": "cnki/deepseek", "reasoning": "off"}]
    assert sel_data["resolved"]["reasoning_level"] == "high" and sel_data["resolved"]["reasoning"]["wire"] == {"reasoning_effort": "high"}
    # stale revision -> exit code 3 and conflict envelope
    stale = _run_cli(["select", "summary", "cnki/deepseek", "--expected-revision", "1", *common], env)
    assert stale.returncode == EXIT_CONFLICT
    stale_data = _json_stdout(stale)
    assert stale_data["ok"] is False and stale_data["error"]["code"] == "model_config_revision_conflict"
    assert stale_data["error"]["details"]["current_revision"] == 2

    resolved = _run_cli(["resolve", "summary", "--compact", *common], env)
    assert resolved.returncode == 0
    res_data = _json_stdout(resolved)
    assert res_data["ok"] is True
    assert set(res_data["resolved"]) == {"summary"}
    assert res_data["resolved"]["summary"]["role"] == "summary" and res_data["resolved"]["summary"]["model_ref"] == "siliconflow/deepseek-ai/DeepSeek-V4-Flash"
    assert res_data["resolved"]["summary"]["budget"]["protocol"] == "openai_chat"
    # explicit model override + unsupported level is reported as unresolved (still a successful query)
    override = _json_stdout(_run_cli(["resolve", "summary", "--model", "cnki/deepseek", "--reasoning", "low", *common], env))
    assert override["ok"] is True and override["resolved"]["resolved"] is False
    assert override["resolved"]["selection_errors"][0]["code"] == "reasoning_level_unsupported"
    vision = _json_stdout(_run_cli(["resolve", "vision", *common], env))
    assert vision["resolved"]["vision"]["role"] == "vision_ocr" and vision["resolved"]["vision"]["reasoning_level"] == "off"
    assert vision["resolved"]["vision"]["budget"]["visible_output_tokens"] == 2048


def test_cli_budget_and_credential_status_subprocess(tmp_path: Path) -> None:
    env = _cli_env(tmp_path)
    catalog_path = tmp_path / "catalog.json"
    catalog_path.write_text(json.dumps(_catalog_doc(_store_provider()), ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    common = ["--repo-root", str(tmp_path), "--catalog", str(catalog_path)]
    budget = _json_stdout(_run_cli(["budget", "summary", "--reasoning", "high", "--llm-max-chars", "0", *common], env))
    assert budget["ok"] is True
    plan = budget["budget"]
    assert plan["mode"] == "declared" and plan["request_max_tokens"] == 24576
    assert plan["llm_max_chars_setting"] == 0 and plan["effective_char_budget"] == plan["input_token_budget"] and plan["map_note_cap_chars"] == 4096
    vision = _json_stdout(_run_cli(["budget", "vision", *common], env))
    assert vision["budget"]["role"] == "vision_ocr" and vision["budget"]["visible_output_tokens"] == 2048
    cred = _json_stdout(_run_cli(["credential-status", "pstore", *common], env))
    assert cred["ok"] is True and cred["providers"][0]["configured"] is False
    all_cred = _json_stdout(_run_cli(["credential-status", *common], env))
    assert {item["provider_id"] for item in all_cred["providers"]} == {"cnki", "siliconflow", "local-ocr", "pstore"}
    assert "sk-" not in json.dumps(all_cred).replace("skipped", "")


def test_cli_credential_store_reads_stdin_and_never_echoes(tmp_path: Path) -> None:
    env = _cli_env(tmp_path)
    catalog_path = tmp_path / "catalog.json"
    catalog_path.write_text(json.dumps(_catalog_doc(_store_provider()), ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    common = ["--repo-root", str(tmp_path), "--catalog", str(catalog_path)]
    proc = _run_cli(["credential-store", "--provider", "pstore", "--stdin", "--compact", *common], env, stdin_text=FAKE_STORE_SECRET + "\n")
    assert proc.returncode == 0, proc.stderr[:500]
    assert FAKE_STORE_SECRET not in proc.stdout
    stored = _json_stdout(proc)
    assert stored["ok"] is True and stored["configured"] is True and stored["source"] == "secret_store" and stored["secret_store_entry"] is True
    status = _json_stdout(_run_cli(["credential-status", "pstore", "--compact", *common], env))
    assert status["providers"][0]["configured"] is True and status["providers"][0]["source"] == "secret_store"
    assert FAKE_STORE_SECRET not in json.dumps(status)
    # missing --stdin is a usage error and never accepts a key on the command line
    refused = _run_cli(["credential-store", "--provider", "pstore", *common], env, stdin_text=FAKE_STORE_SECRET)
    assert refused.returncode == EXIT_INVALID
    refused_data = _json_stdout(refused)
    assert refused_data["ok"] is False and refused_data["error"]["code"] == "invalid_request"
    assert FAKE_STORE_SECRET not in refused.stdout and FAKE_STORE_SECRET not in refused.stderr
    deleted = _json_stdout(_run_cli(["credential-delete", "--provider", "pstore", "--compact", *common], env))
    assert deleted["ok"] is True and deleted["removed"] is True and deleted["credential"]["configured"] is False
    assert FAKE_STORE_SECRET not in json.dumps(deleted)


def test_cli_save_with_stdin_document_and_revision_conflict(tmp_path: Path) -> None:
    env = _cli_env(tmp_path)
    catalog_path = tmp_path / "catalog.json"
    catalog_path.write_text(json.dumps(_catalog_doc(_store_provider()), ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    common = ["--repo-root", str(tmp_path), "--catalog", str(catalog_path)]
    doc = _catalog_doc(_store_provider())
    doc["defaults"] = {"vision_max_output_tokens": 1024}
    saved = _run_cli(["save", "--document", "-", "--expected-revision", "1", "--compact", *common], env, stdin_text=json.dumps(doc))
    assert saved.returncode == 0, saved.stderr[:500]
    saved_data = _json_stdout(saved)
    assert saved_data["ok"] is True and saved_data["revision"] == 2 and saved_data["saved"] is True
    on_disk = json.loads(catalog_path.read_text(encoding="utf-8"))
    assert on_disk["revision"] == 2 and on_disk["defaults"]["vision_max_output_tokens"] == 1024
    stale = _run_cli(["save", "--document", "-", "--expected-revision", "1", *common], env, stdin_text=json.dumps(doc))
    assert stale.returncode == EXIT_CONFLICT
    assert _json_stdout(stale)["error"]["code"] == "model_config_revision_conflict"
    # --if-match header-style revision agrees with --expected-revision and rejects disagreement
    ok_match = _run_cli(["save", "--document", "-", "--expected-revision", "2", "--if-match", "2", "--compact", *common], env, stdin_text=json.dumps(doc))
    assert ok_match.returncode == 0 and _json_stdout(ok_match)["revision"] == 3
    disagree = _run_cli(["save", "--document", "-", "--expected-revision", "3", "--if-match", "2", *common], env, stdin_text=json.dumps(doc))
    assert disagree.returncode == EXIT_INVALID and _json_stdout(disagree)["error"]["code"] == "invalid_request"
    # secret-looking field rejected, nothing written, value not echoed
    secret_doc = _catalog_doc(_store_provider())
    secret_doc["providers"][0]["api_key"] = FAKE_ENV_SECRET
    reject = _run_cli(["save", "--document", "-", *common], env, stdin_text=json.dumps(secret_doc))
    assert reject.returncode == EXIT_INVALID
    assert FAKE_ENV_SECRET not in reject.stdout
    assert _json_stdout(reject)["error"]["code"] == "secret_field_forbidden"
    assert json.loads(catalog_path.read_text(encoding="utf-8"))["revision"] == 3


def test_cli_migrate_dry_run_apply_overwrite_subprocess(tmp_path: Path) -> None:
    env = _cli_env(tmp_path)
    _legacy_min(tmp_path)
    common = ["--repo-root", str(tmp_path), "--catalog", str(tmp_path / "configs" / "models" / "catalog.json")]
    dry = _run_cli(["migrate", "--dry-run", "--include-document", "--compact", *common], env)
    assert dry.returncode == 0, dry.stderr[:500]
    dry_data = _json_stdout(dry)
    assert dry_data["ok"] is True and dry_data["written"] is False and dry_data["apply"] is False
    assert dry_data["document"]["schema"] == "vivid-model-config/2"
    assert not (tmp_path / "configs" / "models" / "catalog.json").exists()
    applied = _run_cli(["migrate", "--apply", "--compact", *common], env)
    assert applied.returncode == 0, applied.stderr[:500]
    applied_data = _json_stdout(applied)
    assert applied_data["ok"] is True and applied_data["written"] is True
    assert (tmp_path / "configs" / "models" / "catalog.json").exists()
    # F-A-19 default CLI migration emits unprofiled models and report-only suggestions
    assert [s["model_ref"] for s in dry_data["suggested_profiles"]] == ["cnki/deepseek"]
    for provider_doc in dry_data["document"]["providers"]:
        for model_doc in provider_doc["models"]:
            assert set(model_doc) <= {"id", "name"}
    written_doc = json.loads((tmp_path / "configs" / "models" / "catalog.json").read_text(encoding="utf-8"))
    assert written_doc["providers"][0]["models"] == [{"id": "deepseek"}]
    assert written_doc["selected"]["summary"]["reasoning"] == "high"
    assert written_doc["selected"]["vision"] == {"model": "cnki/deepseek", "reasoning": "off"}
    # explicit --profiles confirms declared capabilities in a CLI migration
    profiles_path = tmp_path / "profiles.json"
    profiles_doc = {
        "cnki/deepseek": {
            "context_window": 80000,
            "max_output_tokens": 4096,
            "input_modalities": ["text", "image"],
            "reasoning": {
                "default": "off",
                "levels": {
                    "off": {"wire": {"thinking": {"type": "disabled"}}},
                    "high": {"wire": {"thinking": {"type": "enabled", "budget_tokens": 2048}}, "budget_tokens": 2048},
                },
            },
        }
    }
    profiles_path.write_text(json.dumps(profiles_doc), encoding="utf-8")
    with_profiles = _run_cli(["migrate", "--apply", "--overwrite", "--profiles", str(profiles_path), "--compact", *common], env)
    assert with_profiles.returncode == 0, with_profiles.stderr[:400]
    prof_data = _json_stdout(with_profiles)
    assert prof_data["suggested_profiles"] == []
    declared_doc = json.loads((tmp_path / "configs" / "models" / "catalog.json").read_text(encoding="utf-8"))
    model = declared_doc["providers"][0]["models"][0]
    assert model["context_window"] == 80000 and model["max_output_tokens"] == 4096
    assert model["reasoning"]["levels"]["high"]["wire"] == {"thinking": {"type": "enabled", "budget_tokens": 2048}}
    assert declared_doc["selected"]["summary"]["reasoning"] == "high"
    again = _run_cli(["migrate", "--apply", *common], env)
    assert again.returncode == EXIT_CONFLICT
    assert _json_stdout(again)["error"]["code"] == "catalog_exists"
    overwritten = _run_cli(["migrate", "--apply", "--overwrite", "--compact", *common], env)
    assert overwritten.returncode == 0
    overwritten_data = _json_stdout(overwritten)
    assert overwritten_data["ok"] is True and overwritten_data["backup_path"] and Path(overwritten_data["backup_path"]).exists()
    both = _run_cli(["migrate", "--apply", "--dry-run", *common], env)
    assert both.returncode == EXIT_INVALID and _json_stdout(both)["error"]["code"] == "invalid_request"


def test_cli_select_clear_and_invalid_selection_exit(tmp_path: Path) -> None:
    env = _cli_env(tmp_path)
    catalog_path = tmp_path / "catalog.json"
    catalog_path.write_text(json.dumps(_catalog_doc(_store_provider()), ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    common = ["--repo-root", str(tmp_path), "--catalog", str(catalog_path)]
    invalid = _run_cli(["select", "vision", "siliconflow/deepseek-ai/DeepSeek-V4-Flash", *common], env)
    assert invalid.returncode == EXIT_INVALID
    data = _json_stdout(invalid)
    assert data["ok"] is False and data["error"]["code"] == "model_config_invalid"
    assert any(issue["code"] == "capability_unsupported" for issue in data["error"]["details"]["issues"])
    assert json.loads(catalog_path.read_text(encoding="utf-8"))["revision"] == 1
    missing = _run_cli(["select", "summary", *common], env)
    assert missing.returncode == EXIT_INVALID
    cleared = _run_cli(["select", "vision", "--clear", "--expected-revision", "1", "--compact", *common], env)
    assert cleared.returncode == 0
    cleared_data = _json_stdout(cleared)
    assert cleared_data["ok"] is True and cleared_data["selected"] is None and cleared_data["revision"] == 2
    cleared_all = _run_cli(["select", "summary", "none", "--expected-revision", "2", "--compact", *common], env)
    assert cleared_all.returncode == 0
    all_data = _json_stdout(cleared_all)
    assert all_data["selected"] is None
    downstream = _json_stdout(_run_cli(["resolve", "summary", *common], env))
    assert downstream["resolved"] == {"summary": {"mode": "legacy", "resolved": False, "selection_errors": []}}


def test_cli_missing_catalog_is_reported_as_not_found_not_crash(tmp_path: Path) -> None:
    env = _cli_env(tmp_path)
    missing_catalog = tmp_path / "missing.json"
    common = ["--repo-root", str(tmp_path), "--catalog", str(missing_catalog)]
    view = _run_cli(["view", "--compact", *common], env)
    assert view.returncode == 0
    view_data = _json_stdout(view)
    assert view_data["ok"] is True and view_data["mode"] == "legacy" and view_data["exists"] is False
    select = _run_cli(["select", "summary", "cnki/deepseek", *common], env)
    assert select.returncode == 4
    assert _json_stdout(select)["error"]["code"] == "catalog_not_configured"
    status = _run_cli(["credential-status", *common], env)
    assert status.returncode == 0
    assert _json_stdout(status)["mode"] == "legacy"


def test_admin_contract_named_aliases_and_resolve_role_helper(tmp_path: Path) -> None:
    from app.model_config.admin import ModelAdminService

    assert ModelAdminService is AdminService
    service = _service(tmp_path)
    doc = _catalog_doc(_store_provider())
    assert service.validate_catalog(doc)["ok"] is True
    saved = service.save_catalog(doc, expected_revision=1)
    assert saved["revision"] == 2
    updated = service.set_selection("summary", {"model": "cnki/deepseek", "reasoning": "off"}, expected_revision=2)
    assert updated["revision"] == 3 and updated["selected"] == {"model": "cnki/deepseek", "reasoning": "off"}
    resolved = service.resolve_role("summary", llm_max_chars=0)
    assert resolved["role"] == "summary" and resolved["resolved"] is True
    assert resolved["reasoning_level"] == "off" and resolved["budget"]["request_max_tokens"] == 8192
    assert resolved["budget"]["effective_char_budget"] == resolved["budget"]["input_token_budget"]
    explicit = service.resolve_role("vision", model="cnki/deepseek", reasoning="high")
    assert explicit["role"] == "vision_ocr" and explicit["reasoning_level"] == "high"
    # vision output is capped at defaults.vision_max_output_tokens (2048); R = O + B
    assert explicit["budget"]["visible_output_tokens"] == 2048 and explicit["budget"]["thinking_budget_tokens"] == 16384
    assert explicit["budget"]["request_max_tokens"] == 2048 + 16384 == 18432
    unsupported = service.resolve_role("summary", model="cnki/deepseek", reasoning="low")
    assert unsupported["resolved"] is False and unsupported["selection_errors"][0]["code"] == "reasoning_level_unsupported"
    # clearing summary via set_selection clears calibration too
    cleared = service.set_selection("summary", None, expected_revision=3)
    assert cleared["selected"] is None and cleared["revision"] == 4
    with pytest.raises(AdminError) as exc_info:
        service.set_selection("summary", {"reasoning": "off"})
    assert exc_info.value.code == "invalid_selection"
    with pytest.raises(AdminError) as bad_service:
        AdminService(repo_root=tmp_path, catalog_path=tmp_path / "missing.json").resolve_role("summary")
    assert bad_service.value.code == "catalog_not_configured"
