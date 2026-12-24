from __future__ import annotations

import io
import json
import subprocess
import sys
import time
from types import SimpleNamespace
from pathlib import Path
from threading import Lock
from zipfile import ZipFile

import pytest
from fastapi.testclient import TestClient

from app.config import Settings
from app.exceptions import BilibiliSessdataExpiredError
from app.pipeline.orchestrator import OrchestratorResult
from app.models.artifact import ArtifactBundle
from app.models.source import SourceInfo
from app.models.summary import SummaryResult
from app.models.transcript import TranscriptResult
from app.services.run_state import save_run_state
from app.web import WebJobRecord, WebJobManager, app, build_open_folder_command
from app.web_worker import _settings_from_payload


def _build_settings(tmp_path: Path) -> Settings:
    return Settings(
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
    )


def _write_config_files(settings: Settings) -> None:
    settings.data_dir.mkdir(parents=True, exist_ok=True)
    settings.vision_api_configs_path.parent.mkdir(parents=True, exist_ok=True)
    settings.transcription_presets_path.parent.mkdir(parents=True, exist_ok=True)
    settings.vision_api_configs_path.write_text(
        '{"items":[{"id":"cfg-1","name":"cfg","api_base":"https://example.com","model":"vl","timeout":60}],"selected_id":"cfg-1"}',
        encoding="utf-8",
    )
    settings.vision_prompts_path.write_text(
        '[{"id":"default","name":"默认","content":"只返回字幕"}]',
        encoding="utf-8",
    )
    settings.transcription_presets_path.write_text(
        '{"items":[{"id":"preset-1","name":"默认","model":"base","device":"auto","task":"transcribe","extract_audio":true}],"selected_id":"preset-1"}',
        encoding="utf-8",
    )
    summary_providers_path = settings.repo_root / "configs" / "summary" / "providers.json"
    summary_providers_path.parent.mkdir(parents=True, exist_ok=True)
    summary_providers_path.write_text(
        '{"items":[{"id":"siliconflow","name":"SiliconFlow","base_url":"https://summary.example.com/v1/chat/completions","model":"summary-model","api_key_env":"SUMMARY_API_KEY","enabled":true}],"selected_id":"siliconflow"}',
        encoding="utf-8",
    )
    settings.summary_providers_path = summary_providers_path


def test_web_index_renders(tmp_path, monkeypatch):
    settings = _build_settings(tmp_path)
    _write_config_files(settings)
    monkeypatch.setattr("app.web.load_settings", lambda: settings)
    client = TestClient(app)

    # The default root now serves the built Vite SPA (app/web_ui_dist); its shell is a single
    # mount point plus hashed assets, with no inline legacy markup.
    response = client.get("/")

    assert response.status_code == 200
    assert '<div id="root"></div>' in response.text
    assert "/assets/" in response.text
    # The previous single-page UI stays reachable under /legacy with its full markup.
    legacy = client.get("/legacy")
    assert legacy.status_code == 200
    response = legacy
    assert "Vivid Web UI" in response.text
    assert "Whisper 模型" in response.text
    assert "历史任务" in response.text
    assert 'id="history-page-size"' in response.text
    assert "10 条" in response.text
    assert "20 条" in response.text
    assert "50 条" in response.text
    assert "100 条" in response.text
    assert 'id="history-prev-page"' in response.text
    assert 'id="history-next-page"' in response.text
    assert "批量 URL" in response.text
    assert 'name="bili_cookie"' in response.text
    assert 'name="sessdata"' in response.text
    assert "扫码登录 Bilibili" in response.text
    assert "/api/bilibili/auth/qrcode" in response.text


def test_web_index_keeps_multiline_url_split_regex_escaped(tmp_path, monkeypatch):
    settings = _build_settings(tmp_path)
    _write_config_files(settings)
    monkeypatch.setattr("app.web.load_settings", lambda: settings)
    client = TestClient(app)

    response = client.get("/legacy")

    assert response.status_code == 200
    assert r"text.split(/\r?\n/)" in response.text
    assert "text.split(/\r?\n/)" not in response.text


def test_web_bootstrap_returns_options(tmp_path, monkeypatch):
    settings = _build_settings(tmp_path)
    _write_config_files(settings)
    monkeypatch.setattr("app.web.load_settings", lambda: settings)
    monkeypatch.setattr(
        "app.web.ensure_opencv_dependency",
        lambda raise_on_failure=False: {"ok": True, "package": "opencv-python", "installed": False},
    )
    client = TestClient(app)

    response = client.get("/api/bootstrap")

    assert response.status_code == 200
    payload = response.json()
    assert payload["ok"] is True
    assert payload["defaults"]["whisper_model"] == "large-v3-turbo"
    assert "large-v3-turbo" in payload["options"]["whisper_models"]
    assert "paraformer-zh" in payload["options"]["whisper_models"]
    assert payload["options"]["vision_api_configs"]["selected_id"] == "cfg-1"
    assert payload["options"]["transcription_presets"]["selected_id"] == "preset-1"
    assert payload["dependencies"]["opencv"]["package"] == "opencv-python"
    assert payload["stats"]["queued"] == 0
    assert payload["defaults"]["data_dir"] == str(settings.data_dir)
    assert payload["defaults"]["summary_api_base"] == "https://summary.example.com/v1/chat/completions"
    assert payload["defaults"]["summary_model"] == "summary-model"
    assert "sessdata" not in payload["defaults"]
    assert "no_sessdata" not in payload["defaults"]
    assert "bili_cookie" not in payload["defaults"]


def test_web_bootstrap_summary_defaults_prefer_settings_over_provider_file(tmp_path, monkeypatch):
    settings = _build_settings(tmp_path)
    _write_config_files(settings)
    settings.siliconflow_base_url = "https://env-summary.example.com/v1/chat/completions"
    settings.siliconflow_model = "env-summary-model"
    monkeypatch.setattr("app.web.load_settings", lambda: settings)
    monkeypatch.setattr(
        "app.web.ensure_opencv_dependency",
        lambda raise_on_failure=False: {"ok": True, "package": "opencv-python", "installed": False},
    )
    client = TestClient(app)

    response = client.get("/api/bootstrap")

    assert response.status_code == 200
    defaults = response.json()["defaults"]
    assert defaults["summary_api_base"] == "https://env-summary.example.com/v1/chat/completions"
    assert defaults["summary_model"] == "env-summary-model"


def test_web_default_output_dir_can_be_saved(tmp_path, monkeypatch):
    settings = _build_settings(tmp_path)
    _write_config_files(settings)
    monkeypatch.setattr("app.web.load_settings", lambda: settings)
    client = TestClient(app)
    custom_dir = tmp_path / "custom-output"

    response = client.post("/api/preferences/output-dir", data={"data_dir": str(custom_dir)})

    assert response.status_code == 200
    payload = response.json()
    assert payload["ok"] is True
    assert Path(payload["data_dir"]).resolve() == custom_dir.resolve()
    assert custom_dir.exists()

    bootstrap_response = client.get("/api/bootstrap")
    assert bootstrap_response.status_code == 200
    bootstrap_payload = bootstrap_response.json()
    assert bootstrap_payload["defaults"]["data_dir"] == str(custom_dir.resolve())

    preferences_path = settings.repo_root / "configs" / "web_ui" / "preferences.json"
    preferences_payload = preferences_path.read_text(encoding="utf-8")
    assert '"default_output_dir": "./custom-output"' in preferences_payload


def test_web_default_vision_openai_can_be_saved(tmp_path, monkeypatch):
    settings = _build_settings(tmp_path)
    _write_config_files(settings)
    monkeypatch.setattr("app.web.load_settings", lambda: settings)
    client = TestClient(app)

    response = client.post(
        "/api/preferences/vision-openai",
        data={
            "vision_api_base": "https://api.example.com",
            "vision_api_path": "/v1/chat/completions",
            "vision_api_key": "sk-test",
            "vision_model": "demo-vl",
            "vision_prompt": "只返回字幕",
            "vision_system_prompt": "system",
            "vision_timeout": "90",
        },
    )

    assert response.status_code == 200
    payload = response.json()
    assert payload["ok"] is True
    assert payload["vision_model"] == "demo-vl"

    bootstrap_response = client.get("/api/bootstrap")
    assert bootstrap_response.status_code == 200
    defaults = bootstrap_response.json()["defaults"]
    assert defaults["vision_api_base"] == "https://api.example.com"
    # SEC-04: the stored key is never returned by bootstrap; only its presence.
    assert "vision_api_key" not in defaults
    assert defaults["has_vision_api_key"] is True
    assert "sk-test" not in bootstrap_response.text
    # the POST response does not echo the key either
    assert "vision_api_key" not in payload and payload["has_vision_api_key"] is True
    assert "sk-test" not in response.text
    assert defaults["vision_model"] == "demo-vl"
    assert defaults["vision_prompt"] == "只返回字幕"


def test_web_default_summary_openai_can_be_saved(tmp_path, monkeypatch):
    settings = _build_settings(tmp_path)
    _write_config_files(settings)
    monkeypatch.setattr("app.web.load_settings", lambda: settings)
    client = TestClient(app)

    response = client.post(
        "/api/preferences/summary-openai",
        data={
            "summary_api_base": "https://llm.example.com/v1/chat/completions",
            "summary_api_key": "sk-summary",
            "summary_model": "demo-summary-model",
        },
    )

    assert response.status_code == 200
    payload = response.json()
    assert payload["ok"] is True
    assert payload["summary_model"] == "demo-summary-model"

    bootstrap_response = client.get("/api/bootstrap")
    assert bootstrap_response.status_code == 200
    defaults = bootstrap_response.json()["defaults"]
    assert defaults["summary_api_base"] == "https://llm.example.com/v1/chat/completions"
    # SEC-04: no key material in bootstrap or in the save response.
    assert "summary_api_key" not in defaults
    assert defaults["has_summary_api_key"] is True
    assert "sk-summary" not in bootstrap_response.text
    assert "summary_api_key" not in payload and payload["has_summary_api_key"] is True
    assert "sk-summary" not in response.text
    assert defaults["summary_model"] == "demo-summary-model"


def test_web_summary_provider_management_selects_real_provider(tmp_path, monkeypatch):
    settings = _build_settings(tmp_path)
    _write_config_files(settings)
    monkeypatch.setattr("app.web.load_settings", lambda: settings)
    client = TestClient(app)

    save_response = client.post(
        "/api/preferences/summary-providers",
        data={
            "provider_id": "provider-a",
            "name": "Provider A",
            "base_url": "https://provider-a.example.com/v1/chat/completions",
            "api_key": "sk-provider-a",
            "model": "model-a",
            "select": "true",
        },
    )

    assert save_response.status_code == 200
    payload = save_response.json()
    assert payload["ok"] is True
    assert payload["selected_id"] == "provider-a"
    assert payload["items"][0]["id"] == "provider-a"
    assert payload["items"][0]["has_api_key"] is True
    assert "api_key" not in payload["items"][0]

    bootstrap_response = client.get("/api/bootstrap")
    assert bootstrap_response.status_code == 200
    bootstrap_payload = bootstrap_response.json()
    assert bootstrap_payload["defaults"]["summary_provider_id"] == "provider-a"
    assert bootstrap_payload["defaults"]["summary_api_base"] == "https://provider-a.example.com/v1/chat/completions"
    assert "summary_api_key" not in bootstrap_payload["defaults"]
    assert bootstrap_payload["defaults"]["has_summary_api_key"] is True
    assert "sk-provider-a" not in bootstrap_response.text
    assert bootstrap_payload["defaults"]["summary_model"] == "model-a"
    assert bootstrap_payload["options"]["summary_providers"]["selected_id"] == "provider-a"


def test_web_summary_provider_save_keeps_existing_key_when_input_is_blank(tmp_path, monkeypatch):
    settings = _build_settings(tmp_path)
    _write_config_files(settings)
    monkeypatch.setattr("app.web.load_settings", lambda: settings)
    client = TestClient(app)

    create_response = client.post(
        "/api/preferences/summary-providers",
        data={
            "provider_id": "provider-a",
            "name": "Provider A",
            "base_url": "https://provider-a.example.com/v1/chat/completions",
            "api_key": "sk-provider-a",
            "model": "model-a",
            "select": "true",
        },
    )
    assert create_response.status_code == 200

    update_response = client.post(
        "/api/preferences/summary-providers",
        data={
            "provider_id": "provider-a",
            "name": "Provider A Updated",
            "base_url": "https://provider-a.example.com/v2/chat/completions",
            "api_key": "",
            "model": "model-b",
            "select": "true",
        },
    )

    assert update_response.status_code == 200
    payload = update_response.json()
    assert payload["items"][0]["has_api_key"] is True
    assert "api_key" not in payload["items"][0]

    bootstrap_response = client.get("/api/bootstrap")
    assert bootstrap_response.status_code == 200
    defaults = bootstrap_response.json()["defaults"]
    assert defaults["summary_provider_id"] == "provider-a"
    assert defaults["summary_provider_name"] == "Provider A Updated"
    assert defaults["summary_api_base"] == "https://provider-a.example.com/v2/chat/completions"
    assert "summary_api_key" not in defaults and defaults["has_summary_api_key"] is True
    assert "sk-provider-a" not in bootstrap_response.text
    assert defaults["summary_model"] == "model-b"

    preferences = json.loads((settings.repo_root / "configs" / "web_ui" / "preferences.json").read_text(encoding="utf-8"))
    saved_provider = next(item for item in preferences["summary_providers"] if item["id"] == "provider-a")
    assert saved_provider["api_key"] == "sk-provider-a"


def test_web_job_uses_selected_managed_summary_provider(tmp_path, monkeypatch):
    settings = _build_settings(tmp_path)
    _write_config_files(settings)
    monkeypatch.setattr("app.web.load_settings", lambda: settings)
    client = TestClient(app)
    client.post(
        "/api/preferences/summary-providers",
        data={
            "provider_id": "provider-a",
            "name": "Provider A",
            "base_url": "https://provider-a.example.com/v1/chat/completions",
            "api_key": "sk-provider-a",
            "model": "model-a",
            "select": "true",
        },
    )
    captured_options = []

    def fake_run(options):
        captured_options.append(options)
        workdir = settings.data_dir / "managed-summary-provider"
        artifacts_dir = workdir / "artifacts"
        artifacts_dir.mkdir(parents=True, exist_ok=True)
        bundle = ArtifactBundle(
            workdir=workdir,
            artifacts_dir=artifacts_dir,
            quickread_markdown=artifacts_dir / "quickread.md",
            transcript_text=artifacts_dir / "transcript.txt",
            summary_markdown=artifacts_dir / "summary.md",
            summary_json=artifacts_dir / "summary.json",
            metadata_json=artifacts_dir / "metadata.json",
        )
        for path in [
            bundle.quickread_markdown,
            bundle.transcript_text,
            bundle.summary_markdown,
            bundle.summary_json,
            bundle.metadata_json,
        ]:
            path.write_text("ok", encoding="utf-8")
        return OrchestratorResult(
            source=SourceInfo(raw_source=options.source, platform="local", title="managed-summary-provider"),
            transcript=TranscriptResult(text="逐字稿", acquisition_method="Internal Whisper base"),
            summary=SummaryResult(one_line="一句话", detailed="详细", key_points=["a"], provider="test"),
            artifacts=bundle,
            rendered="rendered",
        )

    monkeypatch.setattr("app.web.run_quickread", fake_run)

    create_response = client.post("/api/jobs", data={"source_url": "https://example.com/demo"})

    assert create_response.status_code == 200
    job_id = create_response.json()["job"]["job_id"]
    completed_job = None
    for _ in range(40):
        response = client.get(f"/api/jobs/{job_id}")
        completed_job = response.json()["job"]
        if completed_job["status"] == "completed":
            break
        time.sleep(0.05)

    assert completed_job is not None
    assert completed_job["request"]["summary_provider_id"] == "provider-a"
    assert completed_job["request"]["summary_provider_name"] == "Provider A"
    assert completed_job["request"]["summary_api_base"] == "https://provider-a.example.com/v1/chat/completions"
    assert completed_job["request"]["summary_model"] == "model-a"
    assert "summary_api_key" not in completed_job["request"]
    assert captured_options[0].summary_provider_id == "provider-a"
    assert captured_options[0].summary_provider_name == "Provider A"
    assert captured_options[0].siliconflow_base_url == "https://provider-a.example.com/v1/chat/completions"
    assert captured_options[0].siliconflow_model == "model-a"
    assert captured_options[0].siliconflow_api_key == "sk-provider-a"


def test_web_job_changed_summary_provider_fields_override_selected_provider_id(tmp_path, monkeypatch):
    settings = _build_settings(tmp_path)
    _write_config_files(settings)
    monkeypatch.setattr("app.web.load_settings", lambda: settings)
    client = TestClient(app)
    client.post(
        "/api/preferences/summary-providers",
        data={
            "provider_id": "provider-a",
            "name": "Provider A",
            "base_url": "https://provider-a.example.com/v1/chat/completions",
            "api_key": "sk-provider-a",
            "model": "model-a",
            "select": "true",
        },
    )
    captured_options = []

    def fake_run(options):
        captured_options.append(options)
        workdir = settings.data_dir / "changed-selected-summary-provider"
        artifacts_dir = workdir / "artifacts"
        artifacts_dir.mkdir(parents=True, exist_ok=True)
        bundle = ArtifactBundle(
            workdir=workdir,
            artifacts_dir=artifacts_dir,
            quickread_markdown=artifacts_dir / "quickread.md",
            transcript_text=artifacts_dir / "transcript.txt",
            summary_markdown=artifacts_dir / "summary.md",
            summary_json=artifacts_dir / "summary.json",
            metadata_json=artifacts_dir / "metadata.json",
        )
        for path in [
            bundle.quickread_markdown,
            bundle.transcript_text,
            bundle.summary_markdown,
            bundle.summary_json,
            bundle.metadata_json,
        ]:
            path.write_text("ok", encoding="utf-8")
        return OrchestratorResult(
            source=SourceInfo(raw_source=options.source, platform="local", title="changed-selected-summary-provider"),
            transcript=TranscriptResult(text="逐字稿", acquisition_method="Internal Whisper base"),
            summary=SummaryResult(one_line="一句话", detailed="详细", key_points=["a"], provider="test"),
            artifacts=bundle,
            rendered="rendered",
        )

    monkeypatch.setattr("app.web.run_quickread", fake_run)

    create_response = client.post(
        "/api/jobs",
        data={
            "source_url": "https://example.com/demo",
            "summary_provider_id": "provider-a",
            "summary_provider_name": "Provider A",
            "summary_provider_changed": "true",
            "summary_api_base": "https://changed.example.com/v1/chat/completions",
            "summary_api_key": "",
            "summary_model": "changed-model",
        },
    )

    assert create_response.status_code == 200
    job_id = create_response.json()["job"]["job_id"]
    completed_job = None
    for _ in range(40):
        response = client.get(f"/api/jobs/{job_id}")
        completed_job = response.json()["job"]
        if completed_job["status"] == "completed":
            break
        time.sleep(0.05)

    assert completed_job is not None
    assert "summary_provider_id" not in completed_job["request"]
    assert completed_job["request"]["summary_api_base"] == "https://changed.example.com/v1/chat/completions"
    assert completed_job["request"]["summary_model"] == "changed-model"
    assert captured_options
    assert captured_options[0].summary_provider_id is None
    assert captured_options[0].siliconflow_base_url == "https://changed.example.com/v1/chat/completions"
    assert captured_options[0].siliconflow_model == "changed-model"
    assert captured_options[0].siliconflow_api_key == "sk-provider-a"


def test_web_diagnose_summary_provider_uses_selected_provider_id(tmp_path, monkeypatch):
    settings = _build_settings(tmp_path)
    _write_config_files(settings)
    monkeypatch.setattr("app.web.load_settings", lambda: settings)
    client = TestClient(app)
    client.post(
        "/api/preferences/summary-providers",
        data={
            "provider_id": "provider-a",
            "name": "Provider A",
            "base_url": "https://provider-a.example.com/v1/chat/completions",
            "api_key": "sk-provider-a",
            "model": "model-a",
            "select": "true",
        },
    )
    captured = {}

    class FakeResponse:
        status_code = 200
        text = ""

        def json(self):
            return {"choices": [{"message": {"content": "OK"}}]}

    def fake_post(url, headers=None, json=None, timeout=None, stream=False):
        captured["url"] = url
        captured["headers"] = headers
        captured["json"] = json
        captured["stream"] = stream
        return FakeResponse()

    monkeypatch.setattr("app.web.requests.post", fake_post)

    response = client.post("/api/diagnostics/summary-openai", data={"summary_provider_id": "provider-a"})

    assert response.status_code == 200
    assert response.json()["ok"] is True
    assert captured["url"] == "https://provider-a.example.com/v1/chat/completions"
    assert captured["headers"]["Authorization"] == "Bearer sk-provider-a"
    assert captured["json"]["model"] == "model-a"
    assert captured["json"]["stream"] is True
    assert captured["stream"] is True


def test_web_job_uses_saved_summary_provider_over_stale_form_values(tmp_path, monkeypatch):
    settings = _build_settings(tmp_path)
    _write_config_files(settings)
    monkeypatch.setattr("app.web.load_settings", lambda: settings)
    client = TestClient(app)

    save_response = client.post(
        "/api/preferences/summary-openai",
        data={
            "summary_api_base": "https://api.siliconflow.cn/v1/chat/completions",
            "summary_api_key": "sk-saved",
            "summary_model": "deepseek-ai/DeepSeek-V4-Flash",
        },
    )
    assert save_response.status_code == 200

    captured_options = []

    def fake_run(options):
        captured_options.append(options)
        workdir = settings.data_dir / "saved-summary-provider"
        artifacts_dir = workdir / "artifacts"
        artifacts_dir.mkdir(parents=True, exist_ok=True)
        bundle = ArtifactBundle(
            workdir=workdir,
            artifacts_dir=artifacts_dir,
            quickread_markdown=artifacts_dir / "quickread.md",
            transcript_text=artifacts_dir / "transcript.txt",
            summary_markdown=artifacts_dir / "summary.md",
            summary_json=artifacts_dir / "summary.json",
            metadata_json=artifacts_dir / "metadata.json",
        )
        for path in [
            bundle.quickread_markdown,
            bundle.transcript_text,
            bundle.summary_markdown,
            bundle.summary_json,
            bundle.metadata_json,
        ]:
            path.write_text("ok", encoding="utf-8")
        return OrchestratorResult(
            source=SourceInfo(raw_source=options.source, platform="local", title="summary-provider"),
            transcript=TranscriptResult(text="逐字稿", acquisition_method="Internal Whisper base"),
            summary=SummaryResult(one_line="一句话", detailed="详细", key_points=["a"], provider="test"),
            artifacts=bundle,
            rendered="rendered",
        )

    monkeypatch.setattr("app.web.run_quickread", fake_run)

    create_response = client.post(
        "/api/jobs",
        data={
            "source_url": "https://example.com/demo",
            "summary_api_base": "http://203.0.113.10:8080",
            "summary_api_key": "sk-stale",
            "summary_model": "gpt-5.4-mini",
        },
    )

    assert create_response.status_code == 200
    job_id = create_response.json()["job"]["job_id"]
    completed_job = None
    for _ in range(40):
        response = client.get(f"/api/jobs/{job_id}")
        completed_job = response.json()["job"]
        if completed_job["status"] == "completed":
            break
        time.sleep(0.05)

    assert completed_job is not None
    assert completed_job["request"]["summary_api_base"] == "https://api.siliconflow.cn/v1/chat/completions"
    assert completed_job["request"]["summary_model"] == "deepseek-ai/DeepSeek-V4-Flash"
    assert "summary_api_key" not in completed_job["request"]
    assert captured_options
    assert captured_options[0].siliconflow_base_url == "https://api.siliconflow.cn/v1/chat/completions"
    assert captured_options[0].siliconflow_model == "deepseek-ai/DeepSeek-V4-Flash"
    assert captured_options[0].siliconflow_api_key == "sk-saved"


def test_web_job_without_changed_summary_provider_uses_provider_store_key(tmp_path, monkeypatch):
    settings = _build_settings(tmp_path)
    _write_config_files(settings)
    monkeypatch.setattr("app.web.load_settings", lambda: settings)
    captured_options = []

    def fake_run(options):
        captured_options.append(options)
        workdir = settings.data_dir / "store-summary-provider"
        artifacts_dir = workdir / "artifacts"
        artifacts_dir.mkdir(parents=True, exist_ok=True)
        bundle = ArtifactBundle(
            workdir=workdir,
            artifacts_dir=artifacts_dir,
            quickread_markdown=artifacts_dir / "quickread.md",
            transcript_text=artifacts_dir / "transcript.txt",
            summary_markdown=artifacts_dir / "summary.md",
            summary_json=artifacts_dir / "summary.json",
            metadata_json=artifacts_dir / "metadata.json",
        )
        for path in [
            bundle.quickread_markdown,
            bundle.transcript_text,
            bundle.summary_markdown,
            bundle.summary_json,
            bundle.metadata_json,
        ]:
            path.write_text("ok", encoding="utf-8")
        return OrchestratorResult(
            source=SourceInfo(raw_source=options.source, platform="local", title="store-summary-provider"),
            transcript=TranscriptResult(text="逐字稿", acquisition_method="Internal Whisper base"),
            summary=SummaryResult(one_line="一句话", detailed="详细", key_points=["a"], provider="test"),
            artifacts=bundle,
            rendered="rendered",
        )

    monkeypatch.setattr("app.web.run_quickread", fake_run)
    client = TestClient(app)

    create_response = client.post(
        "/api/jobs",
        data={
            "source_url": "https://example.com/demo",
            "summary_api_base": "https://summary.example.com/v1/chat/completions",
            "summary_model": "summary-model",
        },
    )

    assert create_response.status_code == 200
    job_id = create_response.json()["job"]["job_id"]
    completed_job = None
    for _ in range(40):
        response = client.get(f"/api/jobs/{job_id}")
        completed_job = response.json()["job"]
        if completed_job["status"] == "completed":
            break
        time.sleep(0.05)

    assert completed_job is not None
    assert "summary_api_base" not in completed_job["request"]
    assert captured_options
    assert captured_options[0].summary_provider_override is False
    assert captured_options[0].siliconflow_api_key is None


def test_web_job_uses_changed_summary_provider_over_saved_default(tmp_path, monkeypatch):
    settings = _build_settings(tmp_path)
    _write_config_files(settings)
    monkeypatch.setattr("app.web.load_settings", lambda: settings)
    client = TestClient(app)

    save_response = client.post(
        "/api/preferences/summary-openai",
        data={
            "summary_api_base": "https://saved.example.com/v1/chat/completions",
            "summary_api_key": "sk-saved",
            "summary_model": "saved-model",
        },
    )
    assert save_response.status_code == 200

    captured_options = []

    def fake_run(options):
        captured_options.append(options)
        workdir = settings.data_dir / "changed-summary-provider"
        artifacts_dir = workdir / "artifacts"
        artifacts_dir.mkdir(parents=True, exist_ok=True)
        bundle = ArtifactBundle(
            workdir=workdir,
            artifacts_dir=artifacts_dir,
            quickread_markdown=artifacts_dir / "quickread.md",
            transcript_text=artifacts_dir / "transcript.txt",
            summary_markdown=artifacts_dir / "summary.md",
            summary_json=artifacts_dir / "summary.json",
            metadata_json=artifacts_dir / "metadata.json",
        )
        for path in [
            bundle.quickread_markdown,
            bundle.transcript_text,
            bundle.summary_markdown,
            bundle.summary_json,
            bundle.metadata_json,
        ]:
            path.write_text("ok", encoding="utf-8")
        return OrchestratorResult(
            source=SourceInfo(raw_source=options.source, platform="local", title="changed-summary-provider"),
            transcript=TranscriptResult(text="逐字稿", acquisition_method="Internal Whisper base"),
            summary=SummaryResult(one_line="一句话", detailed="详细", key_points=["a"], provider="test"),
            artifacts=bundle,
            rendered="rendered",
        )

    monkeypatch.setattr("app.web.run_quickread", fake_run)

    create_response = client.post(
        "/api/jobs",
        data={
            "source_url": "https://example.com/demo",
            "summary_provider_changed": "true",
            "summary_api_base": "https://changed.example.com/v1/chat/completions",
            "summary_api_key": "sk-changed",
            "summary_model": "changed-model",
        },
    )

    assert create_response.status_code == 200
    job_id = create_response.json()["job"]["job_id"]
    completed_job = None
    for _ in range(40):
        response = client.get(f"/api/jobs/{job_id}")
        completed_job = response.json()["job"]
        if completed_job["status"] == "completed":
            break
        time.sleep(0.05)

    assert completed_job is not None
    assert completed_job["request"]["summary_api_base"] == "https://changed.example.com/v1/chat/completions"
    assert completed_job["request"]["summary_model"] == "changed-model"
    assert captured_options[0].siliconflow_base_url == "https://changed.example.com/v1/chat/completions"
    assert captured_options[0].siliconflow_model == "changed-model"
    assert captured_options[0].siliconflow_api_key == "sk-changed"


def test_web_form_storage_excludes_ai_connection_fields(tmp_path, monkeypatch):
    settings = _build_settings(tmp_path)
    _write_config_files(settings)
    monkeypatch.setattr("app.web.load_settings", lambda: settings)
    client = TestClient(app)

    response = client.get("/legacy")

    assert response.status_code == 200
    assert '"summary_api_base"' in response.text
    assert '"summary_api_key"' in response.text
    assert '"summary_model"' in response.text
    assert '"summary_provider_changed"' in response.text
    assert '"vision_api_base"' in response.text
    assert '"vision_api_key"' in response.text
    assert 'storageIgnoredFields.has(element.name)' in response.text
    assert 'const storageIgnoredFields = new Set' in response.text
    assert 'const sensitiveFields = new Set(["bili_cookie", "sessdata", "summary_api_key"])' not in response.text


def test_web_diagnose_vision_openai_posts_current_config(tmp_path, monkeypatch):
    settings = _build_settings(tmp_path)
    _write_config_files(settings)
    monkeypatch.setattr("app.web.load_settings", lambda: settings)
    captured = {}

    class FakeResponse:
        status_code = 200
        text = ""

        def json(self):
            return {"choices": [{"message": {"content": "OK"}}]}

    def fake_post(url, headers=None, json=None, timeout=None, stream=False):
        captured["url"] = url
        captured["headers"] = headers
        captured["json"] = json
        captured["timeout"] = timeout
        captured["stream"] = stream
        return FakeResponse()

    monkeypatch.setattr("app.web.requests.post", fake_post)
    client = TestClient(app)

    response = client.post(
        "/api/diagnostics/vision-openai",
        data={
            "vision_api_base": "https://vision.example.com",
            "vision_api_path": "/v1/chat/completions",
            "vision_api_key": "sk-vision",
            "vision_model": "vision-model",
            "vision_timeout": "7",
        },
    )

    assert response.status_code == 200
    payload = response.json()
    assert payload["ok"] is True
    assert captured["url"] == "https://vision.example.com/v1/chat/completions"
    assert captured["headers"]["Authorization"] == "Bearer sk-vision"
    assert captured["json"]["model"] == "vision-model"
    assert captured["json"]["messages"][0]["content"][1]["type"] == "image_url"
    assert captured["json"]["stream"] is True
    assert captured["stream"] is True
    assert captured["timeout"] == 7


def test_web_diagnose_vision_openai_uses_selected_config_env_key(tmp_path, monkeypatch):
    settings = _build_settings(tmp_path)
    _write_config_files(settings)
    monkeypatch.setattr("app.web.load_settings", lambda: settings)
    monkeypatch.setenv("VISION_ENV_KEY", "sk-from-env")
    settings.vision_api_configs_path.write_text(
        json.dumps(
            {
                "items": [
                    {
                        "id": "env-cfg",
                        "name": "Env",
                        "api_base": "https://vision-env.example.com",
                        "api_path": "/v1/chat/completions",
                        "model": "vision-env-model",
                        "timeout": 9,
                        "api_key_env": "VISION_ENV_KEY",
                    }
                ],
                "selected_id": "env-cfg",
            }
        ),
        encoding="utf-8",
    )
    captured = {}

    class FakeResponse:
        status_code = 200
        text = ""

        def json(self):
            return {"choices": [{"message": {"content": "OK"}}]}

    def fake_post(url, headers=None, json=None, timeout=None, stream=False):
        captured["url"] = url
        captured["headers"] = headers
        captured["json"] = json
        captured["timeout"] = timeout
        captured["stream"] = stream
        return FakeResponse()

    monkeypatch.setattr("app.web.requests.post", fake_post)
    client = TestClient(app)

    response = client.post("/api/diagnostics/vision-openai", data={"vision_api_config_id": "env-cfg"})

    assert response.status_code == 200
    assert response.json()["ok"] is True
    assert captured["url"] == "https://vision-env.example.com/v1/chat/completions"
    assert captured["headers"]["Authorization"] == "Bearer sk-from-env"
    assert captured["json"]["model"] == "vision-env-model"
    assert captured["json"]["stream"] is True
    assert captured["stream"] is True


def test_web_diagnose_summary_openai_posts_current_config(tmp_path, monkeypatch):
    settings = _build_settings(tmp_path)
    _write_config_files(settings)
    monkeypatch.setattr("app.web.load_settings", lambda: settings)
    captured = {}

    class FakeResponse:
        status_code = 200
        text = ""

        def json(self):
            return {"choices": [{"message": {"content": "OK"}}]}

    def fake_post(url, headers=None, json=None, timeout=None, stream=False):
        captured["url"] = url
        captured["headers"] = headers
        captured["json"] = json
        captured["timeout"] = timeout
        captured["stream"] = stream
        return FakeResponse()

    monkeypatch.setattr("app.web.requests.post", fake_post)
    client = TestClient(app)

    response = client.post(
        "/api/diagnostics/summary-openai",
        data={
            "summary_api_base": "https://summary.example.com/v1/chat/completions",
            "summary_api_key": "sk-summary",
            "summary_model": "summary-model",
        },
    )

    assert response.status_code == 200
    payload = response.json()
    assert payload["ok"] is True
    assert captured["url"] == "https://summary.example.com/v1/chat/completions"
    assert captured["headers"]["Authorization"] == "Bearer sk-summary"
    assert captured["json"]["model"] == "summary-model"
    assert captured["json"]["messages"][1]["content"] == "Reply with OK only."
    assert captured["json"]["stream"] is True
    assert captured["stream"] is True
    assert captured["timeout"] == 20


def test_web_diagnose_summary_openai_expands_root_base_url(tmp_path, monkeypatch):
    settings = _build_settings(tmp_path)
    _write_config_files(settings)
    monkeypatch.setattr("app.web.load_settings", lambda: settings)
    captured = {}

    class FakeResponse:
        status_code = 200
        text = ""

        def json(self):
            return {"choices": [{"message": {"content": "OK"}}]}

    def fake_post(url, headers=None, json=None, timeout=None, stream=False):
        captured["url"] = url
        return FakeResponse()

    monkeypatch.setattr("app.web.requests.post", fake_post)
    client = TestClient(app)

    response = client.post(
        "/api/diagnostics/summary-openai",
        data={
            "summary_api_base": "http://127.0.0.1:8080",
            "summary_api_key": "sk-summary",
            "summary_model": "summary-model",
        },
    )

    assert response.status_code == 200
    assert response.json()["ok"] is True
    assert captured["url"] == "http://127.0.0.1:8080/v1/chat/completions"


def test_web_diagnose_summary_openai_uses_provider_env_key(tmp_path, monkeypatch):
    settings = _build_settings(tmp_path)
    _write_config_files(settings)
    monkeypatch.setattr("app.web.load_settings", lambda: settings)
    monkeypatch.setenv("SUMMARY_ENV_KEY", "sk-summary-env")
    settings.summary_providers_path.write_text(
        json.dumps(
            {
                "items": [
                    {
                        "id": "env-summary",
                        "name": "Env Summary",
                        "base_url": "https://summary-env.example.com/v1/chat/completions",
                        "model": "summary-env-model",
                        "api_key_env": "SUMMARY_ENV_KEY",
                        "enabled": True,
                    }
                ],
                "selected_id": "env-summary",
            }
        ),
        encoding="utf-8",
    )
    captured = {}

    class FakeResponse:
        status_code = 200
        text = ""

        def json(self):
            return {"choices": [{"message": {"content": "OK"}}]}

    def fake_post(url, headers=None, json=None, timeout=None, stream=False):
        captured["url"] = url
        captured["headers"] = headers
        captured["json"] = json
        captured["timeout"] = timeout
        captured["stream"] = stream
        return FakeResponse()

    monkeypatch.setattr("app.web.requests.post", fake_post)
    client = TestClient(app)

    response = client.post("/api/diagnostics/summary-openai", data={})

    assert response.status_code == 200
    assert response.json()["ok"] is True
    assert captured["url"] == "https://summary-env.example.com/v1/chat/completions"
    assert captured["headers"]["Authorization"] == "Bearer sk-summary-env"
    assert captured["json"]["model"] == "summary-env-model"
    assert captured["json"]["stream"] is True
    assert captured["stream"] is True


def test_web_diagnose_summary_openai_uses_saved_default_without_form_values(tmp_path, monkeypatch):
    settings = _build_settings(tmp_path)
    _write_config_files(settings)
    monkeypatch.setattr("app.web.load_settings", lambda: settings)
    captured = {}

    class FakeResponse:
        status_code = 200
        text = ""

        def json(self):
            return {"choices": [{"message": {"content": "OK"}}]}

    def fake_post(url, headers=None, json=None, timeout=None, stream=False):
        captured["url"] = url
        captured["headers"] = headers
        captured["json"] = json
        captured["stream"] = stream
        return FakeResponse()

    monkeypatch.setattr("app.web.requests.post", fake_post)
    client = TestClient(app)

    save_response = client.post(
        "/api/preferences/summary-openai",
        data={
            "summary_api_base": "https://saved-summary.example.com/v1/chat/completions",
            "summary_api_key": "sk-saved-summary",
            "summary_model": "saved-summary-model",
        },
    )
    assert save_response.status_code == 200

    response = client.post("/api/diagnostics/summary-openai", data={})

    assert response.status_code == 200
    assert response.json()["ok"] is True
    assert captured["url"] == "https://saved-summary.example.com/v1/chat/completions"
    assert captured["headers"]["Authorization"] == "Bearer sk-saved-summary"
    assert captured["json"]["model"] == "saved-summary-model"
    assert captured["json"]["stream"] is True
    assert captured["stream"] is True


def test_web_diagnose_summary_openai_retries_non_stream_after_empty_stream(tmp_path, monkeypatch):
    settings = _build_settings(tmp_path)
    _write_config_files(settings)
    monkeypatch.setattr("app.web.load_settings", lambda: settings)
    calls = []

    class EmptyStreamResponse:
        status_code = 200
        text = ""
        closed = False

        def iter_lines(self, decode_unicode=False):
            del decode_unicode
            return iter(())

        def json(self):
            raise ValueError("stream body already consumed")

        def close(self):
            self.closed = True

    class JsonResponse:
        status_code = 200
        text = ""
        closed = False

        def json(self):
            return {"choices": [{"message": {"content": "OK"}}]}

        def close(self):
            self.closed = True

    responses = [EmptyStreamResponse(), JsonResponse()]

    def fake_post(url, headers=None, json=None, timeout=None, stream=False):
        calls.append(
            {
                "url": url,
                "headers": headers,
                "json": json,
                "timeout": timeout,
                "stream": stream,
            }
        )
        return responses[len(calls) - 1]

    monkeypatch.setattr("app.web.requests.post", fake_post)
    client = TestClient(app)

    response = client.post(
        "/api/diagnostics/summary-openai",
        data={
            "summary_api_base": "https://summary.example.com/v1/chat/completions",
            "summary_api_key": "sk-summary",
            "summary_model": "summary-model",
        },
    )

    assert response.status_code == 200
    assert response.json()["ok"] is True
    assert len(calls) == 2
    assert calls[0]["stream"] is True
    assert calls[0]["json"]["stream"] is True
    assert calls[1]["stream"] is False
    assert "stream" not in calls[1]["json"]
    assert responses[0].closed is True
    assert responses[1].closed is True


def test_web_diagnose_summary_openai_reports_http_error(tmp_path, monkeypatch):
    settings = _build_settings(tmp_path)
    _write_config_files(settings)
    monkeypatch.setattr("app.web.load_settings", lambda: settings)

    class FakeResponse:
        status_code = 401
        text = ""

        def json(self):
            return {"error": {"message": "invalid api key"}}

    monkeypatch.setattr("app.web.requests.post", lambda *args, **kwargs: FakeResponse())
    client = TestClient(app)

    response = client.post(
        "/api/diagnostics/summary-openai",
        data={
            "summary_api_base": "https://summary.example.com/v1/chat/completions",
            "summary_api_key": "bad-key",
            "summary_model": "summary-model",
        },
    )

    assert response.status_code == 200
    payload = response.json()
    assert payload["ok"] is False
    assert payload["status_code"] == 401
    assert payload["message"] == "invalid api key"


def test_web_diagnose_summary_openai_rejects_200_without_choices(tmp_path, monkeypatch):
    settings = _build_settings(tmp_path)
    _write_config_files(settings)
    monkeypatch.setattr("app.web.load_settings", lambda: settings)

    class FakeResponse:
        status_code = 200
        text = ""

        def json(self):
            return {"status": "reachable"}

    monkeypatch.setattr("app.web.requests.post", lambda *args, **kwargs: FakeResponse())
    client = TestClient(app)

    response = client.post(
        "/api/diagnostics/summary-openai",
        data={
            "summary_api_base": "https://summary.example.com/v1/chat/completions",
            "summary_api_key": "sk-summary",
            "summary_model": "summary-model",
        },
    )

    assert response.status_code == 200
    payload = response.json()
    assert payload["ok"] is False
    assert "choices" in payload["message"]


def test_web_diagnose_summary_openai_requires_ok_response(tmp_path, monkeypatch):
    settings = _build_settings(tmp_path)
    _write_config_files(settings)
    monkeypatch.setattr("app.web.load_settings", lambda: settings)

    class FakeResponse:
        status_code = 200
        text = ""

        def json(self):
            return {"choices": [{"message": {"content": "model is online"}}]}

    monkeypatch.setattr("app.web.requests.post", lambda *args, **kwargs: FakeResponse())
    client = TestClient(app)

    response = client.post(
        "/api/diagnostics/summary-openai",
        data={
            "summary_api_base": "https://summary.example.com/v1/chat/completions",
            "summary_api_key": "sk-summary",
            "summary_model": "summary-model",
        },
    )

    assert response.status_code == 200
    payload = response.json()
    assert payload["ok"] is False
    assert "未返回 OK" in payload["message"]


def test_web_quickread_upload_works(tmp_path, monkeypatch):
    settings = _build_settings(tmp_path)
    _write_config_files(settings)
    monkeypatch.setattr("app.web.load_settings", lambda: settings)

    workdir = settings.data_dir / "demo"
    artifacts_dir = workdir / "artifacts"
    artifacts_dir.mkdir(parents=True, exist_ok=True)
    bundle = ArtifactBundle(
        workdir=workdir,
        artifacts_dir=artifacts_dir,
        quickread_markdown=artifacts_dir / "quickread.md",
        transcript_text=artifacts_dir / "transcript.txt",
        summary_markdown=artifacts_dir / "summary.md",
        summary_json=artifacts_dir / "summary.json",
        metadata_json=artifacts_dir / "metadata.json",
    )
    for path in [
        bundle.quickread_markdown,
        bundle.transcript_text,
        bundle.summary_markdown,
        bundle.summary_json,
        bundle.metadata_json,
    ]:
        path.write_text("ok", encoding="utf-8")

    monkeypatch.setattr(
        "app.web.run_quickread",
        lambda _options: OrchestratorResult(
            source=SourceInfo(raw_source="local", platform="local", title="demo"),
            transcript=TranscriptResult(text="逐字稿", acquisition_method="Internal Whisper base"),
            summary=SummaryResult(
                one_line="一句话",
                detailed="详细",
                key_points=["a", "b"],
                provider="test",
            ),
            artifacts=bundle,
            rendered="rendered",
        ),
    )

    client = TestClient(app)
    response = client.post(
        "/api/quickread",
        data={
            "project_name": "demo",
            "whisper_model": "base",
            "output_format": "both",
            "platform": "local",
            "language": "zh",
            "acquisition_mode": "auto",
            "transcription_backend": "internal",
            "vision_backend": "internal",
        },
        files={"media_file": ("demo.mp4", b"123", "video/mp4")},
    )

    assert response.status_code == 200
    payload = response.json()
    assert payload["ok"] is True
    assert payload["transcript"]["acquisition_method"] == "Internal Whisper base"
    assert "quickread_markdown" in payload["files"]


def test_web_quickread_returns_vector_source_files(tmp_path, monkeypatch):
    settings = _build_settings(tmp_path)
    _write_config_files(settings)
    monkeypatch.setattr("app.web.load_settings", lambda: settings)

    workdir = settings.data_dir / "demo"
    artifacts_dir = workdir / "artifacts"
    vector_dir = workdir / "vector_source"
    artifacts_dir.mkdir(parents=True, exist_ok=True)
    vector_dir.mkdir(parents=True, exist_ok=True)
    file_map = {
        "quickread_markdown": artifacts_dir / "quickread.md",
        "transcript_text": artifacts_dir / "transcript.txt",
        "summary_markdown": artifacts_dir / "summary.md",
        "summary_json": artifacts_dir / "summary.json",
        "metadata_json": artifacts_dir / "metadata.json",
        "vector_document_json": vector_dir / "document.json",
        "vector_chunks_jsonl": vector_dir / "chunks.jsonl",
        "vector_manifest_json": vector_dir / "manifest.json",
    }
    for path in file_map.values():
        path.write_text("ok", encoding="utf-8")

    monkeypatch.setattr(
        "app.web.run_quickread",
        lambda _options: OrchestratorResult(
            source=SourceInfo(raw_source="local", platform="local", title="demo"),
            transcript=TranscriptResult(text="逐字稿", acquisition_method="Internal Whisper base"),
            summary=SummaryResult(
                title="标题",
                overview="概览",
                core_points=["a"],
                controversies=["b"],
                action_suggestions=["c"],
                playful_comment="d",
                provider="test",
            ),
            artifacts=SimpleNamespace(
                workdir=workdir,
                artifacts_dir=artifacts_dir,
                quickread_markdown=file_map["quickread_markdown"],
                transcript_text=file_map["transcript_text"],
                summary_markdown=file_map["summary_markdown"],
                summary_json=file_map["summary_json"],
                metadata_json=file_map["metadata_json"],
                checkpoint_json=None,
                vector_source_dir=vector_dir,
                vector_document_json=file_map["vector_document_json"],
                vector_chunks_jsonl=file_map["vector_chunks_jsonl"],
                vector_manifest_json=file_map["vector_manifest_json"],
                calibrated_cn_markdown=None,
                calibrated_en_markdown=None,
            ),
            rendered="rendered",
            calibration=None,
        ),
    )

    client = TestClient(app)
    response = client.post(
        "/api/quickread",
        data={
            "project_name": "demo",
            "whisper_model": "base",
            "output_format": "both",
            "platform": "local",
            "language": "zh",
            "acquisition_mode": "auto",
            "transcription_backend": "internal",
            "vision_backend": "internal",
        },
        files={"media_file": ("demo.mp4", b"123", "video/mp4")},
    )

    assert response.status_code == 200
    payload = response.json()
    assert payload["files"]["vector_source_dir"].endswith("vector_source")
    assert payload["files"]["vector_document_json"].endswith("document.json")
    assert payload["files"]["vector_chunks_jsonl"].endswith("chunks.jsonl")
    assert payload["files"]["vector_manifest_json"].endswith("manifest.json")


def test_web_quickread_collects_legacy_sessdata_without_echoing_it(tmp_path, monkeypatch):
    settings = _build_settings(tmp_path)
    _write_config_files(settings)
    monkeypatch.setattr("app.web.load_settings", lambda: settings)
    captured = {}

    def fake_build_runtime_options(_settings, values):
        captured["values"] = values
        return object()

    monkeypatch.setattr("app.web.build_runtime_options", fake_build_runtime_options)
    monkeypatch.setattr(
        "app.web.run_quickread",
        lambda _options: OrchestratorResult(
            source=SourceInfo(raw_source="https://www.bilibili.com/video/BV1xx", platform="bilibili", title="demo"),
            transcript=TranscriptResult(text="逐字稿", acquisition_method="Internal Whisper base"),
            summary=SummaryResult(one_line="一句话", detailed="详细", key_points=["a"], provider="test"),
            artifacts=ArtifactBundle(
                workdir=settings.data_dir / "demo",
                artifacts_dir=settings.data_dir / "demo" / "artifacts",
                quickread_markdown=settings.data_dir / "demo" / "artifacts" / "quickread.md",
                transcript_text=settings.data_dir / "demo" / "artifacts" / "transcript.txt",
                summary_markdown=settings.data_dir / "demo" / "artifacts" / "summary.md",
                summary_json=settings.data_dir / "demo" / "artifacts" / "summary.json",
                metadata_json=settings.data_dir / "demo" / "artifacts" / "metadata.json",
            ),
            rendered="rendered",
        ),
    )

    client = TestClient(app)
    response = client.post(
        "/api/quickread",
        data={
            "source_url": "https://www.bilibili.com/video/BV1xx",
            "sessdata": "fresh-cookie",
        },
    )

    assert response.status_code == 200
    assert captured["values"]["sessdata"] == "fresh-cookie"
    assert "no_sessdata" not in captured["values"]
    assert "fresh-cookie" not in response.text


def test_web_quickread_collects_bili_cookie_without_echoing_it(tmp_path, monkeypatch):
    settings = _build_settings(tmp_path)
    _write_config_files(settings)
    monkeypatch.setattr("app.web.load_settings", lambda: settings)
    captured = {}

    def fake_build_runtime_options(_settings, values):
        captured["values"] = values
        return object()

    monkeypatch.setattr("app.web.build_runtime_options", fake_build_runtime_options)
    monkeypatch.setattr(
        "app.web.save_bili_cookie",
        lambda repo_root, cookie, source="unknown": captured.update(
            {
                "saved_repo_root": repo_root,
                "saved_cookie": cookie,
                "saved_source": source,
            }
        ),
    )
    monkeypatch.setattr(
        "app.web.run_quickread",
        lambda _options: OrchestratorResult(
            source=SourceInfo(raw_source="https://www.bilibili.com/video/BV1xx", platform="bilibili", title="demo"),
            transcript=TranscriptResult(text="逐字稿", acquisition_method="Internal Whisper base"),
            summary=SummaryResult(one_line="一句话", detailed="详细", key_points=["a"], provider="test"),
            artifacts=ArtifactBundle(
                workdir=settings.data_dir / "demo",
                artifacts_dir=settings.data_dir / "demo" / "artifacts",
                quickread_markdown=settings.data_dir / "demo" / "artifacts" / "quickread.md",
                transcript_text=settings.data_dir / "demo" / "artifacts" / "transcript.txt",
                summary_markdown=settings.data_dir / "demo" / "artifacts" / "summary.md",
                summary_json=settings.data_dir / "demo" / "artifacts" / "summary.json",
                metadata_json=settings.data_dir / "demo" / "artifacts" / "metadata.json",
            ),
            rendered="rendered",
        ),
    )

    client = TestClient(app)
    response = client.post(
        "/api/quickread",
        data={
            "source_url": "https://www.bilibili.com/video/BV1xx",
            "bili_cookie": "SESSDATA=demo; bili_jct=token",
        },
    )

    assert response.status_code == 200
    assert captured["values"]["bili_cookie"] == "SESSDATA=demo; bili_jct=token"
    assert captured["saved_repo_root"] == tmp_path
    assert captured["saved_cookie"] == "SESSDATA=demo; bili_jct=token"
    assert captured["saved_source"] == "web"
    assert "bili_cookie" not in response.text


def test_web_quickread_treats_bili_sessdata_errors_as_generic_failures(tmp_path, monkeypatch):
    settings = _build_settings(tmp_path)
    _write_config_files(settings)
    monkeypatch.setattr("app.web.load_settings", lambda: settings)

    def fake_run(_options):
        raise BilibiliSessdataExpiredError("api error -101: 账号未登录")

    monkeypatch.setattr("app.web.run_quickread", fake_run)
    client = TestClient(app)

    response = client.post("/api/quickread", data={"source_url": "https://www.bilibili.com/video/BV1xx"})

    assert response.status_code == 500
    payload = response.json()
    assert payload["ok"] is False
    assert "api error -101: 账号未登录" in payload["error"]
    assert "error_code" not in payload


def test_web_bili_auth_qrcode_endpoint_returns_public_payload(tmp_path, monkeypatch):
    settings = _build_settings(tmp_path)
    _write_config_files(settings)
    monkeypatch.setattr("app.web.load_settings", lambda: settings)

    class FakeQrCode:
        def to_public_dict(self):
            return {
                "qrcode_key": "abc",
                "url": "https://passport.bilibili.com/login?qrcode_key=abc",
                "status": "waiting_for_scan",
            }

    monkeypatch.setattr("app.web.generate_bili_qrcode", lambda: FakeQrCode())
    client = TestClient(app)

    response = client.post("/api/bilibili/auth/qrcode")

    assert response.status_code == 200
    payload = response.json()
    assert payload["ok"] is True
    assert payload["qrcode"]["qrcode_key"] == "abc"
    assert "SESSDATA" not in response.text


def test_web_bili_auth_poll_endpoint_handles_pending(tmp_path, monkeypatch):
    settings = _build_settings(tmp_path)
    _write_config_files(settings)
    monkeypatch.setattr("app.web.load_settings", lambda: settings)

    from app.services.bili_auth import BiliQrCodePending

    monkeypatch.setattr(
        "app.web.poll_bili_qrcode",
        lambda repo_root, qrcode_key: (_ for _ in ()).throw(BiliQrCodePending("waiting for scan")),
    )
    client = TestClient(app)

    response = client.get("/api/bilibili/auth/poll", params={"qrcode_key": "abc"})

    assert response.status_code == 200
    assert response.json() == {
        "ok": False,
        "status": "waiting_for_scan",
        "message": "waiting for scan",
    }


def test_web_bili_auth_status_endpoint_does_not_expose_cookie(tmp_path, monkeypatch):
    settings = _build_settings(tmp_path)
    _write_config_files(settings)
    monkeypatch.setattr("app.web.load_settings", lambda: settings)

    class FakeStatus:
        def to_public_dict(self):
            return {
                "is_login": True,
                "cookie_present": True,
                "uname": "tester",
                "mid": 42,
            }

    monkeypatch.setattr("app.web.get_bili_login_status", lambda repo_root: FakeStatus())
    client = TestClient(app)

    response = client.get("/api/bilibili/auth/status")

    assert response.status_code == 200
    payload = response.json()
    assert payload["ok"] is True
    assert payload["status"]["is_login"] is True
    assert "SESSDATA" not in response.text


def test_web_bili_auth_logout_endpoint_returns_clear_result(tmp_path, monkeypatch):
    settings = _build_settings(tmp_path)
    _write_config_files(settings)
    monkeypatch.setattr("app.web.load_settings", lambda: settings)

    class FakeLogout:
        def to_public_dict(self):
            return {"ok": True, "cleared": True, "message": "ok"}

    monkeypatch.setattr("app.web.logout_bili", lambda repo_root: FakeLogout())
    client = TestClient(app)

    response = client.post("/api/bilibili/auth/logout")

    assert response.status_code == 200
    assert response.json() == {
        "ok": True,
        "logout": {"ok": True, "cleared": True, "message": "ok"},
    }


def test_web_jobs_request_omits_sessdata_from_history(tmp_path, monkeypatch):
    settings = _build_settings(tmp_path)
    _write_config_files(settings)
    monkeypatch.setattr("app.web.load_settings", lambda: settings)
    monkeypatch.setattr("app.web.build_runtime_options", lambda *_args, **_kwargs: object())
    monkeypatch.setattr(
        "app.web._invoke_run_quickread",
        lambda *_args, **_kwargs: OrchestratorResult(
            source=SourceInfo(raw_source="https://www.bilibili.com/video/BV1xx", platform="bilibili", title="demo"),
            transcript=TranscriptResult(text="逐字稿", acquisition_method="Internal Whisper base"),
            summary=SummaryResult(one_line="一句话", detailed="详细", key_points=["a"], provider="test"),
            artifacts=ArtifactBundle(
                workdir=settings.data_dir / "demo",
                artifacts_dir=settings.data_dir / "demo" / "artifacts",
                quickread_markdown=settings.data_dir / "demo" / "artifacts" / "quickread.md",
                transcript_text=settings.data_dir / "demo" / "artifacts" / "transcript.txt",
                summary_markdown=settings.data_dir / "demo" / "artifacts" / "summary.md",
                summary_json=settings.data_dir / "demo" / "artifacts" / "summary.json",
                metadata_json=settings.data_dir / "demo" / "artifacts" / "metadata.json",
            ),
            rendered="rendered",
        ),
    )

    client = TestClient(app)
    response = client.post(
        "/api/jobs",
        data={
            "source_url": "https://www.bilibili.com/video/BV1xx",
            "sessdata": "fresh-cookie",
        },
    )

    assert response.status_code == 200
    job = response.json()["job"]
    assert "sessdata" not in job["request"]


def test_web_jobs_request_omits_bili_cookie_from_history(tmp_path, monkeypatch):
    settings = _build_settings(tmp_path)
    _write_config_files(settings)
    monkeypatch.setattr("app.web.load_settings", lambda: settings)
    captured = {}

    def fake_build_runtime_options(_settings, values):
        captured["values"] = values
        return object()

    monkeypatch.setattr("app.web.build_runtime_options", fake_build_runtime_options)
    monkeypatch.setattr(
        "app.web.save_bili_cookie",
        lambda repo_root, cookie, source="unknown": captured.update(
            {
                "saved_repo_root": repo_root,
                "saved_cookie": cookie,
                "saved_source": source,
            }
        ),
    )
    monkeypatch.setattr(
        "app.web._invoke_run_quickread",
        lambda *_args, **_kwargs: OrchestratorResult(
            source=SourceInfo(raw_source="https://www.bilibili.com/video/BV1xx", platform="bilibili", title="demo"),
            transcript=TranscriptResult(text="逐字稿", acquisition_method="Internal Whisper base"),
            summary=SummaryResult(one_line="一句话", detailed="详细", key_points=["a"], provider="test"),
            artifacts=ArtifactBundle(
                workdir=settings.data_dir / "demo",
                artifacts_dir=settings.data_dir / "demo" / "artifacts",
                quickread_markdown=settings.data_dir / "demo" / "artifacts" / "quickread.md",
                transcript_text=settings.data_dir / "demo" / "artifacts" / "transcript.txt",
                summary_markdown=settings.data_dir / "demo" / "artifacts" / "summary.md",
                summary_json=settings.data_dir / "demo" / "artifacts" / "summary.json",
                metadata_json=settings.data_dir / "demo" / "artifacts" / "metadata.json",
            ),
            rendered="rendered",
        ),
    )

    client = TestClient(app)
    response = client.post(
        "/api/jobs",
        data={
            "source_url": "https://www.bilibili.com/video/BV1xx",
            "bili_cookie": "SESSDATA=demo; bili_jct=token",
        },
    )

    assert response.status_code == 200
    assert captured["values"]["bili_cookie"] == "SESSDATA=demo; bili_jct=token"
    assert captured["saved_repo_root"] == tmp_path
    assert captured["saved_cookie"] == "SESSDATA=demo; bili_jct=token"
    assert captured["saved_source"] == "web"
    job = response.json()["job"]
    assert "bili_cookie" not in job["request"]


def test_web_retry_job_forwards_auth_overrides(tmp_path, monkeypatch):
    settings = _build_settings(tmp_path)
    _write_config_files(settings)
    monkeypatch.setattr("app.web.load_settings", lambda: settings)
    captured = {}

    class FakeManager:
        def retry(self, _settings, job_id, overrides=None):
            captured["job_id"] = job_id
            captured["overrides"] = overrides
            return {"job_id": "new-job"}

    monkeypatch.setattr("app.web.get_job_manager", lambda _settings: FakeManager())
    monkeypatch.setattr(
        "app.web.save_bili_cookie",
        lambda repo_root, cookie, source="unknown": captured.update(
            {
                "saved_repo_root": repo_root,
                "saved_cookie": cookie,
                "saved_source": source,
            }
        ),
    )
    client = TestClient(app)

    response = client.post(
        "/api/jobs/job-1/retry",
        data={
            "sessdata": "fresh-cookie",
            "bili_cookie": "SESSDATA=demo; bili_jct=token",
            "no_sessdata": "true",
        },
    )

    assert response.status_code == 200
    assert captured["job_id"] == "job-1"
    assert captured["overrides"] == {
        "sessdata": "fresh-cookie",
        "bili_cookie": "SESSDATA=demo; bili_jct=token",
        "no_sessdata": True,
    }
    assert captured["saved_repo_root"] == tmp_path
    assert captured["saved_cookie"] == "SESSDATA=demo; bili_jct=token"
    assert captured["saved_source"] == "web-retry"


def test_web_quickread_requires_source(tmp_path, monkeypatch):
    settings = _build_settings(tmp_path)
    _write_config_files(settings)
    monkeypatch.setattr("app.web.load_settings", lambda: settings)
    client = TestClient(app)

    response = client.post("/api/quickread", data={})

    assert response.status_code == 400


def test_web_jobs_flow_works(tmp_path, monkeypatch):
    settings = _build_settings(tmp_path)
    _write_config_files(settings)
    monkeypatch.setattr("app.web.load_settings", lambda: settings)

    workdir = settings.data_dir / "demo"
    artifacts_dir = workdir / "artifacts"
    artifacts_dir.mkdir(parents=True, exist_ok=True)
    bundle = ArtifactBundle(
        workdir=workdir,
        artifacts_dir=artifacts_dir,
        quickread_markdown=artifacts_dir / "quickread.md",
        transcript_text=artifacts_dir / "transcript.txt",
        summary_markdown=artifacts_dir / "summary.md",
        summary_json=artifacts_dir / "summary.json",
        metadata_json=artifacts_dir / "metadata.json",
    )
    for path in [
        bundle.quickread_markdown,
        bundle.transcript_text,
        bundle.summary_markdown,
        bundle.summary_json,
        bundle.metadata_json,
    ]:
        path.write_text("ok", encoding="utf-8")

    monkeypatch.setattr(
        "app.web.run_quickread",
        lambda _options: OrchestratorResult(
            source=SourceInfo(raw_source="local", platform="local", title="demo"),
            transcript=TranscriptResult(text="逐字稿", acquisition_method="Internal Whisper small"),
            summary=SummaryResult(
                one_line="一句话",
                detailed="详细",
                key_points=["a", "b"],
                provider="test",
            ),
            artifacts=bundle,
            rendered="rendered",
        ),
    )

    client = TestClient(app)
    create_response = client.post(
        "/api/jobs",
        data={
            "project_name": "demo",
            "whisper_model": "small",
            "output_format": "both",
            "platform": "local",
            "language": "zh",
            "acquisition_mode": "auto",
            "transcription_backend": "internal",
            "vision_backend": "internal",
        },
        files={"media_file": ("demo.mp4", b"123", "video/mp4")},
    )

    assert create_response.status_code == 200
    create_payload = create_response.json()
    assert create_payload["ok"] is True
    job_id = create_payload["job"]["job_id"]

    job_payload = None
    for _ in range(40):
        response = client.get(f"/api/jobs/{job_id}")
        assert response.status_code == 200
        job_payload = response.json()["job"]
        if job_payload["status"] == "completed":
            break
        time.sleep(0.05)

    assert job_payload is not None
    assert job_payload["status"] == "completed"
    assert job_payload["result"]["transcript"]["acquisition_method"] == "Internal Whisper small"

    list_response = client.get("/api/jobs")
    assert list_response.status_code == 200
    jobs = list_response.json()["jobs"]
    assert any(item["job_id"] == job_id for item in jobs)


def test_web_jobs_list_supports_pagination_and_fuzzy_query(tmp_path, monkeypatch):
    settings = _build_settings(tmp_path)
    _write_config_files(settings)
    monkeypatch.setattr("app.web.load_settings", lambda: settings)
    manager = WebJobManager(settings.data_dir / "web_ui" / "jobs.json")
    for index in range(25):
        status = "completed" if index % 2 == 0 else "failed"
        title = "needle title" if index == 7 else f"title {index:02d}"
        source = "https://example.com/special-source" if index == 12 else f"https://example.com/{index:02d}"
        job_id = f"job-{index:02d}"
        manager.records[job_id] = WebJobRecord(
            job_id=job_id,
            status=status,
            stage=status,
            progress=100,
            message=f"message {index}",
            created_at=f"2026-05-09T00:{index:02d}:00",
            updated_at=f"2026-05-09T00:{index:02d}:30",
            source=source,
            request={"source": source, "project_name": title},
            project_name=title,
            title=title,
        )
        manager.order.append(job_id)
    monkeypatch.setattr("app.web.get_job_manager", lambda _settings: manager)
    client = TestClient(app)

    first_page = client.get("/api/jobs", params={"page": 1, "page_size": 10})

    assert first_page.status_code == 200
    first_payload = first_page.json()
    assert len(first_payload["jobs"]) == 10
    assert first_payload["jobs"][0]["job_id"] == "job-24"
    assert first_payload["pagination"] == {
        "page": 1,
        "page_size": 10,
        "total": 25,
        "total_pages": 3,
        "has_prev": False,
        "has_next": True,
        "query": "",
    }
    assert first_payload["stats"]["completed"] == 13
    assert first_payload["stats"]["failed"] == 12

    third_page = client.get("/api/jobs", params={"page": 3, "page_size": 10})
    assert third_page.status_code == 200
    assert [job["job_id"] for job in third_page.json()["jobs"]] == ["job-04", "job-03", "job-02", "job-01", "job-00"]
    assert third_page.json()["pagination"]["has_next"] is False

    title_query = client.get("/api/jobs", params={"page": 1, "page_size": 10, "q": "needle"})
    assert title_query.status_code == 200
    title_payload = title_query.json()
    assert title_payload["pagination"]["total"] == 1
    assert title_payload["jobs"][0]["job_id"] == "job-07"

    source_query = client.get("/api/jobs", params={"page": 1, "page_size": 10, "q": "SPECIAL-SOURCE"})
    assert source_query.status_code == 200
    assert source_query.json()["jobs"][0]["job_id"] == "job-12"


def test_web_job_retry_delete_and_open_folder(tmp_path, monkeypatch):
    settings = _build_settings(tmp_path)
    _write_config_files(settings)
    monkeypatch.setattr("app.web.load_settings", lambda: settings)

    counter = {"value": 0}

    def fake_run(_options):
        counter["value"] += 1
        workdir = settings.data_dir / f"demo-{counter['value']}"
        artifacts_dir = workdir / "artifacts"
        artifacts_dir.mkdir(parents=True, exist_ok=True)
        bundle = ArtifactBundle(
            workdir=workdir,
            artifacts_dir=artifacts_dir,
            quickread_markdown=artifacts_dir / "quickread.md",
            transcript_text=artifacts_dir / "transcript.txt",
            summary_markdown=artifacts_dir / "summary.md",
            summary_json=artifacts_dir / "summary.json",
            metadata_json=artifacts_dir / "metadata.json",
        )
        for path in [
            bundle.quickread_markdown,
            bundle.transcript_text,
            bundle.summary_markdown,
            bundle.summary_json,
            bundle.metadata_json,
        ]:
            path.write_text("ok", encoding="utf-8")
        return OrchestratorResult(
            source=SourceInfo(raw_source="local", platform="local", title=f"demo-{counter['value']}"),
            transcript=TranscriptResult(text="逐字稿", acquisition_method="Internal Whisper base"),
            summary=SummaryResult(one_line="一句话", detailed="详细", key_points=["a"], provider="test"),
            artifacts=bundle,
            rendered="rendered",
        )

    popen_calls = []
    monkeypatch.setattr("app.web.run_quickread", fake_run)
    monkeypatch.setattr("app.web.subprocess.Popen", lambda args: popen_calls.append(args))

    client = TestClient(app)
    create_response = client.post(
        "/api/jobs",
        data={"project_name": "demo", "platform": "local", "whisper_model": "base"},
        files={"media_file": ("demo.mp4", b"123", "video/mp4")},
    )
    assert create_response.status_code == 200
    first_job_id = create_response.json()["job"]["job_id"]

    first_job = None
    for _ in range(40):
        response = client.get(f"/api/jobs/{first_job_id}")
        first_job = response.json()["job"]
        if first_job["status"] == "completed":
            break
        time.sleep(0.05)
    assert first_job is not None
    assert first_job["status"] == "completed"
    assert first_job["data_paths"]
    assert first_job["result"]["files"]["workdir"] in first_job["data_paths"]

    open_response = client.post(
        "/api/open-folder",
        params={"path": first_job["result"]["files"]["workdir"]},
    )
    assert open_response.status_code == 200
    assert popen_calls

    retry_response = client.post(f"/api/jobs/{first_job_id}/retry")
    assert retry_response.status_code == 200
    second_job_id = retry_response.json()["job"]["job_id"]
    assert second_job_id != first_job_id

    second_job = None
    for _ in range(40):
        response = client.get(f"/api/jobs/{second_job_id}")
        second_job = response.json()["job"]
        if second_job["status"] == "completed":
            break
        time.sleep(0.05)
    assert second_job is not None
    assert second_job["status"] == "completed"

    delete_response = client.delete(f"/api/jobs/{first_job_id}", params={"delete_files": "true"})
    assert delete_response.status_code == 200
    assert not Path(first_job["result"]["files"]["workdir"]).exists()

    missing_response = client.get(f"/api/jobs/{first_job_id}")
    assert missing_response.status_code == 404


def test_web_job_delete_cleans_recorded_failed_job_data_paths(tmp_path, monkeypatch):
    settings = _build_settings(tmp_path)
    _write_config_files(settings)
    monkeypatch.setattr("app.web.load_settings", lambda: settings)

    def fake_run(_options, event_callback=None):
        workdir = settings.data_dir / "failed-demo"
        artifacts_dir = workdir / "artifacts"
        media_dir = workdir / "media"
        artifacts_dir.mkdir(parents=True, exist_ok=True)
        media_dir.mkdir(parents=True, exist_ok=True)
        (artifacts_dir / "partial.txt").write_text("partial", encoding="utf-8")
        (media_dir / "partial.mp4").write_text("video", encoding="utf-8")
        if event_callback:
            event_callback(
                "prepare",
                "创建工作目录",
                {
                    "workdir": str(workdir),
                    "artifacts_dir": str(artifacts_dir),
                    "media_path": str(media_dir / "partial.mp4"),
                },
            )
        raise RuntimeError("failed after writing files")

    monkeypatch.setattr("app.web.run_quickread", fake_run)
    client = TestClient(app)

    create_response = client.post(
        "/api/jobs",
        data={"source_url": "https://example.com/demo", "project_name": "failed-demo"},
    )
    assert create_response.status_code == 200
    job_id = create_response.json()["job"]["job_id"]

    failed_job = None
    for _ in range(40):
        response = client.get(f"/api/jobs/{job_id}")
        failed_job = response.json()["job"]
        if failed_job["status"] == "failed":
            break
        time.sleep(0.05)

    assert failed_job is not None
    assert failed_job["status"] == "failed"
    assert settings.data_dir.joinpath("failed-demo").exists()
    assert str(settings.data_dir / "failed-demo") in failed_job["data_paths"]
    assert str(settings.data_dir / "failed-demo" / "artifacts") in failed_job["data_paths"]

    delete_response = client.delete(f"/api/jobs/{job_id}", params={"delete_files": "true"})

    assert delete_response.status_code == 200
    assert not settings.data_dir.joinpath("failed-demo").exists()
    assert client.get(f"/api/jobs/{job_id}").status_code == 404


def test_web_job_delete_does_not_remove_non_uploaded_local_source(tmp_path, monkeypatch):
    settings = _build_settings(tmp_path)
    _write_config_files(settings)
    monkeypatch.setattr("app.web.load_settings", lambda: settings)
    source_path = settings.data_dir / "library" / "input.mp4"
    source_path.parent.mkdir(parents=True, exist_ok=True)
    source_path.write_text("user media", encoding="utf-8")

    def fake_run(options, event_callback=None):
        workdir = settings.data_dir / "local-source-result"
        artifacts_dir = workdir / "artifacts"
        artifacts_dir.mkdir(parents=True, exist_ok=True)
        bundle = ArtifactBundle(
            workdir=workdir,
            artifacts_dir=artifacts_dir,
            quickread_markdown=artifacts_dir / "quickread.md",
            transcript_text=artifacts_dir / "transcript.txt",
            summary_markdown=artifacts_dir / "summary.md",
            summary_json=artifacts_dir / "summary.json",
            metadata_json=artifacts_dir / "metadata.json",
        )
        for path in [
            bundle.quickread_markdown,
            bundle.transcript_text,
            bundle.summary_markdown,
            bundle.summary_json,
            bundle.metadata_json,
        ]:
            path.write_text("ok", encoding="utf-8")
        return OrchestratorResult(
            source=SourceInfo(raw_source=options.source, platform="local", title="local-source"),
            transcript=TranscriptResult(text="逐字稿", acquisition_method="Internal Whisper base"),
            summary=SummaryResult(one_line="一句话", detailed="详细", key_points=["a"], provider="test"),
            artifacts=bundle,
            rendered="rendered",
        )

    monkeypatch.setattr("app.web.run_quickread", fake_run)
    client = TestClient(app)

    create_response = client.post("/api/jobs", data={"source_url": str(source_path)})
    assert create_response.status_code == 200
    job_id = create_response.json()["job"]["job_id"]

    completed_job = None
    for _ in range(40):
        response = client.get(f"/api/jobs/{job_id}")
        completed_job = response.json()["job"]
        if completed_job["status"] == "completed":
            break
        time.sleep(0.05)

    assert completed_job is not None
    assert completed_job["status"] == "completed"
    assert str(source_path) not in completed_job["data_paths"]

    delete_response = client.delete(f"/api/jobs/{job_id}", params={"delete_files": "true"})

    assert delete_response.status_code == 200
    assert source_path.exists()
    assert not settings.data_dir.joinpath("local-source-result").exists()


def test_web_job_delete_ignores_event_media_path_outside_workdir(tmp_path, monkeypatch):
    settings = _build_settings(tmp_path)
    _write_config_files(settings)
    monkeypatch.setattr("app.web.load_settings", lambda: settings)
    source_path = settings.data_dir / "library" / "event-source.mp4"
    source_path.parent.mkdir(parents=True, exist_ok=True)
    source_path.write_text("user media", encoding="utf-8")

    def fake_run(options, event_callback=None):
        workdir = settings.data_dir / "event-source-result"
        artifacts_dir = workdir / "artifacts"
        artifacts_dir.mkdir(parents=True, exist_ok=True)
        if event_callback:
            event_callback("media_ready", "媒体准备完成", {"media_path": str(source_path)})
        bundle = ArtifactBundle(
            workdir=workdir,
            artifacts_dir=artifacts_dir,
            quickread_markdown=artifacts_dir / "quickread.md",
            transcript_text=artifacts_dir / "transcript.txt",
            summary_markdown=artifacts_dir / "summary.md",
            summary_json=artifacts_dir / "summary.json",
            metadata_json=artifacts_dir / "metadata.json",
        )
        for path in [
            bundle.quickread_markdown,
            bundle.transcript_text,
            bundle.summary_markdown,
            bundle.summary_json,
            bundle.metadata_json,
        ]:
            path.write_text("ok", encoding="utf-8")
        return OrchestratorResult(
            source=SourceInfo(raw_source=options.source, platform="local", title="event-source"),
            transcript=TranscriptResult(text="逐字稿", acquisition_method="Internal Whisper base"),
            summary=SummaryResult(one_line="一句话", detailed="详细", key_points=["a"], provider="test"),
            artifacts=bundle,
            rendered="rendered",
        )

    monkeypatch.setattr("app.web.run_quickread", fake_run)
    client = TestClient(app)

    create_response = client.post("/api/jobs", data={"source_url": str(source_path)})
    assert create_response.status_code == 200
    job_id = create_response.json()["job"]["job_id"]

    completed_job = None
    for _ in range(40):
        response = client.get(f"/api/jobs/{job_id}")
        completed_job = response.json()["job"]
        if completed_job["status"] == "completed":
            break
        time.sleep(0.05)

    assert completed_job is not None
    assert completed_job["status"] == "completed"
    assert str(source_path) not in completed_job["data_paths"]

    delete_response = client.delete(f"/api/jobs/{job_id}", params={"delete_files": "true"})

    assert delete_response.status_code == 200
    assert source_path.exists()
    assert not settings.data_dir.joinpath("event-source-result").exists()


def test_web_job_retry_uses_current_saved_summary_provider_without_exposing_keys(tmp_path, monkeypatch):
    settings = _build_settings(tmp_path)
    _write_config_files(settings)
    monkeypatch.setattr("app.web.load_settings", lambda: settings)

    captured_configs = []

    def fake_run(options):
        captured_configs.append(
            (options.siliconflow_base_url, options.siliconflow_model, options.siliconflow_api_key)
        )
        workdir = settings.data_dir / f"summary-key-{len(captured_configs)}"
        artifacts_dir = workdir / "artifacts"
        artifacts_dir.mkdir(parents=True, exist_ok=True)
        bundle = ArtifactBundle(
            workdir=workdir,
            artifacts_dir=artifacts_dir,
            quickread_markdown=artifacts_dir / "quickread.md",
            transcript_text=artifacts_dir / "transcript.txt",
            summary_markdown=artifacts_dir / "summary.md",
            summary_json=artifacts_dir / "summary.json",
            metadata_json=artifacts_dir / "metadata.json",
        )
        for path in [
            bundle.quickread_markdown,
            bundle.transcript_text,
            bundle.summary_markdown,
            bundle.summary_json,
            bundle.metadata_json,
        ]:
            path.write_text("ok", encoding="utf-8")
        return OrchestratorResult(
            source=SourceInfo(raw_source=options.source, platform="local", title="summary-key"),
            transcript=TranscriptResult(text="逐字稿", acquisition_method="Internal Whisper base"),
            summary=SummaryResult(one_line="一句话", detailed="详细", key_points=["a"], provider="test"),
            artifacts=bundle,
            rendered="rendered",
        )

    monkeypatch.setattr("app.web.run_quickread", fake_run)
    client = TestClient(app)

    create_response = client.post(
        "/api/jobs",
        data={
            "source_url": "https://example.com/demo",
            "summary_api_base": "https://llm.example.com/v1/chat/completions",
            "summary_api_key": "sk-summary",
            "summary_model": "demo-summary-model",
        },
    )
    assert create_response.status_code == 200
    first_job_id = create_response.json()["job"]["job_id"]

    first_job = None
    for _ in range(40):
        response = client.get(f"/api/jobs/{first_job_id}")
        first_job = response.json()["job"]
        if first_job["status"] == "completed":
            break
        time.sleep(0.05)
    assert first_job is not None
    assert first_job["status"] == "completed"
    assert "summary_api_key" not in first_job["request"]
    history_text = (settings.data_dir / "web_ui" / "jobs.json").read_text(encoding="utf-8")
    assert "sk-summary" not in history_text

    save_response = client.post(
        "/api/preferences/summary-openai",
        data={
            "summary_api_base": "https://current-default.example.com/v1/chat/completions",
            "summary_api_key": "sk-current-default",
            "summary_model": "current-default-model",
        },
    )
    assert save_response.status_code == 200

    retry_response = client.post(f"/api/jobs/{first_job_id}/retry")
    assert retry_response.status_code == 200
    second_job_id = retry_response.json()["job"]["job_id"]

    second_job = None
    for _ in range(40):
        response = client.get(f"/api/jobs/{second_job_id}")
        second_job = response.json()["job"]
        if second_job["status"] == "completed":
            break
        time.sleep(0.05)
    assert second_job is not None
    assert second_job["status"] == "completed"
    assert "summary_api_key" not in second_job["request"]
    assert second_job["request"]["summary_api_base"] == "https://current-default.example.com/v1/chat/completions"
    assert second_job["request"]["summary_model"] == "current-default-model"
    assert captured_configs == [
        ("https://llm.example.com/v1/chat/completions", "demo-summary-model", "sk-summary"),
        ("https://current-default.example.com/v1/chat/completions", "current-default-model", "sk-current-default"),
    ]


def test_build_open_folder_command_cross_platform(monkeypatch, tmp_path):
    folder = tmp_path
    monkeypatch.setattr("app.web.sys.platform", "win32")
    assert build_open_folder_command(folder) == ["explorer.exe", str(folder)]

    monkeypatch.setattr("app.web.sys.platform", "darwin")
    monkeypatch.setattr("app.web.shutil.which", lambda name: "/usr/bin/open" if name == "open" else None)
    assert build_open_folder_command(folder) == ["open", str(folder)]

    monkeypatch.setattr("app.web.sys.platform", "linux")
    monkeypatch.setattr("app.web.shutil.which", lambda name: "/usr/bin/xdg-open" if name == "xdg-open" else None)
    assert build_open_folder_command(folder) == ["xdg-open", str(folder)]


def test_web_queue_progress_and_cancel(tmp_path, monkeypatch):
    settings = _build_settings(tmp_path)
    _write_config_files(settings)
    monkeypatch.setattr("app.web.load_settings", lambda: settings)

    def slow_run(_options):
        time.sleep(0.25)
        workdir = settings.data_dir / f"job-{time.time_ns()}"
        artifacts_dir = workdir / "artifacts"
        artifacts_dir.mkdir(parents=True, exist_ok=True)
        bundle = ArtifactBundle(
            workdir=workdir,
            artifacts_dir=artifacts_dir,
            quickread_markdown=artifacts_dir / "quickread.md",
            transcript_text=artifacts_dir / "transcript.txt",
            summary_markdown=artifacts_dir / "summary.md",
            summary_json=artifacts_dir / "summary.json",
            metadata_json=artifacts_dir / "metadata.json",
        )
        for path in [
            bundle.quickread_markdown,
            bundle.transcript_text,
            bundle.summary_markdown,
            bundle.summary_json,
            bundle.metadata_json,
        ]:
            path.write_text("ok", encoding="utf-8")
        return OrchestratorResult(
            source=SourceInfo(raw_source="local", platform="local", title="slow"),
            transcript=TranscriptResult(text="逐字稿", acquisition_method="Internal Whisper base"),
            summary=SummaryResult(one_line="一句话", detailed="详细", key_points=["a"], provider="test"),
            artifacts=bundle,
            rendered="rendered",
        )

    monkeypatch.setattr("app.web.run_quickread", slow_run)
    client = TestClient(app)

    job_ids = []
    for _ in range(3):
        response = client.post(
            "/api/jobs",
            data={"project_name": "demo", "platform": "local", "whisper_model": "base"},
            files={"media_file": ("demo.mp4", b"123", "video/mp4")},
        )
        assert response.status_code == 200
        payload = response.json()["job"]
        job_ids.append(payload["job_id"])

    queued_job = None
    for _ in range(40):
        response = client.get(f"/api/jobs/{job_ids[2]}")
        queued_job = response.json()["job"]
        if queued_job["status"] == "queued":
            break
        time.sleep(0.02)

    assert queued_job is not None
    assert queued_job["status"] == "queued"
    assert queued_job["queue_position"] == 2
    assert queued_job["can_cancel"] is True
    assert queued_job["progress"] == 5

    cancel_response = client.post(f"/api/jobs/{job_ids[2]}/cancel")
    assert cancel_response.status_code == 200
    cancelled = cancel_response.json()["job"]
    assert cancelled["status"] == "cancelled"
    assert cancelled["can_retry"] is True

    bootstrap_response = client.get("/api/bootstrap")
    assert bootstrap_response.status_code == 200
    stats = bootstrap_response.json()["stats"]
    assert stats["cancelled"] >= 1


def test_web_job_cancel_terminates_running_worker_process(tmp_path):
    manager = WebJobManager(tmp_path / "jobs.json")
    command = [sys.executable, "-c", "import time; time.sleep(60)"]
    kwargs = {}
    if sys.platform != "win32":
        kwargs["start_new_session"] = True
    process = subprocess.Popen(command, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, **kwargs)
    record = WebJobRecord(
        job_id="job-running",
        status="running",
        stage="processing",
        progress=55,
        message="running",
        created_at="2026-05-09T00:00:00",
        updated_at="2026-05-09T00:00:00",
        source="local",
        request={"source": "local"},
        events=[],
        worker_pid=process.pid,
    )

    try:
        with manager.lock:
            manager.records[record.job_id] = record
            manager.order.append(record.job_id)
            manager.running_processes[record.job_id] = process
        cancelled = manager.cancel(record.job_id)
        assert cancelled["status"] == "cancelled"
        assert cancelled["can_cancel"] is False
        assert process.wait(timeout=5) is not None
    finally:
        if process.poll() is None:
            process.kill()
            process.wait(timeout=5)


def test_web_job_records_worker_input_failure(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    settings = _build_settings(tmp_path)
    manager = WebJobManager(tmp_path / "jobs.json")
    values = {"source": "https://example.com/demo"}

    def fail_input(*_args: object, **_kwargs: object) -> None:
        raise PermissionError("worker input is not writable")

    with manager.executor:
        monkeypatch.setattr(manager.executor, "submit", lambda *_args: None)
        monkeypatch.setattr("app.web._write_worker_input", fail_input)
        queued = manager.submit(settings, values)

        manager._run_job_subprocess(settings, queued["job_id"], values)

    job = manager.get_job(queued["job_id"])
    assert job["status"] == "failed"
    assert job["error"] == "worker input is not writable"
    assert job["worker_pid"] is None


def test_web_job_terminates_worker_after_monitor_failure(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    settings = _build_settings(tmp_path)
    manager = WebJobManager(tmp_path / "jobs.json")
    values = {"source": "https://example.com/demo"}
    process = SimpleNamespace(pid=12345, returncode=None)
    process.poll = lambda: process.returncode
    terminated_pids = []

    def fail_events(*_args: object, **_kwargs: object) -> None:
        raise OSError("worker event read failed")

    def terminate_worker(pid: int, **_kwargs: object) -> None:
        terminated_pids.append(pid)
        process.returncode = -1

    with manager.executor:
        monkeypatch.setattr(manager.executor, "submit", lambda *_args: None)
        monkeypatch.setattr("app.web._start_worker_process", lambda *_args, **_kwargs: process)
        monkeypatch.setattr("app.web._terminate_process_tree", terminate_worker)
        monkeypatch.setattr(manager, "_drain_worker_events", fail_events)
        queued = manager.submit(settings, values)

        manager._run_job_subprocess(settings, queued["job_id"], values)

    job = manager.get_job(queued["job_id"])
    assert job["status"] == "failed"
    assert job["error"] == "worker event read failed"
    assert terminated_pids == [process.pid]
    assert not manager.running_processes


def test_web_worker_input_does_not_persist_credentials(tmp_path, monkeypatch):
    settings = _build_settings(tmp_path)
    input_path = tmp_path / "input.json"
    values = {
        "source": "https://example.com/demo",
        "summary_api_key": "sk-summary",
        "vision_api_key": "sk-vision",
        "bili_cookie": "SESSDATA=secret",
        "sessdata": "sess-secret",
        "project_name": "demo",
    }
    settings.siliconflow_api_key = "settings-summary"
    settings.vision_api_key = "settings-vision"
    settings.bili_cookie = "settings-cookie"
    settings.sessdata = "settings-sess"

    from app import web

    web._write_worker_input(input_path, settings, values)
    payload = json.loads(input_path.read_text(encoding="utf-8"))

    serialized = input_path.read_text(encoding="utf-8")
    for secret in [
        "sk-summary",
        "sk-vision",
        "SESSDATA=secret",
        "sess-secret",
        "settings-summary",
        "settings-vision",
        "settings-cookie",
        "settings-sess",
    ]:
        assert secret not in serialized
    assert payload["values"]["project_name"] == "demo"
    assert "summary_api_key" not in payload["values"]
    assert payload["settings"]["siliconflow_api_key"] is None
    assert "summary_api_key" not in payload["settings"]
    _settings_from_payload(payload["settings"])

    env = web._build_worker_env(settings, values)

    assert env["VIVID_WORKER_SUMMARY_API_KEY"] == "sk-summary"
    assert env["VIVID_WORKER_VISION_API_KEY"] == "sk-vision"
    assert env["VIVID_WORKER_BILI_COOKIE"] == "SESSDATA=secret"
    assert env["VIVID_WORKER_SESSDATA"] == "sess-secret"


def test_web_worker_env_uses_project_temp_without_changing_parent(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    from app import web

    settings = _build_settings(tmp_path)
    settings.data_dir = tmp_path / "custom-output"
    for name in ("TEMP", "TMP", "TMPDIR"):
        monkeypatch.setenv(name, "unwritable-user-temp")

    env = web._build_worker_env(settings, {})

    expected = settings.repo_root / "data" / ".vivid" / "tmp"
    assert expected.is_dir()
    assert all(env[name] == str(expected) for name in ("TEMP", "TMP", "TMPDIR"))
    assert all(web.os.environ[name] == "unwritable-user-temp" for name in ("TEMP", "TMP", "TMPDIR"))


def test_web_worker_env_does_not_reuse_settings_summary_key_for_override(tmp_path):
    settings = _build_settings(tmp_path)
    settings.siliconflow_api_key = "settings-summary"
    values = {
        "source": "https://example.com/demo",
        "summary_api_base": "https://changed.example.com/v1/chat/completions",
        "summary_model": "changed-model",
    }

    from app import web

    env = web._build_worker_env(settings, values)

    assert "VIVID_WORKER_SUMMARY_API_KEY" not in env


def test_web_job_load_marks_running_jobs_interrupted(tmp_path, monkeypatch):
    history_path = tmp_path / "jobs.json"
    history_path.write_text(
        """[
  {
    "job_id": "stale",
    "status": "running",
    "stage": "processing",
    "progress": 55,
    "message": "running",
    "created_at": "2026-05-09T00:00:00",
    "updated_at": "2026-05-09T00:00:00",
    "source": "local",
    "request": {"source": "local"},
    "worker_pid": 12345
  }
]
""",
        encoding="utf-8",
    )

    from app import web

    terminated_pids = []
    monkeypatch.setattr(web, "_terminate_process_tree", lambda pid: terminated_pids.append(pid))
    manager = WebJobManager(history_path)
    job = manager.get_job("stale")

    assert job is not None
    assert job["status"] == "failed"
    assert job["worker_pid"] is None
    assert "重启" in job["error"]
    assert terminated_pids == [12345]


def test_web_job_manager_defaults_to_single_worker(tmp_path):
    manager = __import__("app.web", fromlist=["WebJobManager"]).WebJobManager(tmp_path / "jobs.json")

    assert manager.executor._max_workers == 1


def test_web_job_manager_accepts_configured_worker_count(tmp_path):
    manager = __import__("app.web", fromlist=["WebJobManager"]).WebJobManager(
        tmp_path / "jobs.json",
        max_workers=3,
    )

    assert manager.executor._max_workers == 3


def test_web_job_events_stream(tmp_path, monkeypatch):
    settings = _build_settings(tmp_path)
    _write_config_files(settings)
    monkeypatch.setattr("app.web.load_settings", lambda: settings)

    def fake_run(_options, event_callback=None):
        if event_callback:
            event_callback("download", "开始下载媒体", {"platform": "douyin"})
            event_callback("transcription", "开始 Whisper 转录", {"model": "base"})
            event_callback("summarize", "开始生成总结")
        workdir = settings.data_dir / "events-demo"
        artifacts_dir = workdir / "artifacts"
        artifacts_dir.mkdir(parents=True, exist_ok=True)
        bundle = ArtifactBundle(
            workdir=workdir,
            artifacts_dir=artifacts_dir,
            quickread_markdown=artifacts_dir / "quickread.md",
            transcript_text=artifacts_dir / "transcript.txt",
            summary_markdown=artifacts_dir / "summary.md",
            summary_json=artifacts_dir / "summary.json",
            metadata_json=artifacts_dir / "metadata.json",
        )
        for path in [
            bundle.quickread_markdown,
            bundle.transcript_text,
            bundle.summary_markdown,
            bundle.summary_json,
            bundle.metadata_json,
        ]:
            path.write_text("ok", encoding="utf-8")
        return OrchestratorResult(
            source=SourceInfo(raw_source="local", platform="douyin", title="events-demo"),
            transcript=TranscriptResult(text="逐字稿", acquisition_method="Internal Whisper base"),
            summary=SummaryResult(one_line="一句话", detailed="详细", key_points=["a"], provider="test"),
            artifacts=bundle,
            rendered="rendered",
        )

    monkeypatch.setattr("app.web.run_quickread", fake_run)
    client = TestClient(app)
    response = client.post(
        "/api/jobs",
        data={"project_name": "demo", "platform": "douyin"},
        files={"media_file": ("demo.mp4", b"123", "video/mp4")},
    )
    assert response.status_code == 200
    job_id = response.json()["job"]["job_id"]

    job = None
    for _ in range(40):
        detail = client.get(f"/api/jobs/{job_id}")
        job = detail.json()["job"]
        if job["status"] == "completed":
            break
        time.sleep(0.05)

    assert job is not None
    assert job["status"] == "completed"
    stages = [event["stage"] for event in job["events"]]
    assert "download" in stages
    assert "transcription" in stages
    assert "summarize" in stages


def test_web_job_sse_endpoint(tmp_path, monkeypatch):
    settings = _build_settings(tmp_path)
    _write_config_files(settings)
    monkeypatch.setattr("app.web.load_settings", lambda: settings)

    def fake_run(_options, event_callback=None):
        if event_callback:
            event_callback("download", "开始下载媒体")
            event_callback("summarize", "开始生成总结")
        workdir = settings.data_dir / "sse-demo"
        artifacts_dir = workdir / "artifacts"
        artifacts_dir.mkdir(parents=True, exist_ok=True)
        bundle = ArtifactBundle(
            workdir=workdir,
            artifacts_dir=artifacts_dir,
            quickread_markdown=artifacts_dir / "quickread.md",
            transcript_text=artifacts_dir / "transcript.txt",
            summary_markdown=artifacts_dir / "summary.md",
            summary_json=artifacts_dir / "summary.json",
            metadata_json=artifacts_dir / "metadata.json",
        )
        for path in [
            bundle.quickread_markdown,
            bundle.transcript_text,
            bundle.summary_markdown,
            bundle.summary_json,
            bundle.metadata_json,
        ]:
            path.write_text("ok", encoding="utf-8")
        return OrchestratorResult(
            source=SourceInfo(raw_source="local", platform="local", title="sse-demo"),
            transcript=TranscriptResult(text="逐字稿", acquisition_method="Internal Whisper base"),
            summary=SummaryResult(one_line="一句话", detailed="详细", key_points=["a"], provider="test"),
            artifacts=bundle,
            rendered="rendered",
        )

    monkeypatch.setattr("app.web.run_quickread", fake_run)
    client = TestClient(app)
    create_response = client.post(
        "/api/jobs",
        data={"project_name": "demo", "platform": "local"},
        files={"media_file": ("demo.mp4", b"123", "video/mp4")},
    )
    assert create_response.status_code == 200
    job_id = create_response.json()["job"]["job_id"]

    with client.stream("GET", f"/api/jobs/{job_id}/events") as response:
        assert response.status_code == 200
        body = "".join(response.iter_text())

    assert "event: job" in body
    assert "\"status\": \"completed\"" in body


def test_web_batch_urls_create_multiple_jobs(tmp_path, monkeypatch):
    settings = _build_settings(tmp_path)
    _write_config_files(settings)
    monkeypatch.setattr("app.web.load_settings", lambda: settings)

    calls = []

    def fake_run(options):
        calls.append((options.source, options.whisper_model, str(options.data_dir)))
        workdir = settings.data_dir / f"batch-{len(calls)}"
        artifacts_dir = workdir / "artifacts"
        artifacts_dir.mkdir(parents=True, exist_ok=True)
        bundle = ArtifactBundle(
            workdir=workdir,
            artifacts_dir=artifacts_dir,
            quickread_markdown=artifacts_dir / "quickread.md",
            transcript_text=artifacts_dir / "transcript.txt",
            summary_markdown=artifacts_dir / "summary.md",
            summary_json=artifacts_dir / "summary.json",
            metadata_json=artifacts_dir / "metadata.json",
        )
        for path in [
            bundle.quickread_markdown,
            bundle.transcript_text,
            bundle.summary_markdown,
            bundle.summary_json,
            bundle.metadata_json,
        ]:
            path.write_text("ok", encoding="utf-8")
        return OrchestratorResult(
            source=SourceInfo(raw_source=options.source, platform="douyin", title=f"batch-{len(calls)}"),
            transcript=TranscriptResult(text="逐字稿", acquisition_method=f"Internal Whisper {options.whisper_model}"),
            summary=SummaryResult(one_line="一句话", detailed="详细", key_points=["a"], provider="test"),
            artifacts=bundle,
            rendered="rendered",
        )

    monkeypatch.setattr("app.web.run_quickread", fake_run)
    client = TestClient(app)
    response = client.post(
        "/api/jobs",
        data={
            "source_urls": "https://example.com/1\n\nhttps://example.com/2\nhttps://example.com/1",
            "project_name": "batch-demo",
            "platform": "douyin",
            "whisper_model": "small",
            "data_dir": str(settings.data_dir),
        },
    )

    assert response.status_code == 200
    payload = response.json()
    assert payload["ok"] is True
    assert payload["batch"]["count"] == 2
    assert len(payload["jobs"]) == 2

    job_ids = [job["job_id"] for job in payload["jobs"]]
    completed = set()
    for _ in range(40):
        for job_id in job_ids:
            detail = client.get(f"/api/jobs/{job_id}")
            assert detail.status_code == 200
            job = detail.json()["job"]
            if job["status"] == "completed":
                completed.add(job_id)
                assert job["request"]["whisper_model"] == "small"
                assert Path(job["request"]["data_dir"]).resolve() == settings.data_dir.resolve()
        if len(completed) == 2:
            break
        time.sleep(0.05)

    assert len(completed) == 2
    assert {item[0] for item in calls} == {"https://example.com/1", "https://example.com/2"}
    assert all(item[1] == "small" for item in calls)


def test_web_batch_urls_run_serially_with_multiple_workers(tmp_path, monkeypatch):
    settings = _build_settings(tmp_path)
    settings.web_max_workers = 3
    _write_config_files(settings)
    monkeypatch.setattr("app.web.load_settings", lambda: settings)

    lock = Lock()
    active = {"count": 0, "max": 0}
    started: list[str] = []
    finished: list[str] = []

    def fake_run(options):
        with lock:
            active["count"] += 1
            active["max"] = max(active["max"], active["count"])
            started.append(options.source)
        time.sleep(0.05)
        with lock:
            finished.append(options.source)
            index = len(finished)
            active["count"] -= 1
        workdir = settings.data_dir / f"serial-batch-{index}"
        artifacts_dir = workdir / "artifacts"
        artifacts_dir.mkdir(parents=True, exist_ok=True)
        bundle = ArtifactBundle(
            workdir=workdir,
            artifacts_dir=artifacts_dir,
            quickread_markdown=artifacts_dir / "quickread.md",
            transcript_text=artifacts_dir / "transcript.txt",
            summary_markdown=artifacts_dir / "summary.md",
            summary_json=artifacts_dir / "summary.json",
            metadata_json=artifacts_dir / "metadata.json",
        )
        for path in [
            bundle.quickread_markdown,
            bundle.transcript_text,
            bundle.summary_markdown,
            bundle.summary_json,
            bundle.metadata_json,
        ]:
            path.write_text("ok", encoding="utf-8")
        return OrchestratorResult(
            source=SourceInfo(raw_source=options.source, platform="douyin", title=f"serial-{index}"),
            transcript=TranscriptResult(text="逐字稿", acquisition_method=f"Internal Whisper {options.whisper_model}"),
            summary=SummaryResult(one_line="一句话", detailed="详细", key_points=["a"], provider="test"),
            artifacts=bundle,
            rendered="rendered",
        )

    monkeypatch.setattr("app.web.run_quickread", fake_run)
    client = TestClient(app)
    response = client.post(
        "/api/jobs",
        data={
            "source_urls": "\n".join(
                [
                    "https://example.com/1",
                    "https://example.com/2",
                    "https://example.com/3",
                ]
            ),
            "platform": "douyin",
            "data_dir": str(settings.data_dir),
        },
    )

    assert response.status_code == 200
    job_ids = [job["job_id"] for job in response.json()["jobs"]]
    completed = set()
    for _ in range(80):
        for job_id in job_ids:
            detail = client.get(f"/api/jobs/{job_id}")
            assert detail.status_code == 200
            if detail.json()["job"]["status"] == "completed":
                completed.add(job_id)
        if len(completed) == 3:
            break
        time.sleep(0.05)

    assert len(completed) == 3
    assert active["max"] == 1
    assert started == [
        "https://example.com/1",
        "https://example.com/2",
        "https://example.com/3",
    ]
    assert finished == started


def test_web_batch_export_returns_zip(tmp_path, monkeypatch):
    settings = _build_settings(tmp_path)
    _write_config_files(settings)
    monkeypatch.setattr("app.web.load_settings", lambda: settings)

    counter = {"value": 0}

    def fake_run(options):
        counter["value"] += 1
        workdir = settings.data_dir / f"export-{counter['value']}"
        artifacts_dir = workdir / "artifacts"
        artifacts_dir.mkdir(parents=True, exist_ok=True)
        bundle = ArtifactBundle(
            workdir=workdir,
            artifacts_dir=artifacts_dir,
            quickread_markdown=artifacts_dir / "quickread.md",
            transcript_text=artifacts_dir / "transcript.txt",
            summary_markdown=artifacts_dir / "summary.md",
            summary_json=artifacts_dir / "summary.json",
            metadata_json=artifacts_dir / "metadata.json",
        )
        for path in [
            bundle.quickread_markdown,
            bundle.transcript_text,
            bundle.summary_markdown,
            bundle.summary_json,
            bundle.metadata_json,
        ]:
            path.write_text(f"{options.source}-{path.name}", encoding="utf-8")
        return OrchestratorResult(
            source=SourceInfo(raw_source=options.source, platform="douyin", title=f"export-{counter['value']}"),
            transcript=TranscriptResult(text="逐字稿", acquisition_method="Internal Whisper base"),
            summary=SummaryResult(one_line="一句话", detailed="详细", key_points=["a"], provider="test"),
            artifacts=bundle,
            rendered="rendered",
        )

    monkeypatch.setattr("app.web.run_quickread", fake_run)
    client = TestClient(app)
    create_response = client.post(
        "/api/jobs",
        data={
            "source_urls": "https://example.com/a\nhttps://example.com/b",
            "project_name": "export-demo",
            "platform": "douyin",
        },
    )
    assert create_response.status_code == 200
    job_ids = [job["job_id"] for job in create_response.json()["jobs"]]

    for _ in range(40):
        statuses = []
        for job_id in job_ids:
            detail = client.get(f"/api/jobs/{job_id}")
            statuses.append(detail.json()["job"]["status"])
        if all(status == "completed" for status in statuses):
            break
        time.sleep(0.05)

    export_response = client.post("/api/jobs/export", json={"job_ids": job_ids})

    assert export_response.status_code == 200
    assert export_response.headers["content-type"].startswith("application/zip")
    assert "attachment" in export_response.headers.get("content-disposition", "").lower()

    with ZipFile(io.BytesIO(export_response.content)) as archive:
        names = archive.namelist()

    assert "manifest.json" in names
    assert any(name.endswith("/artifacts/quickread.md") for name in names)
    assert any(name.endswith("/artifacts/transcript.txt") for name in names)


def test_web_job_continue_from_summarize(tmp_path, monkeypatch):
    settings = _build_settings(tmp_path)
    _write_config_files(settings)
    monkeypatch.setattr("app.web.load_settings", lambda: settings)
    captured_keys = []

    def fake_run(options, event_callback=None):
        captured_keys.append(options.siliconflow_api_key)
        if not options.resume_stage:
            workdir = settings.data_dir / "continue-demo"
            if event_callback:
                event_callback("prepare", "创建工作目录", {"workdir": str(workdir)})
            artifacts_dir = workdir / "artifacts"
            artifacts_dir.mkdir(parents=True, exist_ok=True)
            media_path = workdir / "media" / "demo.mp4"
            media_path.parent.mkdir(parents=True, exist_ok=True)
            media_path.write_text("video", encoding="utf-8")
            save_run_state(
                workdir,
                {
                    "source": options.source,
                    "platform": "douyin",
                    "title": "continue-demo",
                    "workdir": str(workdir),
                    "media_path": str(media_path),
                    "transcript": {
                        "text": "已有逐字稿",
                        "acquisition_method": "Internal Whisper base",
                        "media_path": str(media_path),
                        "audio_path": None,
                    },
                    "last_completed_stage": "title",
                },
            )
            raise RuntimeError("summary failed")
        assert options.resume_stage == "summarize"
        assert options.resume_workdir == settings.data_dir / "continue-demo"
        workdir = options.resume_workdir
        if event_callback:
            event_callback("prepare", "加载断点工作目录", {"workdir": str(workdir)})
        artifacts_dir = workdir / "artifacts"
        artifacts_dir.mkdir(parents=True, exist_ok=True)
        bundle = ArtifactBundle(
            workdir=workdir,
            artifacts_dir=artifacts_dir,
            quickread_markdown=artifacts_dir / "quickread.md",
            transcript_text=artifacts_dir / "transcript.txt",
            summary_markdown=artifacts_dir / "summary.md",
            summary_json=artifacts_dir / "summary.json",
            metadata_json=artifacts_dir / "metadata.json",
        )
        for path in [
            bundle.quickread_markdown,
            bundle.transcript_text,
            bundle.summary_markdown,
            bundle.summary_json,
            bundle.metadata_json,
        ]:
            path.write_text("ok", encoding="utf-8")
        return OrchestratorResult(
            source=SourceInfo(raw_source=options.source, platform="douyin", title="continue-demo"),
            transcript=TranscriptResult(text="已有逐字稿", acquisition_method="Internal Whisper base"),
            summary=SummaryResult(one_line="一句话", detailed="详细", key_points=["a"], provider="test"),
            artifacts=bundle,
            rendered="rendered",
        )

    monkeypatch.setattr("app.web.run_quickread", fake_run)
    client = TestClient(app)

    create_response = client.post(
        "/api/jobs",
        data={
            "source_url": "https://example.com/demo",
            "project_name": "continue-demo",
            "platform": "douyin",
            "summary_api_base": "https://llm.example.com/v1/chat/completions",
            "summary_api_key": "sk-summary",
            "summary_model": "demo-summary-model",
        },
    )
    assert create_response.status_code == 200
    failed_job_id = create_response.json()["job"]["job_id"]

    failed_job = None
    for _ in range(40):
        detail = client.get(f"/api/jobs/{failed_job_id}")
        failed_job = detail.json()["job"]
        if failed_job["status"] == "failed":
            break
        time.sleep(0.05)

    assert failed_job is not None
    assert failed_job["status"] == "failed"
    assert failed_job["can_continue"] is True
    assert "summarize" in failed_job["available_resume_stages"]

    save_response = client.post(
        "/api/preferences/summary-openai",
        data={
            "summary_api_base": "https://current-default.example.com/v1/chat/completions",
            "summary_api_key": "sk-current-default",
            "summary_model": "current-default-model",
        },
    )
    assert save_response.status_code == 200

    continue_response = client.post(
        f"/api/jobs/{failed_job_id}/continue",
        data={"resume_stage": "summarize"},
    )
    assert continue_response.status_code == 200
    resumed_job_id = continue_response.json()["job"]["job_id"]
    assert resumed_job_id != failed_job_id

    resumed_job = None
    for _ in range(40):
        detail = client.get(f"/api/jobs/{resumed_job_id}")
        resumed_job = detail.json()["job"]
        if resumed_job["status"] == "completed":
            break
        time.sleep(0.05)

    assert resumed_job is not None
    assert resumed_job["status"] == "completed"
    assert "summary_api_key" not in failed_job["request"]
    assert "summary_api_key" not in resumed_job["request"]
    assert resumed_job["request"]["summary_api_base"] == "https://current-default.example.com/v1/chat/completions"
    assert resumed_job["request"]["summary_model"] == "current-default-model"
    assert captured_keys == ["sk-summary", "sk-current-default"]


def test_web_job_exposes_failure_chain(tmp_path, monkeypatch):
    settings = _build_settings(tmp_path)
    _write_config_files(settings)
    monkeypatch.setattr("app.web.load_settings", lambda: settings)

    def fake_run(_options, event_callback=None):
        if event_callback:
            event_callback("subtitle_failed", "字幕提取失败", {"error": "subtitle broken"})
            event_callback("transcription_fallback", "改走转录")
        workdir = settings.data_dir / "failure-chain-demo"
        artifacts_dir = workdir / "artifacts"
        artifacts_dir.mkdir(parents=True, exist_ok=True)
        bundle = ArtifactBundle(
            workdir=workdir,
            artifacts_dir=artifacts_dir,
            quickread_markdown=artifacts_dir / "quickread.md",
            transcript_text=artifacts_dir / "transcript.txt",
            summary_markdown=artifacts_dir / "summary.md",
            summary_json=artifacts_dir / "summary.json",
            metadata_json=artifacts_dir / "metadata.json",
        )
        for path in [
            bundle.quickread_markdown,
            bundle.transcript_text,
            bundle.summary_markdown,
            bundle.summary_json,
            bundle.metadata_json,
        ]:
            path.write_text("ok", encoding="utf-8")
        return OrchestratorResult(
            source=SourceInfo(raw_source="https://example.com/video", platform="bilibili", title="failure-chain-demo"),
            transcript=TranscriptResult(text="逐字稿", acquisition_method="Internal Whisper base"),
            summary=SummaryResult(one_line="一句话", detailed="详细", key_points=["a"], provider="test"),
            artifacts=bundle,
            rendered="rendered",
        )

    monkeypatch.setattr("app.web.run_quickread", fake_run)
    client = TestClient(app)

    create_response = client.post(
        "/api/jobs",
        data={"source_url": "https://example.com/video", "project_name": "failure-chain-demo", "platform": "bilibili"},
    )
    assert create_response.status_code == 200
    job_id = create_response.json()["job"]["job_id"]

    job = None
    for _ in range(40):
        detail = client.get(f"/api/jobs/{job_id}")
        job = detail.json()["job"]
        if job["status"] == "completed":
            break
        time.sleep(0.05)

    assert job is not None
    assert job["failure_chain"]
    assert job["failure_chain"][0]["stage"] == "subtitle_failed"
    assert job["failure_chain"][0]["error"] == "subtitle broken"
    assert job["error_summary"]["has_issues"] is True
    assert job["error_summary"]["items"]


def test_web_job_does_not_classify_sessdata_style_errors(tmp_path, monkeypatch):
    settings = _build_settings(tmp_path)
    _write_config_files(settings)
    monkeypatch.setattr("app.web.load_settings", lambda: settings)

    def fake_run(_options, event_callback=None):
        raise RuntimeError("sessdata expired while downloading")

    monkeypatch.setattr("app.web.run_quickread", fake_run)
    client = TestClient(app)

    create_response = client.post(
        "/api/jobs",
        data={"source_url": "https://www.bilibili.com/video/BV1xx", "platform": "bilibili"},
    )
    assert create_response.status_code == 200
    job_id = create_response.json()["job"]["job_id"]

    job = None
    for _ in range(40):
        detail = client.get(f"/api/jobs/{job_id}")
        job = detail.json()["job"]
        if job["status"] == "failed":
            break
        time.sleep(0.05)

    assert job is not None
    assert job["status"] == "failed"
    assert job["error_code"] is None
    assert job["requires_user_input"] is False
    assert job["can_continue_without_sessdata"] is False
    assert job["user_prompt"] is None
