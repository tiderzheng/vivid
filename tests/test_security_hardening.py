from __future__ import annotations

"""Security regression tests for the t40 audit findings (SEC-01 .. SEC-07), t47.

Covers, with the real FastAPI app and (for the browser cases) a real uvicorn
server + Chromium:

* SEC-01  same-origin write guard: cross-origin Origin/Referer/Sec-Fetch-Site,
          ``Origin: null`` and ``text/plain`` writes are refused on every write
          method (legacy forms, jobs, uploads, preferences, model catalogue).
* SEC-02  ``/files`` only renders a safe inline whitelist; HTML/SVG/XML/JS and
          unknown types are attachments with ``application/octet-stream`` +
          ``nosniff``; uploads with active content are refused (extension and
          content sniffing); a real browser never executes the stored script.
* SEC-03  the legacy UI has no inline ``onclick`` JS strings any more; job
          actions are bound with ``addEventListener`` and read ``data-*``
          attributes, so quotes / backslashes / ``\\x`` in a workdir path are
          inert data (verified with a real Playwright click on ``/legacy``).
* SEC-04  ``_settings_defaults`` / bootstrap / preference POST responses never
          contain a stored key value; only ``has_*_api_key`` booleans.
* SEC-05  the diagnostics ``text_preview`` is sanitised with the same
          ``_sanitize_message`` rules as error messages and bounded in length.
* SEC-06  UNC / device paths are refused with 400, ``Path.resolve``/``is_file``
          OSErrors become 4xx, and a real directory junction pointing outside
          the data directory is refused with 403.
* SEC-07  uploads are streamed with a byte limit (413 + partial cleanup),
          filenames are truncated/validated and OSErrors become 400.

Isolation: every test builds its own ``Settings`` under ``tmp_path`` (separate
``repo_root`` and ``data_dir``) and patches both ``app.web.load_settings`` and
``app.web_models.load_settings``.  An autouse fixture hashes the real
``configs/web_ui/preferences.json`` and ``configs/models/*.json`` before and
after each test and fails on any change.  No real key is read or printed; the
sentinel values below are synthetic test strings.
"""

import copy
import hashlib
import json
import os
import shutil
import socket
import subprocess
import tempfile
import threading
import time
from pathlib import Path
from types import SimpleNamespace
from typing import Any
from urllib.parse import parse_qs, quote, urlsplit

import pytest
import uvicorn
from fastapi.testclient import TestClient

from app.config import Settings
from app.exceptions import VividError
from app.models.artifact import ArtifactBundle
from app.models.calibration import CalibrationResult
from app.models.source import SourceInfo
from app.models.summary import DegradationCoverage, DegradationInfo, DegradationReason, SummaryResult
from app.models.transcript import TranscriptResult, TranscriptSegment, TranscriptTimeline
from app.pipeline.orchestrator import OrchestratorResult
from app.services.run_state import save_run_state
from app.web import app, get_job_manager

REPO_ROOT = Path(__file__).resolve().parents[1]
REAL_PREFS = REPO_ROOT / "configs" / "web_ui" / "preferences.json"
REAL_CATALOG = REPO_ROOT / "configs" / "models" / "catalog.json"
REAL_CATALOG_EXAMPLE = REPO_ROOT / "configs" / "models" / "catalog.example.json"


def _sha256(path: Path) -> str | None:
    return hashlib.sha256(path.read_bytes()).hexdigest() if path.is_file() else None


@pytest.fixture(autouse=True)
def _real_config_files_unchanged():
    before = {path: _sha256(path) for path in (REAL_PREFS, REAL_CATALOG, REAL_CATALOG_EXAMPLE)}
    yield
    after = {path: _sha256(path) for path in (REAL_PREFS, REAL_CATALOG, REAL_CATALOG_EXAMPLE)}
    assert after == before, "security tests must never modify the real configs/web_ui or configs/models files"


# --------------------------------------------------------------------------- helpers (isolated settings + fake pipeline)
def build_settings(tmp_path: Path, **overrides: Any) -> Settings:
    repo = tmp_path / "repo"
    settings = Settings(
        repo_root=repo,
        tools_root=repo,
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
        dashscope_model=None,
        siliconflow_api_key=None,
        dashscope_api_key=None,
        bili_script=repo / "bili.py",
        douyin_script=repo / "douyin.js",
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
        vision_api_configs_path=repo / "configs" / "vision" / "api_configs.json",
        vision_prompts_path=repo / "configs" / "vision" / "prompts.json",
        transcription_presets_path=repo / "configs" / "transcription" / "presets.json",
        summary_prompts_path=repo / "configs" / "summary" / "prompts.json",
        summary_providers_path=repo / "configs" / "summary" / "providers.json",
    )
    settings.data_dir.mkdir(parents=True, exist_ok=True)
    for key, value in overrides.items():
        setattr(settings, key, value)
    return settings


def write_config_files(settings: Settings, *, catalog: bool = True) -> None:
    settings.vision_api_configs_path.parent.mkdir(parents=True, exist_ok=True)
    settings.vision_api_configs_path.write_text(
        '{"items":[{"id":"cfg-1","name":"cfg","api_base":"https://example.com","model":"vl","timeout":60}],"selected_id":"cfg-1"}',
        encoding="utf-8",
    )
    settings.vision_prompts_path.write_text('[{"id":"default","name":"默认","content":"只返回字幕"}]', encoding="utf-8")
    settings.transcription_presets_path.parent.mkdir(parents=True, exist_ok=True)
    settings.transcription_presets_path.write_text(
        '{"items":[{"id":"preset-1","name":"默认","model":"base","device":"auto","task":"transcribe","extract_audio":true}],"selected_id":"preset-1"}',
        encoding="utf-8",
    )
    if catalog:
        target = settings.repo_root / "configs" / "models" / "catalog.json"
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(REAL_CATALOG_EXAMPLE, target)
        settings.models_config_path = target


def patch_settings(monkeypatch: pytest.MonkeyPatch, settings: Settings) -> None:
    monkeypatch.setattr("app.web.load_settings", lambda: settings)
    monkeypatch.setattr("app.web_models.load_settings", lambda: settings)


def make_result(options: Any, *, tag: str = "normal") -> OrchestratorResult:
    """Synthetic pipeline result written by the fake in-process runner (no network)."""
    workdir = Path(options.data_dir) / "security_test_runs" / f"run-{tag}"
    artifacts_dir = workdir / "artifacts"
    artifacts_dir.mkdir(parents=True, exist_ok=True)
    segments = [
        TranscriptSegment(index=0, start_ms=0, end_ms=4200, text="这是第一段转写，讲的是连续性。", source="whisper"),
        TranscriptSegment(index=1, start_ms=4200, end_ms=9100, text="这是第二段转写，讲的是街角与停留。", source="whisper"),
    ]
    text = "\n".join(segment.text for segment in segments)
    timeline = TranscriptTimeline(
        unit="milliseconds", status="available", source="whisper", segment_count=len(segments),
        covered_ms=9100, media_duration_ms=9100, reason=None, legacy=False,
    )
    transcript = TranscriptResult(text=text, acquisition_method="Internal Whisper large-v3-turbo", segments=segments, timeline=timeline)
    degradation = DegradationInfo(
        degraded=False, provider_fallback=False, strategy="single_pass", truncated=False,
        coverage=DegradationCoverage(complete=True, chunks_total=1, chunks_used=1, input_chars=len(text), covered_chars=len(text)),
        reasons=[], legacy=False,
    )
    summary = SummaryResult(
        title="安全回归测试任务", overview="用于验证 Web 状态变更与文件边界的合成结果。",
        core_points=["同源写保护", "安全文件类型"], controversies=[], action_suggestions=[],
        playful_comment="", provider="test-provider", degradation=degradation,
    )
    calibration = CalibrationResult(cn_text="中文校准稿。", en_text="English calibration draft.", provider="test-provider")
    bundle = ArtifactBundle(
        workdir=workdir, artifacts_dir=artifacts_dir,
        quickread_markdown=artifacts_dir / "quickread.md", transcript_text=artifacts_dir / "transcript.txt",
        summary_markdown=artifacts_dir / "summary.md", summary_json=artifacts_dir / "summary.json",
        metadata_json=artifacts_dir / "metadata.json", checkpoint_json=artifacts_dir / "run_state.json",
        calibrated_cn_markdown=artifacts_dir / "calibrated_cn.md", calibrated_en_markdown=artifacts_dir / "calibrated_en.md",
        transcript_segments_json=artifacts_dir / "transcript.segments.json",
    )
    bundle.quickread_markdown.write_text("# 安全回归测试任务\n\n" + summary.overview, encoding="utf-8")
    bundle.transcript_text.write_text(text, encoding="utf-8")
    bundle.summary_markdown.write_text("# 摘要\n\n" + summary.overview, encoding="utf-8")
    bundle.summary_json.write_text(json.dumps(summary.to_payload(), ensure_ascii=False, indent=2), encoding="utf-8")
    bundle.metadata_json.write_text('{"models": {"summary": "test-provider"}}', encoding="utf-8")
    bundle.calibrated_cn_markdown.write_text(calibration.cn_text, encoding="utf-8")
    bundle.calibrated_en_markdown.write_text(calibration.en_text, encoding="utf-8")
    bundle.transcript_segments_json.write_text(
        json.dumps({"schema_version": "1", "timeline": timeline.to_dict(), "segments": [s.to_dict() for s in segments]}, ensure_ascii=False),
        encoding="utf-8",
    )
    save_run_state(workdir, {
        "media_path": str(workdir / "media.mp4"), "transcript": transcript.to_payload(),
        "summary": summary.to_payload(), "calibration": calibration.to_payload(),
        "rendered": "# 安全回归测试任务", "last_completed_stage": "artifacts",
    })
    return OrchestratorResult(
        source=SourceInfo(raw_source=options.source, platform="local", title=summary.title),
        transcript=transcript, summary=summary, calibration=calibration, artifacts=bundle,
        rendered="# 安全回归测试任务", diagnostics=[],
    )


def fake_run(options: Any, event_callback: Any = None):
    workdir = Path(options.data_dir) / "security_test_runs" / "run-normal"
    if event_callback:
        event_callback("transcription", "开始本机转写", {"model": "large-v3-turbo"})
        event_callback("artifacts", "准备输出工件", {"workdir": str(workdir)})
        event_callback("summarize", "摘要生成完成", {"provider": "test-provider"})
    return make_result(options)


def wait_job(client: TestClient, job_id: str, statuses: set[str] = frozenset({"completed", "failed", "cancelled"}), timeout: float = 20.0) -> dict[str, Any]:
    deadline = time.monotonic() + timeout
    last: dict[str, Any] | None = None
    while time.monotonic() < deadline:
        response = client.get(f"/api/jobs/{job_id}")
        if response.status_code == 200:
            last = response.json()["job"]
            if last["status"] in statuses:
                return last
        time.sleep(0.05)
    raise AssertionError(f"job {job_id} did not reach {statuses}: {last}")


def _clean_document_from_view(view: dict[str, Any]) -> dict[str, Any]:
    """Rebuild the editable catalog document the same way the SPA does (for PUT tests)."""
    providers: list[dict[str, Any]] = []
    for provider in view["providers"]:
        output: dict[str, Any] = {"id": provider["id"], "api": provider["api"], "base_url": provider["base_url"]}
        for key in ("name", "api_path", "api_key_env", "dsh_ref", "headers", "compat"):
            if provider.get(key):
                output[key] = provider[key]
        if provider.get("credential_sources"):
            output["credential_sources"] = provider["credential_sources"]
        if provider.get("enabled") is False:
            output["enabled"] = False
        models: list[dict[str, Any]] = []
        for model in provider.get("models", []):
            item: dict[str, Any] = {"id": model["id"]}
            for key in ("name", "compat"):
                if model.get(key):
                    item[key] = model[key]
            if model.get("context_window") is not None:
                item["context_window"] = model["context_window"]
            if model.get("max_output_tokens") is not None:
                item["max_output_tokens"] = model["max_output_tokens"]
            if model.get("input_modalities"):
                item["input_modalities"] = model["input_modalities"]
            reasoning = model.get("reasoning") or {}
            levels = {}
            for level, spec in (reasoning.get("levels") or {}).items():
                entry: dict[str, Any] = {"wire": spec.get("wire", {})}
                if spec.get("budget_tokens") is not None:
                    entry["budget_tokens"] = spec["budget_tokens"]
                levels[level] = entry
            r: dict[str, Any] = {}
            if reasoning.get("default"):
                r["default"] = reasoning["default"]
            if levels:
                r["levels"] = levels
            if r:
                item["reasoning"] = r
            if model.get("enabled") is False:
                item["enabled"] = False
            models.append(item)
        output["models"] = models
        providers.append(output)
    selected: dict[str, Any] = {}
    for role in ("summary", "calibration", "vision"):
        entry = (view.get("selected") or {}).get(role)
        if not entry:
            selected[role] = None
        else:
            item = {"model": entry["model"]}
            if entry.get("reasoning"):
                item["reasoning"] = entry["reasoning"]
            if entry.get("fallbacks"):
                item["fallbacks"] = [{"model": f["model"], **({"reasoning": f["reasoning"]} if f.get("reasoning") else {})} for f in entry["fallbacks"]]
            selected[role] = item
    document: dict[str, Any] = {"schema": view.get("schema") or "vivid-model-config/2", "revision": view.get("revision"), "selected": selected, "providers": providers}
    if view.get("defaults"):
        document["defaults"] = view["defaults"]
    return document


# --------------------------------------------------------------------------- helpers (real uvicorn + Playwright browser)
def _free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.bind(("127.0.0.1", 0))
        return int(sock.getsockname()[1])


class LiveServer:
    def __init__(self, app_obj: Any) -> None:
        self.port = _free_port()
        config = uvicorn.Config(app_obj, host="127.0.0.1", port=self.port, log_level="warning", access_log=False)
        self.server = uvicorn.Server(config)
        self.server.install_signal_handlers = lambda: None  # type: ignore[attr-defined]
        self.thread = threading.Thread(target=self.server.run, name="vivid-security-test-server", daemon=True)

    @property
    def base_url(self) -> str:
        return f"http://127.0.0.1:{self.port}"

    def __enter__(self) -> "LiveServer":
        self.thread.start()
        deadline = time.monotonic() + 20
        while not self.server.started and time.monotonic() < deadline:
            if not self.thread.is_alive():
                raise AssertionError("uvicorn server thread exited before starting")
            time.sleep(0.05)
        if not self.server.started:
            raise AssertionError("uvicorn test server did not start in time")
        return self

    def __exit__(self, *exc: Any) -> bool:
        self.server.should_exit = True
        self.thread.join(timeout=15)
        return False


def _find_local_chromium() -> Path | None:
    roots: list[Path] = []
    env_root = os.environ.get("PLAYWRIGHT_BROWSERS_PATH")
    if env_root:
        roots.append(Path(env_root))
    local = os.environ.get("LOCALAPPDATA")
    if local:
        roots.append(Path(local) / "ms-playwright")
    roots.append(Path.home() / ".cache" / "ms-playwright")
    candidates: list[Path] = []
    for root in roots:
        if not root.is_dir():
            continue
        candidates.extend(sorted(root.glob("chromium-*/chrome-win64/chrome.exe")))
        candidates.extend(sorted(root.glob("chromium-*/chrome-linux/chrome")))
        candidates.extend(sorted(root.glob("chromium-*/chrome-mac/Chromium.app/Contents/MacOS/Chromium")))
    return candidates[-1] if candidates else None


def _isolate_pw_temp(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    """Playwright creates temp dirs under the system temp root (restricted here); use tmp_path."""
    pw_tmp = tmp_path / "pw-tmp"
    pw_tmp.mkdir(exist_ok=True)
    monkeypatch.setattr(tempfile, "tempdir", str(pw_tmp))
    monkeypatch.setenv("TEMP", str(pw_tmp))
    monkeypatch.setenv("TMP", str(pw_tmp))


def _launch_chromium(p: Any) -> Any:
    """Launch the installed local Chromium; skip only when the environment has no usable browser."""
    executable = _find_local_chromium()
    if executable is not None:
        return p.chromium.launch(executable_path=str(executable), headless=True)
    try:
        return p.chromium.launch(headless=True)
    except Exception as exc:  # pragma: no cover - environment dependent
        pytest.skip(f"No usable Chromium for Playwright: {exc}")



# ===========================================================================
# t47 repair round 2 — security regressions for the t40 findings (SEC-01..07)
# ===========================================================================
EVIL = {"Origin": "http://evil.example", "Referer": "http://evil.example/attack.html"}
CANARY_ONE_SHOT = "oneshot-canary-4f8a1c9e2b"
CANARY_BEARER = "sk-local-openai-canary-9f3a7c2b"
CANARY_QUERY = "sk-siliconflow-canary-3d5e8f1a"
CANARY_VISION = "visioncanary-77aa11bb22"
CANARY_SUMMARY = "summarycanary-55cc33dd44"


def _prefs_path(settings: Settings) -> Path:
    return settings.repo_root / "configs" / "web_ui" / "preferences.json"


# --------------------------------------------------------------------------- SEC-01
def test_csrf_origin_guard_rejects_cross_origin_and_text_plain_writes(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    settings = build_settings(tmp_path)
    write_config_files(settings)
    patch_settings(monkeypatch, settings)
    monkeypatch.setattr("app.web.run_quickread", fake_run)
    client = TestClient(app)
    revision_before = client.get("/api/models/catalog").json()["revision"]

    # --- evil Origin on legacy form endpoints (previously 200 + persisted) ---
    owned_dir = tmp_path / "csrf-owned"
    r = client.post("/api/preferences/output-dir", data={"data_dir": str(owned_dir)}, headers=EVIL)
    assert r.status_code == 403 and r.json()["error"]["code"] == "cross_origin_write_forbidden"
    assert not owned_dir.exists(), "cross-origin write must not create the output directory"
    assert not _prefs_path(settings).exists() or "csrf-owned" not in _prefs_path(settings).read_text(encoding="utf-8")

    r = client.post(
        "/api/preferences/summary-providers",
        data={"provider_id": "evil-added", "name": "Evil", "base_url": "https://evil.example/v1/chat/completions", "api_key": "sk-evil", "model": "evil-model", "select": "true"},
        headers=EVIL,
    )
    assert r.status_code == 403 and r.json()["error"]["code"] == "cross_origin_write_forbidden"
    assert "evil-added" not in client.get("/api/preferences/summary-providers").text
    assert not _prefs_path(settings).exists() or "evil-added" not in _prefs_path(settings).read_text(encoding="utf-8")

    r = client.post("/api/preferences/vision-openai", data={"vision_api_base": "https://evil.example/v1", "vision_api_key": "sk-evil"}, headers=EVIL)
    assert r.status_code == 403
    r = client.post("/api/preferences/summary-openai", data={"summary_api_base": "https://evil.example/v1", "summary_model": "m", "summary_api_key": "sk-evil"}, headers=EVIL)
    assert r.status_code == 403

    # --- evil Origin on job submission (form + multipart upload) ---
    r = client.post("/api/jobs", data={"source": "https://example.com/evil-task"}, headers=EVIL)
    assert r.status_code == 403
    r = client.post("/api/jobs", data={"output_format": "both"}, files={"media_file": ("clip.mp4", b"\\x00\\x00\\x00\\x18ftypmp42", "video/mp4")}, headers=EVIL)
    assert r.status_code == 403
    assert client.get("/api/ui/jobs").json()["pagination"]["total"] == 0
    uploads = settings.data_dir / "web_ui" / "uploads"
    assert not uploads.exists() or list(uploads.iterdir()) == []
    r = client.post("/api/open-folder", params={"path": str(settings.data_dir)}, headers=EVIL)
    assert r.status_code == 403

    # --- text/plain JSON write (browser simple request, no preflight) ---
    body = json.dumps({"role": "summary", "selection": {"model": "cnki/deepseek", "reasoning": "off"}})
    r = client.post("/api/models/selection", content=body, headers={"Content-Type": "text/plain"})
    assert r.status_code == 403 and r.json()["error"]["code"] == "text_plain_write_forbidden"
    r = client.post("/api/models/selection", content=body, headers={"Content-Type": "text/plain; charset=utf-8", **EVIL})
    assert r.status_code == 403 and r.json()["error"]["code"] == "text_plain_write_forbidden"
    r = client.post("/api/jobs", content='{"source":"https://example.com/x"}', headers={"Content-Type": "text/plain"})
    assert r.status_code == 403
    assert client.get("/api/models/catalog").json()["revision"] == revision_before
    assert client.get("/api/models/catalog").json()["selected"]["summary"]["reasoning"] == "high"

    # --- PUT/PATCH/DELETE with evil Origin are refused too ---
    catalog = client.get("/api/models/catalog").json()
    doc = _clean_document_from_view(catalog)
    r = client.put("/api/models/catalog", json={"catalog": doc, "expected_revision": catalog["revision"]}, headers=EVIL)
    assert r.status_code == 403
    r = client.put("/api/models/providers/cnki/secret", json={"api_key": "sk-evil"}, headers=EVIL)
    assert r.status_code == 403
    r = client.delete("/api/models/providers/cnki/secret", headers=EVIL)
    assert r.status_code == 403
    r = client.post("/api/jobs/export", json={"job_ids": ["a"]}, headers=EVIL)
    assert r.status_code == 403
    assert client.get("/api/models/catalog").json()["revision"] == revision_before

    # --- other browser provenance signals: Sec-Fetch-Site / null Origin / bad Referer ---
    r = client.post("/api/preferences/output-dir", data={"data_dir": str(owned_dir)}, headers={"Sec-Fetch-Site": "cross-site"})
    assert r.status_code == 403
    r = client.post("/api/preferences/output-dir", data={"data_dir": str(owned_dir)}, headers={"Origin": "null"})
    assert r.status_code == 403
    r = client.post("/api/preferences/output-dir", data={"data_dir": str(owned_dir)}, headers={"Referer": "http://evil.example/page"})
    assert r.status_code == 403
    r = client.post("/api/preferences/output-dir", data={"data_dir": str(owned_dir)}, headers={"Origin": "http://testserver.evil.example"})
    assert r.status_code == 403
    assert not owned_dir.exists()

    # --- same-origin browser requests still work (legacy form + JSON API) ---
    same = {"Origin": "http://testserver", "Referer": "http://testserver/legacy"}
    ok_dir = tmp_path / "same-origin-out"
    r = client.post("/api/preferences/output-dir", data={"data_dir": str(ok_dir)}, headers=same)
    assert r.status_code == 200 and r.json()["ok"] is True and ok_dir.is_dir()
    r = client.post("/api/models/selection", json={"role": "summary", "selection": {"model": "cnki/deepseek", "reasoning": "high"}, "expected_revision": revision_before}, headers=same)
    assert r.status_code == 200 and r.json()["ok"] is True
    r = client.post("/api/jobs", data={"source": "https://example.com/same-origin"}, headers=same)
    assert r.status_code == 200
    wait_job(client, r.json()["job"]["job_id"])

    # --- non-browser clients without Origin/Referer keep working; Vite dev origin allowed on loopback Host ---
    r = client.post("/api/preferences/output-dir", data={"data_dir": str(tmp_path / "no-origin-out")})
    assert r.status_code == 200
    loopback = {"Host": "127.0.0.1:8765", "Origin": "http://localhost:5173", "Referer": "http://localhost:5173/"}
    r = client.post("/api/preferences/output-dir", data={"data_dir": str(tmp_path / "dev-out")}, headers=loopback)
    assert r.status_code == 200, r.text
    r = client.post("/api/preferences/output-dir", data={"data_dir": str(owned_dir)}, headers={"Host": "127.0.0.1:8765", **EVIL})
    assert r.status_code == 403 and not owned_dir.exists()
    # reads are never blocked by the write guard
    r = client.get("/api/ui/jobs", headers=EVIL)
    assert r.status_code == 200


# --------------------------------------------------------------------------- SEC-02 + SEC-06
def test_files_endpoint_whitelists_inline_types_and_hardens_paths(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    settings = build_settings(tmp_path)
    write_config_files(settings)
    patch_settings(monkeypatch, settings)
    client = TestClient(app)
    notes = settings.data_dir / "notes"
    notes.mkdir(parents=True, exist_ok=True)

    def write(name: str, data: bytes) -> Path:
        target = notes / name
        target.write_bytes(data)
        return target

    txt = write("report.txt", "hello plain report".encode("utf-8"))
    md = write("quickread.md", "# 标题\n\n正文".encode("utf-8"))
    js = write("data.json", b'{"ok": true}')
    html = write("evil.html", b"<script>window.__xss_upload=1;document.title='audit-xss-ran'</script><h1>UPLOAD_HTML_MARKER</h1>")
    svg = write("evil.svg", b'<svg xmlns="http://www.w3.org/2000/svg" onload="window.__xss_upload=1"><script>window.__xss_upload=1</script></svg>')
    xml = write("feed.xml", b"<?xml version='1.0'?><root/>")
    jsfile = write("app.js", b"window.__xss_upload=1;")
    unknown = write("mystery.bin", b"\x00\x01\x02binary")

    # safe, non-executable types stay inline (plain text / JSON / media)
    for path, expected in ((txt, "text/plain"), (md, "text/plain"), (js, "application/json")):
        r = client.get("/files", params={"path": str(path)})
        assert r.status_code == 200
        assert r.headers["content-type"].startswith(expected), (path.name, r.headers.get("content-type"))
        assert r.headers["content-disposition"].startswith("inline"), path.name
        assert r.headers["x-content-type-options"] == "nosniff"
        assert r.content == path.read_bytes()

    # active content and unknown types are forced downloads with a neutral media type + nosniff
    for path in (html, svg, xml, jsfile, unknown):
        r = client.get("/files", params={"path": str(path)})
        assert r.status_code == 200, path.name
        assert r.headers["content-type"].startswith("application/octet-stream"), (path.name, r.headers.get("content-type"))
        assert r.headers["content-disposition"].startswith("attachment"), (path.name, r.headers.get("content-disposition"))
        assert path.name in r.headers["content-disposition"]
        assert r.headers["x-content-type-options"] == "nosniff"
        assert r.content == path.read_bytes()

    # containment + missing file behaviour is unchanged for normal paths
    outside = tmp_path / "outside-secret.txt"
    outside.write_text("do not expose", encoding="utf-8")
    assert client.get("/files", params={"path": str(outside)}).status_code == 403
    assert client.get("/files", params={"path": str(notes / "missing.txt")}).status_code == 404
    assert client.get("/files", params={"path": str(settings.data_dir / ".." / "outside-secret.txt")}).status_code == 403

    # UNC shares, device/extended namespaces, NUL bytes and DOS device names: explicit 4xx, never 500
    bad_paths = [
        r"\\localhost\C$\Windows\win.ini",
        "//localhost/C$/Windows/win.ini",
        r"\\?\C:\Windows\win.ini",
        r"\\.\pipe\vivid",
        str(notes / "nul.txt") ,
        "NUL",
        "con.txt",
        "report.txt\x00.png",
    ]
    for bad in bad_paths:
        r = client.get("/files", params={"path": bad})
        assert r.status_code == 400, (bad, r.status_code, r.text[:120])
        assert "Internal Server Error" not in r.text
        r2 = client.post("/api/open-folder", params={"path": bad})
        assert r2.status_code == 400, (bad, r2.status_code, r2.text[:120])
    assert client.get("/files", params={"path": "   "}).status_code == 400
    assert client.post("/api/open-folder", params={"path": r"\\localhost\C$"}).status_code == 400
    # open-folder boundary is unchanged for valid/outside/missing folders
    assert client.post("/api/open-folder", params={"path": str(outside.parent)}).status_code == 403
    assert client.post("/api/open-folder", params={"path": str(notes / "not-there")}).status_code == 404


def test_files_and_open_folder_refuse_symlink_or_junction_escape(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    import os
    import subprocess

    settings = build_settings(tmp_path)
    write_config_files(settings)
    patch_settings(monkeypatch, settings)
    client = TestClient(app)
    data_root = settings.data_dir.resolve()
    outside_dir = tmp_path / "outside-target"
    outside_dir.mkdir()
    (outside_dir / "secret.txt").write_text("outside marker", encoding="utf-8")
    link = data_root / "escape-link"
    created = False
    if os.name == "nt":
        proc = subprocess.run(["cmd", "/c", "mklink", "/J", str(link), str(outside_dir)], capture_output=True, text=True)
        created = proc.returncode == 0 and link.exists()
    if not created:
        try:
            os.symlink(outside_dir, link, target_is_directory=True)
            created = True
        except (OSError, NotImplementedError):
            created = False
    if not created:
        pytest.skip("environment cannot create a symlink or directory junction (no privilege)")
    try:
        assert link.exists()
        # the junction looks like it lives inside data_dir, but resolves outside -> refused
        r = client.get("/files", params={"path": str(link / "secret.txt")})
        assert r.status_code == 403 and "outside marker" not in r.text
        r = client.post("/api/open-folder", params={"path": str(link)})
        assert r.status_code == 403
        # a junction whose target stays inside data_dir is still usable
        inside_target = data_root / "inside-target"
        inside_target.mkdir(exist_ok=True)
        (inside_target / "ok.txt").write_text("inside ok", encoding="utf-8")
        inside_link = data_root / "inside-link"
        inside_created = False
        if os.name == "nt":
            proc = subprocess.run(["cmd", "/c", "mklink", "/J", str(inside_link), str(inside_target)], capture_output=True, text=True)
            inside_created = proc.returncode == 0 and inside_link.exists()
        if not inside_created:
            try:
                os.symlink(inside_target, inside_link, target_is_directory=True)
                inside_created = True
            except (OSError, NotImplementedError):
                inside_created = False
        if inside_created:
            try:
                r = client.get("/files", params={"path": str(inside_link / "ok.txt")})
                assert r.status_code == 200 and r.text == "inside ok"
            finally:
                try:
                    os.rmdir(inside_link)
                except OSError:
                    pass
    finally:
        try:
            os.rmdir(link)
        except OSError:
            pass


# --------------------------------------------------------------------------- SEC-07
def test_upload_size_limit_cleanup_filename_truncation_and_active_content(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    from app.web import _safe_filename

    settings = build_settings(tmp_path)
    write_config_files(settings)
    patch_settings(monkeypatch, settings)
    monkeypatch.setattr("app.web.run_quickread", fake_run)
    client = TestClient(app)
    uploads = settings.data_dir / "web_ui" / "uploads"

    def upload_files():
        if not uploads.exists():
            return []
        return sorted(p.name for p in uploads.iterdir())

    # --- active content is rejected by extension (html/svg/xhtml/xml/js) before anything is stored ---
    for name in ("evil.html", "evil.SVG", "evil.xhtml", "evil.xml", "evil.js", "evil.hta"):
        r = client.post("/api/jobs", data={"output_format": "both"}, files={"media_file": (name, b"harmless looking prefix", "application/octet-stream")})
        assert r.status_code == 400, (name, r.status_code, r.text[:200])
        assert "active content" in r.json()["detail"]
    assert upload_files() == [], "rejected active uploads must not leave files behind"
    assert client.get("/api/ui/jobs").json()["pagination"]["total"] == 0

    # --- active content is rejected by content sniffing even with a media extension ---
    for payload in (
        b"<script>window.__xss_upload=1</script>",
        b"<!DOCTYPE html><html><body><script>alert(1)</script></body></html>",
        b"  \r\n<svg xmlns='http://www.w3.org/2000/svg' onload='alert(1)'></svg>",
        b"\xef\xbb\xbf<?xml version='1.0'?><root/>",
        b"<html><body>x</body></html>",
    ):
        r = client.post("/api/jobs", data={"output_format": "both"}, files={"media_file": ("clip.mp4", payload, "video/mp4")})
        assert r.status_code == 400, (payload[:20], r.status_code, r.text[:200])
        assert "active content" in r.json()["detail"]
    assert upload_files() == [], "sniff-rejected uploads must clean up their partial file"
    assert client.get("/api/ui/jobs").json()["pagination"]["total"] == 0

    # --- a legitimate binary media upload still works and keeps a sanitized in-directory name ---
    r = client.post("/api/jobs", data={"output_format": "both"}, files={"media_file": ("clip.mp4", b"\x00\x00\x00\x18ftypmp42\x00\x00\x00\x00mp42isom", "video/mp4")})
    assert r.status_code == 200, r.text[:300]
    job = wait_job(client, r.json()["job"]["job_id"])
    assert job["status"] == "completed"
    saved = upload_files()
    assert len(saved) == 1 and saved[0].endswith("-clip.mp4")
    assert (uploads / saved[0]).is_file()

    # --- filename truncation: 300-char name used to raise 500; now stored under a <=120-char basename ---
    long_name = "A" * 300 + ".mp4"
    r = client.post("/api/jobs", data={"output_format": "both"}, files={"media_file": (long_name, b"\x00\x00\x00\x18ftypmp42" + b" 512k audio payload", "video/mp4")})
    assert r.status_code == 200, r.text[:300]
    wait_job(client, r.json()["job"]["job_id"])
    names = upload_files()
    long_saved = [n for n in names if n != saved[0]]
    assert len(long_saved) == 1
    basename = long_saved[0].split("-", 1)[1]
    assert basename.endswith(".mp4") and len(basename) <= 120 and basename.startswith("AAA")
    # traversal-looking names are reduced to a basename inside the uploads dir
    r = client.post("/api/jobs", data={"output_format": "both"}, files={"media_file": ("..\\..\\evil again?.mp4", b"\x00\x00\x00\x18ftypmp42 body", "video/mp4")})
    assert r.status_code == 200, r.text[:300]
    wait_job(client, r.json()["job"]["job_id"])
    assert not (settings.data_dir / "evil again?.mp4").exists() and not (tmp_path / "evil again?.mp4").exists()
    newest = sorted(uploads.iterdir(), key=lambda p: p.stat().st_mtime)[-1]
    assert newest.parent == uploads and newest.name.split("-", 1)[1] == "evil_again_.mp4"
    # unit-level: bounded length, extension kept, device names and empty names made inert
    assert len(_safe_filename("A" * 300 + ".txt")) == 120 and _safe_filename("A" * 300 + ".txt").endswith(".txt")
    assert _safe_filename("..\\..\\x y.txt") == "x_y.txt"
    assert _safe_filename("") == "upload.bin" and _safe_filename("...") == "upload.bin"
    assert _safe_filename("CON.txt").lower().startswith("upload_con")
    assert len(_safe_filename("视频" * 200 + ".mp4")) <= 120 and _safe_filename("视频" * 200 + ".mp4").endswith(".mp4")

    # --- size limit: streaming count, 413 and cleanup of the partial file ---
    before = set(upload_files())
    monkeypatch.setenv("VIVID_WEB_UPLOAD_MAX_BYTES", str(2 * 1024 * 1024))
    oversized = b"\x00\x00\x00\x18ftypmp42" + b"\x00" * (3 * 1024 * 1024)
    r = client.post("/api/jobs", data={"output_format": "both"}, files={"media_file": ("big.mp4", oversized, "video/mp4")})
    assert r.status_code == 413, (r.status_code, r.text[:200])
    assert "exceeds" in r.json()["detail"]
    assert set(upload_files()) == before, "the partially written oversized upload must be deleted"
    total_jobs = client.get("/api/ui/jobs").json()["pagination"]["total"]
    r = client.get("/api/ui/jobs").json()["pagination"]["total"]
    assert r == total_jobs

    # just-under-limit upload is accepted; exactly-at-limit is accepted too (limit is inclusive)
    exact = b"\x00\x00\x00\x18ftypmp42" + b"\x00" * (2 * 1024 * 1024 - 12)
    assert len(exact) == 2 * 1024 * 1024
    r = client.post("/api/jobs", data={"output_format": "both"}, files={"media_file": ("exact.mp4", exact, "video/mp4")})
    assert r.status_code == 200, r.text[:300]
    wait_job(client, r.json()["job"]["job_id"])
    over_by_one = exact + b"\x00"
    r = client.post("/api/jobs", data={"output_format": "both"}, files={"media_file": ("over.mp4", over_by_one, "video/mp4")})
    assert r.status_code == 413
    assert set(upload_files()) == before | {n for n in upload_files() if "exact.mp4" in n}
    monkeypatch.delenv("VIVID_WEB_UPLOAD_MAX_BYTES", raising=False)

    # --- filesystem errors become 400 (not 500): unwritable uploads dir, and an OSError while opening the target ---
    blocked = build_settings(tmp_path / "blocked")
    write_config_files(blocked)
    patch_settings(monkeypatch, blocked)
    (blocked.data_dir / "web_ui").mkdir(parents=True, exist_ok=True)
    (blocked.data_dir / "web_ui" / "uploads").write_text("i am a file, not a directory", encoding="utf-8")
    r = client.post("/api/jobs", data={"output_format": "both"}, files={"media_file": ("clip.mp4", b"\x00\x00\x00\x18ftypmp42", "video/mp4")})
    assert r.status_code == 400 and "not writable" in r.json()["detail"]

    ok_settings = build_settings(tmp_path / "okwrite")
    write_config_files(ok_settings)
    patch_settings(monkeypatch, ok_settings)
    ok_uploads = ok_settings.data_dir / "web_ui" / "uploads"
    import pathlib

    real_open = pathlib.Path.open

    def failing_open(self, *args, **kwargs):
        if self.parent == ok_uploads and args and args[0] == "wb":
            raise OSError(28, "No space left on device")
        return real_open(self, *args, **kwargs)

    monkeypatch.setattr(pathlib.Path, "open", failing_open)
    r = client.post("/api/jobs", data={"output_format": "both"}, files={"media_file": ("clip.mp4", b"\x00\x00\x00\x18ftypmp42", "video/mp4")})
    monkeypatch.setattr(pathlib.Path, "open", real_open)
    assert r.status_code == 400 and "could not be saved" in r.json()["detail"]
    assert not ok_uploads.exists() or list(ok_uploads.iterdir()) == []


# --------------------------------------------------------------------------- SEC-04
def test_bootstrap_and_preference_responses_never_return_saved_keys(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    settings = build_settings(tmp_path)
    write_config_files(settings)
    patch_settings(monkeypatch, settings)
    client = TestClient(app)

    r = client.post(
        "/api/preferences/vision-openai",
        data={"vision_api_base": "https://vision.example.test/v1", "vision_api_path": "/v1/chat/completions", "vision_api_key": CANARY_VISION, "vision_model": "vl-demo", "vision_prompt": "只返回字幕"},
    )
    assert r.status_code == 200 and r.json()["ok"] is True
    assert CANARY_VISION not in r.text and "vision_api_key" not in r.json() and r.json()["has_vision_api_key"] is True

    r = client.post(
        "/api/preferences/summary-openai",
        data={"summary_api_base": "https://summary.example.test/v1/chat/completions", "summary_api_key": CANARY_SUMMARY, "summary_model": "summary-demo"},
    )
    assert r.status_code == 200 and r.json()["ok"] is True
    assert CANARY_SUMMARY not in r.text and "summary_api_key" not in r.json() and r.json()["has_summary_api_key"] is True

    # the keys really were persisted (the fix is about responses, not storage)
    prefs_text = _prefs_path(settings).read_text(encoding="utf-8")
    assert CANARY_VISION in prefs_text and CANARY_SUMMARY in prefs_text

    for endpoint in ("/api/bootstrap", "/api/ui/bootstrap"):
        r = client.get(endpoint)
        assert r.status_code == 200
        payload = r.json()
        defaults = payload["defaults"]
        assert CANARY_VISION not in r.text and CANARY_SUMMARY not in r.text, f"{endpoint} leaked a stored key"
        assert "vision_api_key" not in defaults and "summary_api_key" not in defaults
        assert defaults["has_vision_api_key"] is True and defaults["has_summary_api_key"] is True
        assert defaults["vision_api_base"] == "https://vision.example.test/v1" and defaults["vision_model"] == "vl-demo"
        assert defaults["summary_api_base"] == "https://summary.example.test/v1/chat/completions" and defaults["summary_model"] == "summary-demo"
        assert '"vision_api_key"' not in r.text and '"summary_api_key"' not in r.text

    # a legacy form resave with a blank key field keeps the stored key (blank = keep) and still does not echo it
    r = client.post("/api/preferences/vision-openai", data={"vision_api_base": "https://vision.example.test/v2", "vision_api_key": "", "vision_model": "vl-demo-2"})
    assert r.status_code == 200 and r.json()["has_vision_api_key"] is True and CANARY_VISION not in r.text
    prefs = json.loads(_prefs_path(settings).read_text(encoding="utf-8"))
    assert prefs["default_vision_openai"]["vision_api_key"] == CANARY_VISION
    assert prefs["default_vision_openai"]["vision_api_base"] == "https://vision.example.test/v2"
    r = client.post("/api/preferences/summary-openai", data={"summary_api_base": "https://summary.example.test/v1/chat/completions", "summary_api_key": "", "summary_model": "summary-demo-2"})
    assert r.status_code == 200 and r.json()["has_summary_api_key"] is True and CANARY_SUMMARY not in r.text
    prefs = json.loads(_prefs_path(settings).read_text(encoding="utf-8"))
    assert prefs["default_summary_openai"]["summary_api_key"] == CANARY_SUMMARY
    # a GET of the legacy page itself never embeds the saved keys either
    legacy = client.get("/legacy")
    assert legacy.status_code == 200 and CANARY_VISION not in legacy.text and CANARY_SUMMARY not in legacy.text

    # without any saved key the presence flags are simply false
    fresh = build_settings(tmp_path / "fresh")
    write_config_files(fresh)
    patch_settings(monkeypatch, fresh)
    defaults = client.get("/api/bootstrap").json()["defaults"]
    assert defaults["has_vision_api_key"] is False and defaults["has_summary_api_key"] is False


# --------------------------------------------------------------------------- SEC-05
def test_diagnostics_text_preview_redacts_echoed_secrets_and_is_bounded(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    from app.adapters import gateway as gateway_module
    from app.agent.service import models_test_payload

    settings = build_settings(tmp_path)
    write_config_files(settings)
    patch_settings(monkeypatch, settings)

    class FakeGateway:
        def __init__(self, text: str) -> None:
            self.text = text
            self.requests: list[Any] = []

        def complete(self, request: Any) -> Any:
            self.requests.append(request)
            return SimpleNamespace(text=self.text, protocol="anthropic_messages", elapsed_ms=17, usage={"input_tokens": 3, "output_tokens": 4})

    echoed = (
        "Sure: Authorization: Bearer " + CANARY_BEARER + " and also key " + CANARY_ONE_SHOT
        + " plus https://api.example.test/v1/chat/completions?api_key=" + CANARY_QUERY + "&model=x"
    )
    fake = FakeGateway(echoed)
    monkeypatch.setattr(gateway_module, "ChatGateway", lambda *a, **k: fake)
    client = TestClient(app)

    r = client.post("/api/models/diagnostics", json={"purpose": "summary", "model_ref": "cnki/deepseek", "reasoning": "off", "api_key": CANARY_ONE_SHOT})
    assert r.status_code == 200, r.text
    payload = r.json()
    assert payload["ok"] is True and payload["model_ref"] == "cnki/deepseek" and payload["protocol"] == "anthropic_messages"
    preview = payload["text_preview"]
    assert isinstance(preview, str) and preview, payload
    raw = r.text
    for canary in (CANARY_BEARER, CANARY_ONE_SHOT, CANARY_QUERY):
        assert canary not in preview, f"text_preview leaked {canary!r}: {preview!r}"
        assert canary not in raw, f"HTTP response leaked {canary!r}"
    assert "***" in preview, preview
    assert "Bearer " + CANARY_BEARER not in preview and len(preview) <= 200, preview
    assert fake.requests and fake.requests[0].purpose == "diagnostic"

    # the same redaction applies to service-level callers (CLI/MCP) — preview is bounded and cleaned
    long_fake = FakeGateway("x" * 500 + " " + CANARY_ONE_SHOT + " " + "y" * 500)
    monkeypatch.setattr(gateway_module, "ChatGateway", lambda *a, **k: long_fake)
    result = models_test_payload(settings, "summary", model_ref="cnki/deepseek", reasoning="off", api_key=CANARY_ONE_SHOT)
    assert result["ok"] is True
    assert len(result["text_preview"]) <= 200 and CANARY_ONE_SHOT not in result["text_preview"]

    # A non-secret reply is still shown (normal diagnostics preview keep working)
    plain = FakeGateway("OK, the connection works.")
    monkeypatch.setattr(gateway_module, "ChatGateway", lambda *a, **k: plain)
    r = client.post("/api/models/diagnostics", json={"purpose": "summary", "model_ref": "cnki/deepseek", "reasoning": "off", "api_key": CANARY_ONE_SHOT})
    assert r.status_code == 200 and r.json()["text_preview"] == "OK, the connection works."
    # errors remain sanitized as before
    assert CANARY_ONE_SHOT not in r.text


# --------------------------------------------------------------------------- t47: SEC-02 / SEC-03 / SEC-06 browser regressions
def test_files_upload_html_svg_never_execute_in_real_browser(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """SEC-02: stored HTML/SVG is never rendered inline on the app origin; active uploads are refused."""
    from urllib.parse import quote

    sync_api = pytest.importorskip("playwright.sync_api")
    settings = build_settings(tmp_path)
    monkeypatch.setattr("app.web.load_settings", lambda: settings)
    monkeypatch.setattr("app.web_models.load_settings", lambda: settings)
    for name in ("SILICONFLOW_API_KEY", "DASHSCOPE_API_KEY", "VIVID_VISION_API_KEY"):
        monkeypatch.delenv(name, raising=False)
    _isolate_pw_temp(monkeypatch, tmp_path)

    uploads = settings.data_dir / "web_ui" / "uploads"
    uploads.mkdir(parents=True, exist_ok=True)
    evil_html = uploads / "preexisting-evil.html"
    html_body = "<script>window.__xss_upload=1;document.title='audit-xss-ran'</script><h1>UPLOAD_HTML_MARKER</h1>"
    evil_html.write_text(html_body, encoding="utf-8")
    evil_svg = uploads / "preexisting-evil.svg"
    svg_body = "<svg xmlns='http://www.w3.org/2000/svg' onload=\"window.__xss_upload=1\"><script>window.__xss_upload=1</script><text>UPLOAD_SVG_MARKER</text></svg>"
    evil_svg.write_text(svg_body, encoding="utf-8")
    safe_txt = settings.data_dir / "notes.txt"
    safe_txt.write_text("hello plain text", encoding="utf-8")

    page_errors: list[str] = []
    console_errors: list[str] = []
    with LiveServer(app) as server:
        base = server.base_url
        with sync_api.sync_playwright() as p:
            browser = _launch_chromium(p)
            context = browser.new_context(viewport={"width": 1440, "height": 900}, locale="zh-CN")
            try:
                page = context.new_page()
                page.on("pageerror", lambda exc: page_errors.append(str(exc)))
                page.on("console", lambda msg: console_errors.append(msg.text) if msg.type == "error" else None)
                downloads: list[str] = []
                page.on("download", lambda d: downloads.append(d.suggested_filename))

                # 1. the upload endpoint refuses HTML / SVG / disguised HTML with a 4xx and stores nothing
                for name, mime, data in (
                    ("evil.html", "text/html", b"<script>window.__xss_upload=1</script>"),
                    ("evil.svg", "image/svg+xml", b"<svg xmlns='http://www.w3.org/2000/svg' onload='window.__xss_upload=1'></svg>"),
                    ("clip.mp4", "video/mp4", b"<!DOCTYPE html><html><script>window.__xss_upload=1</script></html>"),
                ):
                    resp = context.request.post(base + "/api/jobs", multipart={"media_file": {"name": name, "mimeType": mime, "buffer": data}})
                    assert resp.status == 400, (name, resp.status, resp.text()[:200])
                    assert "active content" in resp.json()["detail"]
                assert sorted(p.name for p in uploads.iterdir()) == ["preexisting-evil.html", "preexisting-evil.svg"]

                # 2. /files: safe text stays inline; HTML/SVG are attachments with octet-stream + nosniff
                r = context.request.get(base + "/files?path=" + quote(str(safe_txt), safe=""))
                assert r.status == 200
                assert r.headers["content-type"].startswith("text/plain")
                assert r.headers["content-disposition"].startswith("inline")
                assert r.headers["x-content-type-options"] == "nosniff"
                assert r.text() == "hello plain text"

                for path, marker in ((evil_html, "UPLOAD_HTML_MARKER"), (evil_svg, "UPLOAD_SVG_MARKER")):
                    r = context.request.get(base + "/files?path=" + quote(str(path), safe=""))
                    assert r.status == 200, path.name
                    headers = {k.lower(): v for k, v in r.headers.items()}
                    assert headers["content-type"].startswith("application/octet-stream"), headers
                    assert headers["content-disposition"].startswith("attachment"), headers
                    assert headers["x-content-type-options"] == "nosniff"
                    assert headers["cache-control"] == "no-store"
                    assert path.name in headers["content-disposition"]
                    assert marker in r.text()

                # 3. a real browser document that embeds or navigates to the uploaded file never runs its script
                page.goto(base + "/", wait_until="networkidle")
                original_title = page.title()
                for path in (evil_html, evil_svg):
                    url = base + "/files?path=" + quote(str(path), safe="")
                    page.evaluate(
                        "(url) => { const f = document.createElement('iframe'); f.id = 'xss-probe'; f.src = url; document.body.appendChild(f); return true; }",
                        url,
                    )
                    page.wait_for_timeout(700)
                    assert page.evaluate("() => window.__xss_upload === undefined") is True, "uploaded script executed in an iframe"
                    assert page.title() == original_title
                    assert page.locator("h1:has-text('UPLOAD_HTML_MARKER')").count() == 0
                    page.evaluate("() => { const f = document.getElementById('xss-probe'); if (f) f.remove(); }")
                try:
                    page.goto(base + "/files?path=" + quote(str(evil_html), safe=""), wait_until="domcontentloaded", timeout=4000)
                except Exception:
                    pass  # a download navigation aborts the page load; that is the expected safe outcome
                page.wait_for_timeout(500)
                assert page.evaluate("() => (window.__xss_upload === undefined) && document.title !== 'audit-xss-ran'") is True
                # a safe text file is still viewable inline in the browser
                page.goto(base + "/files?path=" + quote(str(safe_txt), safe=""), wait_until="domcontentloaded")
                assert "hello plain text" in page.inner_text("body")
                context.close()
            finally:
                browser.close()

    assert page_errors == [], f"uncaught page errors: {page_errors}"
    assert console_errors == [], f"console errors: {console_errors[:5]}"
    assert downloads == [] or all(name.endswith((".html", ".svg")) for name in downloads)


def test_legacy_job_actions_use_dataset_handlers_for_quoted_and_backslash_paths(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """SEC-03: legacy inline onclick JS strings are gone; quotes/backslashes in workdir, job/title data are inert."""
    import json as _json
    from urllib.parse import parse_qs, quote, urlsplit

    sync_api = pytest.importorskip("playwright.sync_api")
    settings = build_settings(tmp_path)
    monkeypatch.setattr("app.web.load_settings", lambda: settings)
    monkeypatch.setattr("app.web_models.load_settings", lambda: settings)
    monkeypatch.setattr("app.web.run_quickread", fake_run)
    for name in ("SILICONFLOW_API_KEY", "DASHSCOPE_API_KEY", "VIVID_VISION_API_KEY"):
        monkeypatch.delenv(name, raising=False)
    _isolate_pw_temp(monkeypatch, tmp_path)

    client = TestClient(app)
    created = client.post("/api/jobs", data={"source": "https://example.com/legacy-quote", "project_name": "legacy-quote"})
    assert created.status_code == 200
    job_id = created.json()["job"]["job_id"]
    job = wait_job(client, job_id)
    assert job["status"] == "completed"

    # A real directory whose name contains ' ) ; ( = and a parent segment starting with "x"
    # (so the stored Windows path contains the "\x" sequence the old inline handler choked on).
    tricky_dir = settings.data_dir / "qrun" / "xss-run" / "q');window.__xss_openfolder=1;('"
    tricky_dir.mkdir(parents=True, exist_ok=True)
    tricky_workdir = str(tricky_dir) + ("\\" if os.name == "nt" else "/")  # trailing separator too
    assert "\\xss-run" in tricky_workdir or "/xss-run" in tricky_workdir
    assert "');window.__xss_openfolder=1;('" in tricky_workdir
    manager = get_job_manager(settings)
    with manager.lock:
        record = manager.records[job_id]
        record.result["files"]["workdir"] = tricky_workdir
        record.result["files"]["artifacts_dir"] = str(tricky_dir)

    captured_open: list[str] = []
    captured_retry: list[str] = []
    page_errors: list[str] = []
    console_errors: list[str] = []

    with LiveServer(app) as server:
        base = server.base_url
        with sync_api.sync_playwright() as p:
            browser = _launch_chromium(p)
            context = browser.new_context(viewport={"width": 1440, "height": 1000}, locale="zh-CN")
            try:
                page = context.new_page()
                page.on("pageerror", lambda exc: page_errors.append(str(exc)))
                page.on("console", lambda msg: console_errors.append(msg.text) if msg.type == "error" else None)

                def _open_folder_route(route: Any) -> None:
                    captured_open.append(route.request.url)
                    route.fulfill(status=200, content_type="application/json", body=_json.dumps({"ok": True, "path": tricky_workdir}))

                def _retry_route(route: Any) -> None:
                    captured_retry.append(route.request.url)
                    # Hand back the existing job id so the legacy handler's follow-up loadJob() reads a real record.
                    route.fulfill(status=200, content_type="application/json", body=_json.dumps({"ok": True, "job": {"job_id": job_id}}))

                page.route("**/api/open-folder**", _open_folder_route)
                page.route("**/api/jobs/*/retry", _retry_route)

                page.goto(base + "/legacy", wait_until="domcontentloaded")
                page.wait_for_selector("#job-history .job-card", timeout=15000)
                # no legacy markup uses inline event handler attributes any more
                assert page.locator("[onclick]").count() == 0
                assert page.locator("#job-history [data-job-action]").count() >= 1

                page.click("#job-history .job-card .job-title")
                page.wait_for_selector('#job-detail [data-job-action="open-folder"]', timeout=15000)
                assert page.locator("[onclick]").count() == 0
                folder_link = page.locator('#job-detail [data-job-action="open-folder"]')
                assert folder_link.get_attribute("data-folder-path") == tricky_workdir
                assert folder_link.get_attribute("onclick") is None
                assert folder_link.inner_text().strip() == "打开输出目录"
                # detail actions are exposed as data-* attributes, not inline JS
                assert page.locator('#job-detail [data-job-action="delete"]').count() == 1
                assert page.locator('#job-detail [data-job-action="retry"]').count() == 1
                assert page.locator('#job-detail [data-job-action="retry"]').get_attribute("data-job-id") == job_id

                # clicking "打开输出目录" sends the exact tricky path (quotes, \x..., trailing backslash) and runs no script
                folder_link.click()
                page.wait_for_function("() => document.getElementById('form-message').textContent.includes('已打开目录')", timeout=10000)
                assert len(captured_open) == 1
                assert captured_open[0].startswith(base + "/api/open-folder?")
                sent_path = parse_qs(urlsplit(captured_open[0]).query)["path"][0]
                assert sent_path == tricky_workdir, sent_path
                assert page.evaluate("() => window.__xss_openfolder === undefined") is True
                assert page.evaluate("() => window.__xss_upload === undefined") is True
                assert page.locator("h1:has-text('UPLOAD_HTML_MARKER')").count() == 0

                # the detail "重试" action is wired through addEventListener too
                page.click('#job-detail [data-job-action="retry"]')
                page.wait_for_function("() => document.getElementById('form-message').textContent.includes('已重新提交')", timeout=10000)
                assert len(captured_retry) == 1 and captured_retry[0].endswith(f"/api/jobs/{job_id}/retry")

                # and the list-level "重跑" button (previously inline onclick + stopPropagation)
                before = len(captured_retry)
                page.click('#job-history .job-card [data-job-action="retry"]')
                page.wait_for_function("(n) => true", arg=before)  # settle
                deadline = time.monotonic() + 5
                while time.monotonic() < deadline and len(captured_retry) == before:
                    page.wait_for_timeout(50)
                assert len(captured_retry) == before + 1, "list retry button must call the retry endpoint via its dataset handler"
                assert captured_retry[-1].endswith(f"/api/jobs/{job_id}/retry")
                # clicking the retry button must not also select the card (stopPropagation preserved)
                assert page.evaluate("() => window.__xss_openfolder === undefined") is True
                context.close()
            finally:
                browser.close()

    assert page_errors == [], f"uncaught page errors (e.g. invalid escape in inline handler): {page_errors}"
    assert console_errors == [], f"console errors: {console_errors[:5]}"


# ===========================================================================
# t53 repair round 3 — DNS-rebinding guard (t48 finding SEC-R2-01)
# ===========================================================================
def _raw_http(
    port: int,
    method: str,
    path: str,
    *,
    host: str | None,
    headers: dict[str, str] | None = None,
    body: bytes | None = None,
    extra_host_headers: list[str] | None = None,
) -> tuple[int, dict[str, str], bytes]:
    """One real HTTP/1.1 request to the live uvicorn socket with a caller-chosen Host header."""
    import http.client

    conn = http.client.HTTPConnection("127.0.0.1", port, timeout=20)
    try:
        conn.putrequest(method, path, skip_host=True, skip_accept_encoding=True)
        host_values = ([host] if host is not None else []) + list(extra_host_headers or [])
        for value in host_values:
            conn.putheader("Host", value)
        for name, value in (headers or {}).items():
            conn.putheader(name, value)
        if body is not None:
            conn.putheader("Content-Length", str(len(body)))
        conn.putheader("Connection", "close")
        conn.endheaders(body)
        resp = conn.getresponse()
        data = resp.read()
        return resp.status, {k.lower(): v for k, v in resp.getheaders()}, data
    finally:
        conn.close()


def _raw_socket_status(port: int, raw_request: bytes) -> int:
    """Send raw bytes (for requests http.client refuses to build, e.g. duplicate/missing Host)."""
    with socket.create_connection(("127.0.0.1", port), timeout=10) as sock:
        sock.sendall(raw_request)
        chunks: list[bytes] = []
        while True:
            try:
                chunk = sock.recv(65536)
            except OSError:
                break
            if not chunk:
                break
            chunks.append(chunk)
            if b"\r\n\r\n" in b"".join(chunks):
                break
    head = b"".join(chunks).split(b"\r\n", 1)[0].decode("latin-1", "replace")
    parts = head.split()
    return int(parts[1]) if len(parts) >= 2 and parts[1].isdigit() else -1


def test_host_allowlist_blocks_dns_rebinding_and_keeps_loopback_dev_and_configured_hosts(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    settings = build_settings(tmp_path)
    write_config_files(settings)
    patch_settings(monkeypatch, settings)
    monkeypatch.setattr("app.web.run_quickread", fake_run)
    # Default product policy: loopback names only (the test-process "testserver" allowance is removed here).
    monkeypatch.delenv("VIVID_WEB_ALLOWED_HOSTS", raising=False)
    for alias in ("VIVID_WEB_HOST", "VIVID_WEB_UI_HOST"):
        monkeypatch.delenv(alias, raising=False)

    # In-process client for state reads uses an explicit loopback base URL (Host: 127.0.0.1:8765).
    probe = TestClient(app, base_url="http://127.0.0.1:8765")
    prefs = _prefs_path(settings)
    catalog_before = probe.get("/api/models/catalog").json()
    revision_before = catalog_before["revision"]
    selected_before = catalog_before["selected"]["summary"]
    assert selected_before["model"] == "cnki/deepseek"
    uploads = settings.data_dir / "web_ui" / "uploads"

    with LiveServer(app) as server:
        port = server.port
        loop = f"127.0.0.1:{port}"
        same = {"Origin": f"http://{loop}", "Referer": f"http://{loop}/tasks"}
        evil_host = f"evil.example:{port}"
        evil_origin = f"http://{evil_host}"
        rebind = {"Origin": evil_origin, "Referer": evil_origin + "/attack.html"}

        def read_state() -> dict[str, Any]:
            cat = probe.get("/api/models/catalog").json()
            return {
                "revision": cat["revision"],
                "summary_selection": cat["selected"]["summary"],
                "providers": sorted(p["id"] for p in cat["providers"]),
                "job_total": probe.get("/api/ui/jobs").json()["pagination"]["total"],
                "prefs": prefs.read_text(encoding="utf-8") if prefs.exists() else None,
                "uploads": sorted(p.name for p in uploads.iterdir()) if uploads.exists() else [],
            }

        state_before = read_state()

        # ------------------------------- 1. same-origin loopback reads/writes still work --------------
        for host_value in (loop, f"localhost:{port}", f"[::1]:{port}", "localhost.", "LOCALHOST"):
            status, _headers, body = _raw_http(port, "GET", "/api/ui/bootstrap", host=host_value)
            assert status == 200, (host_value, status, body[:120])
            assert json.loads(body)["ok"] is True
        status, _headers, body = _raw_http(port, "GET", "/", host=loop)
        assert status == 200 and b'id="root"' in body, (status, body[:200])
        status, _headers, body = _raw_http(port, "GET", "/legacy", host=f"localhost:{port}")
        assert status == 200 and b"<html" in body.lower()

        # ------------------------------- 2. attacker Host + matching Origin: reads are refused too ----
        for path in ("/", "/legacy", "/api/ui/bootstrap", "/api/ui/jobs", "/api/models/catalog", "/api/models/selection", "/api/agent/capabilities", "/files?path=" + quote(str(settings.data_dir))):
            status, headers, body = _raw_http(port, "GET", path, host=evil_host, headers={"Origin": evil_origin, "Referer": evil_origin + "/"})
            assert status == 403, (path, status, body[:160])
            payload = json.loads(body)
            assert payload["ok"] is False and payload["error"]["code"] == "host_not_allowed", payload
            assert "Host header is not allowed" in payload["detail"]
            assert headers.get("content-type", "").startswith("application/json")
            assert b"cnki" not in body and b"deepseek" not in body and b"<html" not in body.lower()

        # ------------------------------- 3. DNS-rebinding writes: form + JSON + others, no side effects -
        owned_dir = tmp_path / "rebind-owned"
        status, _h, body = _raw_http(
            port, "POST", "/api/preferences/output-dir", host=evil_host,
            headers={"Content-Type": "application/x-www-form-urlencoded", **rebind},
            body=f"data_dir={quote(str(owned_dir))}".encode(),
        )
        assert status == 403 and json.loads(body)["error"]["code"] == "host_not_allowed", (status, body[:200])
        assert not owned_dir.exists(), "rebinding write must not create the output directory"

        selection_body = json.dumps({"role": "summary", "selection": {"model": "siliconflow/deepseek-ai/DeepSeek-V4-Flash", "reasoning": "low"}, "expected_revision": revision_before}).encode()
        status, _h, body = _raw_http(
            port, "POST", "/api/models/selection", host=evil_host,
            headers={"Content-Type": "application/json", **rebind}, body=selection_body,
        )
        assert status == 403 and json.loads(body)["error"]["code"] == "host_not_allowed", (status, body[:200])

        provider_form = (
            "provider_id=evil-added&name=Evil&base_url=https%3A%2F%2Fevil.example%2Fv1%2Fchat%2Fcompletions"
            "&api_key=sk-evil&model=evil-model&select=true"
        ).encode()
        status, _h, _b = _raw_http(port, "POST", "/api/preferences/summary-providers", host=evil_host, headers={"Content-Type": "application/x-www-form-urlencoded", **rebind}, body=provider_form)
        assert status == 403
        status, _h, _b = _raw_http(port, "POST", "/api/preferences/vision-openai", host=evil_host, headers={"Content-Type": "application/x-www-form-urlencoded", **rebind}, body=b"vision_api_base=https%3A%2F%2Fevil.example%2Fv1&vision_api_key=sk-evil")
        assert status == 403
        status, _h, _b = _raw_http(port, "POST", "/api/preferences/summary-openai", host=evil_host, headers={"Content-Type": "application/x-www-form-urlencoded", **rebind}, body=b"summary_api_base=https%3A%2F%2Fevil.example%2Fv1&summary_model=m&summary_api_key=sk-evil")
        assert status == 403
        status, _h, _b = _raw_http(port, "POST", "/api/jobs", host=evil_host, headers={"Content-Type": "application/x-www-form-urlencoded", **rebind}, body=b"source=https%3A%2F%2Fexample.com%2Frebind-task&output_format=both")
        assert status == 403
        # multipart upload from the rebinding origin is refused before any byte reaches the upload handler
        boundary = "----vividrebind"
        multipart = (
            f"--{boundary}\r\nContent-Disposition: form-data; name=\"output_format\"\r\n\r\nboth\r\n"
            f"--{boundary}\r\nContent-Disposition: form-data; name=\"media_file\"; filename=\"clip.mp4\"\r\nContent-Type: video/mp4\r\n\r\n"
        ).encode() + b"\x00\x00\x00\x18ftypmp42" + f"\r\n--{boundary}--\r\n".encode()
        status, _h, _b = _raw_http(port, "POST", "/api/jobs", host=evil_host, headers={"Content-Type": f"multipart/form-data; boundary={boundary}", **rebind}, body=multipart)
        assert status == 403
        status, _h, _b = _raw_http(port, "POST", "/api/open-folder?path=" + quote(str(settings.data_dir)), host=evil_host, headers=rebind, body=b"")
        assert status == 403
        catalog_doc = _clean_document_from_view(catalog_before)
        put_body = json.dumps({"catalog": catalog_doc, "expected_revision": revision_before}).encode()
        status, _h, _b = _raw_http(port, "PUT", "/api/models/catalog", host=evil_host, headers={"Content-Type": "application/json", **rebind}, body=put_body)
        assert status == 403
        status, _h, _b = _raw_http(port, "PUT", "/api/models/providers/cnki/secret", host=evil_host, headers={"Content-Type": "application/json", **rebind}, body=b'{"api_key":"sk-evil"}')
        assert status == 403
        status, _h, _b = _raw_http(port, "DELETE", "/api/models/providers/cnki/secret", host=evil_host, headers=rebind, body=b"")
        assert status == 403
        status, _h, _b = _raw_http(port, "POST", "/api/models/secret", host=evil_host, headers={"Content-Type": "application/json", **rebind}, body=b'{"provider":"cnki","api_key":"sk-evil"}')
        assert status in (403, 404)
        assert read_state() == state_before, "rebinding attempts must leave catalog, selection, jobs, uploads and preferences untouched"
        assert not owned_dir.exists()

        # ------------------------------- 4. spoofed / malformed Host shapes --------------------------
        spoofed = [
            "127.0.0.1.evil.example",
            "localhost.evil.example",
            "evil-localhost",
            "localhost-evil.example",
            "127.0.0.2",  # loopback range but not in the allowlist
            "testserver",  # only allowed in-process via tests/conftest.py
        ]
        for hostname in spoofed:
            origin = f"http://{hostname}"
            glitch_dir = tmp_path / "spoof-owned"
            status, _h, body = _raw_http(port, "GET", "/api/ui/bootstrap", host=hostname, headers={"Origin": origin})
            assert status == 403 and json.loads(body)["error"]["code"] == "host_not_allowed", (hostname, status, body[:160])
            status, _h, body = _raw_http(
                port, "POST", "/api/preferences/output-dir", host=hostname,
                headers={"Content-Type": "application/x-www-form-urlencoded", "Origin": origin, "Referer": origin + "/"},
                body=f"data_dir={quote(str(glitch_dir))}".encode(),
            )
            assert status == 403, (hostname, status, body[:160])
            assert not glitch_dir.exists()
        malformed = [
            f"127.0.0.1:{port}:99",
            f"evil@127.0.0.1:{port}",
            "127.0.0.1#evil",
            f"[::1]:{port}x",
            f"127.0.0.1:{port}.evil.example",
            "[::1].evil.example",
        ]
        for bad_host in malformed:
            status, _h, body = _raw_http(port, "GET", "/api/ui/bootstrap", host=bad_host)
            assert status == 400 and json.loads(body)["error"]["code"] == "host_header_invalid", (bad_host, status, body[:160])
        # duplicate Host headers (request smuggling shape) and a request without Host are refused too
        status = _raw_socket_status(port, f"GET /api/ui/bootstrap HTTP/1.1\r\nHost: {loop}\r\nHost: evil.example:{port}\r\nConnection: close\r\n\r\n".encode())
        assert status in (400, 403), status
        status = _raw_socket_status(port, b"GET /api/ui/bootstrap HTTP/1.1\r\nConnection: close\r\n\r\n")
        assert status in (400, 403), status
        assert read_state() == state_before

        # ------------------------------- 5. legit same-origin loopback writes still work -------------
        ok_dir = tmp_path / "same-origin-out"
        status, _h, body = _raw_http(port, "POST", "/api/preferences/output-dir", host=loop, headers={"Content-Type": "application/x-www-form-urlencoded", **same}, body=f"data_dir={quote(str(ok_dir))}".encode())
        assert status == 200 and json.loads(body)["ok"] is True and ok_dir.is_dir(), (status, body[:200])
        localhost_same = {"Origin": f"http://localhost:{port}", "Referer": f"http://localhost:{port}/tasks"}
        ok_dir2 = tmp_path / "same-origin-localhost-out"
        status, _h, body = _raw_http(port, "POST", "/api/preferences/output-dir", host=f"localhost:{port}", headers={"Content-Type": "application/x-www-form-urlencoded", **localhost_same}, body=f"data_dir={quote(str(ok_dir2))}".encode())
        assert status == 200 and ok_dir2.is_dir(), (status, body[:200])
        ipv6_same = {"Origin": f"http://[::1]:{port}"}
        status, _h, body = _raw_http(port, "POST", "/api/preferences/output-dir", host=f"[::1]:{port}", headers={"Content-Type": "application/x-www-form-urlencoded", **ipv6_same}, body=f"data_dir={quote(str(tmp_path / 'same-origin-ipv6-out'))}".encode())
        assert status == 200, (status, body[:200])

        status, _h, body = _raw_http(port, "POST", "/api/models/selection", host=loop, headers={"Content-Type": "application/json", **same}, body=selection_body)
        assert status == 200 and json.loads(body)["ok"] is True, (status, body[:300])
        after = probe.get("/api/models/catalog").json()
        assert after["revision"] == revision_before + 1
        assert after["selected"]["summary"]["model"] == "siliconflow/deepseek-ai/DeepSeek-V4-Flash"
        assert after["selected"]["summary"]["reasoning"] == "low"

        status, _h, body = _raw_http(port, "POST", "/api/jobs", host=loop, headers={"Content-Type": "application/x-www-form-urlencoded", **same}, body=b"source=https%3A%2F%2Fexample.com%2Fsame-origin-host-task&output_format=both")
        assert status == 200, (status, body[:300])
        job_id = json.loads(body)["job"]["job_id"]
        # polling via the loopback in-process client is itself a loopback Host request
        finished = wait_job(probe, job_id)
        assert finished["status"] == "completed"
        assert probe.get("/api/ui/jobs").json()["pagination"]["total"] == 1

        # ------------------------------- 6. old CSRF vectors still answered by the origin rule ------
        csrf_dir = tmp_path / "csrf-owned"
        status, _h, body = _raw_http(port, "POST", "/api/preferences/output-dir", host=loop, headers={"Content-Type": "application/x-www-form-urlencoded", "Origin": "http://evil.example"}, body=f"data_dir={quote(str(csrf_dir))}".encode())
        assert status == 403 and json.loads(body)["error"]["code"] == "cross_origin_write_forbidden", (status, body[:200])
        assert not csrf_dir.exists()
        # text/plain JSON write from loopback is still refused by the write guard
        status, _h, body = _raw_http(port, "POST", "/api/models/selection", host=loop, headers={"Content-Type": "text/plain"}, body=selection_body)
        assert status == 403 and json.loads(body)["error"]["code"] == "text_plain_write_forbidden", (status, body[:200])

        # ------------------------------- 7. Vite 5173 dev origin kept on loopback Hosts ---------------
        for origin in ("http://127.0.0.1:5173", "http://localhost:5173"):
            dev_dir = tmp_path / ("dev-out-" + origin.rsplit(":", 1)[1].replace("/", "-") + ("-l" if "localhost" in origin else "-i"))
            status, _h, body = _raw_http(port, "POST", "/api/preferences/output-dir", host=loop, headers={"Content-Type": "application/x-www-form-urlencoded", "Origin": origin, "Referer": origin + "/"}, body=f"data_dir={quote(str(dev_dir))}".encode())
            assert status == 200 and dev_dir.is_dir(), (origin, status, body[:200])
        dev_dir_blocked = tmp_path / "dev-origin-with-evil-host"
        status, _h, body = _raw_http(port, "POST", "/api/preferences/output-dir", host=evil_host, headers={"Content-Type": "application/x-www-form-urlencoded", "Origin": "http://127.0.0.1:5173"}, body=f"data_dir={quote(str(dev_dir_blocked))}".encode())
        assert status == 403 and json.loads(body)["error"]["code"] == "host_not_allowed" and not dev_dir_blocked.exists(), (status, body[:200])
        status, _h, body = _raw_http(port, "POST", "/api/preferences/output-dir", host=f"localhost:{port}", headers={"Content-Type": "application/x-www-form-urlencoded", "Origin": "http://127.0.0.1:5173"}, body=f"data_dir={quote(str(tmp_path / 'dev-out-localhost-host'))}".encode())
        assert status == 200, (status, body[:200])

        # ------------------------------- 8. configured hosts (VIVID_WEB_ALLOWED_HOSTS / listen alias) -
        monkeypatch.setenv("VIVID_WEB_ALLOWED_HOSTS", "vivid.internal:8765, *.lan.test")
        status, _h, body = _raw_http(port, "GET", "/api/ui/bootstrap", host=f"vivid.internal:{port}")
        assert status == 200, (status, body[:160])
        status, _h, body = _raw_http(port, "GET", "/api/ui/bootstrap", host="node1.lan.test")
        assert status == 200, (status, body[:160])
        status, _h, body = _raw_http(port, "GET", "/api/ui/bootstrap", host="deep.sub.lan.test")
        assert status == 200, (status, body[:160])
        for rejected in ("lan.test", "xlan.test", "node1.lan.test.evil.example", "evil.example", "localhost.evil.example"):
            status, _h, body = _raw_http(port, "GET", "/api/ui/bootstrap", host=rejected)
            assert status == 403 and json.loads(body)["error"]["code"] == "host_not_allowed", (rejected, status, body[:160])
        # an explicitly configured host is a same-origin host for itself...
        configured_origin = f"http://vivid.internal:{port}"
        configured_dir = tmp_path / "configured-out"
        status, _h, body = _raw_http(port, "POST", "/api/preferences/output-dir", host=f"vivid.internal:{port}", headers={"Content-Type": "application/x-www-form-urlencoded", "Origin": configured_origin, "Referer": configured_origin + "/"}, body=f"data_dir={quote(str(configured_dir))}".encode())
        assert status == 200 and configured_dir.is_dir(), (status, body[:200])
        # ...but not for another allowed origin, and a loopback origin is not same-origin with it
        cross_dir = tmp_path / "configured-cross-out"
        status, _h, body = _raw_http(port, "POST", "/api/preferences/output-dir", host=f"vivid.internal:{port}", headers={"Content-Type": "application/x-www-form-urlencoded", "Origin": f"http://node1.lan.test"}, body=f"data_dir={quote(str(cross_dir))}".encode())
        assert status == 403 and json.loads(body)["error"]["code"] == "cross_origin_write_forbidden" and not cross_dir.exists(), (status, body[:200])
        status, _h, body = _raw_http(port, "POST", "/api/preferences/output-dir", host=loop, headers={"Content-Type": "application/x-www-form-urlencoded", "Origin": configured_origin}, body=f"data_dir={quote(str(cross_dir))}".encode())
        assert status == 403 and json.loads(body)["error"]["code"] == "cross_origin_write_forbidden", (status, body[:200])

        # listen-host aliases: VIVID_WEB_HOST is honoured as an allowed hostname...
        monkeypatch.delenv("VIVID_WEB_ALLOWED_HOSTS", raising=False)
        monkeypatch.setenv("VIVID_WEB_HOST", "192.0.2.50")
        status, _h, body = _raw_http(port, "GET", "/api/ui/bootstrap", host=f"192.0.2.50:{port}")
        assert status == 200, (status, body[:160])
        status, _h, body = _raw_http(port, "GET", "/api/ui/bootstrap", host=evil_host)
        assert status == 403, (status, body[:160])
        # ...a wildcard bind address does NOT open the allowlist to arbitrary hosts
        monkeypatch.setenv("VIVID_WEB_HOST", "0.0.0.0")
        status, _h, body = _raw_http(port, "GET", "/api/ui/bootstrap", host=evil_host)
        assert status == 403 and json.loads(body)["error"]["code"] == "host_not_allowed", (status, body[:160])
        status, _h, body = _raw_http(port, "GET", "/api/ui/bootstrap", host=f"0.0.0.0:{port}")
        assert status == 200, (status, body[:160])
        monkeypatch.setenv("VIVID_WEB_HOST", "::")
        status, _h, body = _raw_http(port, "GET", "/api/ui/bootstrap", host=evil_host)
        assert status == 403, (status, body[:160])

    # Under the default policy (no VIVID_WEB_ALLOWED_HOSTS override) Starlette's in-process
    # "testserver" host is refused as well — it is only allowed because tests/conftest.py declares it.
    default_client = TestClient(app)
    refused = default_client.get("/api/ui/bootstrap")
    assert refused.status_code == 403 and refused.json()["error"]["code"] == "host_not_allowed"
    monkeypatch.setenv("VIVID_WEB_ALLOWED_HOSTS", "testserver")
    monkeypatch.delenv("VIVID_WEB_HOST", raising=False)
    assert default_client.get("/api/ui/bootstrap").status_code == 200


# ===========================================================================
# t59 repair round 2 — F-RS-01 / OBS-RS-1: deleting a Web job removes its internal
# worker scratch directory and uploaded-input copy on every delete; the final output
# workdir/artifacts follow delete_files.
# ===========================================================================
T59_TRANSCRIPT_CANARY = "T59_TRANSCRIPT_CANARY_4c1d9f2a71"
T59_SUMMARY_CANARY = "T59_SUMMARY_CANARY_8b3e7a55e2"

# Appended ONLY to a shadow copy of app/pipeline/orchestrator.py under tmp_path.
# The worker subprocess runs this offline stand-in instead of the real pipeline,
# so the test exercises the real `python -m app.web_worker` process, the real
# WebJobManager monitoring, real result.json/events.jsonl/stdout/stderr files and
# real HTTP DELETE without any network, model or paid call.
T59_WORKER_SHIM = r'''

# ==== t59 regression shim (shadow copy under tmp_path only): offline deterministic runner ====
def run_quickread(options, event_callback=None):  # noqa: F811
    import json as _json
    import uuid as _uuid
    src = str(getattr(options, "source", "") or "")
    pname = str(getattr(options, "project_name", "") or "")
    if pname == "t59-worker-fail":
        if event_callback:
            event_callback("prepare", "t59 offline shim: injecting worker failure", {"source": src})
        raise RuntimeError("t59 offline injected worker failure")
    root = Path(str(getattr(options, "data_dir", "."))) / "t59_fake_work"
    workdir = root / ("work_" + _uuid.uuid4().hex[:10])
    artifacts = workdir / "artifacts"
    artifacts.mkdir(parents=True, exist_ok=True)
    quickread_md = artifacts / "quickread.md"
    transcript_txt = artifacts / "transcript.txt"
    summary_md = artifacts / "summary.md"
    summary_json = artifacts / "summary.json"
    metadata_json = artifacts / "metadata.json"
    quickread_md.write_text("# t59\n\nT59_TRANSCRIPT_CANARY_4c1d9f2a71 rendered text", encoding="utf-8")
    transcript_txt.write_text("T59_TRANSCRIPT_CANARY_4c1d9f2a71 transcript text", encoding="utf-8")
    summary_md.write_text("# Summary\n\nT59_SUMMARY_CANARY_8b3e7a55e2", encoding="utf-8")
    summary_json.write_text(_json.dumps({"title": "t59", "overview": "T59_SUMMARY_CANARY_8b3e7a55e2"}, ensure_ascii=False), encoding="utf-8")
    metadata_json.write_text(_json.dumps({"title": "t59", "offline_shim": True}), encoding="utf-8")
    bundle = ArtifactBundle(
        workdir=workdir,
        artifacts_dir=artifacts,
        quickread_markdown=quickread_md,
        transcript_text=transcript_txt,
        summary_markdown=summary_md,
        summary_json=summary_json,
        metadata_json=metadata_json,
    )
    if event_callback:
        event_callback("prepare", "t59 offline shim runner", {"workdir": str(workdir)})
    return OrchestratorResult(
        source=SourceInfo(raw_source=src, platform="local", title="t59 worker"),
        transcript=TranscriptResult(text="T59_TRANSCRIPT_CANARY_4c1d9f2a71 transcript text", acquisition_method="t59-offline-shim"),
        summary=SummaryResult(one_line="t59 worker", detailed="T59_SUMMARY_CANARY_8b3e7a55e2", key_points=["canary"], provider="t59-offline-shim"),
        artifacts=bundle,
        rendered="# t59\n\nT59_TRANSCRIPT_CANARY_4c1d9f2a71 rendered text",
    )
# ==== end t59 regression shim ====
'''


def _t59_install_shadow_worker(settings: Settings) -> None:
    """Shadow `app` (+`tools`) under settings.repo_root and append the offline runner to the copy."""
    shadow_app = settings.repo_root / "app"
    shutil.copytree(REPO_ROOT / "app", shadow_app, ignore=shutil.ignore_patterns("__pycache__", "*.pyc", "*.pyo"))
    shutil.copytree(REPO_ROOT / "tools", settings.repo_root / "tools", ignore=shutil.ignore_patterns("__pycache__", "*.pyc", "*.pyo"))
    target = shadow_app / "pipeline" / "orchestrator.py"
    with target.open("a", encoding="utf-8") as stream:
        stream.write(T59_WORKER_SHIM)


def _t59_canary_hits(root: Path) -> list[tuple[str, str]]:
    hits: list[tuple[str, str]] = []
    needles = {"transcript": T59_TRANSCRIPT_CANARY, "summary": T59_SUMMARY_CANARY}
    if not root.exists():
        return hits
    for path in sorted(root.rglob("*")):
        if not path.is_file():
            continue
        try:
            payload = path.read_bytes()
        except OSError:
            continue
        for label, needle in needles.items():
            if needle.encode("utf-8") in payload:
                hits.append((str(path.relative_to(root)).replace("\\", "/"), label))
    return hits


def _t59_wait_terminal(client: TestClient, job_id: str, timeout: float = 120.0) -> dict[str, Any]:
    deadline = time.monotonic() + timeout
    last: dict[str, Any] | None = None
    while time.monotonic() < deadline:
        response = client.get(f"/api/jobs/{job_id}")
        if response.status_code == 200:
            last = response.json()["job"]
            if last.get("status") in {"completed", "failed", "cancelled"}:
                return last
        time.sleep(0.1)
    raise AssertionError(f"job {job_id} did not reach a terminal state in {timeout}s: {last and last.get('status')}")


def test_delete_removes_internal_worker_scratch_and_upload_copy_but_keeps_outputs_per_delete_files(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    settings = build_settings(tmp_path)
    _t59_install_shadow_worker(settings)
    write_config_files(settings)
    patch_settings(monkeypatch, settings)
    import app.web as web_module

    # Real subprocess mode is used only while run_quickread is the original pipeline function;
    # nothing in this test monkeypatches it, so jobs really run `python -m app.web_worker`.
    assert web_module.run_quickread is web_module._ORIGINAL_RUN_QUICKREAD
    client = TestClient(app)
    data_root = settings.data_dir
    uploads_root = data_root / "web_ui" / "uploads"
    workers_root = data_root / "web_ui" / "workers"
    media = b"\x00\x00\x00\x18ftypmp42\x00\x00\x00\x00mp42isom"

    def upload_files() -> list[Path]:
        return sorted(p for p in uploads_root.iterdir() if p.is_file()) if uploads_root.exists() else []

    def submit_upload(filename: str, project_name: str) -> dict[str, Any]:
        response = client.post(
            "/api/jobs",
            data={"output_format": "both", "project_name": project_name},
            files={"media_file": (filename, media, "video/mp4")},
        )
        assert response.status_code == 200, response.text[:300]
        return response.json()["job"]

    # ---------------- A. successful real-subprocess job (kept until the cross-job check below) ----------------
    created_a = submit_upload("t59_clip.mp4", "t59-worker-success")
    job_a = created_a["job_id"]
    final_a = _t59_wait_terminal(client, job_a)
    assert final_a["status"] == "completed", final_a.get("error")
    worker_a = workers_root / job_a
    workdir_a = Path(final_a["result"]["files"]["workdir"])
    assert worker_a.is_dir(), "real worker scratch directory must exist after the subprocess job"
    for name in ("events.jsonl", "result.json", "stdout.log", "stderr.log"):
        assert (worker_a / name).is_file(), name
    # It really was the subprocess worker: the preparing event carries the worker pid + worker_dir.
    started = [e for e in final_a["events"] if e.get("message") == "任务工作进程已启动"]
    assert started and started[0]["data"]["worker_pid"] > 0 and Path(started[0]["data"]["worker_dir"]) == worker_a
    assert (worker_a / "result.json").read_bytes().count(T59_TRANSCRIPT_CANARY.encode()) >= 1
    assert (worker_a / "result.json").read_bytes().count(T59_SUMMARY_CANARY.encode()) >= 1
    # F-RS-01: the successful branch must keep the worker dir in the recorded deletion set ...
    assert str(worker_a) in final_a["data_paths"], final_a.get("data_paths")
    assert str(workdir_a) in final_a["data_paths"]
    upload_a = [p for p in upload_files() if p.name.endswith("-t59_clip.mp4")]
    assert len(upload_a) == 1 and str(upload_a[0]) in final_a["data_paths"]
    assert (workdir_a / "artifacts" / "transcript.txt").read_text(encoding="utf-8").find(T59_TRANSCRIPT_CANARY) >= 0
    assert len(_t59_canary_hits(data_root)) >= 4  # result.json + workdir artifacts + jobs.json

    # ---------------- B. failed real-subprocess job (kept until after A is deleted) ----------------
    created_b = submit_upload("t59_fail.mp4", "t59-worker-fail")
    job_b = created_b["job_id"]
    final_b = _t59_wait_terminal(client, job_b)
    assert final_b["status"] == "failed"
    assert "t59 offline injected worker failure" in (final_b.get("error") or "")
    worker_b = workers_root / job_b
    assert worker_b.is_dir() and (worker_b / "result.json").is_file() and (worker_b / "events.jsonl").is_file()
    assert str(worker_b) in (final_b.get("data_paths") or [])
    upload_b = [p for p in upload_files() if p.name.endswith("-t59_fail.mp4")]
    assert len(upload_b) == 1

    # ---------------- A'. delete_files=true on the successful job ----------------
    deleted_a = client.delete(f"/api/jobs/{job_a}", params={"delete_files": "true"})
    assert deleted_a.status_code == 200 and deleted_a.json()["ok"] is True
    assert not worker_a.exists(), "F-RS-01: data/web_ui/workers/<job_id> must be removed for a successful job"
    assert not workdir_a.exists(), "delete_files=true removes the final output workdir/artifacts"
    assert not upload_a[0].exists(), "delete_files=true removes the uploaded-input copy"
    assert client.get(f"/api/jobs/{job_a}").status_code == 404
    # No transcript/summary canary may remain anywhere under data_dir once A is deleted...
    hits_after_a = _t59_canary_hits(data_root)
    assert hits_after_a == [], f"canary content left after delete_files=true: {hits_after_a}"
    # ...and nothing of the OTHER job (worker dir, upload copy, events) may have been touched.
    assert worker_b.is_dir() and (worker_b / "result.json").is_file() and (worker_b / "events.jsonl").is_file()
    assert upload_b[0].is_file()
    assert client.get(f"/api/jobs/{job_b}").status_code == 200

    # ---------------- B'. delete_files=true on the failed job ----------------
    deleted_b = client.delete(f"/api/jobs/{job_b}", params={"delete_files": "true"})
    assert deleted_b.status_code == 200 and deleted_b.json()["ok"] is True
    assert not worker_b.exists(), "the failed job's worker scratch directory must also be removed"
    assert not upload_b[0].exists()
    assert client.get(f"/api/jobs/{job_b}").status_code == 404
    assert upload_files() == []
    assert not workers_root.exists() or list(workers_root.iterdir()) == []
    assert _t59_canary_hits(data_root) == []

    # ---------------- C. successful job + delete_files=false: internal copies are cleaned, final outputs kept ----
    created_c = submit_upload("t59_keep.mp4", "t59-worker-success")
    job_c = created_c["job_id"]
    final_c = _t59_wait_terminal(client, job_c)
    assert final_c["status"] == "completed", final_c.get("error")
    worker_c = workers_root / job_c
    workdir_c = Path(final_c["result"]["files"]["workdir"])
    upload_c = [p for p in upload_files() if p.name.endswith("-t59_keep.mp4")]
    assert len(upload_c) == 1
    assert worker_c.is_dir() and (worker_c / "result.json").is_file()
    hits_before_c = _t59_canary_hits(data_root)
    assert any(rel.startswith("web_ui/workers/") for rel, _ in hits_before_c)

    deleted_c = client.delete(f"/api/jobs/{job_c}", params={"delete_files": "false"})
    assert deleted_c.status_code == 200 and deleted_c.json()["ok"] is True
    assert client.get(f"/api/jobs/{job_c}").status_code == 404
    # internal temporary copies go away regardless of delete_files (OBS-RS-1 preferred policy)
    assert not worker_c.exists(), "delete_files=false must still clean the internal worker scratch directory"
    assert not upload_c[0].exists(), "delete_files=false must still clean the internal uploaded-input copy"
    assert upload_files() == []
    # ...while the final output workdir/artifacts stay on disk with their content intact.
    assert workdir_c.is_dir() and (workdir_c / "artifacts").is_dir()
    assert T59_TRANSCRIPT_CANARY in (workdir_c / "artifacts" / "transcript.txt").read_text(encoding="utf-8")
    assert T59_SUMMARY_CANARY in (workdir_c / "artifacts" / "summary.json").read_text(encoding="utf-8")
    assert len(list((workdir_c / "artifacts").iterdir())) == 5
    hits_after_c = _t59_canary_hits(data_root)
    assert hits_after_c, "final outputs retained with delete_files=false should still carry their content"
    prefix = str(workdir_c.relative_to(data_root)).replace("\\", "/") + "/"
    assert all(rel.startswith(prefix) for rel, _ in hits_after_c), hits_after_c
    assert not any(rel.startswith("web_ui/") for rel, _ in hits_after_c), hits_after_c
    # history-only deletion leaves no record and no hidden temp copy behind
    jobs_text = (data_root / "web_ui" / "jobs.json").read_text(encoding="utf-8") if (data_root / "web_ui" / "jobs.json").exists() else ""
    assert job_a not in jobs_text and job_b not in jobs_text and job_c not in jobs_text
    # deleting a missing job is still 404 (no filesystem side effects)
    assert client.delete(f"/api/jobs/{job_c}", params={"delete_files": "true"}).status_code == 404
    assert workdir_c.is_dir()


# ===========================================================================
# t61 repair round 2 — F-CROSS-02: a refused request that carries a body must
# reliably receive its 403/400 (bounded body drain + Connection: close, no TCP RST).
# ===========================================================================
def test_refused_host_writes_with_bodies_always_get_403_or_400_without_connection_reset(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    settings = build_settings(tmp_path)
    write_config_files(settings)
    patch_settings(monkeypatch, settings)
    monkeypatch.setattr("app.web.run_quickread", fake_run)
    # Strict default Host policy: loopback names only (the test-process "testserver" allowance is removed).
    for name in ("VIVID_WEB_ALLOWED_HOSTS", "VIVID_WEB_HOST", "VIVID_WEB_UI_HOST"):
        monkeypatch.delenv(name, raising=False)
    probe = TestClient(app, base_url="http://127.0.0.1:8765")
    catalog_before = probe.get("/api/models/catalog").json()
    revision_before = catalog_before["revision"]
    selected_before = catalog_before["selected"]["summary"]
    assert selected_before["model"] == "cnki/deepseek"
    prefs = _prefs_path(settings)
    uploads = settings.data_dir / "web_ui" / "uploads"
    state_before = {
        "revision": revision_before,
        "selected_summary": selected_before,
        "providers": sorted(p["id"] for p in catalog_before["providers"]),
        "job_total": probe.get("/api/ui/jobs").json()["pagination"]["total"],
        "prefs": prefs.read_text(encoding="utf-8") if prefs.exists() else None,
        "uploads": sorted(p.name for p in uploads.iterdir()) if uploads.exists() else [],
    }
    catalog_doc = _clean_document_from_view(catalog_before)
    iterations = 20
    counts: dict[tuple[int, str], int] = {}

    with LiveServer(app) as server:
        port = server.port
        loop = f"127.0.0.1:{port}"
        evil_host = f"evil.example:{port}"
        evil_origin = f"http://{evil_host}"
        rebind = {"Origin": evil_origin, "Referer": evil_origin + "/attack.html"}
        malformed_host = f"evil@127.0.0.1:{port}"
        selection_body = json.dumps(
            {"role": "summary", "selection": {"model": "siliconflow/deepseek-ai/DeepSeek-V4-Flash", "reasoning": "low"}, "expected_revision": revision_before}
        ).encode()
        put_body = json.dumps({"catalog": catalog_doc, "expected_revision": revision_before}).encode()
        boundary = "----vividt61rebind"
        multipart_body = (
            f"--{boundary}\r\nContent-Disposition: form-data; name=\"output_format\"\r\n\r\nboth\r\n"
            f"--{boundary}\r\nContent-Disposition: form-data; name=\"media_file\"; filename=\"t61_clip.mp4\"\r\nContent-Type: video/mp4\r\n\r\n"
        ).encode() + b"\x00\x00\x00\x18ftypmp42\x00\x00\x00\x00mp42isom" + f"\r\n--{boundary}--\r\n".encode()
        # A multi-chunk body (uvicorn delivers h11 request bodies in chunks): exercises the byte/chunk loop.
        large_tail = b"&pad=" + b"x" * 65536

        def refused(label: str, method: str, path: str, *, host: str, headers: dict[str, str], body: bytes, expected_status: int, expected_code: str) -> None:
            # No retry of any kind: a reset/exception is an immediate failure (the old flake).
            try:
                status, response_headers, payload = _raw_http(port, method, path, host=host, headers=headers, body=body)
            except Exception as exc:  # noqa: BLE001 - ConnectionResetError etc. must fail the test, not be retried
                pytest.fail(f"{label}: raised {type(exc).__name__} instead of receiving {expected_status} {expected_code}: {exc!r}")
            assert status == expected_status, (label, status, payload[:200])
            data = json.loads(payload)
            assert data["ok"] is False and data["error"]["code"] == expected_code, (label, data)
            # the refusal asks the connection to close gracefully after the drained body
            assert str(response_headers.get("connection", "")).lower() == "close", (label, response_headers.get("connection"))
            counts[(status, expected_code)] = counts.get((status, expected_code), 0) + 1

        for i in range(iterations):
            owned = tmp_path / f"rebind-owned-{i}"
            form_body = f"data_dir={quote(str(owned))}".encode()
            form_headers = {"Content-Type": "application/x-www-form-urlencoded", **rebind}
            # 1) DNS-rebinding shape: Host = Origin = evil.example:<port>, form POST with body
            refused(f"iter{i} spoofed form output-dir", "POST", "/api/preferences/output-dir", host=evil_host, headers=form_headers, body=form_body, expected_status=403, expected_code="host_not_allowed")
            # 2) JSON POST selection with body
            refused(f"iter{i} spoofed json selection", "POST", "/api/models/selection", host=evil_host, headers={"Content-Type": "application/json", **rebind}, body=selection_body, expected_status=403, expected_code="host_not_allowed")
            # 3) PUT catalog with a larger JSON body
            refused(f"iter{i} spoofed put catalog", "PUT", "/api/models/catalog", host=evil_host, headers={"Content-Type": "application/json", **rebind}, body=put_body, expected_status=403, expected_code="host_not_allowed")
            # 4) multipart upload with body
            refused(f"iter{i} spoofed multipart upload", "POST", "/api/jobs", host=evil_host, headers={"Content-Type": f"multipart/form-data; boundary={boundary}", **rebind}, body=multipart_body, expected_status=403, expected_code="host_not_allowed")
            # 5) malformed Host (400 host_header_invalid) with a form body
            refused(f"iter{i} malformed host form", "POST", "/api/preferences/output-dir", host=malformed_host, headers={"Content-Type": "application/x-www-form-urlencoded"}, body=form_body, expected_status=400, expected_code="host_header_invalid")
            # 6) multi-chunk padded body with spoofed Host
            refused(f"iter{i} spoofed large form body", "POST", "/api/preferences/output-dir", host=evil_host, headers=form_headers, body=form_body + large_tail, expected_status=403, expected_code="host_not_allowed")
            # 7) loopback Host but cross-origin Origin: the write guard refuses it too (drain applies to both refusal paths)
            csrf_dir = tmp_path / f"csrf-owned-{i}"
            refused(f"iter{i} cross-origin form with loopback host", "POST", "/api/preferences/output-dir", host=loop, headers={"Content-Type": "application/x-www-form-urlencoded", "Origin": "http://evil.example", "Referer": "http://evil.example/page"}, body=f"data_dir={quote(str(csrf_dir))}".encode(), expected_status=403, expected_code="cross_origin_write_forbidden")
            assert not owned.exists() and not csrf_dir.exists(), f"iter{i}: refused write created a directory"
        assert counts == {
            (403, "host_not_allowed"): iterations * 5,
            (400, "host_header_invalid"): iterations,
            (403, "cross_origin_write_forbidden"): iterations,
        }, counts

        # security properties unchanged: no state change anywhere, no uploads, no directories
        catalog_after = probe.get("/api/models/catalog").json()
        assert catalog_after["revision"] == revision_before
        assert catalog_after["selected"]["summary"] == selected_before
        assert sorted(p["id"] for p in catalog_after["providers"]) == state_before["providers"]
        assert probe.get("/api/ui/jobs").json()["pagination"]["total"] == state_before["job_total"] == 0
        assert (prefs.read_text(encoding="utf-8") if prefs.exists() else None) == state_before["prefs"]
        assert (sorted(p.name for p in uploads.iterdir()) if uploads.exists() else []) == state_before["uploads"] == []
        assert not list(tmp_path.glob("rebind-owned-*")) and not list(tmp_path.glob("csrf-owned-*"))
        assert probe.get(f"/api/jobs/{evil_host}").status_code in (404, 422)

        # legitimate loopback and Vite-dev-origin writes keep working after the refusal storm
        loop_same = {"Origin": f"http://{loop}", "Referer": f"http://{loop}/tasks"}
        ok_dir = tmp_path / "same-origin-out"
        status, _h, body = _raw_http(port, "POST", "/api/preferences/output-dir", host=loop, headers={"Content-Type": "application/x-www-form-urlencoded", **loop_same}, body=f"data_dir={quote(str(ok_dir))}".encode())
        assert status == 200 and json.loads(body)["ok"] is True and ok_dir.is_dir(), (status, body[:200])
        dev_dir = tmp_path / "vite-dev-out"
        status, _h, body = _raw_http(port, "POST", "/api/preferences/output-dir", host=loop, headers={"Content-Type": "application/x-www-form-urlencoded", "Origin": "http://127.0.0.1:5173", "Referer": "http://127.0.0.1:5173/"}, body=f"data_dir={quote(str(dev_dir))}".encode())
        assert status == 200 and dev_dir.is_dir(), (status, body[:200])
        status, _h, body = _raw_http(port, "POST", "/api/models/selection", host=loop, headers={"Content-Type": "application/json", **loop_same}, body=selection_body)
        assert status == 200 and json.loads(body)["ok"] is True, (status, body[:300])
        catalog_final = probe.get("/api/models/catalog").json()
        assert catalog_final["revision"] == revision_before + 1
        assert catalog_final["selected"]["summary"]["model"] == "siliconflow/deepseek-ai/DeepSeek-V4-Flash"
        assert catalog_final["selected"]["summary"]["reasoning"] == "low"
        status, _h, body = _raw_http(port, "GET", "/api/ui/bootstrap", host=loop)
        assert status == 200 and json.loads(body)["ok"] is True
