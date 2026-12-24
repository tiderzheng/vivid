from __future__ import annotations

"""API-level tests for the new Web UI (W5).

They exercise the real FastAPI routes the SPA calls: static hosting of the
built Vite bundle, ``/api/ui/*`` task + artifact projections, the existing
task submission/cancel/retry/continue endpoints that the SPA drives, and the
``/api/models/*`` catalog surfaces rendered by the model settings panel.

Isolation: every test builds a Settings object rooted in ``tmp_path`` (its own
``data_dir`` and ``repo_root``) and patches BOTH ``app.web.load_settings`` and
``app.web_models.load_settings``.  An autouse fixture records the SHA-256 of
the real ``configs/web_ui/preferences.json`` and ``configs/models/catalog.json``
and fails the test if either changes.  No real API keys are read or printed.
"""

import copy
import hashlib
import json
import re
import shutil
import threading
import time
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest
from fastapi.testclient import TestClient

from app.agent.errors import AgentError
from app.config import Settings
from app.exceptions import VividError
from app.models.artifact import ArtifactBundle
from app.models.calibration import CalibrationResult
from app.models.source import SourceInfo
from app.models.summary import DegradationCoverage, DegradationInfo, DegradationReason, SummaryResult
from app.models.transcript import TranscriptResult, TranscriptSegment, TranscriptTimeline
from app.pipeline.orchestrator import OrchestratorResult
from app.services.run_state import save_run_state
from app.web import WebJobRecord, app, get_job_manager

REPO_ROOT = Path(__file__).resolve().parents[1]
DIST = REPO_ROOT / "app" / "web_ui_dist"
REAL_PREFS = REPO_ROOT / "configs" / "web_ui" / "preferences.json"
REAL_CATALOG = REPO_ROOT / "configs" / "models" / "catalog.json"
EXAMPLE_CATALOG = REPO_ROOT / "configs" / "models" / "catalog.example.json"
SECRET_SENTINEL = "sk-ui-test-secret-must-never-appear-7c1e"


def _sha256(path: Path) -> str | None:
    return hashlib.sha256(path.read_bytes()).hexdigest() if path.is_file() else None


@pytest.fixture(autouse=True)
def _real_config_files_unchanged():
    before = {path: _sha256(path) for path in (REAL_PREFS, REAL_CATALOG, EXAMPLE_CATALOG)}
    yield
    after = {path: _sha256(path) for path in (REAL_PREFS, REAL_CATALOG, EXAMPLE_CATALOG)}
    assert after == before, "tests must never modify the real configs/web_ui or configs/models files"


# --------------------------------------------------------------------------- helpers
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
        shutil.copyfile(EXAMPLE_CATALOG, target)
        settings.models_config_path = target


def patch_settings(monkeypatch: pytest.MonkeyPatch, settings: Settings) -> None:
    monkeypatch.setattr("app.web.load_settings", lambda: settings)
    monkeypatch.setattr("app.web_models.load_settings", lambda: settings)


def make_result(options: Any, *, degraded: bool = False, tag: str = "normal") -> OrchestratorResult:
    """Synthetic pipeline result written by the fake in-process runner (no network)."""
    data_dir = Path(options.data_dir)
    workdir = data_dir / "ui_test_runs" / f"run-{tag}"
    artifacts_dir = workdir / "artifacts"
    artifacts_dir.mkdir(parents=True, exist_ok=True)
    segments = [
        TranscriptSegment(index=0, start_ms=0, end_ms=4200, text="这是第一段转写，讲的是连续性。", source="whisper"),
        TranscriptSegment(index=1, start_ms=4200, end_ms=9100, text="这是第二段转写，讲的是街角与停留。", source="whisper"),
        TranscriptSegment(index=2, start_ms=9100, end_ms=15000, text="这是第三段转写，讲的是骑行与接驳。", source="whisper"),
    ]
    text = "\n".join(segment.text for segment in segments)
    timeline = TranscriptTimeline(
        unit="milliseconds", status="available", source="whisper", segment_count=len(segments),
        covered_ms=15000, media_duration_ms=15000, reason=None, legacy=False,
    )
    transcript = TranscriptResult(text=text, acquisition_method="Internal Whisper large-v3-turbo", segments=segments, timeline=timeline)
    if degraded:
        degradation = DegradationInfo(
            degraded=True, provider_fallback=False, strategy="hierarchical", truncated=True,
            coverage=DegradationCoverage(complete=False, chunks_total=5, chunks_used=3, input_chars=50000, covered_chars=30000),
            reasons=[DegradationReason(code="summary_provider_partial", message="2 of 5 chunks failed"), DegradationReason(code="partial_input_coverage", message="partial")],
            legacy=False,
        )
        provider = "test-provider"
    else:
        degradation = DegradationInfo(
            degraded=False, provider_fallback=False, strategy="single_pass", truncated=False,
            coverage=DegradationCoverage(complete=True, chunks_total=1, chunks_used=1, input_chars=len(text), covered_chars=len(text)),
            reasons=[], legacy=False,
        )
        provider = "test-provider"
    summary = SummaryResult(
        title="城市里的慢行系统" if not degraded else "讲座：如何读懂一座城市",
        overview="从连续性、街角与骑行接驳三个角度解释慢行系统。" if not degraded else "讲座从街道观察的维度切入，当前摘要只覆盖部分内容块。",
        core_points=["连续性优先于单点设施", "街角是停留与相遇的关键", "骑行网络需要与公交接驳"],
        controversies=["机动车路权再分配"], action_suggestions=["优先补齐过街断点", "开展街角微更新试点"],
        playful_comment="慢一点，城市才看得清。", provider=provider, degradation=degradation,
    )
    calibration = CalibrationResult(cn_text="中文校准稿：连续性决定体验。", en_text="English calibration draft.", provider=provider)
    bundle = ArtifactBundle(
        workdir=workdir, artifacts_dir=artifacts_dir,
        quickread_markdown=artifacts_dir / "quickread.md", transcript_text=artifacts_dir / "transcript.txt",
        summary_markdown=artifacts_dir / "summary.md", summary_json=artifacts_dir / "summary.json",
        metadata_json=artifacts_dir / "metadata.json", checkpoint_json=artifacts_dir / "run_state.json",
        calibrated_cn_markdown=artifacts_dir / "calibrated_cn.md", calibrated_en_markdown=artifacts_dir / "calibrated_en.md",
        transcript_segments_json=artifacts_dir / "transcript.segments.json",
    )
    bundle.quickread_markdown.write_text("# 城市里的慢行系统\n\n" + summary.overview, encoding="utf-8")
    bundle.transcript_text.write_text(text, encoding="utf-8")
    bundle.summary_markdown.write_text("# 摘要\n\n" + summary.overview, encoding="utf-8")
    bundle.summary_json.write_text(json.dumps(summary.to_payload(), ensure_ascii=False, indent=2), encoding="utf-8")
    bundle.metadata_json.write_text(json.dumps({"models": {"summary": "test-provider"}}, ensure_ascii=False), encoding="utf-8")
    bundle.calibrated_cn_markdown.write_text(calibration.cn_text, encoding="utf-8")
    bundle.calibrated_en_markdown.write_text(calibration.en_text, encoding="utf-8")
    bundle.transcript_segments_json.write_text(
        json.dumps({"schema_version": "1", "timeline": timeline.to_dict(), "segments": [s.to_dict() for s in segments]}, ensure_ascii=False),
        encoding="utf-8",
    )
    (artifacts_dir / "thumbnail.png").write_bytes(b"\x89PNG\r\n\x1a\n" + b"\x00" * 64)
    (artifacts_dir / "notes.bin").write_bytes(b"\xff\xfe\x00binary")
    state_payload = {
        "media_path": str(workdir / "media.mp4"), "transcript": transcript.to_payload(),
        "summary": summary.to_payload(), "calibration": calibration.to_payload(),
        "rendered": "# 城市里的慢行系统", "last_completed_stage": "artifacts",
    }
    save_run_state(workdir, state_payload)
    if options.source == "https://example.com/fail":
        raise VividError("模拟的摘要模型调用失败：provider 请求超时")
    return OrchestratorResult(
        source=SourceInfo(raw_source=options.source, platform="local", title=summary.title),
        transcript=transcript, summary=summary, calibration=calibration, artifacts=bundle,
        rendered="# 城市里的慢行系统", diagnostics=[{"stage": "completed", "message": "完成"}],
    )


def fake_run(options: Any, event_callback: Any = None):
    tag = "degraded" if "degraded" in str(options.source) else ("fail" if str(options.source).endswith("/fail") else "normal")
    workdir = Path(options.data_dir) / "ui_test_runs" / f"run-{tag}"
    resume_stage = getattr(options, "resume_stage", None)
    if event_callback:
        if resume_stage != "summarize":
            event_callback("transcription", "开始本机转写", {"model": "large-v3-turbo"})
        event_callback("summarize", "摘要生成完成", {"provider": "test-provider"})
        # the real worker reports its workdir through events before a failure; this makes the
        # checkpoint discoverable for “从检查点续跑”
        event_callback("artifacts", "准备输出工件", {"workdir": str(workdir)})
    return make_result(options, degraded=tag == "degraded", tag=tag)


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


# --------------------------------------------------------------------------- 1. static hosting
def test_root_serves_built_spa_without_cdn_and_legacy_remains(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    assert (DIST / "index.html").is_file(), "app/web_ui_dist/index.html must be shipped (run npm --prefix web run build)"
    settings = build_settings(tmp_path)
    write_config_files(settings)
    patch_settings(monkeypatch, settings)
    client = TestClient(app)

    root = client.get("/")
    assert root.status_code == 200
    assert root.headers["content-type"].startswith("text/html")
    html = root.text
    assert '<div id="root"></div>' in html
    assert "/assets/" in html and ".js" in html and ".css" in html
    # no external/CDN resources in the SPA shell or its build output
    import re

    for text in (html, *[p.read_text(encoding="utf-8") for p in (DIST / "assets").glob("*.css")]):
        assert not re.search(r"(?:src|href)=\"https?://", text), "SPA shell must not reference external hosts"
    assert "cdn." not in html.lower()

    # referenced assets are served by FastAPI and non-empty
    assets = re.findall(r"/assets/([A-Za-z0-9_.\-]+)", html)
    assert assets, html
    for name in assets:
        response = client.get(f"/assets/{name}")
        assert response.status_code == 200, name
        assert len(response.content) > 100
    js = next(client.get(f"/assets/{n}") for n in assets if n.endswith(".js"))
    js_body = js.text
    assert "__VITE" not in js_body
    for external in ("https://cdn", "unpkg.com", "cdn.jsdelivr.net", "fonts.googleapis.com"):
        assert external not in js_body, f"bundle references external resource {external}"

    # SPA fallback serves index.html for client routes, never for API namespaces
    deep = client.get("/tasks/job_does_not_exist?tab=transcript")
    assert deep.status_code == 200 and '<div id="root"></div>' in deep.text
    assert client.get("/settings/models").status_code == 200
    assert client.get("/api/definitely-not-a-route").status_code == 404
    assert client.get("/assets/not-a-real-file.js").status_code == 404

    # legacy single-page UI remains reachable with its full markup
    legacy = client.get("/legacy")
    assert legacy.status_code == 200
    assert "Vivid Web UI" in legacy.text
    assert "Whisper 模型" in legacy.text
    assert "历史任务" in legacy.text
    assert 'id="history-page-size"' in legacy.text
    assert "/api/bilibili/auth/qrcode" in legacy.text

    # existing API health unaffected
    assert client.get("/api/health").status_code == 200


# --------------------------------------------------------------------------- 2. secret-free UI bootstrap
def test_ui_bootstrap_is_secret_free_and_reports_live_defaults(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    settings = build_settings(tmp_path)
    write_config_files(settings)
    patch_settings(monkeypatch, settings)
    monkeypatch.setenv("UI_TEST_SUMMARY_KEY", SECRET_SENTINEL)
    client = TestClient(app)

    # legacy bootstrap includes masked legacy defaults; the SPA loader must strip key material
    legacy_boot = client.get("/api/bootstrap")
    assert legacy_boot.status_code == 200

    response = client.get("/api/ui/bootstrap")
    assert response.status_code == 200
    body = response.text
    assert SECRET_SENTINEL not in body
    data = response.json()
    assert data["ok"] is True
    assert set(data) >= {"defaults", "options", "stats", "models_summary"}
    for key in ("summary_api_key", "vision_api_key", "bili_cookie", "sessdata", "siliconflow_api_key", "dashscope_api_key"):
        assert key not in data["defaults"], f"{key} must never be sent to the SPA bootstrap"
    assert data["defaults"]["data_dir"] == str(settings.data_dir)
    assert data["defaults"]["llm_max_chars"] == settings.llm_max_chars
    assert data["defaults"]["output_format"] == "both"
    assert data["options"]["summary_providers"]["items"] is not None
    assert "models_summary" in data["options"]
    assert data["stats"] == {"queued": 0, "running": 0, "completed": 0, "failed": 0, "cancelled": 0}


# --------------------------------------------------------------------------- 3. task list projection
def test_ui_jobs_projection_filters_search_sort_and_pagination(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    settings = build_settings(tmp_path)
    write_config_files(settings)
    patch_settings(monkeypatch, settings)
    monkeypatch.setattr("app.web.run_quickread", fake_run)
    client = TestClient(app)

    created = client.post("/api/jobs", data={"source": "https://example.com/slow-lecture", "project_name": "慢行系统调研"}).json()["job"]
    degraded = client.post("/api/jobs", data={"source": "https://example.com/degraded-lecture"}).json()["job"]
    failing = client.post("/api/jobs", data={"source": "https://example.com/fail"}).json()["job"]
    normal = wait_job(client, created["job_id"])
    degraded_done = wait_job(client, degraded["job_id"])
    failed_done = wait_job(client, failing["job_id"])
    assert normal["status"] == "completed" and degraded_done["status"] == "completed" and failed_done["status"] == "failed"

    # Seed a queued and a cancelled record directly (no worker thread) to test filters/stats.
    manager = get_job_manager(settings)
    queued = manager._create_queued_job({"source": "https://example.com/queued-one", "project_name": "排队任务"})
    cancelled = manager._create_queued_job({"source": "https://example.com/cancelled-one", "project_name": "取消任务"})
    client.post(f"/api/jobs/{cancelled['job_id']}/cancel")

    everything = client.get("/api/ui/jobs?page_size=100").json()
    assert everything["ok"] is True
    ids = [job["job_id"] for job in everything["jobs"]]
    assert set(ids) == {created["job_id"], degraded["job_id"], failing["job_id"], queued["job_id"], cancelled["job_id"]}
    assert everything["stats"] == {"queued": 1, "running": 0, "completed": 2, "failed": 1, "cancelled": 1, "attention": 2}
    assert everything["pagination"]["total"] == 5 and everything["pagination"]["page_size"] == 100
    assert everything["filter"] == "all" and everything["sort"] == "created"

    # status filters used by the filter chips
    assert [j["job_id"] for j in client.get("/api/ui/jobs?filter=active").json()["jobs"]] == [queued["job_id"]]
    done_ids = {j["job_id"] for j in client.get("/api/ui/jobs?filter=done").json()["jobs"]}
    assert done_ids == {created["job_id"], degraded["job_id"]}
    attention_ids = {j["job_id"] for j in client.get("/api/ui/jobs?filter=attention").json()["jobs"]}
    assert attention_ids == {failing["job_id"], degraded["job_id"]}, "attention = failed + degraded completed"
    assert {j["job_id"] for j in client.get("/api/ui/jobs?filter=failed").json()["jobs"]} == {failing["job_id"]}
    assert {j["job_id"] for j in client.get("/api/ui/jobs?filter=cancelled").json()["jobs"]} == {cancelled["job_id"]}

    # keyword search (title / project name / overview / source)
    by_title = client.get("/api/ui/jobs", params={"q": "慢行系统"}).json()
    assert [j["job_id"] for j in by_title["jobs"]] == [created["job_id"]]
    by_overview = client.get("/api/ui/jobs", params={"q": "骑行接驳"}).json()
    assert {j["job_id"] for j in by_overview["jobs"]} >= {created["job_id"]}
    by_source = client.get("/api/ui/jobs", params={"q": "degraded-lecture"}).json()
    assert [j["job_id"] for j in by_source["jobs"]] == [degraded["job_id"]]
    none_found = client.get("/api/ui/jobs", params={"q": "绝对不存在的关键词zzz"}).json()
    assert none_found["jobs"] == [] and none_found["pagination"]["total"] == 0 and none_found["stats"]["completed"] == 2

    # pagination
    page1 = client.get("/api/ui/jobs?page=1&page_size=2").json()
    page2 = client.get("/api/ui/jobs?page=2&page_size=2").json()
    page3 = client.get("/api/ui/jobs?page=3&page_size=2").json()
    assert len(page1["jobs"]) == 2 and page1["pagination"]["has_next"] is True and page1["pagination"]["has_prev"] is False
    assert page1["pagination"]["total_pages"] == 3
    assert page2["pagination"]["page"] == 2 and len(page2["jobs"]) == 2
    assert page3["pagination"]["has_next"] is False
    collected = [j["job_id"] for page in (page1, page2, page3) for j in page["jobs"]]
    assert len(collected) == 5 and len(set(collected)) == 5

    # sort=updated puts the most recently updated task first
    updated = client.get("/api/ui/jobs?sort=updated&page_size=100").json()["jobs"]
    stamps = [str(j["updated_at"]) for j in updated]
    assert stamps == sorted(stamps, reverse=True)

    # invalid query parameters are rejected
    assert client.get("/api/ui/jobs?filter=bogus").status_code == 400
    assert client.get("/api/ui/jobs?sort=bogus").status_code == 400
    assert client.get("/api/ui/jobs?page_size=0").status_code == 422
    # the legacy list endpoint still behaves as before
    legacy = client.get("/api/jobs?page=1&page_size=2").json()
    assert len(legacy["jobs"]) == 2 and "pagination" in legacy


# --------------------------------------------------------------------------- 4. artifacts API
def test_ui_artifacts_list_preview_download_and_boundaries(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    settings = build_settings(tmp_path)
    write_config_files(settings)
    patch_settings(monkeypatch, settings)
    monkeypatch.setattr("app.web.run_quickread", fake_run)
    client = TestClient(app)

    job = wait_job(client, client.post("/api/jobs", data={"source": "https://example.com/artifacts"}).json()["job"]["job_id"])
    assert job["status"] == "completed"
    job_id = job["job_id"]

    listing = client.get(f"/api/ui/jobs/{job_id}/artifacts")
    assert listing.status_code == 200
    data = listing.json()
    assert data["ok"] is True and data["job_id"] == job_id
    assert data["workdir"] == str(Path(job["workdir"]).resolve())
    by_name = {item["name"]: item for item in data["artifacts"]}
    assert {"quickread_markdown", "transcript_text", "transcript_segments_json", "summary_json", "calibrated_cn_markdown", "checkpoint_json", "thumbnail_png", "workdir", "artifacts_dir"} <= set(by_name)
    assert by_name["quickread_markdown"]["kind"] == "file" and by_name["quickread_markdown"]["text"] is True
    assert by_name["quickread_markdown"]["media_type"] == "text/markdown"
    assert by_name["summary_json"]["media_type"] == "application/json"
    assert by_name["thumbnail_png"]["text"] is False and by_name["thumbnail_png"]["kind"] == "file"
    assert by_name["artifacts_dir"]["kind"] == "dir" and by_name["artifacts_dir"]["text"] is False
    assert all(item["exists"] for item in data["artifacts"])
    for item in data["artifacts"]:
        assert set(item) == {"name", "kind", "path", "relative_path", "media_type", "exists", "bytes", "text"}
        assert not Path(item["path"]).is_relative_to(settings.data_dir.parent) or Path(item["path"]).is_relative_to(Path(job["workdir"]).resolve())

    # preview of a JSON text artifact carries the real tool payload
    preview = client.get(f"/api/ui/jobs/{job_id}/artifacts/transcript_segments_json/preview")
    assert preview.status_code == 200
    body = preview.json()
    assert body["ok"] is True and body["name"] == "transcript_segments_json"
    assert body["truncated"] is False and body["media_type"] == "application/json"
    payload = json.loads(body["content"])
    assert payload["timeline"]["status"] == "available" and payload["timeline"]["segment_count"] == 3
    assert [s["text"] for s in payload["segments"]][0].startswith("这是第一段转写")

    # summary_json preview includes the structured degradation metadata
    summary_preview = json.loads(client.get(f"/api/ui/jobs/{job_id}/artifacts/summary_json/preview").json()["content"])
    assert summary_preview["degradation"]["degraded"] is False
    assert summary_preview["degradation"]["strategy"] == "single_pass"

    # byte-bounded preview: cutting inside a multi-byte UTF-8 character trims to a valid prefix
    summary_item = by_name["summary_json"]
    raw = Path(summary_item["path"]).read_bytes()
    # find a cut point that lands inside a multi-byte character
    cut = next(i for i in range(4, len(raw)) if 0x80 <= raw[i] < 0xC0 or raw[i] >= 0xC0)
    if raw[cut] >= 0xC0:
        cut += 1
    clipped = client.get(f"/api/ui/jobs/{job_id}/artifacts/summary_json/preview", params={"max_bytes": cut})
    assert clipped.status_code == 200, clipped.text
    clipped_body = clipped.json()
    assert clipped_body["truncated"] is True
    assert clipped_body["content"].encode("utf-8") == raw[: len(clipped_body["content"].encode("utf-8"))]
    assert len(clipped_body["content"]) < len(raw.decode("utf-8"))
    small = client.get(f"/api/ui/jobs/{job_id}/artifacts/transcript_text/preview", params={"max_bytes": 24})
    assert small.status_code == 200 and small.json()["truncated"] is True
    assert client.get(f"/api/ui/jobs/{job_id}/artifacts/summary_json/preview?max_bytes=0").status_code == 400
    assert client.get(f"/api/ui/jobs/{job_id}/artifacts/summary_json/preview?max_bytes=99999999").status_code == 400
    assert client.get(f"/api/ui/jobs/{job_id}/artifacts/summary_json/preview?max_bytes=abc").status_code == 400

    # non-text / directory / missing names are rejected with precise codes
    binary = client.get(f"/api/ui/jobs/{job_id}/artifacts/thumbnail_png/preview")
    assert binary.status_code == 415 and binary.json()["error"]["code"] == "artifact_not_text"
    not_utf8 = client.get(f"/api/ui/jobs/{job_id}/artifacts/not_in_list/preview")
    assert not_utf8.status_code == 404 and not_utf8.json()["error"]["code"] == "artifact_not_found"
    directory = client.get(f"/api/ui/jobs/{job_id}/artifacts/artifacts_dir/preview")
    assert directory.status_code == 400 and directory.json()["error"]["code"] == "artifact_not_file"
    assert client.get(f"/api/ui/jobs/{job_id}/artifacts/..%2Fescape/preview").status_code == 404
    assert client.get("/api/ui/jobs/job_missing/artifacts").status_code == 404
    assert client.get("/api/ui/jobs/job_missing/artifacts/summary_json/preview").json()["error"]["code"] == "job_not_found"

    # downloads carry the bytes and a usable media type
    download = client.get(f"/api/ui/jobs/{job_id}/artifacts/thumbnail_png/download")
    assert download.status_code == 200
    assert download.headers["content-type"].startswith("image/png")
    assert download.content.startswith(b"\x89PNG")
    md = client.get(f"/api/ui/jobs/{job_id}/artifacts/quickread_markdown/download")
    assert md.status_code == 200 and "# 城市里的慢行系统" in md.text
    assert client.get(f"/api/ui/jobs/{job_id}/artifacts/artifacts_dir/download").status_code == 400
    assert client.get(f"/api/ui/jobs/{job_id}/artifacts/missing_name/download").status_code == 404

    # a file declared outside the job workdir must never be listed or readable
    outside = tmp_path / "outside-secret.txt"
    outside.write_text("do not expose", encoding="utf-8")
    manager = get_job_manager(settings)
    record = manager.records[job_id]
    assert isinstance(record, WebJobRecord)
    record.result["files"]["outside_secret"] = str(outside)
    record.result["artifacts"]["outside_secret"] = str(outside)
    relisted = client.get(f"/api/ui/jobs/{job_id}/artifacts").json()
    assert "outside_secret" not in {item["name"] for item in relisted["artifacts"]}
    assert client.get(f"/api/ui/jobs/{job_id}/artifacts/outside_secret/preview").status_code == 404
    assert client.get(f"/api/ui/jobs/{job_id}/artifacts/outside_secret/download").status_code == 404

    # a queued job has no artifacts yet → empty list with its (none) workdir
    queued = manager._create_queued_job({"source": "https://example.com/waiting"})
    empty = client.get(f"/api/ui/jobs/{queued['job_id']}/artifacts")
    assert empty.status_code == 200 and empty.json()["artifacts"] == []


# --------------------------------------------------------------------------- 5. submission + lifecycle through real endpoints
def test_ui_task_submission_upload_options_and_lifecycle(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    settings = build_settings(tmp_path)
    write_config_files(settings)
    patch_settings(monkeypatch, settings)
    monkeypatch.setattr("app.web.run_quickread", fake_run)
    client = TestClient(app)

    # multi-URL submission (one per line) creates one job per source with the same options
    batch = client.post(
        "/api/jobs",
        data={
            "source": "https://example.com/slow-lecture\nhttps://example.com/degraded-lecture\n\nhttps://example.com/slow-lecture",
            "project_name": "慢行系统调研",
            "output_format": "both",
            "language": "zh",
            "whisper_model": "large-v3",
            "acquisition_mode": "smart",
            "summary_model_ref": "cnki/deepseek",
            "summary_reasoning": "high",
            "llm_max_chars": "6000",
            "keep_files": "false",
        },
    )
    assert batch.status_code == 200, batch.text
    payload = batch.json()
    assert payload["batch"]["count"] == 2 and len(payload["jobs"]) == 2
    for job in payload["jobs"]:
        assert job["request"]["project_name"] == "慢行系统调研"
        assert job["request"]["output_format"] == "both"
        assert job["request"]["whisper_model"] == "large-v3"
        assert job["request"]["acquisition_mode"] == "smart"
        assert job["request"]["summary_model_ref"] == "cnki/deepseek"
        assert job["request"]["summary_reasoning"] == "high"
        assert str(job["request"]["llm_max_chars"]) == "6000"
    done = [wait_job(client, job["job_id"]) for job in payload["jobs"]]
    assert {j["status"] for j in done} == {"completed"}
    assert all(j["request"]["project_name"] == "慢行系统调研" for j in done)

    # local file upload path (saved under the isolated data_dir)
    upload = client.post(
        "/api/jobs",
        data={"output_format": "summary", "project_name": "上传测试", "keep_files": "true"},
        files={"media_file": ("demo-lecture.mp4", b"fake-media-bytes", "video/mp4")},
    )
    assert upload.status_code == 200, upload.text
    uploaded = upload.json()["job"]
    assert uploaded["request"]["source"].startswith(str(settings.data_dir / "web_ui" / "uploads"))
    assert Path(uploaded["request"]["source"]).is_file()
    upload_done = wait_job(client, uploaded["job_id"])
    assert upload_done["status"] == "completed" and upload_done["request"]["output_format"] == "summary"

    # failed job keeps its checkpoint and can resume from a selected stage
    failed = client.post("/api/jobs", data={"source": "https://example.com/fail"}).json()["job"]
    failed_done = wait_job(client, failed["job_id"])
    assert failed_done["status"] == "failed"
    assert failed_done["can_continue"] is True and "summarize" in failed_done["available_resume_stages"]
    assert failed_done["error_summary"]["has_issues"] is True
    bad_stage = client.post(f"/api/jobs/{failed['job_id']}/continue", data={"resume_stage": "download"})
    assert bad_stage.status_code == 400
    continued = client.post(f"/api/jobs/{failed['job_id']}/continue", data={"resume_stage": "summarize"})
    assert continued.status_code == 200, continued.text
    child = continued.json()["job"]
    assert child["job_id"] != failed["job_id"]
    # the child inherits the parent's workdir (resume_workdir), while the public request stays secret-free
    assert child["workdir"] == failed_done["workdir"]
    assert "resume_workdir" not in child["request"] and "resume_stage" not in child["request"]
    child_done = wait_job(client, child["job_id"])
    assert child_done["status"] == "failed"  # the fake fail source keeps failing; the resume path itself was exercised
    stages = [event["stage"] for event in client.get(f"/api/jobs/{child['job_id']}").json()["job"]["events"]]
    assert "transcription" not in stages and "summarize" in stages, "resuming from summarize must skip the completed transcription stage"

    # retry creates a fresh job from the original request
    retried = client.post(f"/api/jobs/{failed['job_id']}/retry")
    assert retried.status_code == 200
    retry_job = retried.json()["job"]
    assert retry_job["job_id"] != failed["job_id"] and retry_job["request"]["source"] == "https://example.com/fail"
    wait_job(client, retry_job["job_id"])

    # cancel a queued job (real endpoint the SPA's “取消任务” button calls)
    manager = get_job_manager(settings)
    queued = manager._create_queued_job({"source": "https://example.com/never-started"})
    cancelled = client.post(f"/api/jobs/{queued['job_id']}/cancel")
    assert cancelled.status_code == 200 and cancelled.json()["job"]["status"] == "cancelled"
    assert cancelled.json()["job"]["can_retry"] is True
    assert client.post(f"/api/jobs/{queued['job_id']}/cancel").status_code == 409

    # deleting a job removes it from the UI list projection
    deleted = client.delete(f"/api/jobs/{queued['job_id']}")
    assert deleted.status_code == 200
    assert queued["job_id"] not in {j["job_id"] for j in client.get("/api/ui/jobs?page_size=100").json()["jobs"]}
    assert client.get(f"/api/ui/jobs/{queued['job_id']}/artifacts").status_code == 404

    # batch export used by “导出所选（ZIP）”
    ids = [upload_done["job_id"], done[0]["job_id"]]
    exported = client.post("/api/jobs/export", json={"job_ids": ids})
    assert exported.status_code == 200 and exported.headers["content-type"].startswith("application/zip")
    import io
    from zipfile import ZipFile

    archive = ZipFile(io.BytesIO(exported.content))
    names = archive.namelist()
    assert any(upload_done["job_id"] in name for name in names) and any(done[0]["job_id"] in name for name in names)


# --------------------------------------------------------------------------- 6. model settings surfaces
def test_models_ui_surfaces_catalog_selection_budget_validation_credentials_and_diagnostics(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    settings = build_settings(tmp_path)
    write_config_files(settings)
    patch_settings(monkeypatch, settings)
    client = TestClient(app)

    # --- catalog view: providers / selected / resolved / validation / budget ---
    catalog = client.get("/api/models/catalog").json()
    assert catalog["ok"] is True and catalog["mode"] == "catalog"
    assert catalog["revision"] == 1 and catalog["validation"]["ok"] is True
    assert {p["id"] for p in catalog["providers"]} >= {"cnki", "siliconflow"}
    resolved_summary = catalog["resolved"]["summary"]
    assert resolved_summary["resolved"] is True and resolved_summary["model_ref"] == "cnki/deepseek"
    assert resolved_summary["protocol"] == "anthropic_messages"
    assert resolved_summary["reasoning"]["level"] == "high"
    assert resolved_summary["reasoning"]["wire"] == {"thinking": {"type": "enabled", "budget_tokens": 16384}}
    assert resolved_summary["capabilities"]["context_window"] == 800000
    assert resolved_summary["capabilities"]["max_output_tokens"] == 8192
    assert resolved_summary["capabilities"]["input_modalities"] == ["text", "image"]
    assert resolved_summary["budget"]["effective_char_budget"] == 8000
    assert "configured" in resolved_summary["credential"]
    assert catalog["resolved"]["calibration"]["selection_source"] == "catalog.inherited_calibration"
    cnki = next(p for p in catalog["providers"] if p["id"] == "cnki")
    deepseek = cnki["models"][0]
    assert deepseek["reasoning"]["available_levels"] == ["off", "high", "max"]
    assert deepseek["input_modalities"] == ["text", "image"]

    # --- budget preview: the UI adapter parses query strings and previews non-persistent overrides ---
    preview = client.get("/api/ui/models/resolve/summary?llm_max_chars=4000")
    assert preview.status_code == 200, preview.text
    preview_body = preview.json()
    assert preview_body["ok"] is True
    assert preview_body["budget"]["llm_max_chars_setting"] == 4000
    assert preview_body["budget"]["effective_char_budget"] == 4000
    auto_preview = client.get("/api/ui/models/resolve/summary?llm_max_chars=0").json()
    assert auto_preview["budget"]["effective_char_budget"] > 4000  # 0 = auto derives a larger budget from the window
    # reasoning override is previewed without touching the persisted selection
    low_preview = client.get("/api/ui/models/resolve/summary?reasoning=off&llm_max_chars=2000").json()
    assert low_preview["resolved"] is True and low_preview["reasoning"]["level"] == "off"
    assert low_preview["reasoning"]["wire"] == {"thinking": {"type": "disabled"}}
    assert low_preview["reasoning"]["thinking_budget_tokens"] == 0
    assert low_preview["budget"]["request_timeout_seconds"] != resolved_summary["budget"]["request_timeout_seconds"]
    assert client.get("/api/models/catalog").json()["selected"]["summary"]["reasoning"] == "high", "preview must not persist"
    # calibration (not selected explicitly) inherits the summary model
    inherited = client.get("/api/ui/models/resolve/calibration").json()
    assert inherited["resolved"] is True and inherited["model_ref"] == "cnki/deepseek"
    assert inherited["selection_source"] == "catalog.inherited_calibration"
    # model override previews a different provider/protocol
    other = client.get("/api/ui/models/resolve/summary", params={"model": "siliconflow/deepseek-ai/DeepSeek-V4-Flash", "reasoning": "off"}).json()
    assert other["resolved"] is True and other["model_ref"] == "siliconflow/deepseek-ai/DeepSeek-V4-Flash" and other["protocol"] == "openai_chat"
    # invalid preview input is a field-scoped 400; unknown role/model is rejected
    assert client.get("/api/ui/models/resolve/summary?llm_max_chars=abc").status_code == 400
    assert client.get("/api/ui/models/resolve/summary?llm_max_chars=-1").status_code == 400
    bad_role = client.get("/api/ui/models/resolve/not_a_role")
    assert bad_role.status_code == 400 and bad_role.json()["ok"] is False
    # the raw W4 endpoint (no override) still works; the UI adapter exists because W4's
    # /api/models/resolved/{role} does not parse string query values (reported to the owner).
    plain = client.get("/api/models/resolved/summary")
    assert plain.status_code == 200 and plain.json()["budget"]["effective_char_budget"] == 8000

    # --- role selection: change reasoning, reject invalid choices with field paths ---
    selected = client.post("/api/models/selection", json={"role": "summary", "selection": {"model": "cnki/deepseek", "reasoning": "off"}, "expected_revision": 1})
    assert selected.status_code == 200, selected.text
    after_reasoning = client.get("/api/models/catalog").json()
    assert after_reasoning["revision"] == 2
    assert after_reasoning["resolved"]["summary"]["reasoning"]["level"] == "off"
    assert after_reasoning["resolved"]["summary"]["reasoning"]["wire"] == {"thinking": {"type": "disabled"}}
    assert after_reasoning["resolved"]["calibration"]["reasoning"]["level"] == "off"  # inherited

    conflict = client.post("/api/models/selection", json={"role": "summary", "selection": {"model": "cnki/deepseek", "reasoning": "high"}, "expected_revision": 1})
    assert conflict.status_code == 409
    assert conflict.json()["error"]["code"] == "model_config_revision_conflict"

    invalid_level = client.post("/api/models/selection", json={"role": "cnki/deepseek", "selection": {"model": "cnki/deepseek"}})
    assert invalid_level.status_code == 400
    unsupported = client.post("/api/models/selection", json={"role": "summary", "selection": {"model": "cnki/deepseek", "reasoning": "medium"}, "expected_revision": 2})
    assert unsupported.status_code in {400, 422}
    body = unsupported.json()
    assert body["ok"] is False
    issues = body["error"].get("details", {}).get("issues", [])
    assert any("reasoning" in str(issue.get("path", "")) for issue in issues), body

    # vision role with an explicit selection (the model declares image input)
    vision = client.post("/api/models/selection", json={"role": "vision", "selection": {"model": "siliconflow/deepseek-ai/DeepSeek-V4-Flash", "reasoning": "off"}, "expected_revision": 2})
    assert vision.status_code in {200, 400}, vision.text
    if vision.status_code == 400:
        assert any("image" in json.dumps(issue) or "modality" in json.dumps(issue) for issue in vision.json()["error"].get("details", {}).get("issues", []))
    # switch back to the valid vision selection
    rev = client.get("/api/models/catalog").json()["revision"]
    client.post("/api/models/selection", json={"role": "vision", "selection": {"model": "cnki/deepseek", "reasoning": "off"}, "expected_revision": rev})

    # --- validate draft: invalid fields produce field-level issues; valid draft passes ---
    current = client.get("/api/models/catalog").json()
    doc = _clean_document_from_view(current)
    bad = copy.deepcopy(doc)
    bad["providers"][0]["models"][0]["context_window"] = 10
    bad["providers"][0]["base_url"] = ""
    validation = client.post("/api/models/catalog/validate", json={"catalog": bad, "strict": True})
    assert validation.status_code == 200
    vbody = validation.json()
    assert vbody["ok"] is False
    paths = {issue["path"] for issue in vbody["validation"]["errors"]}
    assert "providers[0].models[0].context_window" in paths
    assert any(path.startswith("providers[0].base_url") for path in paths), paths
    assert vbody["preview"]["resolved"] is None

    ok_validation = client.post("/api/models/catalog/validate", json={"catalog": doc, "strict": True})
    assert ok_validation.status_code == 200 and ok_validation.json()["ok"] is True
    assert ok_validation.json()["preview"]["resolved"]["summary"]["resolved"] is True

    # --- save draft: invalid PUT is rejected with issues; valid PUT bumps revision; stale revision conflicts ---
    bad_put = client.put("/api/models/catalog", json={"catalog": bad, "expected_revision": current["revision"]})
    assert bad_put.status_code == 400
    assert bad_put.json()["error"]["code"] == "model_config_invalid"
    assert any(issue["path"] == "providers[0].models[0].context_window" for issue in bad_put.json()["error"]["details"]["issues"])

    secret_put = copy.deepcopy(doc)
    secret_put["providers"][0]["api_key"] = SECRET_SENTINEL
    rejected_secret = client.put("/api/models/catalog", json={"catalog": secret_put, "expected_revision": current["revision"]})
    assert rejected_secret.status_code == 400 and rejected_secret.json()["error"]["code"] == "secret_field_forbidden"
    assert SECRET_SENTINEL not in rejected_secret.text

    edited = copy.deepcopy(doc)
    edited["providers"][0]["models"][0]["max_output_tokens"] = 4096
    edited["providers"][0]["models"][0]["context_window"] = 100000
    sf_provider = next(p for p in edited["providers"] if p["id"] == "siliconflow")
    sf_provider["credential_sources"] = ["env", "secret_store"]
    saved = client.put("/api/models/catalog", json={"catalog": edited, "expected_revision": current["revision"]})
    assert saved.status_code == 200, saved.text
    saved_body = saved.json()
    assert saved_body["ok"] is True and saved_body["revision"] == current["revision"] + 1
    assert saved_body["validation"]["ok"] is True
    saved_view = saved_body["catalog"]
    assert saved_view["providers"][0]["models"][0]["max_output_tokens"] == 4096
    assert saved_view["providers"][0]["models"][0]["context_window"] == 100000
    assert saved_view["resolved"]["summary"]["capabilities"]["max_output_tokens"] == 4096
    assert SECRET_SENTINEL not in saved.text
    # only the temp catalog was touched
    assert settings.models_config_path.is_file() and settings.models_config_path.is_relative_to(tmp_path)
    stale = client.put("/api/models/catalog", json={"catalog": edited, "expected_revision": current["revision"]})
    assert stale.status_code == 409

    # --- credentials: write-only secret store for the UI's API-key field ---
    latest = client.get("/api/models/catalog").json()["revision"]
    put_secret = client.put("/api/models/providers/siliconflow/secret", json={"api_key": SECRET_SENTINEL})
    assert put_secret.status_code == 200, put_secret.text
    secret_body = put_secret.json()
    assert secret_body["ok"] is True and secret_body["configured"] is True and secret_body["source"] == "secret_store"
    assert SECRET_SENTINEL not in put_secret.text
    status = client.get("/api/models/providers/siliconflow/credential-status").json()
    assert status["configured"] is True and status["source"] == "secret_store" and status["secret_store_entry"] is True
    assert SECRET_SENTINEL not in json.dumps(status)
    catalog_text = client.get("/api/models/catalog").text
    assert SECRET_SENTINEL not in catalog_text
    stored_file = settings.repo_root / "configs" / "secrets" / "provider_keys.json"
    assert stored_file.is_file() and SECRET_SENTINEL in stored_file.read_text(encoding="utf-8"), "secret is stored only in the local (temp) secret store"
    assert client.put("/api/models/providers/siliconflow/secret", json={"api_key": ""}).status_code == 400
    assert client.put("/api/models/providers/no_such_provider/secret", json={"api_key": SECRET_SENTINEL}).status_code == 404
    deleted = client.delete("/api/models/providers/siliconflow/secret")
    assert deleted.status_code == 200 and deleted.json()["removed"] is True
    assert SECRET_SENTINEL not in deleted.text
    after_delete = client.get("/api/models/providers/siliconflow/credential-status").json()
    assert after_delete["secret_store_entry"] is False
    assert SECRET_SENTINEL not in stored_file.read_text(encoding="utf-8")

    # --- diagnostics: the endpoint forwards the form fields; provider failures are ok:false results; key never echoed ---
    captured: list[dict[str, Any]] = []

    def fake_test(settings_arg: Any, purpose: str, **kwargs: Any) -> dict[str, Any]:
        captured.append({"purpose": purpose, **kwargs})
        if kwargs.get("model_ref") == "cnki/deepseek":
            return {"ok": True, "purpose": purpose, "role": "summary", "model_ref": kwargs["model_ref"], "protocol": "anthropic_messages",
                    "reasoning": kwargs.get("reasoning"), "latency_ms": 321, "http_status": 200}
        return {"ok": False, "purpose": purpose, "role": "summary", "model_ref": kwargs.get("model_ref"),
                "error": {"code": "provider_timeout", "message": "模拟超时", "retryable": True, "http_status": None, "protocol": "anthropic_messages"}}

    monkeypatch.setattr("app.web_models.models_test_payload", fake_test)
    ok_diag = client.post("/api/models/diagnostics", json={"purpose": "summary", "model_ref": "cnki/deepseek", "reasoning": "high", "timeout_seconds": 15, "api_key": "sk-one-shot-diag-key"})
    assert ok_diag.status_code == 200
    ok_body = ok_diag.json()
    assert ok_body["ok"] is True and ok_body["latency_ms"] == 321 and ok_body["model_ref"] == "cnki/deepseek" and ok_body["reasoning"] == "high"
    assert "sk-one-shot-diag-key" not in ok_diag.text
    assert captured[-1]["purpose"] == "summary" and captured[-1]["model_ref"] == "cnki/deepseek" and captured[-1]["reasoning"] == "high" and captured[-1]["timeout_seconds"] == 15
    assert captured[-1]["api_key"] == "sk-one-shot-diag-key"  # passed in memory only

    failed_diag = client.post("/api/models/test", json={"purpose": "vision", "model_ref": "siliconflow/deepseek-ai/DeepSeek-V4-Flash", "reasoning": "off", "timeout_seconds": 5})
    assert failed_diag.status_code == 200
    failed_body = failed_diag.json()
    assert failed_body["ok"] is False and failed_body["error"]["code"] == "provider_timeout" and failed_body["error"]["retryable"] is True
    assert captured[-1]["purpose"] == "vision"

    bad_diag = client.post("/api/models/diagnostics", json={"purpose": "not-a-purpose"})
    assert bad_diag.status_code == 400 and bad_diag.json()["error"]["code"] == "invalid_request"
    slow_timeout = client.post("/api/models/diagnostics", json={"purpose": "summary", "timeout_seconds": 999})
    assert slow_timeout.status_code == 400


def _clean_document_from_view(view: dict[str, Any]) -> dict[str, Any]:
    """Rebuild the editable catalog document exactly like the SPA's buildDocument()."""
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
            item: dict[str, Any] = {"model": entry["model"]}
            if entry.get("reasoning"):
                item["reasoning"] = entry["reasoning"]
            if entry.get("fallbacks"):
                item["fallbacks"] = [{"model": f["model"], **({"reasoning": f["reasoning"]} if f.get("reasoning") else {})} for f in entry["fallbacks"]]
            selected[role] = item
    document: dict[str, Any] = {"schema": view.get("schema") or "vivid-model-config/2", "revision": view.get("revision"), "selected": selected, "providers": providers}
    if view.get("defaults"):
        document["defaults"] = view["defaults"]
    return document


# --------------------------------------------------------------------------- 7. host helpers
def test_ui_host_helpers_and_missing_build_page(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    from app import web_ui_static

    assert web_ui_static.has_built_ui() is True
    assert web_ui_static.index_path().is_file() and web_ui_static.assets_dir().is_dir()
    response = web_ui_static.spa_index_response()
    assert response.status_code == 200 and response.media_type.startswith("text/html")

    # When the dist is absent the helper explains how to build instead of failing silently.
    missing = tmp_path / "missing_dist"
    monkeypatch.setattr(web_ui_static, "_DIST_DIR", missing)
    monkeypatch.setattr(web_ui_static, "_INDEX_HTML", missing / "index.html")
    assert web_ui_static.has_built_ui() is False
    missing_response = web_ui_static.spa_index_response()
    assert missing_response.status_code == 503
    assert "npm" in missing_response.body.decode("utf-8") and "/legacy" in missing_response.body.decode("utf-8")


# --------------------------------------------------------------------------- 8. delete copy / docs consistency
def test_delete_confirmation_copy_and_docs_describe_internal_temp_cleanup() -> None:
    """The SPA copy, its rebuilt bundle and both docs must describe the same delete semantics.

    delete_files=false keeps the final output workdir/artifacts but still removes the
    internal worker scratch directory and the uploaded-input copy; delete_files=true
    removes the final output as well.  The built bundle under app/web_ui_dist is what
    FastAPI actually serves, so the new copy must be present there (not just in web/src).
    """
    repo = Path(__file__).resolve().parents[1]
    src = (repo / "web" / "src" / "views" / "TasksView.tsx").read_text(encoding="utf-8")
    assert "同时删除最终输出文件（workdir / 工件）" in src
    assert "输出目录中的工件文件会保留；上传输入副本与运行临时文件（worker 目录）会一并清理。" in src
    assert "同时删除输出目录中的工件文件（workdir）、上传输入副本与运行临时文件，此操作不可恢复。" in src
    assert "已删除任务历史（输出已保留，临时副本已清理）" in src

    index = (repo / "app" / "web_ui_dist" / "index.html").read_text(encoding="utf-8")
    assets = re.findall(r"/assets/([A-Za-z0-9_.\-]+)", index)
    js = "".join(
        (repo / "app" / "web_ui_dist" / "assets" / name).read_text(encoding="utf-8")
        for name in assets
        if name.endswith(".js")
    )
    for needle in (
        "同时删除最终输出文件（workdir / 工件）",
        "输出目录中的工件文件会保留；上传输入副本与运行临时文件（worker 目录）会一并清理。",
        "同时删除输出目录中的工件文件（workdir）、上传输入副本与运行临时文件，此操作不可恢复。",
        "已删除任务历史（输出已保留，临时副本已清理）",
        "已删除任务、输出文件与临时副本",
    ):
        assert needle in js, f"rebuilt SPA bundle is missing the t59 copy: {needle}"
    # the old ambiguous wording must be gone from the served bundle
    assert "默认保留输出目录中的工件文件。" not in js
    assert "同时删除输出目录中的工件文件，此操作不可恢复。" not in js

    docs = (repo / "docs" / "ui.md").read_text(encoding="utf-8")
    assert "### 3.1 删除任务的清理语义" in docs
    for needle in (
        "无论 `delete_files` 取值都会在删除任务时清理",
        "`delete_files=false` 仅保留最终输出 workdir/工件",
        "data/web_ui/workers/<job_id>/",
        "data/web_ui/uploads/<uuid>-<name>",
    ):
        assert needle in docs, needle
    agent_docs = (repo / "docs" / "agent-native.md").read_text(encoding="utf-8")
    assert "删除任务的清理口径（详见 [docs/ui.md](ui.md) §3.1）" in agent_docs
    assert "无论 `delete_files` 取值都会删除该任务的两个**内部临时副本**" in agent_docs
