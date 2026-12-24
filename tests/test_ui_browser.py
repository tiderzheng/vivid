from __future__ import annotations

"""Executable browser tests for the new Vivid Web UI (W5).

A real uvicorn server (in-process, temp settings/temp repo, fake pipeline runner
so nothing downloads media or calls a paid model) serves the real built SPA from
``/``.  Playwright drives the installed Chromium through the main user journeys:
task list → result tabs → degraded/failed states → resume → new-task sheet →
keyboard search → settings (model catalog editing, budget preview, credentials,
storage) → mobile viewport → legacy page.

Isolation: the real ``configs/web_ui/preferences.json`` and ``configs/models/*``
are hashed before/after and must not change; every write goes to ``tmp_path``.
"""

import hashlib
import os
import shutil
import socket
import tempfile
import threading
import time
from pathlib import Path
from typing import Any
from urllib.parse import urlparse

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
from app.web import app

REPO_ROOT = Path(__file__).resolve().parents[1]
REAL_PREFS = REPO_ROOT / "configs" / "web_ui" / "preferences.json"
REAL_CATALOG = REPO_ROOT / "configs" / "models" / "catalog.json"
EXAMPLE_CATALOG = REPO_ROOT / "configs" / "models" / "catalog.example.json"
SECRET_KEY_SENTINEL = "sk-browser-test-key-must-never-be-echoed-4b9d"


def _sha256(path: Path) -> str | None:
    return hashlib.sha256(path.read_bytes()).hexdigest() if path.is_file() else None


@pytest.fixture(autouse=True)
def _real_config_files_unchanged():
    before = {path: _sha256(path) for path in (REAL_PREFS, REAL_CATALOG, EXAMPLE_CATALOG)}
    yield
    after = {path: _sha256(path) for path in (REAL_PREFS, REAL_CATALOG, EXAMPLE_CATALOG)}
    assert after == before, "browser tests must never modify the real configs/web_ui or configs/models files"


# --------------------------------------------------------------------------- server fixtures
def build_settings(tmp_path: Path) -> Settings:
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
    catalog_path = repo / "configs" / "models" / "catalog.json"
    catalog_path.parent.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(EXAMPLE_CATALOG, catalog_path)
    settings.models_config_path = catalog_path
    return settings


def fake_run(options: Any, event_callback: Any = None):
    """Offline stand-in for run_quickread: writes real artifacts into the temp data_dir."""
    source = str(options.source)
    tag = "degraded" if "degraded" in source else ("fail" if source.endswith("/fail") else "normal")
    resume_stage = getattr(options, "resume_stage", None)
    workdir = Path(options.data_dir) / "ui_test_runs" / f"run-{tag}"
    artifacts_dir = workdir / "artifacts"
    artifacts_dir.mkdir(parents=True, exist_ok=True)
    if event_callback:
        if resume_stage != "summarize":
            event_callback("transcription", "开始本机转写", {"model": "large-v3-turbo"})
        event_callback("artifacts", "准备输出工件", {"workdir": str(workdir)})
        event_callback("summarize", "摘要生成完成", {"provider": "test-provider"})
    segments = [
        TranscriptSegment(index=0, start_ms=0, end_ms=4200, text="这是第一段转写，讲的是连续性。", source="whisper"),
        TranscriptSegment(index=1, start_ms=4200, end_ms=9100, text="这是第二段转写，讲的是街角与停留。", source="whisper"),
        TranscriptSegment(index=2, start_ms=9100, end_ms=15000, text="这是第三段转写，讲的是骑行与接驳。", source="whisper"),
    ]
    text = "\n".join(s.text for s in segments)
    timeline = TranscriptTimeline(status="available", source="whisper", segment_count=3, covered_ms=15000, media_duration_ms=15000)
    transcript = TranscriptResult(text=text, acquisition_method="Internal Whisper large-v3-turbo", segments=segments, timeline=timeline)
    if tag == "degraded":
        degradation = DegradationInfo(
            degraded=True, provider_fallback=False, strategy="hierarchical", truncated=True,
            coverage=DegradationCoverage(complete=False, chunks_total=5, chunks_used=3, input_chars=50000, covered_chars=30000),
            reasons=[DegradationReason(code="summary_provider_partial", message="2 of 5 chunks failed"), DegradationReason(code="partial_input_coverage", message="partial")],
        )
        title = "讲座：如何读懂一座城市"
        overview = "讲座从街道观察的维度切入，当前摘要只覆盖部分内容块。"
    else:
        degradation = DegradationInfo(
            degraded=False, provider_fallback=False, strategy="single_pass", truncated=False,
            coverage=DegradationCoverage(complete=True, chunks_total=1, chunks_used=1, input_chars=len(text), covered_chars=len(text)),
        )
        title = "城市里的慢行系统"
        overview = "从连续性、街角与骑行接驳三个角度解释慢行系统。"
    summary = SummaryResult(
        title=title, overview=overview,
        core_points=["连续性优先于单点设施", "街角是停留与相遇的关键", "骑行网络需要与公交接驳"],
        controversies=["机动车路权再分配"], action_suggestions=["优先补齐过街断点", "开展街角微更新试点"],
        playful_comment="慢一点，城市才看得清。", provider="test-provider", degradation=degradation,
    )
    calibration = CalibrationResult(cn_text="中文校准稿：连续性决定体验。", en_text="English calibration draft.", provider="test-provider")
    bundle = ArtifactBundle(
        workdir=workdir, artifacts_dir=artifacts_dir,
        quickread_markdown=artifacts_dir / "quickread.md", transcript_text=artifacts_dir / "transcript.txt",
        summary_markdown=artifacts_dir / "summary.md", summary_json=artifacts_dir / "summary.json",
        metadata_json=artifacts_dir / "metadata.json", checkpoint_json=artifacts_dir / "run_state.json",
        calibrated_cn_markdown=artifacts_dir / "calibrated_cn.md", calibrated_en_markdown=artifacts_dir / "calibrated_en.md",
        transcript_segments_json=artifacts_dir / "transcript.segments.json",
    )
    bundle.quickread_markdown.write_text("# " + title + "\n\n" + overview, encoding="utf-8")
    bundle.transcript_text.write_text(text, encoding="utf-8")
    bundle.summary_markdown.write_text("# 摘要\n\n" + overview, encoding="utf-8")
    bundle.summary_json.write_text(summary.to_payload() and __import__("json").dumps(summary.to_payload(), ensure_ascii=False, indent=2), encoding="utf-8")
    bundle.metadata_json.write_text('{"models": {"summary": "test-provider"}}', encoding="utf-8")
    bundle.calibrated_cn_markdown.write_text(calibration.cn_text, encoding="utf-8")
    bundle.calibrated_en_markdown.write_text(calibration.en_text, encoding="utf-8")
    bundle.transcript_segments_json.write_text(
        __import__("json").dumps({"schema_version": "1", "timeline": timeline.to_dict(), "segments": [s.to_dict() for s in segments]}, ensure_ascii=False),
        encoding="utf-8",
    )
    (artifacts_dir / "thumbnail.png").write_bytes(b"\x89PNG\r\n\x1a\n" + b"\x00" * 32)
    save_run_state(workdir, {"media_path": str(workdir / "media.mp4"), "transcript": transcript.to_payload(),
                             "summary": summary.to_payload(), "calibration": calibration.to_payload(),
                             "rendered": "# " + title, "last_completed_stage": "artifacts"})
    if tag == "fail":
        raise VividError("模拟的摘要模型调用失败：provider 请求超时")
    return OrchestratorResult(
        source=SourceInfo(raw_source=source, platform="local", title=title),
        transcript=transcript, summary=summary, calibration=calibration, artifacts=bundle,
        rendered="# " + title, diagnostics=[{"stage": "completed", "message": "完成"}],
    )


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
        self.thread = threading.Thread(target=self.server.run, name="vivid-ui-test-server", daemon=True)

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


def wait_job(client: TestClient, job_id: str, timeout: float = 20.0) -> dict[str, Any]:
    deadline = time.monotonic() + timeout
    last: dict[str, Any] | None = None
    while time.monotonic() < deadline:
        response = client.get(f"/api/jobs/{job_id}")
        if response.status_code == 200:
            last = response.json()["job"]
            if last["status"] in {"completed", "failed", "cancelled"}:
                return last
        time.sleep(0.05)
    raise AssertionError(f"job {job_id} did not finish: {last}")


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


# --------------------------------------------------------------------------- the browser journey

def _isolate_pw_temp(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    """Playwright creates temp dirs under the system temp root (restricted here); use tmp_path."""
    pw_tmp = tmp_path / "pw-tmp"
    pw_tmp.mkdir(exist_ok=True)
    monkeypatch.setattr(tempfile, "tempdir", str(pw_tmp))
    monkeypatch.setenv("TEMP", str(pw_tmp))
    monkeypatch.setenv("TMP", str(pw_tmp))


def _wait_for_react_commit(page: Any) -> None:
    """Let React flush pending controlled-input updates before the next click.

    Playwright's ``fill`` dispatches a synthetic ``input`` event; React 18 handles text
    inputs at continuous priority and may schedule that re-render asynchronously.  A click
    dispatched immediately afterwards can then run an ``onSubmit`` closure from the
    previous render (observed once in ~12 repeated runs of the t61 browser e2e: the batch
    job was created without ``project_name`` although the input showed the typed name, so
    the server-side ``q=浏览器批量`` filter legitimately returned nothing).  This fence posts
    a message on a fresh MessageChannel — posted-message tasks are FIFO with the
    scheduler's own channel task — and then waits one animation frame, so it resolves only
    after React has committed the update.  It does not relax any assertion; it removes the
    test-side race.
    """
    page.wait_for_function(
        """() => new Promise((resolve) => {
          const channel = new MessageChannel();
          channel.port1.onmessage = () => requestAnimationFrame(() => resolve(true));
          channel.port2.postMessage(0);
        })""",
        timeout=5000,
    )


def test_spa_browser_end_to_end(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    sync_api = pytest.importorskip("playwright.sync_api")
    settings = build_settings(tmp_path)
    monkeypatch.setattr("app.web.load_settings", lambda: settings)
    monkeypatch.setattr("app.web_models.load_settings", lambda: settings)
    monkeypatch.setattr("app.web.run_quickread", fake_run)
    # make sure no ambient API keys influence anything the browser loads (all provider calls are faked anyway)
    for name in ("SILICONFLOW_API_KEY", "DASHSCOPE_API_KEY", "VIVID_VISION_API_KEY"):
        monkeypatch.delenv(name, raising=False)

    client = TestClient(app)
    created: dict[str, str] = {}
    for label, payload in (
        ("fail", {"source": "https://example.com/fail", "project_name": "街角观察：超时"}),
        ("degraded", {"source": "https://example.com/degraded-lecture", "project_name": "降级讲座"}),
        ("normal", {"source": "https://example.com/slow-lecture", "project_name": "慢行系统调研"}),
    ):
        response = client.post("/api/jobs", data=payload)
        assert response.status_code == 200, response.text
        job_id = response.json()["job"]["job_id"]
        created[label] = job_id
        wait_job(client, job_id)

    # Playwright's driver creates temp dirs under the system temp root, which is restricted in
    # some sandboxes; point it at a workspace-local temp directory for this test only.
    pw_tmp = tmp_path / "pw-tmp"
    pw_tmp.mkdir()
    monkeypatch.setattr(tempfile, "tempdir", str(pw_tmp))
    monkeypatch.setenv("TEMP", str(pw_tmp))
    monkeypatch.setenv("TMP", str(pw_tmp))

    page_errors: list[str] = []
    console_errors: list[str] = []

    with LiveServer(app) as server:
        base = server.base_url
        with sync_api.sync_playwright() as p:
            executable = _find_local_chromium()
            if executable is not None:
                browser = p.chromium.launch(executable_path=str(executable), headless=True)
            else:
                try:
                    browser = p.chromium.launch(headless=True)
                except Exception as exc:  # pragma: no cover - environment dependent
                    pytest.skip(f"No usable Chromium for Playwright: {exc}")
            # Dark OS preference: the first visit now follows prefers-color-scheme (t51/F-UI-04),
            # so pin the emulated system scheme to dark for this flow which toggles dark -> light.
            context = browser.new_context(viewport={"width": 1440, "height": 1000}, locale="zh-CN", color_scheme="dark")
            page = context.new_page()
            page.on("pageerror", lambda exc: page_errors.append(str(exc)))
            page.on("console", lambda msg: console_errors.append(msg.text) if msg.type == "error" else None)

            # ---------- 1. task list + automatic first selection ----------
            page.goto(base + "/", wait_until="networkidle")
            page.wait_for_selector("h1#tasks-heading")
            page.wait_for_selector(".task-card")
            assert page.locator(".task-card").count() == 3
            assert page.locator(".task-card.is-selected").count() == 1
            assert "任务" in page.inner_text("h1#tasks-heading")
            body_text = page.inner_text("body")
            for label in ("已完成", "失败", "摘要降级"):
                assert label in body_text

            # ---------- 2. normal completed task: five result tabs ----------
            page.click(f'.task-card[data-job-id="{created["normal"]}"]')
            page.wait_for_selector('.detail-title:has-text("城市里的慢行系统")')
            assert page.locator('[role="tab"]').count() == 5
            assert page.locator(".key-points li").count() == 3
            assert "连续性优先于单点设施" in page.inner_text(".key-points")

            page.click("#tab-transcript")
            page.wait_for_selector(".segment-row")
            assert page.locator(".segment-row").count() == 3
            page.click('.segment-row[data-segment="1"]')
            page.wait_for_selector('.now-playing:has-text("已定位到 00:04")')
            assert page.get_attribute('.segment-row[data-segment="1"]', "aria-pressed") == "true"
            page.fill("#transcript-search", "骑行")
            page.wait_for_selector('#transcript-count:has-text("匹配 1 / 3 段")')
            assert page.locator(".segment-row:not([hidden])").count() == 1
            assert "骑行与接驳" in page.inner_text(".segment-row:not([hidden])")

            page.click("#tab-calibration")
            page.wait_for_selector(".calibration-card")
            assert page.locator(".doc-text").count() == 2
            assert "中文校准稿" in page.inner_text(".doc-text >> nth=0")
            assert "English calibration draft" in page.inner_text(".doc-text >> nth=1")

            page.click("#tab-artifacts")
            page.wait_for_selector(".artifact-row")
            assert page.locator(".artifact-row").count() >= 6
            page.click('.artifact-row[data-artifact="quickread_markdown"]')
            page.wait_for_selector('.artifact-pre:has-text("城市里的慢行系统")')
            assert page.get_attribute('.artifact-row[data-artifact="quickread_markdown"]', "aria-pressed") == "true"
            # real download endpoint is linked
            href = page.get_attribute(".preview-actions a.btn", "href")
            assert href == f"/api/ui/jobs/{created['normal']}/artifacts/quickread_markdown/download"
            page.click('.artifact-row[data-artifact="thumbnail_png"]')
            page.wait_for_selector('.preview-empty:has-text("不在页面内预览")')

            page.click("#tab-events")
            page.wait_for_selector(".event-item")
            events_text = page.inner_text(".event-list")
            assert "summarize" in events_text.lower() and "completed" in events_text.lower()

            page.click("#tab-overview")
            page.wait_for_selector(".summary-lede")
            assert "从连续性、街角与骑行接驳" in page.inner_text(".lede-text")

            # ---------- 3. degraded completed task shows explicit degradation diagnostics ----------
            page.click(f'.task-card[data-job-id="{created["degraded"]}"]')
            page.wait_for_selector('.detail-title:has-text("讲座：如何读懂一座城市")')
            page.wait_for_selector(".degraded-chip")
            callout = page.inner_text(".callout-warning")
            assert "摘要基于部分内容生成" in callout
            assert "已处理 3 / 5 个内容块" in callout
            assert "summary_provider_partial" in callout and "partial_input_coverage" in callout
            assert "hierarchical" in callout
            assert page.locator('.detail-actions button:has-text("重试任务")').count() == 1
            assert page.locator('.detail-actions button:has-text("重试摘要")').count() == 0

            # ---------- 4. failed task → resume from checkpoint creates a child job ----------
            page.click(f'.task-card[data-job-id="{created["fail"]}"]')
            page.wait_for_selector('.detail-title:has-text("街角观察：超时")')
            page.wait_for_selector(".callout-danger")
            failure_text = page.inner_text(".callout-danger")
            assert "任务失败" in failure_text and "模拟的摘要模型调用失败" in failure_text
            assert "已保留检查点" in failure_text
            assert page.locator("#resume-stage-banner").count() == 1
            options = page.locator("#resume-stage-banner option").all_inner_texts()
            assert any("摘要" in text for text in options), options
            page.click('.callout-danger button:has-text("从检查点续跑")')
            page.wait_for_function(
                "oldId => !location.pathname.endsWith(oldId)",
                arg=created["fail"],
                timeout=15000,
            )
            # the child keeps failing with the fake source, but it is a new job that inherited the parent workdir
            page.wait_for_selector(".callout-danger", timeout=20000)
            child_id = urlparse(page.url).path.rsplit("/", 1)[-1]
            assert child_id != created["fail"]
            child_job = client.get(f"/api/jobs/{child_id}").json()["job"]
            assert child_job["workdir"] == client.get(f"/api/jobs/{created['fail']}").json()["job"]["workdir"]
            child_stages = [event["stage"] for event in child_job["events"]]
            assert "transcription" not in child_stages and "summarize" in child_stages
            page.wait_for_function("() => document.querySelectorAll('.task-card').length >= 4", timeout=15000)

            # ---------- 5. new-task sheet: multi-URL parse preview + validation + batch submit ----------
            page.click(".topbar-new")
            page.wait_for_selector("#new-task-sheet")
            # The drawer resets its transient state in a passive effect when it opens and
            # autofocuses #source-urls 40 ms later.  Typing before that reset has flushed let
            # the reset wipe the just-filled fields (t61: occasionally the batch jobs were
            # created without project_name although the input had shown it).  Waiting for
            # the documented initial focus proves the reset has run before we type.
            page.wait_for_function("() => document.activeElement && document.activeElement.id === 'source-urls'", timeout=5000)
            assert page.locator("#sheet-submit").is_disabled()
            page.fill("#source-urls", "https://example.com/alpha\nhttps://example.com/beta\nnot-a-url")
            page.wait_for_selector(".source-item")
            assert page.locator(".source-item").count() == 3
            assert page.locator(".source-item.is-invalid").count() == 1
            assert "提交 2 个任务" in page.inner_text("#submit-count-label")
            page.fill("#project-name", "浏览器批量")
            _wait_for_react_commit(page)
            assert page.input_value("#project-name") == "浏览器批量"
            page.click("#sheet-submit")
            page.wait_for_selector("#new-task-sheet", state="hidden")
            page.wait_for_function("() => document.querySelectorAll('.task-card').length >= 6", timeout=15000)
            deadline = time.monotonic() + 15
            batch_jobs: list[dict[str, Any]] = []
            while time.monotonic() < deadline:
                batch_jobs = client.get("/api/ui/jobs", params={"q": "浏览器批量"}).json()["jobs"]
                if len(batch_jobs) == 2 and all(j["status"] == "completed" for j in batch_jobs):
                    break
                time.sleep(0.1)
            assert len(batch_jobs) == 2 and {j["status"] for j in batch_jobs} == {"completed"}
            assert {j["request"]["project_name"] for j in batch_jobs} == {"浏览器批量"}
            assert {j["source"] for j in batch_jobs} == {"https://example.com/alpha", "https://example.com/beta"}

            # empty submit is blocked; an invalid-only list keeps the button disabled and explains why
            page.click(".topbar-new")
            page.wait_for_selector("#new-task-sheet")
            page.wait_for_function("() => document.activeElement && document.activeElement.id === 'source-urls'", timeout=5000)
            assert page.locator("#sheet-submit").is_disabled()
            page.fill("#source-urls", "not-a-url")
            assert page.locator("#sheet-submit").is_disabled()
            assert "不是有效链接" in page.inner_text("#new-task-sheet")
            page.click("#sheet-close")
            page.wait_for_selector("#new-task-sheet", state="hidden")

            # ---------- 6. keyboard: "/" focuses the search; typing filters server-side ----------
            page.keyboard.press("Escape")
            page.click("h1#tasks-heading")
            page.keyboard.press("/")
            assert page.evaluate("document.activeElement && document.activeElement.id") == "global-search"
            page.keyboard.type("讲座")
            page.wait_for_function("() => document.querySelectorAll('.task-card').length === 1", timeout=10000)
            assert page.locator(".task-card .task-title").inner_text() == "讲座：如何读懂一座城市"
            page.fill("#global-search", "")
            page.wait_for_function("() => document.querySelectorAll('.task-card').length >= 6", timeout=10000)

            # ---------- 7. theme toggle persists across reload ----------
            assert page.get_attribute("html", "data-theme") == "dark"
            page.click("#theme-toggle")
            assert page.get_attribute("html", "data-theme") == "light"
            page.reload(wait_until="networkidle")
            assert page.get_attribute("html", "data-theme") == "light"
            page.click("#theme-toggle")
            assert page.get_attribute("html", "data-theme") == "dark"

            # ---------- 8. settings › models: role cards, budget preview, validation, save, credentials ----------
            page.goto(base + "/settings/models", wait_until="networkidle")
            page.wait_for_selector(".role-card")
            assert page.locator(".role-card").count() == 3
            summary_card = page.locator('[data-role-card="summary"]')
            assert "cnki/deepseek" in summary_card.inner_text()
            assert "anthropic_messages" in summary_card.inner_text()
            assert "800,000" in summary_card.inner_text() and "8,192" in summary_card.inner_text()
            assert "text · image" in summary_card.inner_text()
            budget_input = summary_card.locator('input[aria-label="摘要模型单次输入上限"]')
            budget_input.fill("4000")
            _wait_for_react_commit(page)
            summary_card.locator('button:has-text("刷新预算")').click()
            summary_card.locator('.budget-grid:has-text("4,000")').wait_for(timeout=10000)
            assert "reasoning" in summary_card.inner_text() or "wire" in summary_card.inner_text()

            # expand the first model editor (cnki/deepseek), show the wire JSON of each level
            first_editor = page.locator(".model-editor").first
            first_editor.locator(".model-toggle").click()
            editor_body = first_editor.locator(".model-editor-body")
            editor_body.wait_for()
            assert editor_body.locator('textarea[aria-label="high 等级的 wire JSON"]').count() == 1
            assert "thinking" in editor_body.locator('textarea[aria-label="high 等级的 wire JSON"]').input_value()
            context_input = editor_body.locator('input[aria-label="上下文窗口（tokens）"]')
            context_input.fill("10")  # invalid: below the 256 minimum
            _wait_for_react_commit(page)
            page.locator('button:has-text("校验草稿")').click()
            page.wait_for_selector('.issue-card:has-text("context_window")', timeout=10000)
            assert first_editor.locator(".field-error").count() >= 1
            assert "校验失败" in page.inner_text(".callout-danger")
            # fix it to a valid value and also enable the local secret store on the siliconflow provider
            context_input.fill("64000")
            sf_provider = page.locator('[data-provider-editor="siliconflow"]')
            sf_provider.locator('input[aria-label="凭据来源顺序"]').fill("env, secret_store")
            _wait_for_react_commit(page)
            page.locator('button:has-text("校验草稿")').click()
            page.wait_for_selector('.callout-accent:has-text("校验通过")', timeout=10000)
            page.locator('button:has-text("保存草稿")').click()
            page.wait_for_selector('.callout-accent:has-text("已保存（revision")', timeout=10000)
            saved_catalog = client.get("/api/models/catalog").json()
            cnki_model = next(m for p in saved_catalog["providers"] if p["id"] == "cnki" for m in p["models"])
            assert cnki_model["context_window"] == 64000
            assert "secret_store" in next(p for p in saved_catalog["providers"] if p["id"] == "siliconflow")["credential_sources"]
            assert settings.models_config_path.is_relative_to(tmp_path), "the catalog save must hit the temp repo only"
            page.reload(wait_until="networkidle")
            page.wait_for_selector(".role-card")
            page.locator(".model-editor").first.locator(".model-toggle").click()
            assert page.locator(".model-editor").first.locator('input[aria-label="上下文窗口（tokens）"]').input_value() == "64000"

            # credentials: write-only key field, never echoed, can be removed
            sf_provider = page.locator('[data-provider-editor="siliconflow"]')
            sf_provider.locator('input[aria-label="SiliconFlow API Key（只写）"]').fill(SECRET_KEY_SENTINEL)
            sf_provider.locator('button:has-text("保存到本机密钥库")').click()
            sf_provider.locator('.status-inline:has-text("凭据已配置")').wait_for(timeout=10000)
            assert SECRET_KEY_SENTINEL not in page.content()
            assert "secret_store" in sf_provider.inner_text()
            stored = settings.repo_root / "configs" / "secrets" / "provider_keys.json"
            assert stored.is_file() and SECRET_KEY_SENTINEL in stored.read_text(encoding="utf-8")
            sf_provider.locator('button:has-text("删除已存密钥")').click()
            sf_provider.locator('.status-inline:has-text("凭据未配置")').wait_for(timeout=10000)
            assert SECRET_KEY_SENTINEL not in stored.read_text(encoding="utf-8")

            # ---------- 9. settings › providers (legacy preferences), transcribe, accounts, storage ----------
            page.goto(base + "/settings/providers", wait_until="networkidle")
            page.wait_for_selector(".catalog-overview")
            assert "模型目录概览" in page.inner_text(".catalog-overview")
            page.locator('button:has-text("添加 Provider")').click()
            page.fill('input[placeholder^="例如 SiliconFlow"]', "Browser Provider")
            page.fill('input[type="url"]', "https://browser-provider.example.test/v1/chat/completions")
            page.fill('input[placeholder^="例如 deepseek-ai"]', "browser-model")
            page.fill('.provider-form input[type="password"]', "sk-browser-provider-secret")
            _wait_for_react_commit(page)
            page.locator('.provider-form button[type="submit"]').click()
            page.wait_for_selector('.provider-card:has-text("Browser Provider")', timeout=10000)
            assert "sk-browser-provider-secret" not in page.content()
            prefs_path = settings.repo_root / "configs" / "web_ui" / "preferences.json"
            assert prefs_path.is_file() and "browser-provider" in prefs_path.read_text(encoding="utf-8")
            assert prefs_path.resolve().is_relative_to(tmp_path.resolve())

            page.goto(base + "/settings/transcribe", wait_until="networkidle")
            page.wait_for_selector("text=语音转写")
            transcribe_text = page.inner_text("#settings-panel-transcribe")
            assert "large-v3-turbo" in transcribe_text and "画面字幕识别" in transcribe_text

            page.goto(base + "/settings/accounts", wait_until="networkidle")
            page.wait_for_selector('button:has-text("扫码登录 Bilibili")')
            assert "Bilibili 登录" in page.inner_text("#settings-panel-accounts")
            assert "未登录" in page.inner_text("#settings-panel-accounts")

            new_output = tmp_path / "new-output-dir"
            page.goto(base + "/settings/storage", wait_until="networkidle")
            page.wait_for_selector('input[aria-label="默认输出目录"]')
            page.fill('input[aria-label="默认输出目录"]', str(new_output))
            _wait_for_react_commit(page)
            assert page.input_value('input[aria-label="默认输出目录"]') == str(new_output)
            # OOS-RS-4 (t61): the typed value already ends with "new-output-dir", so the old
            # input-value wait was true before the POST was even sent; reading
            # /api/ui/bootstrap right afterwards occasionally raced the save and saw the old
            # default.  Wait for the real POST response (the server persists the preference
            # synchronously before answering), then for the SPA to finish its awaited
            # bootstrap reload (saving spinner gone, button disabled again because the input
            # equals the reloaded server default), and only then read the server state.
            with page.expect_response(
                lambda response: "/api/preferences/output-dir" in response.url and response.request.method == "POST",
                timeout=15000,
            ) as save_info:
                page.click('button:has-text("设为默认目录")')
            save_response = save_info.value
            assert save_response.status == 200
            saved = save_response.json()
            assert saved.get("ok") is True and saved.get("data_dir") == str(new_output), saved
            page.wait_for_function(
                """(expected) => {
                  const input = document.querySelector('input[aria-label="默认输出目录"]');
                  const button = Array.from(document.querySelectorAll('button')).find((b) => b.textContent.includes('设为默认目录'));
                  return !!input && !!button && input.value === expected && button.disabled && !button.querySelector('.spin');
                }""",
                arg=str(new_output),
                timeout=10000,
            )
            boot = client.get("/api/ui/bootstrap").json()
            assert boot["defaults"]["data_dir"] == str(new_output)
            assert new_output.is_dir()

            # ---------- 10. mobile viewport: no horizontal overflow, list ⇄ detail navigation ----------
            page.set_viewport_size({"width": 390, "height": 844})
            page.goto(base + "/", wait_until="networkidle")
            page.wait_for_selector(".task-card")
            overflow = page.evaluate("() => document.documentElement.scrollWidth - document.documentElement.clientWidth")
            assert overflow <= 1, f"mobile tasks view overflows horizontally by {overflow}px"
            page.click(f'.task-card[data-job-id="{created["normal"]}"]')
            page.wait_for_selector(".detail-back")
            assert page.evaluate("document.body.dataset.view") == "detail"
            detail_overflow = page.evaluate("() => document.documentElement.scrollWidth - document.documentElement.clientWidth")
            assert detail_overflow <= 1, f"mobile detail view overflows horizontally by {detail_overflow}px"
            page.click(".detail-back")
            assert page.evaluate("document.body.dataset.view") == "dashboard"
            assert page.locator(".task-column").is_visible() and not page.locator(".detail-column").is_visible()
            page.click(".topbar-new")
            page.wait_for_selector("#new-task-sheet")
            sheet_overflow = page.evaluate("() => document.documentElement.scrollWidth - document.documentElement.clientWidth")
            assert sheet_overflow <= 1, f"mobile sheet overflows horizontally by {sheet_overflow}px"
            page.keyboard.press("Escape")
            page.wait_for_selector("#new-task-sheet", state="hidden")
            page.goto(base + "/settings/models", wait_until="networkidle")
            page.wait_for_selector(".role-card")
            settings_overflow = page.evaluate("() => document.documentElement.scrollWidth - document.documentElement.clientWidth")
            assert settings_overflow <= 1, f"mobile model settings overflow horizontally by {settings_overflow}px"

            # ---------- 11. legacy UI remains reachable ----------
            page.set_viewport_size({"width": 1440, "height": 1000})
            page.goto(base + "/legacy", wait_until="domcontentloaded")
            assert page.title() == "Vivid Web UI"
            assert "历史任务" in page.inner_text("body")

            context.close()
            browser.close()

    assert page_errors == [], f"uncaught page errors: {page_errors}"
    assert console_errors == [], f"console errors: {console_errors[:5]}"
    assert settings.data_dir.resolve().is_relative_to(tmp_path.resolve())
    assert settings.repo_root.resolve().is_relative_to(tmp_path.resolve())
