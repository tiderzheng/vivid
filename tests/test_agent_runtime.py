from __future__ import annotations

import json
import os
import sqlite3
import subprocess
import sys
import threading
import time
from pathlib import Path
from typing import Any

import pytest

from app.agent import AgentError as ExportedAgentError
from app.agent import AgentService as ExportedAgentService
from app.agent.envelope import jsonable, make_envelope, now_iso, parse_utc, redact_secrets
from app.agent.errors import EXIT_CODES, AgentError, map_worker_exception
from app.agent.projection import build_job_view
from app.agent.service import AgentService, validate_request
from app.services.quickread_lock import QuickreadLockBusyError, process_exists

FAKE_RUNNER = "app.agent.testing:fake_run_quickread"
REPO_ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture()
def runtime_env(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    data = tmp_path / "data"
    data.mkdir()
    monkeypatch.setenv("VIVID_DATA_DIR", str(data))
    monkeypatch.setenv("VIVID_AGENT_DB", str(data / "agent" / "agent.db"))
    monkeypatch.setenv("VIVID_AGENT_MAX_WORKERS", "1")
    monkeypatch.setenv("VIVID_AGENT_STALE_SECONDS", "30")
    monkeypatch.setenv("VIVID_AGENT_RUNNER", FAKE_RUNNER)
    monkeypatch.delenv("CNKI_API_KEY", raising=False)
    monkeypatch.setenv("DSH_HOME", str(tmp_path / ".isolated-dsh-home"))
    return data


def make_service(
    data_dir: Path,
    *,
    max_workers: int = 1,
    db_path: Path | None = None,
    runner: str | None = FAKE_RUNNER,
) -> AgentService:
    return AgentService(None, data_dir=data_dir, db_path=db_path, max_workers=max_workers, runner=runner)


def wait_terminal(service: AgentService, job_id: str, timeout_s: float = 40.0) -> dict[str, Any]:
    result = service.wait(job_id, timeout_s=timeout_s)
    assert result["timed_out"] is False, f"job {job_id} did not finish in {timeout_s}s"
    return result


def insert_job_row(
    db_path: Path,
    *,
    job_id: str,
    status: str = "queued",
    stage: str | None = None,
    source: str = "fake://ok",
    request: dict[str, Any] | None = None,
    progress: int = 5,
    message: str = "synthetic",
    worker_pid: int | None = None,
    heartbeat_at: str | None = None,
    workdir: str | None = None,
    cancel_requested: int = 0,
    created_at: str | None = None,
    updated_at: str | None = None,
    started_at: str | None = None,
    finished_at: str | None = None,
    error: dict[str, Any] | None = None,
    result_path: str | None = None,
    title: str | None = None,
    platform: str | None = None,
) -> None:
    ts = created_at or now_iso()
    request_payload = request if request is not None else {"source": source}
    conn = sqlite3.connect(str(db_path))
    conn.execute(
        "INSERT INTO jobs(job_id, status, stage, progress, message, source, title, platform, request_json, "
        "request_fingerprint, idempotency_key, relation_json, parent_job_id, created_at, updated_at, "
        "started_at, finished_at, heartbeat_at, worker_pid, cancel_requested, error_json, result_path, "
        "workdir, summary_provider, degraded, schema_version) "
        "VALUES (?,?,?,?,?,?,?,?,?,?,NULL,NULL,NULL,?,?,?,?,?,?,?,?,?,?,NULL,NULL,1)",
        (
            job_id,
            status,
            stage or status,
            progress,
            message,
            source,
            title,
            platform,
            json.dumps(request_payload, ensure_ascii=False),
            "fp-" + job_id,
            ts,
            updated_at or ts,
            started_at,
            finished_at,
            heartbeat_at,
            worker_pid,
            cancel_requested,
            json.dumps(error) if error is not None else None,
            result_path,
            workdir,
        ),
    )
    conn.commit()
    conn.close()


# --------------------------------------------------------------------------- boundaries
def test_shared_service_import_boundaries_and_no_cross_entrypoint_shelling() -> None:
    code = (
        "import json, sys\n"
        "import app.agent.service, app.agent_cli, app.mcp_server\n"
        "bad = [m for m in ('app.web', 'app.web_worker', 'app.control_cli', 'app.cli', 'app.runtime_factory') "
        "if m in sys.modules]\n"
        "print(json.dumps({'bad': bad, 'agent_service': 'app.agent.service' in sys.modules}))\n"
    )
    completed = subprocess.run(
        [sys.executable, "-c", code],
        cwd=str(REPO_ROOT),
        capture_output=True,
        text=True,
        encoding="utf-8",
        timeout=60,
    )
    assert completed.returncode == 0, completed.stderr
    imported = json.loads(completed.stdout.strip())
    assert imported == {"bad": [], "agent_service": True}

    # No agent module statically imports the pipeline orchestrator: the only
    # reference is the worker's lazy string-based runner spec. (The baseline
    # app/__init__.py eagerly imports run_quickread for every `app.*` import;
    # that file is outside this task's scope.)
    import ast

    for path in sorted((REPO_ROOT / "app" / "agent").glob("*.py")):
        tree = ast.parse(path.read_text(encoding="utf-8"))
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                names = [alias.name for alias in node.names]
            elif isinstance(node, ast.ImportFrom):
                names = [node.module or ""]
            else:
                continue
            for name in names:
                assert "pipeline" not in name and "web" not in name, f"{path.name} imports {name}"
                assert name not in {"control_cli", "app.cli"}, f"{path.name} imports {name}"
    for transport in (REPO_ROOT / "app" / "agent_cli.py", REPO_ROOT / "app" / "mcp_server.py"):
        tree = ast.parse(transport.read_text(encoding="utf-8"))
        for node in ast.walk(tree):
            if isinstance(node, ast.ImportFrom):
                module = node.module or ""
                assert "pipeline" not in module and "web" not in module, transport.name
                assert "orchestrat" not in module and "config" not in module, transport.name

    cli_source = (REPO_ROOT / "app" / "agent_cli.py").read_text(encoding="utf-8")
    mcp_source = (REPO_ROOT / "app" / "mcp_server.py").read_text(encoding="utf-8")
    for source in (cli_source, mcp_source):
        for forbidden in ("subprocess", "os.system", "Popen", "app.pipeline", "run_quickread"):
            assert forbidden not in source, f"transport must not contain {forbidden!r}"
    assert "mcp_server" not in cli_source
    assert "agent_cli" not in mcp_source
    assert "sqlite3" not in cli_source and "sqlite3" not in mcp_source
    assert ExportedAgentService is AgentService
    assert ExportedAgentError is AgentError


def test_error_table_and_agent_error_shape() -> None:
    error = AgentError("job_not_found", "missing", details={"job_id": "job_x"})
    assert error.exit_code == 3
    assert error.retryable is False
    assert error.to_dict() == {
        "code": "job_not_found",
        "message": "missing",
        "retryable": False,
        "details": {"job_id": "job_x"},
    }
    assert EXIT_CODES["usage_error"] == 2
    assert EXIT_CODES["invalid_argument"] == 2
    assert EXIT_CODES["job_not_completed"] == 4
    assert EXIT_CODES["job_failed"] == 5
    assert EXIT_CODES["wait_timeout"] == 6
    assert EXIT_CODES["runtime_error"] == 7
    assert EXIT_CODES["internal_error"] == 1
    busy = QuickreadLockBusyError(
        "locked", lock_path=Path("x.lock"), holder_pid=42, holder_source="src", holder_started_at="t"
    )
    mapped = map_worker_exception(busy, stage="preparing")
    assert mapped["code"] == "data_dir_busy"
    assert mapped["retryable"] is True
    assert mapped["details"] == {"holder_pid": 42, "holder_source": "src", "holder_started_at": "t"}
    assert map_worker_exception(ValueError("bad opt"), stage="preparing")["code"] == "invalid_argument"
    assert map_worker_exception(FileNotFoundError("nope"), stage="acquire")["code"] == "source_not_found"
    assert map_worker_exception(TimeoutError("slow"), stage="transcribe")["code"] == "pipeline_timeout"
    other = map_worker_exception(RuntimeError("x" * 5000), stage="render")
    assert other["code"] == "pipeline_failed" and other["retryable"] is True
    assert len(other["message"]) <= 2000
    assert other["details"] == {"error_type": "RuntimeError"}


def test_envelope_redaction_and_time_helpers() -> None:
    payload = redact_secrets(
        {
            "provider": "p",
            "api_key": "sk-live-123",
            "nested": {"Authorization": "Bearer abc.def", "summary_api_key": "x", "text": "ok SESSDATA=abc123; path"},
            "chunks": [1, 2],
        }
    )
    assert payload["api_key"] == "***"
    assert payload["nested"]["Authorization"] == "***"
    assert payload["nested"]["summary_api_key"] == "***"
    assert "abc123" not in payload["nested"]["text"]
    assert payload["chunks"] == [1, 2]
    stamp = now_iso()
    assert stamp.endswith("Z")
    assert len(stamp) == len("2026-12-23T12:00:00.000Z")
    parsed = parse_utc(stamp)
    assert parsed is not None and parsed.tzinfo is not None
    envelope = make_envelope("submit", data={"path": Path("a/b"), "when": parsed})
    assert envelope["schema_version"] == "1"
    assert envelope["ok"] is True
    assert envelope["data"]["path"] == str(Path("a/b"))
    assert "command" in envelope and "request_id" in envelope and "warnings" in envelope and "meta" in envelope
    failed = make_envelope("submit", error={"code": "job_not_found", "message": "x", "retryable": False, "details": {}})
    assert failed["ok"] is False and "data" not in failed and failed["error"]["code"] == "job_not_found"
    assert jsonable({"s": {1, 2}})["s"] in ([1, 2], [2, 1])


# --------------------------------------------------------------------------- store
def test_schema_migrations_idempotent_and_wal(runtime_env: Path) -> None:
    service = make_service(runtime_env)
    out = service.submit({"source": "fake://ok"})
    wait_terminal(service, out["job"]["job_id"])
    db = service.db_path
    assert db.is_file()
    assert service.store.schema_versions() == [1]
    assert service.store.journal_mode() == "wal"
    assert service.store.initialize() is None
    assert service.store.initialize() is None
    assert service.store.schema_versions() == [1]
    conn = sqlite3.connect(str(db))
    try:
        versions = conn.execute("SELECT version FROM schema_migrations").fetchall()
        columns = {row[1] for row in conn.execute("PRAGMA table_info(jobs)").fetchall()}
        event_columns = {row[1] for row in conn.execute("PRAGMA table_info(job_events)").fetchall()}
    finally:
        conn.close()
    assert versions == [(1,)]
    for column in (
        "job_id",
        "status",
        "stage",
        "progress",
        "message",
        "source",
        "request_json",
        "request_fingerprint",
        "idempotency_key",
        "relation_json",
        "parent_job_id",
        "cancel_requested",
        "error_json",
        "result_path",
        "workdir",
        "summary_provider",
        "degraded",
        "heartbeat_at",
        "worker_pid",
    ):
        assert column in columns
    assert {"seq", "job_id", "ts", "stage", "message", "data_json"} <= event_columns


def test_submit_idempotency_dedup_and_conflict(runtime_env: Path) -> None:
    service = make_service(runtime_env)
    first = service.submit({"source": "fake://ok", "project_name": "one"}, idempotency_key="key-1")
    assert first["created"] is True
    job_id = first["job"]["job_id"]
    row = service.store.get_job(job_id)
    assert row is not None and row.worker_pid is not None and row.worker_pid > 0
    second = service.submit({"source": "fake://ok", "project_name": "one"}, idempotency_key="key-1")
    assert second["created"] is False
    assert second["job"]["job_id"] == job_id
    # the second call must not respawn: the original worker pid is retained
    assert service.store.get_job(job_id).worker_pid == row.worker_pid
    wait_terminal(service, job_id)
    with pytest.raises(AgentError) as exc_info:
        service.submit({"source": "fake://ok", "project_name": "two"}, idempotency_key="key-1")
    assert exc_info.value.code == "idempotency_conflict"
    assert exc_info.value.details == {"existing_job_id": job_id}
    # no key -> no dedup
    a = service.submit({"source": "fake://ok"})
    b = service.submit({"source": "fake://ok"})
    assert a["created"] is True and b["created"] is True
    assert a["job"]["job_id"] != b["job"]["job_id"]
    wait_terminal(service, a["job"]["job_id"])
    wait_terminal(service, b["job"]["job_id"])
    with sqlite3.connect(str(service.db_path)) as conn:
        count = conn.execute("SELECT COUNT(*) FROM jobs WHERE idempotency_key='key-1'").fetchone()[0]
    assert count == 1


def test_concurrent_services_submit_without_losing_rows(runtime_env: Path) -> None:
    db_path = runtime_env / "agent" / "agent.db"
    services = [make_service(runtime_env, db_path=db_path) for _ in range(2)]
    services[0].recover()
    results: list[dict[str, Any]] = []
    errors: list[BaseException] = []

    def submit(service: AgentService, source: str) -> None:
        try:
            results.append(service.submit({"source": source}))
        except BaseException as exc:  # noqa: BLE001
            errors.append(exc)

    threads = [
        threading.Thread(target=submit, args=(services[index % 2], f"fake://ok?n={index}")) for index in range(4)
    ]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join(timeout=30)
    assert not errors
    ids = {item["job"]["job_id"] for item in results}
    assert len(ids) == 4
    for job_id in ids:
        wait_terminal(services[1], job_id)
    with sqlite3.connect(str(db_path)) as conn:
        assert conn.execute("SELECT COUNT(*) FROM jobs").fetchone()[0] == 4
        assert conn.execute("SELECT COUNT(DISTINCT job_id) FROM jobs").fetchone()[0] == 4
    services[0].close()
    services[1].close()


def test_request_validation_whitelist_and_types() -> None:
    with pytest.raises(AgentError) as missing:
        validate_request({})
    assert missing.value.code == "invalid_argument" and missing.value.details["param"] == "source"
    with pytest.raises(AgentError) as blank:
        validate_request({"source": "   "})
    assert blank.value.code == "invalid_argument"
    for key in ("data_dir", "ffmpeg_bin", "bili_script", "summary_api_base", "unknown_field", "whisper_root"):
        with pytest.raises(AgentError) as exc_info:
            validate_request({"source": "x", key: "value"})
        assert exc_info.value.code == "invalid_argument"
        assert exc_info.value.details["param"] == key
    for key in ("bili_cookie", "sessdata", "summary_api_key", "vision_api_key", "openai_api_key", "authorization"):
        with pytest.raises(AgentError) as exc_info:
            validate_request({"source": "x", key: "secret-value"})
        assert exc_info.value.code == "invalid_argument"
        assert exc_info.value.details["param"] == key
        assert "secret-value" not in exc_info.value.message
    with pytest.raises(AgentError) as enum_err:
        validate_request({"source": "x", "output_format": "everything"})
    assert enum_err.value.details["param"] == "output_format"
    with pytest.raises(AgentError) as int_err:
        validate_request({"source": "x", "vision_sample_ms": -1})
    assert int_err.value.details["param"] == "vision_sample_ms"
    with pytest.raises(AgentError) as bool_err:
        validate_request({"source": "x", "no_keep_files": "yes"})
    assert bool_err.value.details["param"] == "no_keep_files"
    with pytest.raises(AgentError) as bool_int_err:
        validate_request({"source": "x", "vision_sample_ms": True})
    assert bool_int_err.value.details["param"] == "vision_sample_ms"
    normalized = validate_request(
        {
            "source": "  fake://ok  ",
            "output_format": "both",
            "forced_platform": "local",
            "language": "zh",
            "llm_max_chars": 4000,
            "no_keep_files": True,
            "project_name": "  ",
            "summary_system_prompt": "",
            "resume_workdir": "  /tmp/x  ",
            "resume_stage": "summarize",
        }
    )
    assert normalized == {
        "source": "fake://ok",
        "output_format": "both",
        "forced_platform": "local",
        "language": "zh",
        "llm_max_chars": 4000,
        "no_keep_files": True,
        "resume_workdir": "/tmp/x",
        "resume_stage": "summarize",
    }
    with pytest.raises(AgentError):
        validate_request({"source": "x", "resume_stage": "download"})


def test_submit_validates_idempotency_key_and_arguments(runtime_env: Path) -> None:
    service = make_service(runtime_env)
    with pytest.raises(AgentError) as exc_info:
        service.submit({"source": "fake://ok"}, idempotency_key="")
    assert exc_info.value.code == "invalid_argument"
    with pytest.raises(AgentError) as exc_info:
        service.submit({"source": "fake://ok"}, idempotency_key="k" * 201)
    assert exc_info.value.code == "invalid_argument"
    with pytest.raises(AgentError) as exc_info:
        service.submit({"source": "fake://ok", "bili_cookie": "cookie"})
    assert exc_info.value.code == "invalid_argument"
    assert service.list_jobs()["jobs"] == []
    with pytest.raises(AgentError) as got:
        service.get_job("job_missing")
    assert got.value.code == "job_not_found" and got.value.exit_code == 3
    with pytest.raises(AgentError) as bad_limit:
        service.list_jobs(limit=0)
    assert bad_limit.value.code == "invalid_argument"
    with pytest.raises(AgentError) as bad_status:
        service.list_jobs(status="bogus")
    assert bad_status.value.code == "invalid_argument"


# --------------------------------------------------------------------------- lifecycle
def test_lifecycle_events_progress_and_persistence(runtime_env: Path) -> None:
    service = make_service(runtime_env)
    submitted = service.submit({"source": "fake://ok", "project_name": "Lifecycle Demo"})
    job_id = submitted["job"]["job_id"]
    assert job_id.startswith("job_") and len(job_id) == 20
    assert submitted["created"] is True
    progress_values: list[int] = []
    deadline = time.monotonic() + 40
    final: dict[str, Any] | None = None
    while time.monotonic() < deadline:
        snapshot = service.get_job(job_id, event_limit=5)
        progress_values.append(snapshot["job"]["progress"])
        if snapshot["job"]["status"] in {"completed", "failed", "cancelled"}:
            final = snapshot
            break
        time.sleep(0.03)
    assert final is not None, "job did not reach a terminal state"
    assert progress_values == sorted(progress_values)
    view = final["job"]
    assert view["status"] == "completed"
    assert view["stage"] == "completed"
    assert view["progress"] == 100
    assert view["error"] is None
    assert view["result_available"] is True
    assert view["degraded"] is False
    assert view["title"] == "Lifecycle Demo"
    assert view["workdir"] and Path(view["workdir"]).is_dir()
    for field in (
        "job_id",
        "status",
        "stage",
        "progress",
        "message",
        "source",
        "title",
        "platform",
        "created_at",
        "updated_at",
        "started_at",
        "finished_at",
        "error",
        "workdir",
        "parent_job_id",
        "relation",
        "idempotency_key",
        "cancel_requested",
        "result_available",
        "degraded",
        "resume",
    ):
        assert field in view, field
    for field in ("created_at", "updated_at", "started_at", "finished_at"):
        assert view[field].endswith("Z"), field
    assert view["resume"]["available"] is True
    assert "summarize" in view["resume"]["stages"]
    assert view["resume"]["suggested_stage"] in view["resume"]["stages"]

    all_events = service.events(job_id, limit=500)
    assert all_events["next_after_seq"] is None
    stages = [event["stage"] for event in all_events["events"]]
    for expected in (
        "queued",
        "preparing",
        "prepare",
        "detect_platform",
        "acquire",
        "transcription",
        "acquire_completed",
        "summarize",
        "summarize_completed",
        "calibrate",
        "render",
        "artifacts",
        "completed",
    ):
        assert expected in stages, expected
    seqs = [event["seq"] for event in all_events["events"]]
    assert seqs == sorted(seqs) and len(set(seqs)) == len(seqs)
    for event in all_events["events"]:
        assert set(event) == {"seq", "ts", "stage", "message", "data"}
        assert event["ts"].endswith("Z")
    assert final["events"][-1]["stage"] == "completed"
    assert len(final["events"]) == 5

    # Result projection
    result = service.result(job_id)
    assert set(result) == {"job", "result"}
    assert "transcript" not in result["result"] and "rendered" not in result["result"]
    with_transcript = service.result(job_id, include_transcript=True, include_rendered=True)
    assert with_transcript["result"]["transcript"]["text"]
    assert with_transcript["result"]["rendered"].startswith("# ")
    assert with_transcript["result"]["degradation"]["legacy"] is False
    assert with_transcript["result"]["summary"]["degradation"]["degraded"] is False
    assert with_transcript["result"]["error_summary"]["has_issues"] is False

    # A rebuilt manager (fresh process-like object) still sees the job and its result
    rebuilt = make_service(runtime_env)
    again = rebuilt.get_job(job_id)
    assert again["job"]["status"] == "completed"
    assert again["job"]["result_available"] is True
    assert rebuilt.result(job_id)["result"]["summary"]["provider"] == "fake-provider"


def test_degraded_fake_marks_job_view_and_summary(runtime_env: Path) -> None:
    service = make_service(runtime_env)
    job_id = service.submit({"source": "fake://degraded"})["job"]["job_id"]
    finished = wait_terminal(service, job_id)["job"]
    assert finished["status"] == "completed"
    assert finished["degraded"] is True
    summary = service.summary(job_id)
    degradation = summary["summary"]["degradation"]
    assert summary["summary"]["provider"] == "rule-based fallback"
    assert degradation["degraded"] is True
    assert degradation["provider_fallback"] is True
    assert degradation["strategy"] == "rule_based_fallback"
    assert degradation["legacy"] is False
    assert service.result(job_id)["result"]["degradation"]["summary"]["provider_fallback"] is True


def test_secrets_are_rejected_and_never_persisted_or_leaked(
    runtime_env: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    secret_a = "sk-test-secret-value-should-never-appear-123"
    secret_b = "SESSDATA=test-cookie-value-should-never-appear;Path=/"
    monkeypatch.setenv("SILICONFLOW_API_KEY", secret_a)
    monkeypatch.setenv("VIVID_BILI_COOKIE", secret_b)
    monkeypatch.setenv("BILI_SESSDATA", "sessdata-secret-value-xyz")
    service = make_service(runtime_env)
    for key in ("bili_cookie", "sessdata", "summary_api_key", "vision_api_key", "authorization"):
        with pytest.raises(AgentError) as exc_info:
            service.submit({"source": "fake://ok", key: secret_a})
        assert exc_info.value.code == "invalid_argument"
        assert secret_a not in json.dumps(exc_info.value.to_dict())

    doctor = service.doctor()
    doctor_text = json.dumps(doctor, ensure_ascii=False)
    assert secret_a not in doctor_text
    assert "sessdata-secret-value-xyz" not in doctor_text
    assert "should-never-appear" not in doctor_text
    assert doctor["secrets_present"]["SILICONFLOW_API_KEY"] is True
    assert doctor["secrets_present"]["VIVID_BILI_COOKIE"] is True
    assert doctor["secrets_present"]["DASHSCOPE_API_KEY"] is False
    assert set(doctor["secrets_present"]) == {
        "SILICONFLOW_API_KEY",
        "DASHSCOPE_API_KEY",
        "VIVID_VISION_API_KEY",
        "VIVID_BILI_COOKIE",
        "BILI_SESSDATA",
    }
    assert service.list_jobs()["jobs"] == []

    job_id = service.submit({"source": "fake://ok"})["job"]["job_id"]
    finished = wait_terminal(service, job_id)["job"]
    assert finished["status"] == "completed"
    result_text = (Path(finished["workdir"]) / "artifacts" / "run_state.json").read_text(encoding="utf-8")
    assert secret_a not in result_text and "should-never-appear" not in result_text
    result_file = service.store.get_job(job_id).result_path
    assert result_file and secret_a not in Path(result_file).read_text(encoding="utf-8")
    conn = sqlite3.connect(str(service.db_path))
    try:
        dump = "\n".join(conn.iterdump())
    finally:
        conn.close()
    assert secret_a not in dump
    assert "should-never-appear" not in dump
    events_text = json.dumps(service.events(job_id, limit=500)["events"], ensure_ascii=False)
    assert secret_a not in events_text and "should-never-appear" not in events_text
    output_views = json.dumps(
        [
            service.get_job(job_id),
            service.result(job_id, include_transcript=True, include_rendered=True),
            service.transcript(job_id),
            service.summary(job_id),
            service.segments(job_id),
            service.artifacts(job_id),
        ],
        ensure_ascii=False,
    )
    assert secret_a not in output_views and "should-never-appear" not in output_views


# --------------------------------------------------------------------------- slots / cancel
def test_worker_slot_limit_serialises_and_two_slots_run_in_parallel(runtime_env: Path) -> None:
    service = make_service(runtime_env, max_workers=1)
    slow_id = service.submit({"source": "fake://slow"})["job"]["job_id"]
    deadline = time.monotonic() + 30
    while time.monotonic() < deadline and service.get_job(slow_id)["job"]["status"] != "running":
        time.sleep(0.05)
    assert service.get_job(slow_id)["job"]["status"] == "running"
    second_id = service.submit({"source": "fake://ok"})["job"]["job_id"]
    time.sleep(0.8)
    second_view = service.get_job(second_id)["job"]
    assert second_view["status"] == "queued"
    assert service.list_jobs()["stats"]["running"] <= 1
    cancelled = service.cancel(slow_id)
    assert cancelled["changed"] is True and cancelled["job"]["status"] == "cancelled"
    second_done = wait_terminal(service, second_id, timeout_s=40)["job"]
    assert second_done["status"] == "completed"

    # two slots can run concurrently
    parallel_service = make_service(runtime_env, max_workers=2, db_path=runtime_env / "agent" / "parallel.db")
    a = parallel_service.submit({"source": "fake://slow"})["job"]["job_id"]
    b = parallel_service.submit({"source": "fake://slow"})["job"]["job_id"]
    deadline = time.monotonic() + 30
    while time.monotonic() < deadline:
        statuses = [parallel_service.get_job(a)["job"]["status"], parallel_service.get_job(b)["job"]["status"]]
        if statuses == ["running", "running"]:
            break
        time.sleep(0.05)
    assert statuses == ["running", "running"]
    assert parallel_service.list_jobs()["stats"]["running"] == 2
    parallel_service.cancel(a)
    parallel_service.cancel(b)
    assert parallel_service.get_job(a)["job"]["status"] == "cancelled"
    assert parallel_service.get_job(b)["job"]["status"] == "cancelled"


def test_cancel_queued_running_idempotent_and_terminal(runtime_env: Path) -> None:
    service = make_service(runtime_env, max_workers=1)
    slow_id = service.submit({"source": "fake://slow"})["job"]["job_id"]
    deadline = time.monotonic() + 30
    while time.monotonic() < deadline:
        record = service.store.get_job(slow_id)
        if record is not None and record.status == "running" and record.worker_pid and record.worker_pid > 0:
            break
        time.sleep(0.05)
    record = service.store.get_job(slow_id)
    assert record.status == "running" and record.worker_pid and record.worker_pid > 0
    worker_pid = record.worker_pid

    queued_id = service.submit({"source": "fake://slow"})["job"]["job_id"]
    queued_view = service.get_job(queued_id)["job"]
    assert queued_view["status"] == "queued"
    queued_cancel = service.cancel(queued_id)
    assert queued_cancel["changed"] is True
    assert queued_cancel["job"]["status"] == "cancelled"
    assert queued_cancel["job"]["stage"] == "cancelled"
    assert queued_cancel["job"]["finished_at"].endswith("Z")
    assert service.cancel(queued_id)["changed"] is False

    running_cancel = service.cancel(slow_id)
    assert running_cancel["changed"] is True
    assert running_cancel["job"]["status"] == "cancelled"
    assert running_cancel["job"]["error"] is None
    assert running_cancel["job"]["cancel_requested"] is True
    stages = [event["stage"] for event in service.events(slow_id, limit=500)["events"]]
    assert "cancel_requested" in stages and "cancelled" in stages
    assert "cancel_requested" not in [event["stage"] for event in service.events(queued_id, limit=500)["events"]]
    deadline = time.monotonic() + 10
    while time.monotonic() < deadline and process_exists(worker_pid):
        time.sleep(0.05)
    assert process_exists(worker_pid) is False, "worker process tree must be terminated on cancel"
    assert service.store.get_job(slow_id).worker_pid is None
    again = service.cancel(slow_id)
    assert again["changed"] is False and again["job"]["status"] == "cancelled"

    ok_id = service.submit({"source": "fake://ok"})["job"]["job_id"]
    assert wait_terminal(service, ok_id)["job"]["status"] == "completed"
    with pytest.raises(AgentError) as exc_info:
        service.cancel(ok_id)
    assert exc_info.value.code == "job_not_cancellable" and exc_info.value.exit_code == 4
    failed_id = service.submit({"source": "fake://fail"})["job"]["job_id"]
    assert wait_terminal(service, failed_id)["job"]["status"] == "failed"
    with pytest.raises(AgentError) as exc_info:
        service.cancel(failed_id)
    assert exc_info.value.code == "job_not_cancellable"


def test_global_lock_conflict_maps_to_structured_data_dir_busy(runtime_env: Path) -> None:
    service = make_service(runtime_env)
    job_id = service.submit({"source": "fake://lock"})["job"]["job_id"]
    finished = wait_terminal(service, job_id)["job"]
    assert finished["status"] == "failed"
    error = finished["error"]
    assert error["code"] == "data_dir_busy"
    assert error["retryable"] is True
    assert error["stage"] == "prepare"
    assert isinstance(error["details"]["holder_pid"], int) and error["details"]["holder_pid"] > 0
    assert set(error["details"]) == {"holder_pid", "holder_source", "holder_started_at"}
    assert error["details"]["holder_source"] == "fake://other"
    assert error["details"]["holder_started_at"]
    assert finished["result_available"] is False
    with pytest.raises(AgentError) as exc_info:
        service.result(job_id)
    assert exc_info.value.code == "job_not_completed"
    assert exc_info.value.details == {"status": "failed"}


# --------------------------------------------------------------------------- recovery
def test_recover_marks_interrupted_running_job_and_resume_succeeds(runtime_env: Path) -> None:
    service = make_service(runtime_env)
    done_id = service.submit({"source": "fake://ok"})["job"]["job_id"]
    assert wait_terminal(service, done_id)["job"]["status"] == "completed"
    done_record = service.store.get_job(done_id)
    assert done_record.workdir and done_record.result_path
    checkpoint_before = (Path(done_record.workdir) / "artifacts" / "run_state.json").read_text(encoding="utf-8")

    insert_job_row(
        service.db_path,
        job_id="job_stale_running",
        status="running",
        stage="summarize",
        request=dict(done_record.request),
        progress=55,
        worker_pid=99999999,
        heartbeat_at="2020-01-01T00:00:00.000Z",
        started_at="2020-01-01T00:00:00.000Z",
        workdir=done_record.workdir,
        title=done_record.title,
        platform=done_record.platform,
    )
    # a fresh manager (simulating process restart) lazily recovers the stale row
    rebuilt = make_service(runtime_env)
    view = rebuilt.get_job("job_stale_running")["job"]
    assert view["status"] == "failed"
    assert view["error"]["code"] == "interrupted_after_restart"
    assert view["error"]["retryable"] is True
    assert view["error"]["stage"] == "summarize"
    assert view["workdir"] == done_record.workdir
    assert Path(done_record.workdir, "artifacts", "run_state.json").read_text(encoding="utf-8") == checkpoint_before
    interrupted = [event for event in rebuilt.events("job_stale_running", limit=500)["events"] if event["stage"] == "interrupted"]
    assert len(interrupted) == 1
    assert interrupted[0]["data"]["code"] == "interrupted_after_restart"

    resumed = rebuilt.resume("job_stale_running")
    assert resumed["created"] is True
    assert resumed["parent_job_id"] == "job_stale_running"
    new_job = resumed["job"]
    assert new_job["relation"] == {
        "kind": "resume",
        "parent_job_id": "job_stale_running",
        "resume_stage": new_job["relation"]["resume_stage"],
    }
    new_record = rebuilt.store.get_job(new_job["job_id"])
    assert new_record.request["resume_workdir"] == str(Path(done_record.workdir).resolve())
    assert new_record.request["resume_stage"] == new_job["relation"]["resume_stage"]
    finished = wait_terminal(rebuilt, new_job["job_id"])["job"]
    assert finished["status"] == "completed"

    # a live process with a fresh heartbeat stays running (not misclassified)
    insert_job_row(
        service.db_path,
        job_id="job_alive_running",
        status="running",
        stage="transcription",
        request=dict(done_record.request),
        progress=40,
        worker_pid=os.getpid(),
        heartbeat_at=now_iso(),
        started_at=now_iso(),
        workdir=done_record.workdir,
    )
    report = rebuilt.recover()
    assert "job_alive_running" in report["alive"]
    alive_view = rebuilt.get_job("job_alive_running")["job"]
    assert alive_view["status"] == "running"

    # an alive worker without a recorded heartbeat yet is not misclassified either
    insert_job_row(
        service.db_path,
        job_id="job_alive_no_heartbeat",
        status="running",
        stage="preparing",
        request=dict(done_record.request),
        progress=15,
        worker_pid=os.getpid(),
        heartbeat_at=None,
        started_at=now_iso(),
        workdir=done_record.workdir,
    )
    rebuilt.recover()
    assert rebuilt.get_job("job_alive_no_heartbeat")["job"]["status"] == "running"

    # an alive pid with an expired heartbeat is still considered dead (second criterion)
    insert_job_row(
        service.db_path,
        job_id="job_expired_heartbeat",
        status="running",
        stage="render",
        request=dict(done_record.request),
        progress=85,
        worker_pid=os.getpid(),
        heartbeat_at="2020-01-01T00:00:00.000Z",
        started_at="2020-01-01T00:00:00.000Z",
        workdir=done_record.workdir,
    )
    rebuilt.recover()
    assert rebuilt.get_job("job_expired_heartbeat")["job"]["status"] == "failed"
    assert rebuilt.get_job("job_expired_heartbeat")["job"]["error"]["code"] == "interrupted_after_restart"


def test_recover_redispatches_dead_queued_and_cancels_queued_with_flag(runtime_env: Path) -> None:
    service = make_service(runtime_env)
    service.store.initialize()
    insert_job_row(
        service.db_path,
        job_id="job_queued_dead",
        status="queued",
        request={"source": "fake://ok"},
        worker_pid=99999999,
        heartbeat_at="2020-01-01T00:00:00.000Z",
    )
    insert_job_row(
        service.db_path,
        job_id="job_queued_cancel",
        status="queued",
        request={"source": "fake://slow"},
        cancel_requested=1,
    )
    insert_job_row(
        service.db_path,
        job_id="job_queued_null",
        status="queued",
        request={"source": "fake://ok"},
        worker_pid=None,
        heartbeat_at=None,
    )
    report = service.recover()
    assert "job_queued_dead" in report["redispatched"]
    assert "job_queued_null" in report["redispatched"]
    assert "job_queued_cancel" in report["cancelled"]
    cancelled_view = service.get_job("job_queued_cancel")["job"]
    assert cancelled_view["status"] == "cancelled"
    assert cancelled_view["finished_at"].endswith("Z")
    assert "cancelled" in [event["stage"] for event in service.events("job_queued_cancel")["events"]]
    stages = [event["stage"] for event in service.events("job_queued_dead")["events"]]
    assert "dispatch_retry" in stages
    finished = wait_terminal(service, "job_queued_dead", timeout_s=40)["job"]
    assert finished["status"] == "completed"
    finished_null = wait_terminal(service, "job_queued_null", timeout_s=40)["job"]
    assert finished_null["status"] == "completed"
    # recover is idempotent
    second = service.recover()
    assert second["interrupted"] == [] and second["redispatched"] == []


def test_recover_spawn_failure_marks_failed(runtime_env: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    service = make_service(runtime_env)
    service.store.initialize()
    insert_job_row(
        service.db_path,
        job_id="job_spawn_fail",
        status="queued",
        request={"source": "fake://ok"},
        worker_pid=None,
        heartbeat_at=None,
    )

    def boom(**_kwargs: Any) -> int:
        raise OSError("spawn refused")

    monkeypatch.setattr("app.agent.service.spawn_worker", boom)
    report = service.recover()
    assert "job_spawn_fail" in report["spawn_failed"]
    view = service.get_job("job_spawn_fail")["job"]
    assert view["status"] == "failed"
    assert view["error"]["code"] == "worker_spawn_failed"
    assert view["error"]["retryable"] is True
    stages = [event["stage"] for event in service.events("job_spawn_fail")["events"]]
    assert "dispatch_failed" in stages and "failed" in stages


# --------------------------------------------------------------------------- resume / retry
def test_resume_retry_relations_validation_and_parent_immutable(runtime_env: Path) -> None:
    service = make_service(runtime_env)
    parent_id = service.submit({"source": "fake://ok", "project_name": "Parent Project"})["job"]["job_id"]
    assert wait_terminal(service, parent_id)["job"]["status"] == "completed"
    parent_before = service.get_job(parent_id)["job"]
    parent_record = service.store.get_job(parent_id)

    resumed = service.resume(parent_id, stage="summarize")
    assert resumed["created"] is True and resumed["parent_job_id"] == parent_id
    child = resumed["job"]
    assert child["parent_job_id"] == parent_id
    assert child["relation"] == {"kind": "resume", "parent_job_id": parent_id, "resume_stage": "summarize"}
    child_record = service.store.get_job(child["job_id"])
    assert child_record.request["resume_workdir"] == str(Path(parent_record.workdir).resolve())
    assert child_record.request["resume_stage"] == "summarize"
    assert child_record.request["source"] == "fake://ok"
    child_done = wait_terminal(service, child["job_id"])["job"]
    assert child_done["status"] == "completed"

    retried = service.retry(parent_id)
    assert retried["created"] is True and retried["parent_job_id"] == parent_id
    retry_job = retried["job"]
    assert retry_job["relation"] == {"kind": "retry", "parent_job_id": parent_id}
    retry_record = service.store.get_job(retry_job["job_id"])
    assert "resume_workdir" not in retry_record.request and "resume_stage" not in retry_record.request
    assert retry_record.request["source"] == "fake://ok"
    assert wait_terminal(service, retry_job["job_id"])["job"]["status"] == "completed"

    assert service.get_job(parent_id)["job"] == parent_before

    # idempotent resume/retry return the same child
    again = service.resume(parent_id, stage="summarize", idempotency_key="resume-key")
    again_same = service.resume(parent_id, stage="summarize", idempotency_key="resume-key")
    assert again["created"] is True and again_same["created"] is False
    assert again_same["job"]["job_id"] == again["job"]["job_id"]
    with pytest.raises(AgentError) as exc_info:
        service.retry(parent_id, idempotency_key="resume-key")
    assert exc_info.value.code == "idempotency_conflict"
    assert exc_info.value.details["existing_job_id"] == again["job"]["job_id"]
    wait_terminal(service, again["job"]["job_id"])

    with pytest.raises(AgentError) as bad_stage:
        service.resume(parent_id, stage="download")  # type: ignore[arg-type]
    assert bad_stage.value.code == "invalid_argument"

    # failed job with checkpoint: unavailable stage carries available list
    failed_id = service.submit({"source": "fake://fail"})["job"]["job_id"]
    failed = wait_terminal(service, failed_id)["job"]
    assert failed["status"] == "failed"
    assert failed["workdir"] and Path(failed["workdir"]).is_dir()
    assert failed["resume"]["available"] is True
    assert "summarize" in failed["resume"]["stages"]
    assert "artifacts" not in failed["resume"]["stages"]
    with pytest.raises(AgentError) as unavailable:
        service.resume(failed_id, stage="artifacts")
    assert unavailable.value.code == "stage_unavailable"
    assert unavailable.value.exit_code == 4
    assert unavailable.value.details["available_stages"] == failed["resume"]["stages"]
    assert unavailable.value.details["suggested_stage"] == "summarize"
    suggested = service.resume(failed_id)
    assert suggested["created"] is True
    assert suggested["job"]["relation"]["resume_stage"] == "summarize"
    suggested_record = service.store.get_job(suggested["job"]["job_id"])
    assert suggested_record.request["resume_workdir"] == str(Path(failed["workdir"]).resolve())
    assert suggested_record.request["resume_stage"] == "summarize"
    # fake://fail keeps failing by design, but the resumed run starts from the parent workdir
    resumed_view = wait_terminal(service, suggested["job"]["job_id"])["job"]
    assert resumed_view["status"] == "failed"
    assert resumed_view["workdir"] == str(Path(failed["workdir"]).resolve())
    resumed_stages = [event["stage"] for event in service.events(suggested["job"]["job_id"])["events"]]
    assert "prepare" in resumed_stages

    # failed without workdir -> workdir_missing
    lock_id = service.submit({"source": "fake://lock"})["job"]["job_id"]
    lock_failed = wait_terminal(service, lock_id)["job"]
    assert lock_failed["status"] == "failed" and lock_failed["workdir"] is None
    with pytest.raises(AgentError) as missing:
        service.resume(lock_id)
    assert missing.value.code == "workdir_missing" and missing.value.exit_code == 4

    # non-terminal parent -> job_not_terminal for both resume and retry
    slow_id = service.submit({"source": "fake://slow"})["job"]["job_id"]
    deadline = time.monotonic() + 30
    while time.monotonic() < deadline and service.get_job(slow_id)["job"]["status"] != "running":
        time.sleep(0.05)
    assert service.get_job(slow_id)["job"]["status"] == "running"
    for call in (lambda: service.resume(slow_id), lambda: service.retry(slow_id)):
        with pytest.raises(AgentError) as not_terminal:
            call()
        assert not_terminal.value.code == "job_not_terminal"
        assert not_terminal.value.exit_code == 4
    service.cancel(slow_id)


# --------------------------------------------------------------------------- artifacts
def test_artifact_listing_reading_boundaries_and_export(runtime_env: Path, tmp_path: Path) -> None:
    service = make_service(runtime_env)
    job_id = service.submit({"source": "fake://ok"})["job"]["job_id"]
    assert wait_terminal(service, job_id)["job"]["status"] == "completed"

    listing = service.artifacts(job_id)
    assert listing["job_id"] == job_id and listing["workdir"]
    by_name = {item["name"]: item for item in listing["artifacts"]}
    for name in (
        "quickread_markdown",
        "transcript_text",
        "transcript_segments_json",
        "summary_markdown",
        "summary_json",
        "metadata_json",
        "checkpoint_json",
        "calibrated_cn_markdown",
        "calibrated_en_markdown",
        "vector_document_json",
        "vector_chunks_jsonl",
        "vector_manifest_json",
        "thumbnail_png",
    ):
        assert name in by_name, name
        assert by_name[name]["exists"] is True
        assert by_name[name]["kind"] == "file"
        assert by_name[name]["bytes"] and by_name[name]["bytes"] > 0
        assert Path(by_name[name]["path"]).is_file()
    assert by_name["summary_json"]["media_type"] == "application/json"
    assert by_name["summary_json"]["text"] is True
    assert by_name["thumbnail_png"]["media_type"] == "image/png"
    assert by_name["thumbnail_png"]["text"] is False
    assert by_name["artifacts_dir"]["kind"] == "dir" and by_name["artifacts_dir"]["text"] is False
    assert by_name["vector_source_dir"]["kind"] == "dir"
    assert by_name["quickread_markdown"]["relative_path"].replace("\\", "/") == "artifacts/quickread.md"

    inline = service.read_artifact(job_id, "summary_json", max_bytes=65536)
    assert inline["job_id"] == job_id and inline["name"] == "summary_json"
    assert inline["encoding"] == "utf-8" and inline["truncated"] is False
    assert inline["bytes"] == len(inline["content"].encode("utf-8"))
    payload = json.loads(inline["content"])
    assert payload["provider"] == "fake-provider" and "degradation" in payload
    clipped = service.read_artifact(job_id, "summary_json", max_bytes=20)
    assert clipped["truncated"] is True and len(clipped["content"].encode("utf-8")) <= 20
    assert clipped["bytes"] == inline["bytes"]

    with pytest.raises(AgentError) as outside:
        service.read_artifact(job_id, "../x")
    assert outside.value.code == "artifact_outside_workdir" and outside.value.exit_code == 2
    for bad in ("/abs/path", "sub/dir", "..", "C:\\Windows\\win.ini"):
        with pytest.raises(AgentError) as exc_info:
            service.read_artifact(job_id, bad)
        assert exc_info.value.code == "artifact_outside_workdir", bad
    with pytest.raises(AgentError) as not_found:
        service.read_artifact(job_id, "missing_name")
    assert not_found.value.code == "artifact_not_found" and not_found.value.exit_code == 3
    assert "summary_json" in not_found.value.details["available"]
    with pytest.raises(AgentError) as not_file:
        service.read_artifact(job_id, "artifacts_dir")
    assert not_file.value.code == "artifact_not_file" and not_file.value.exit_code == 2
    with pytest.raises(AgentError) as not_text:
        service.read_artifact(job_id, "thumbnail_png")
    assert not_text.value.code == "artifact_not_text" and not_text.value.exit_code == 2
    with pytest.raises(AgentError) as max_err:
        service.read_artifact(job_id, "summary_json", max_bytes=0)
    assert max_err.value.code == "invalid_argument"
    with pytest.raises(AgentError) as max_err2:
        service.read_artifact(job_id, "summary_json", max_bytes=1048577)
    assert max_err2.value.code == "invalid_argument"

    # export: copy, refuse overwrite, overwrite explicitly
    destination = tmp_path / "exports" / "quickread.md"
    exported = service.export_artifact(job_id, "quickread_markdown", destination)
    assert destination.is_file()
    assert exported["saved_to"] == str(destination.resolve())
    assert exported["bytes"] == destination.stat().st_size
    destination.write_text("sentinel", encoding="utf-8")
    with pytest.raises(AgentError) as exists_err:
        service.export_artifact(job_id, "quickread_markdown", destination)
    assert exists_err.value.code == "artifact_exists" and exists_err.value.exit_code == 4
    assert exists_err.value.details["path"] == str(destination)
    assert destination.read_text(encoding="utf-8") == "sentinel"
    service.export_artifact(job_id, "quickread_markdown", destination, overwrite=True)
    assert destination.read_text(encoding="utf-8").startswith("# ")
    binary_out = tmp_path / "exports" / "thumb.png"
    service.export_artifact(job_id, "thumbnail_png", binary_out)
    assert binary_out.read_bytes() == Path(by_name["thumbnail_png"]["path"]).read_bytes()
    with pytest.raises(AgentError) as export_missing:
        service.export_artifact(job_id, "nope", tmp_path / "x.txt")
    assert export_missing.value.code == "artifact_not_found"
    with pytest.raises(AgentError) as export_dir:
        service.export_artifact(job_id, "artifacts_dir", tmp_path / "x.txt")
    assert export_dir.value.code == "artifact_not_file"

    # tamper the result manifest so an artifact points outside the workdir
    outside_file = tmp_path / "outside_secret.txt"
    outside_file.write_text("TOP-SECRET-OUTSIDE", encoding="utf-8")
    record = service.store.get_job(job_id)
    result_file = Path(record.result_path)
    payload_obj = json.loads(result_file.read_text(encoding="utf-8"))
    payload_obj["result"]["files"]["metadata_json"] = str(outside_file)
    payload_obj["result"]["artifacts"]["metadata_json"] = str(outside_file)
    result_file.write_text(json.dumps(payload_obj, ensure_ascii=False), encoding="utf-8")
    with pytest.raises(AgentError) as escaped:
        service.read_artifact(job_id, "metadata_json")
    assert escaped.value.code == "artifact_outside_workdir"
    with pytest.raises(AgentError) as escaped_export:
        service.export_artifact(job_id, "metadata_json", tmp_path / "leak.txt")
    assert escaped_export.value.code == "artifact_outside_workdir"
    assert not (tmp_path / "leak.txt").exists()


# --------------------------------------------------------------------------- projections
def test_projection_legacy_shapes_and_new_fields_passthrough(runtime_env: Path) -> None:
    service = make_service(runtime_env)
    job_id = service.submit({"source": "fake://ok"})["job"]["job_id"]
    assert wait_terminal(service, job_id)["job"]["status"] == "completed"

    # new-shape passthrough
    transcript = service.transcript(job_id, include_segments=True, offset=0, limit=1)
    assert transcript["job_id"] == job_id and transcript["status"] == "completed"
    assert transcript["timeline"]["status"] == "available"
    assert transcript["timeline"]["source"] == "whisper"
    assert transcript["timeline"]["legacy"] is False
    assert transcript["timeline"]["unit"] == "milliseconds"
    assert transcript["segments_total"] == 2
    assert len(transcript["segments"]) == 1
    assert transcript["next_segment_offset"] == 1
    second = service.transcript(job_id, include_segments=True, offset=1, limit=10)
    assert second["next_segment_offset"] is None and len(second["segments"]) == 1
    seg = second["segments"][0]
    assert set(seg) == {"index", "start_ms", "end_ms", "text", "source", "chunk_index", "confidence"}
    assert seg["index"] == 1 and seg["start_ms"] == 18000 and seg["end_ms"] == 42000
    no_segments = service.transcript(job_id, include_segments=False)
    assert no_segments["segments"] == [] and no_segments["segments_total"] == 2 and no_segments["next_segment_offset"] is None
    page = service.segments(job_id, offset=1, limit=1)
    assert page["total"] == 2 and len(page["segments"]) == 1 and page["next_offset"] is None

    # rewrite result.json as a legacy payload with a workdir that has no segments artifact
    record = service.store.get_job(job_id)
    legacy_workdir = runtime_env / "legacy_workdir"
    (legacy_workdir / "artifacts").mkdir(parents=True)
    legacy_result = {
        "schema_version": "1",
        "ok": True,
        "result": {
            "source": {"raw_source": "https://example.com/v", "platform": "generic", "title": "Legacy"},
            "transcript": {"acquisition_method": "Old Method", "text": "legacy transcript text"},
            "summary": {
                "title": "Legacy",
                "overview": "old overview",
                "core_points": ["a"],
                "controversies": [],
                "action_suggestions": [],
                "playful_comment": "",
                "provider": "rule-based fallback",
            },
            "calibration": None,
            "artifacts": {
                "workdir": str(legacy_workdir),
                "artifacts_dir": str(legacy_workdir / "artifacts"),
            },
            "files": {},
            "rendered": "# Legacy\n",
            "diagnostics": [],
            "failure_chain": [],
            "error_summary": {"has_issues": False, "headline": "", "items": []},
        },
    }
    result_file = Path(record.result_path)
    result_file.write_text(json.dumps(legacy_result, ensure_ascii=False), encoding="utf-8")

    legacy_transcript = service.transcript(job_id, include_segments=True)
    timeline = legacy_transcript["timeline"]
    assert timeline["status"] == "unavailable"
    assert timeline["source"] == "none"
    assert timeline["reason"] == "legacy_payload"
    assert timeline["legacy"] is True
    assert timeline["segment_count"] == 0
    assert timeline["covered_ms"] is None
    assert legacy_transcript["text"] == "legacy transcript text"
    assert legacy_transcript["acquisition_method"] == "Old Method"
    legacy_segments = service.segments(job_id)
    assert legacy_segments["segments"] == [] and legacy_segments["total"] == 0
    assert legacy_segments["next_offset"] is None

    legacy_summary = service.summary(job_id)
    degradation = legacy_summary["summary"]["degradation"]
    assert degradation["legacy"] is True
    assert degradation["degraded"] is True
    assert degradation["provider_fallback"] is True
    assert degradation["strategy"] == "rule_based_fallback"
    assert degradation["truncated"] is None
    assert degradation["coverage"] == {
        "complete": None,
        "chunks_total": None,
        "chunks_used": None,
        "input_chars": None,
        "covered_chars": None,
    }
    assert degradation["reasons"][0]["code"] == "legacy_payload"
    assert legacy_summary["calibration"] is None
    assert legacy_summary["summary"]["provider"] == "rule-based fallback"

    legacy_result_view = service.result(job_id)["result"]
    assert legacy_result_view["degradation"]["legacy"] is True
    assert legacy_result_view["degradation"]["summary"] == degradation
    assert legacy_result_view["degradation"]["calibration"] is None
    assert legacy_result_view["summary"]["degradation"]["degraded"] is True
    job_view = service.get_job(job_id)["job"]
    assert job_view["degraded"] is True

    # non-fallback legacy provider -> synthesized unknown/not degraded, still legacy
    legacy_result["result"]["summary"]["provider"] = "some-old-provider"
    result_file.write_text(json.dumps(legacy_result, ensure_ascii=False), encoding="utf-8")
    other = service.summary(job_id)["summary"]["degradation"]
    assert other["legacy"] is True and other["degraded"] is False
    assert other["provider_fallback"] is False and other["strategy"] == "unknown"
    assert service.get_job(job_id)["job"]["degraded"] is False

    # segments present but timeline missing -> synthesized available timeline
    legacy_result["result"]["transcript"]["segments"] = [
        {"start_ms": 1000, "end_ms": 2000, "text": "a", "source": "whisper"},
        {"start_ms": 1500, "end_ms": 3500, "text": "b", "source": "whisper"},
    ]
    result_file.write_text(json.dumps(legacy_result, ensure_ascii=False), encoding="utf-8")
    synth = service.transcript(job_id, include_segments=True)
    assert synth["timeline"]["status"] == "available"
    assert synth["timeline"]["legacy"] is True
    assert synth["timeline"]["source"] == "whisper"
    assert synth["timeline"]["segment_count"] == 2
    assert synth["timeline"]["covered_ms"] == 2500
    assert [seg["index"] for seg in synth["segments"]] == [0, 1]
    assert synth["segments"][0]["chunk_index"] is None and synth["segments"][0]["confidence"] is None
    assert synth["segments"][1]["end_ms"] == 3500


def test_transcript_projection_falls_back_to_segments_artifact(runtime_env: Path) -> None:
    service = make_service(runtime_env)
    job_id = service.submit({"source": "fake://ok"})["job"]["job_id"]
    assert wait_terminal(service, job_id)["job"]["status"] == "completed"
    record = service.store.get_job(job_id)
    result_file = Path(record.result_path)
    payload = json.loads(result_file.read_text(encoding="utf-8"))
    payload["result"]["transcript"].pop("timeline", None)
    payload["result"]["transcript"].pop("segments", None)
    result_file.write_text(json.dumps(payload, ensure_ascii=False), encoding="utf-8")
    transcript = service.transcript(job_id, include_segments=True)
    assert transcript["timeline"]["status"] == "available"
    assert transcript["timeline"]["source"] == "whisper"
    assert transcript["segments_total"] == 2
    assert transcript["segments"][0]["start_ms"] == 0
    assert transcript["segments"][1]["end_ms"] == 42000


def test_result_unavailable_when_result_file_missing_or_corrupt(runtime_env: Path) -> None:
    service = make_service(runtime_env)
    job_id = service.submit({"source": "fake://ok"})["job"]["job_id"]
    assert wait_terminal(service, job_id)["job"]["status"] == "completed"
    record = service.store.get_job(job_id)
    result_file = Path(record.result_path)
    result_file.write_text("{not json", encoding="utf-8")
    for method in (service.result, service.transcript, service.summary, service.segments, service.artifacts):
        with pytest.raises(AgentError) as exc_info:
            method(job_id)
        assert exc_info.value.code == "result_unavailable"
        assert exc_info.value.exit_code == 4
        assert exc_info.value.details["reason"] == "invalid_json"
    result_file.unlink()
    with pytest.raises(AgentError) as missing:
        service.result(job_id)
    assert missing.value.code == "result_unavailable"
    assert missing.value.details["reason"] == "result_file_missing"
    assert service.get_job(job_id)["job"]["result_available"] is False


def test_list_jobs_pagination_filter_and_wait_events(runtime_env: Path) -> None:
    service = make_service(runtime_env)
    service.store.initialize()
    stamps = [
        ("job_l1", "completed", "2026-12-23T10:00:00.000Z"),
        ("job_l2", "failed", "2026-12-23T10:00:01.000Z"),
        ("job_l3", "completed", "2026-12-23T10:00:02.000Z"),
        ("job_l4", "completed", "2026-12-23T10:00:03.000Z"),
        ("job_l5", "failed", "2026-12-23T10:00:04.000Z"),
    ]
    for job_id, status, stamp in stamps:
        insert_job_row(service.db_path, job_id=job_id, status=status, created_at=stamp, finished_at=stamp)
    page1 = service.list_jobs(limit=2)
    assert [job["job_id"] for job in page1["jobs"]] == ["job_l5", "job_l4"]
    assert page1["next_cursor"]
    assert page1["stats"] == {"queued": 0, "running": 0, "completed": 3, "failed": 2, "cancelled": 0}
    page2 = service.list_jobs(limit=2, cursor=page1["next_cursor"])
    assert [job["job_id"] for job in page2["jobs"]] == ["job_l3", "job_l2"]
    page3 = service.list_jobs(limit=2, cursor=page2["next_cursor"])
    assert [job["job_id"] for job in page3["jobs"]] == ["job_l1"]
    assert page3["next_cursor"] is None
    failed = service.list_jobs(status="failed", limit=10)
    assert [job["job_id"] for job in failed["jobs"]] == ["job_l5", "job_l2"]
    assert failed["next_cursor"] is None
    with pytest.raises(AgentError) as bad_cursor:
        service.list_jobs(cursor="!!!not-base64!!!")
    assert bad_cursor.value.code == "invalid_argument"
    with pytest.raises(AgentError):
        service.list_jobs(limit=101)

    slow_id = service.submit({"source": "fake://slow"})["job"]["job_id"]
    waited = service.wait(slow_id, timeout_s=0.3)
    assert waited["timed_out"] is True
    assert waited["waited_ms"] >= 250
    assert waited["job"]["status"] in {"queued", "running"}
    deadline = time.monotonic() + 30
    while time.monotonic() < deadline and service.get_job(slow_id)["job"]["status"] != "running":
        time.sleep(0.05)
    deadline = time.monotonic() + 20
    while time.monotonic() < deadline and len(service.events(slow_id, limit=500)["events"]) < 4:
        time.sleep(0.05)
    first = service.events(slow_id, after_seq=0, limit=2)
    assert len(first["events"]) == 2
    assert first["events"][0]["seq"] < first["events"][1]["seq"]
    assert first["next_after_seq"] == first["events"][-1]["seq"]
    second = service.events(slow_id, after_seq=first["events"][-1]["seq"], limit=50)
    assert second["events"] and all(event["seq"] > first["events"][-1]["seq"] for event in second["events"])
    assert second["next_after_seq"] is None
    assert service.events(slow_id, after_seq=10**9, limit=10) == {"events": [], "next_after_seq": None}
    with pytest.raises(AgentError):
        service.events(slow_id, after_seq=-1)
    with pytest.raises(AgentError):
        service.events(slow_id, limit=0)
    with pytest.raises(AgentError):
        service.wait(slow_id, timeout_s=-1)
    service.cancel(slow_id)


def test_doctor_does_not_create_database_and_reports_fixed_checks(runtime_env: Path) -> None:
    service = make_service(runtime_env)
    payload = service.doctor()
    assert service.db_path.exists() is False
    assert service.store.exists() is False
    assert payload["contract_version"] == "1"
    assert payload["schema_version"] == 1
    assert payload["ready"] is True
    check_ids = [check["id"] for check in payload["checks"]]
    assert check_ids == [
        "python",
        "ffmpeg",
        "opencv",
        "faster_whisper",
        "ctranslate2",
        "funasr",
        "modelscope",
        "torch",
        "torchaudio",
        "yt_dlp",
        "node",
        "browser",
        "bilibili_helper",
        "douyin_helper",
        "summary_configs",
        "vision_configs",
        "transcription_presets",
        "db_readable",
        "db_integrity",
        "db_schema",
    ]
    required_ids = [check["id"] for check in payload["checks"] if check["required"]]
    assert required_ids == ["python", "db_readable", "db_integrity", "db_schema"]
    # missing DB is a legitimate state: readable/integrity/schema checks pass and nothing is created
    checks_by_id = {check["id"]: check for check in payload["checks"]}
    assert checks_by_id["db_readable"]["ok"] is True
    assert checks_by_id["db_integrity"]["ok"] is True
    assert checks_by_id["db_schema"]["ok"] is True
    assert payload["runtime"]["db_state"] == "missing"
    assert payload["runtime"]["db_readable"] is True
    assert payload["runtime"]["db_integrity"] == "missing"
    assert payload["runtime"]["db_schema"]["state"] == "missing"
    assert payload["runtime"]["db_schema"]["compatible"] is True
    assert all(isinstance(check["ok"], bool) for check in payload["checks"])
    assert payload["queue"] == {"queued": 0, "running": 0, "completed": 0, "failed": 0, "cancelled": 0}
    assert payload["runtime"]["db_exists"] is False
    assert payload["runtime"]["max_workers"] == 1
    assert payload["runtime"]["runner"] == {
        "module": "app.agent.testing",
        "callable": "fake_run_quickread",
    }
    assert payload["inputs"]["local_file"] is True
    assert set(payload["inputs"]) == {"local_file", "bilibili", "douyin", "youtube", "generic"}
    assert payload["backends"]["output_formats"] == ["transcript", "summary", "both"]
    assert payload["backends"]["resume_stages"] == [
        "transcription",
        "summarize",
        "calibrate",
        "render",
        "artifacts",
    ]
    assert "large-v3-turbo" in payload["backends"]["transcription_models"]
    assert isinstance(payload["backends"]["summary"]["providers_configured"], bool)
    assert set(payload["secrets_present"]) == {
        "SILICONFLOW_API_KEY",
        "DASHSCOPE_API_KEY",
        "VIVID_VISION_API_KEY",
        "VIVID_BILI_COOKIE",
        "BILI_SESSDATA",
    }
    assert all(isinstance(value, bool) for value in payload["secrets_present"].values())
    # once a DB exists, doctor reports queue counts read-only
    job_id = service.submit({"source": "fake://ok"})["job"]["job_id"]
    finished = wait_terminal(service, job_id)["job"]
    payload2 = service.doctor()
    assert payload2["runtime"]["db_exists"] is True
    assert payload2["queue"]["completed"] == 1
    assert payload2["queue"]["queued"] == 0
    assert finished["status"] == "completed"


# --------------------------------------------------------------------------- UTF-8 safe truncation (t11)
def test_read_artifact_truncates_on_utf8_character_boundary_for_multibyte_text(runtime_env: Path) -> None:
    service = make_service(runtime_env)
    job_id = service.submit({"source": "fake://ok", "project_name": "中文项目标题"})["job"]["job_id"]
    finished = wait_terminal(service, job_id)["job"]
    assert finished["status"] == "completed"
    workdir = Path(finished["workdir"])
    raw = (workdir / "artifacts" / "summary.json").read_bytes()
    size = len(raw)
    decoded = raw.decode("utf-8")
    assert size > 40 and any(byte >= 0x80 for byte in raw)
    mid_char_positions = [n for n in range(1, size) if (raw[n] & 0xC0) == 0x80]
    assert mid_char_positions, "fixture summary_json must contain multi-byte UTF-8 characters"
    # At least one of these byte budgets used to raise UnicodeDecodeError (the old bug).
    with pytest.raises(UnicodeDecodeError):
        raw[: mid_char_positions[0]].decode("utf-8")

    probes = sorted(set(list(range(1, min(size, 80) + 1)) + [size - 1, size, size + 1, size + 100]))
    trimmed_count = 0
    for budget in probes:
        result = service.read_artifact(job_id, "summary_json", max_bytes=budget)
        encoded = result["content"].encode("utf-8")
        assert result["job_id"] == job_id and result["name"] == "summary_json"
        assert result["encoding"] == "utf-8"
        assert result["bytes"] == size, f"bytes must be the original file size for max_bytes={budget}"
        assert result["truncated"] is (size > budget), f"truncated mismatch for max_bytes={budget}"
        assert len(encoded) <= budget, f"content exceeded max_bytes={budget}"
        assert raw[: len(encoded)] == encoded, f"content is not a raw byte prefix for max_bytes={budget}"
        if budget >= size:
            assert result["content"] == decoded
        if budget < size and (raw[budget] & 0xC0) == 0x80:
            assert len(encoded) < budget, f"incomplete UTF-8 tail not trimmed for max_bytes={budget}"
            trimmed_count += 1
    assert trimmed_count > 0, "expected at least one probe to land inside a multi-byte character"
    # N == size returns the whole file, truncated=false
    full = service.read_artifact(job_id, "summary_json", max_bytes=size)
    assert full["truncated"] is False and full["content"] == decoded and full["bytes"] == size


def test_read_artifact_small_budget_below_first_character_returns_empty_prefix(runtime_env: Path) -> None:
    service = make_service(runtime_env)
    job_id = service.submit({"source": "fake://ok"})["job"]["job_id"]
    finished = wait_terminal(service, job_id)["job"]
    workdir = Path(finished["workdir"])
    raw = (workdir / "artifacts" / "transcript.txt").read_bytes()
    assert raw[:3] == "这".encode("utf-8"), "fixture transcript must start with a 3-byte Chinese character"
    size = len(raw)

    first = service.read_artifact(job_id, "transcript_text", max_bytes=1)
    assert first["content"] == ""
    assert first["truncated"] is True
    assert first["bytes"] == size
    assert first["encoding"] == "utf-8"

    second = service.read_artifact(job_id, "transcript_text", max_bytes=2)
    assert second["content"] == "" and second["truncated"] is True and second["bytes"] == size

    exact = service.read_artifact(job_id, "transcript_text", max_bytes=3)
    assert exact["content"] == "这" and exact["truncated"] is True and exact["bytes"] == size

    # 4 bytes ends after the lead byte of the next 3-byte character: trimmed back to just the first character
    trimmed = service.read_artifact(job_id, "transcript_text", max_bytes=4)
    assert trimmed["content"] == "这"
    assert len(trimmed["content"].encode("utf-8")) == 3 < 4
    assert trimmed["truncated"] is True and trimmed["bytes"] == size


def test_read_artifact_ascii_truncation_and_emoji_four_byte_boundaries(runtime_env: Path) -> None:
    service = make_service(runtime_env)
    job_id = service.submit({"source": "fake://ok"})["job"]["job_id"]
    finished = wait_terminal(service, job_id)["job"]
    workdir = Path(finished["workdir"])

    ascii_raw = (workdir / "artifacts" / "calibrated_en.md").read_bytes()
    assert all(byte < 0x80 for byte in ascii_raw)
    ascii_size = len(ascii_raw)
    for budget in (1, 2, 5, 10, ascii_size - 1, ascii_size, ascii_size + 5):
        result = service.read_artifact(job_id, "calibrated_en_markdown", max_bytes=budget)
        expected = ascii_raw[:budget].decode("utf-8")
        assert result["content"] == expected
        assert result["bytes"] == ascii_size
        assert result["truncated"] is (ascii_size > budget)
        assert len(result["content"].encode("utf-8")) <= budget

    # register extra text artifacts in the job manifest for 4-byte and invalid-UTF-8 cases
    record = service.store.get_job(job_id)
    result_file = Path(record.result_path)
    payload = json.loads(result_file.read_text(encoding="utf-8"))

    def register(name: str, filename: str, data: bytes) -> None:
        target = workdir / "artifacts" / filename
        target.write_bytes(data)
        payload["result"]["files"][name] = str(target)
        payload["result"]["artifacts"][name] = str(target)

    emoji = "A😀B".encode("utf-8")
    register("emoji_text", "emoji.txt", emoji)
    register("broken_utf8", "broken.txt", b"ok \xff bad")
    register("truncated_utf8", "truncated.txt", b"valid prefix \xe4\xb8")
    register("nul_text", "nul.txt", b"abc\x00def")
    result_file.write_text(json.dumps(payload, ensure_ascii=False), encoding="utf-8")

    expected_emoji = {1: "A", 2: "A", 3: "A", 4: "A", 5: "A😀", 6: "A😀B"}
    for budget, expected in expected_emoji.items():
        result = service.read_artifact(job_id, "emoji_text", max_bytes=budget)
        assert result["content"] == expected, budget
        assert result["bytes"] == len(emoji)
        assert result["truncated"] is (len(emoji) > budget)

    for bad_name in ("broken_utf8", "truncated_utf8", "nul_text"):
        for budget in (2, 6, 65536):
            with pytest.raises(AgentError) as exc_info:
                service.read_artifact(job_id, bad_name, max_bytes=budget)
            assert exc_info.value.code == "artifact_not_text", (bad_name, budget)
            assert exc_info.value.exit_code == 2
            assert exc_info.value.details == {"name": bad_name}


def test_read_artifact_invalid_utf8_beyond_prefix_is_not_masked(runtime_env: Path) -> None:
    service = make_service(runtime_env)
    job_id = service.submit({"source": "fake://ok"})["job"]["job_id"]
    finished = wait_terminal(service, job_id)["job"]
    workdir = Path(finished["workdir"])
    record = service.store.get_job(job_id)
    result_file = Path(record.result_path)
    payload = json.loads(result_file.read_text(encoding="utf-8"))
    target = workdir / "artifacts" / "late_corruption.md"
    # valid multi-byte Chinese prefix, then a corrupted byte far beyond any small budget
    target.write_bytes("合法中文前缀。".encode("utf-8") + b"tail \xff corruption")
    payload["result"]["files"]["late_corruption"] = str(target)
    payload["result"]["artifacts"]["late_corruption"] = str(target)
    result_file.write_text(json.dumps(payload, ensure_ascii=False), encoding="utf-8")

    # the first bytes decode cleanly on their own, yet the whole file is not valid text
    target.read_bytes()[:9].decode("utf-8")
    with pytest.raises(AgentError) as exc_info:
        service.read_artifact(job_id, "late_corruption", max_bytes=9)
    assert exc_info.value.code == "artifact_not_text"
    with pytest.raises(AgentError) as exc_info:
        service.read_artifact(job_id, "late_corruption", max_bytes=65536)
    assert exc_info.value.code == "artifact_not_text"
    # directory/binary/missing semantics are unchanged by the new validation
    with pytest.raises(AgentError) as not_file:
        service.read_artifact(job_id, "artifacts_dir")
    assert not_file.value.code == "artifact_not_file"
    with pytest.raises(AgentError) as not_text:
        service.read_artifact(job_id, "thumbnail_png")
    assert not_text.value.code == "artifact_not_text"
    with pytest.raises(AgentError) as missing:
        service.read_artifact(job_id, "never_registered")
    assert missing.value.code == "artifact_not_found"


# --------------------------------------------------------------------------- t43: DB health, forward schema, missing local source
def _check_map(payload: dict[str, Any]) -> dict[str, dict[str, Any]]:
    return {check["id"]: check for check in payload["checks"]}


def _sqlite_backup(src: Path, dst: Path) -> None:
    dst.parent.mkdir(parents=True, exist_ok=True)
    source = sqlite3.connect(str(src))
    try:
        target = sqlite3.connect(str(dst))
        try:
            source.backup(target)
        finally:
            target.close()
    finally:
        source.close()


def _make_corrupt_copy(runtime_env: Path, tmp_path: Path, kind: str) -> tuple[Path, bytes]:
    service = make_service(runtime_env)
    job_id = service.submit({"source": "fake://ok"})["job"]["job_id"]
    assert wait_terminal(service, job_id)["job"]["status"] == "completed"
    assert service.doctor()["queue"]["completed"] == 1
    copy_dir = tmp_path / f"corrupt-{kind}" / "data" / "agent"
    copy_db = copy_dir / "agent.db"
    _sqlite_backup(service.db_path, copy_db)
    raw = copy_db.read_bytes()
    assert raw.startswith(b"SQLite format 3\x00")
    if kind == "truncated":
        damaged = raw[: max(100, len(raw) // 3)]
    elif kind == "garbage_header":
        damaged = b"this is definitely not a sqlite database\n" * 64
    elif kind == "garbage_body":
        damaged = raw[:4096] + b"\x00\xff" * 4096 + raw[12288:]
    else:  # pragma: no cover - defensive
        raise AssertionError(kind)
    copy_db.write_bytes(damaged)
    return copy_db, damaged


@pytest.mark.parametrize("kind", ["truncated", "garbage_header", "garbage_body"])
def test_doctor_reports_corrupt_db_as_not_ready_with_explicit_queue_error_and_is_readonly(
    runtime_env: Path, tmp_path: Path, kind: str
) -> None:
    copy_db, damaged = _make_corrupt_copy(runtime_env, tmp_path, kind)
    before_files = sorted(p.name for p in copy_db.parent.iterdir())
    corrupt_service = make_service(tmp_path / f"corrupt-{kind}" / "data", db_path=copy_db)
    payload = corrupt_service.doctor()

    assert payload["ready"] is False
    assert payload["runtime"]["db_exists"] is True
    assert payload["runtime"]["db_state"] in {"corrupt", "unreadable"}
    assert payload["runtime"]["db_error"] is not None
    checks = _check_map(payload)
    assert checks["python"]["ok"] is True
    assert checks["db_readable"]["ok"] is False or checks["db_integrity"]["ok"] is False
    assert checks["db_schema"]["ok"] is False
    assert payload["runtime"]["db_readable"] is False or payload["runtime"]["db_integrity"] != "ok"
    assert payload["runtime"]["db_schema"]["compatible"] is False
    # the queue must not pretend to be an empty queue
    assert payload["queue"]["available"] is False
    for key in ("queued", "running", "completed", "failed", "cancelled"):
        assert key not in payload["queue"]
    error = payload["queue"]["error"]
    assert error["code"] == "runtime_error"
    assert error["retryable"] is False
    assert error["details"]["reason"] in {"database_corrupt", "database_unreadable"}
    assert payload["runtime"]["db_error"]["details"]["reason"] == error["details"]["reason"]
    # doctor is strictly read-only: bytes unchanged, no journal/wal/shm created, no new files
    assert sorted(p.name for p in copy_db.parent.iterdir()) == before_files
    assert copy_db.read_bytes() == damaged
    assert not list(copy_db.parent.glob("agent.db-*"))

    # the read-only queue probe raises a structured error instead of returning zeros
    with pytest.raises(AgentError) as queue_info:
        corrupt_service.store.queue_stats_readonly()
    assert queue_info.value.code == "runtime_error"
    assert queue_info.value.retryable is False
    assert queue_info.value.exit_code == 7
    assert queue_info.value.details["reason"] in {"database_corrupt", "database_unreadable", "database_error"}
    assert copy_db.read_bytes() == damaged
    # and list rejects the same database with a runtime error (consistent with doctor ready=false)
    with pytest.raises(AgentError) as list_info:
        corrupt_service.list_jobs()
    assert list_info.value.code == "runtime_error"
    assert list_info.value.exit_code == 7
    assert copy_db.read_bytes() == damaged


def test_missing_db_is_legitimate_zero_queue_and_never_created_by_doctor_or_readonly_probe(runtime_env: Path) -> None:
    service = make_service(runtime_env)
    assert service.db_path.exists() is False
    assert service.store.queue_stats_readonly() == {"queued": 0, "running": 0, "completed": 0, "failed": 0, "cancelled": 0}
    assert service.db_path.exists() is False
    payload = service.doctor()
    assert payload["ready"] is True
    assert payload["queue"] == {"queued": 0, "running": 0, "completed": 0, "failed": 0, "cancelled": 0}
    assert payload["runtime"]["db_state"] == "missing"
    assert payload["runtime"]["db_readable"] is True
    assert payload["runtime"]["db_integrity"] == "missing"
    assert payload["runtime"]["db_schema"]["compatible"] is True
    assert payload["runtime"]["db_schema"]["state"] == "missing"
    assert payload["runtime"]["db_error"] is None
    assert service.db_path.exists() is False
    assert not service.db_path.parent.exists()
    # include_queue=False keeps the legacy all-zero placeholder and performs no DB access
    no_queue = service.doctor(include_queue=False)
    assert no_queue["queue"] == {"queued": 0, "running": 0, "completed": 0, "failed": 0, "cancelled": 0}
    assert service.db_path.exists() is False


def test_healthy_db_doctor_reports_ok_probe_fields(runtime_env: Path) -> None:
    service = make_service(runtime_env)
    job_id = service.submit({"source": "fake://ok"})["job"]["job_id"]
    assert wait_terminal(service, job_id)["job"]["status"] == "completed"
    payload = service.doctor()
    assert payload["ready"] is True
    checks = _check_map(payload)
    assert checks["db_readable"]["ok"] is True and checks["db_integrity"]["ok"] is True and checks["db_schema"]["ok"] is True
    assert payload["runtime"]["db_state"] == "ok"
    assert payload["runtime"]["db_readable"] is True
    assert payload["runtime"]["db_integrity"] == "ok"
    assert payload["runtime"]["db_schema"] == {
        "supported_version": 1,
        "versions": [1],
        "max_version": 1,
        "compatible": True,
        "state": "ok",
    }
    assert payload["runtime"]["db_error"] is None
    assert payload["queue"] == {"queued": 0, "running": 0, "completed": 1, "failed": 0, "cancelled": 0}


def test_newer_schema_version_is_rejected_on_open_and_doctor_reports_incompatible(runtime_env: Path) -> None:
    service = make_service(runtime_env)
    service.store.initialize()
    with sqlite3.connect(str(service.db_path)) as conn:
        conn.execute("INSERT INTO schema_migrations(version, applied_at) VALUES (999, '2099-01-01T00:00:00Z')")
        conn.commit()

    # initialize on a fresh store refuses before writing anything
    with pytest.raises(AgentError) as init_info:
        make_service(runtime_env).store.initialize()
    err = init_info.value
    assert err.code == "runtime_error" and err.retryable is False and err.exit_code == 7
    assert err.details["reason"] == "schema_version_newer"
    assert err.details["database_schema_version"] == 999
    assert err.details["supported_schema_version"] == 1
    assert "schema_version_newer" in err.message

    fresh = make_service(runtime_env)
    # read, write and read-only count paths all reject the forward-incompatible DB
    calls = [
        lambda: fresh.store.initialize(),
        lambda: fresh.store.schema_versions(),
        lambda: fresh.store.queue_stats_readonly(),
        lambda: fresh.list_jobs(),
        lambda: fresh.submit({"source": "fake://ok"}),
        lambda: fresh.get_job("does-not-matter"),
        lambda: fresh.recover(),
    ]
    for call in calls:
        with pytest.raises(AgentError) as info:
            call()
        assert info.value.code == "runtime_error", info.value.details
        assert info.value.details["reason"] == "schema_version_newer"
        assert info.value.retryable is False
        assert info.value.exit_code == 7

    # nothing was inserted or migrated
    with sqlite3.connect(str(service.db_path)) as conn:
        versions = [row[0] for row in conn.execute("SELECT version FROM schema_migrations ORDER BY version")]
        jobs = conn.execute("SELECT COUNT(*) FROM jobs").fetchone()[0]
    assert versions == [1, 999] and jobs == 0

    # doctor reports the incompatibility explicitly and stays read-only
    before = service.db_path.read_bytes()
    doctor = fresh.doctor()
    assert doctor["ready"] is False
    checks = _check_map(doctor)
    assert checks["db_readable"]["ok"] is True and checks["db_integrity"]["ok"] is True
    assert checks["db_schema"]["ok"] is False
    assert checks["db_schema"]["detail"]["state"] == "newer"
    assert checks["db_schema"]["detail"]["max_version"] == 999
    assert checks["db_schema"]["detail"]["compatible"] is False
    assert doctor["runtime"]["db_state"] == "schema_newer"
    assert doctor["runtime"]["db_schema"] == {
        "supported_version": 1,
        "versions": [1, 999],
        "max_version": 999,
        "compatible": False,
        "state": "newer",
    }
    assert doctor["queue"]["available"] is False
    qerr = doctor["queue"]["error"]
    assert qerr["code"] == "runtime_error" and qerr["retryable"] is False
    assert qerr["details"]["reason"] == "schema_version_newer"
    assert "queued" not in doctor["queue"]
    assert service.db_path.read_bytes() == before
    with sqlite3.connect(str(service.db_path)) as conn:
        assert [row[0] for row in conn.execute("SELECT version FROM schema_migrations ORDER BY version")] == [1, 999]
        assert conn.execute("SELECT COUNT(*) FROM jobs").fetchone()[0] == 0


def test_unknown_sqlite_file_without_schema_tables_is_reported_schema_incompatible(runtime_env: Path, tmp_path: Path) -> None:
    db = tmp_path / "not-agent.db"
    with sqlite3.connect(str(db)) as conn:
        conn.execute("CREATE TABLE something_else (id INTEGER PRIMARY KEY)")
    service = make_service(tmp_path, db_path=db)
    payload = service.doctor()
    assert payload["ready"] is False
    assert payload["runtime"]["db_state"] == "schema_incompatible"
    assert payload["runtime"]["db_readable"] is True
    assert payload["runtime"]["db_integrity"] == "ok"
    assert payload["runtime"]["db_schema"]["compatible"] is False
    assert payload["runtime"]["db_schema"]["state"] == "incompatible"
    assert payload["queue"]["available"] is False
    assert payload["queue"]["error"]["details"]["reason"] == "schema_incompatible"
    with pytest.raises(AgentError) as info:
        service.store.queue_stats_readonly()
    assert info.value.code == "runtime_error"


def test_worker_exception_mapping_local_missing_file_is_source_not_found_not_retryable() -> None:
    missing = r"D:\\no_such_dir\\no_such_media_file.mp4"
    error = map_worker_exception(FileNotFoundError(f"Local file does not exist: {missing}. Check the path."), stage="acquire")
    assert error["code"] == "source_not_found"
    assert error["retryable"] is False
    assert "Local file does not exist" in error["message"]
    assert "Unsupported url scheme" not in error["message"]


def test_real_pipeline_worker_submit_missing_local_path_fails_as_source_not_found(runtime_env: Path, tmp_path: Path) -> None:
    # default runner = real orchestrator; a nonexistent Windows-style local path must fail at
    # detection/acquisition as source_not_found (no yt-dlp attempt, no retry).
    missing = tmp_path / "no_such_dir" / "no_such_media_file.mp4"
    service = make_service(runtime_env, runner="app.pipeline.orchestrator:run_quickread")
    job_id = service.submit({"source": str(missing)})["job"]["job_id"]
    job = wait_terminal(service, job_id, timeout_s=90.0)["job"]
    assert job["status"] == "failed"
    assert job["platform"] == "local"
    error = job["error"]
    assert error["code"] == "source_not_found"
    assert error["retryable"] is False
    assert "Local file does not exist" in error["message"]
    assert missing.name in error["message"]
    assert "existing local media file" in error["message"]
    assert "Unsupported url scheme" not in error["message"]
    assert error["details"].get("error_type") in {None, "FileNotFoundError"}
    # a forced --platform local takes the same non-retryable path
    forced = service.submit({"source": str(tmp_path / "another_missing" / "clip.mp4"), "forced_platform": "local"})
    forced_job = wait_terminal(service, forced["job"]["job_id"], timeout_s=90.0)["job"]
    assert forced_job["status"] == "failed"
    assert forced_job["error"]["code"] == "source_not_found"
    assert forced_job["error"]["retryable"] is False
