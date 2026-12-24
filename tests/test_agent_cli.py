from __future__ import annotations

import json
import os
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
FAKE_RUNNER = "app.agent.testing:fake_run_quickread"


def make_env(
    tmp_path: Path,
    *,
    data_dir: Path | None = None,
    db: Path | None = None,
    extra: dict[str, str] | None = None,
) -> dict[str, str]:
    env = os.environ.copy()
    for name in ("VIVID_AGENT_DB", "VIVID_AGENT_RUNNER", "VIVID_AGENT_MAX_WORKERS", "VIVID_AGENT_STALE_SECONDS"):
        env.pop(name, None)
    env.pop("CNKI_API_KEY", None)
    env["DSH_HOME"] = str(tmp_path / ".isolated-dsh-home")
    data = data_dir or (tmp_path / "data")
    data.mkdir(parents=True, exist_ok=True)
    env["VIVID_DATA_DIR"] = str(data)
    env["VIVID_AGENT_MAX_WORKERS"] = "1"
    env["VIVID_AGENT_STALE_SECONDS"] = "30"
    env["VIVID_AGENT_RUNNER"] = FAKE_RUNNER
    env["PYTHONIOENCODING"] = "utf-8"
    env["PYTHONUTF8"] = "1"
    if db is not None:
        env["VIVID_AGENT_DB"] = str(db)
    if extra:
        env.update(extra)
    return env


def run_cli(args: list[str], env: dict[str, str], *, timeout: float = 120.0) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        [sys.executable, "-m", "app.agent_cli", *args],
        cwd=str(REPO_ROOT),
        env=env,
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        timeout=timeout,
    )


def parse_envelope(completed: subprocess.CompletedProcess[str], *, expected_command: str | None = None) -> dict[str, Any]:
    stdout = completed.stdout
    assert stdout.endswith("\n"), f"stdout must end with a newline; got {stdout!r} stderr={completed.stderr!r}"
    document = json.loads(stdout)  # fails on more than one JSON document
    assert isinstance(document, dict)
    assert document["schema_version"] == "1"
    assert isinstance(document["ok"], bool)
    assert isinstance(document["request_id"], str) and len(document["request_id"]) == 32
    assert document["warnings"] == []
    assert set(document["meta"]) == {"elapsed_ms", "contract_version"}
    assert document["meta"]["contract_version"] == "1"
    assert isinstance(document["meta"]["elapsed_ms"], int)
    if expected_command is not None:
        assert document["command"] == expected_command
    if document["ok"]:
        assert "data" in document and "error" not in document
        assert isinstance(document["data"], dict)
    else:
        assert "error" in document and "data" not in document
        error = document["error"]
        assert set(error) == {"code", "message", "retryable", "details"}
        assert isinstance(error["code"], str) and error["code"]
        assert isinstance(error["message"], str)
        assert isinstance(error["retryable"], bool)
        assert isinstance(error["details"], dict)
    return document


def ok_data(completed: subprocess.CompletedProcess[str], command: str) -> dict[str, Any]:
    assert completed.returncode == 0, f"exit={completed.returncode} stdout={completed.stdout} stderr={completed.stderr}"
    document = parse_envelope(completed, expected_command=command)
    assert document["ok"] is True, document
    return document["data"]


def err_envelope(
    completed: subprocess.CompletedProcess[str], command: str, code: str, exit_code: int
) -> dict[str, Any]:
    assert completed.returncode == exit_code, f"exit={completed.returncode} stdout={completed.stdout} stderr={completed.stderr}"
    document = parse_envelope(completed, expected_command=command)
    assert document["ok"] is False
    assert document["error"]["code"] == code, document
    return document["error"]


# --------------------------------------------------------------------------- doctor / version / help
def test_cli_doctor_is_readonly_offline_and_never_leaks_secret_values(tmp_path: Path) -> None:
    secret = "sk-cli-secret-value-must-not-leak-999"
    env = make_env(
        tmp_path,
        extra={"SILICONFLOW_API_KEY": secret, "VIVID_BILI_COOKIE": "SESSDATA=cli-cookie-secret;Path=/"},
    )
    completed = run_cli(["doctor"], env)
    data = ok_data(completed, "doctor")
    assert completed.stdout.count("\n") == 1, "compact output must be a single JSON line"
    assert secret not in completed.stdout
    assert "cli-cookie-secret" not in completed.stdout
    db_path = tmp_path / "data" / "agent" / "agent.db"
    assert data["runtime"]["db_path"] == str(db_path)
    assert data["runtime"]["db_exists"] is False
    assert db_path.exists() is False
    assert not (tmp_path / "data" / "agent").exists(), "doctor must not create the DB directory"
    assert data["ready"] is True
    assert [check["id"] for check in data["checks"]][0] == "python"
    assert len(data["checks"]) == 20
    assert [check["id"] for check in data["checks"]][-3:] == ["db_readable", "db_integrity", "db_schema"]
    assert all(check["ok"] is True for check in data["checks"][-3:])
    assert data["runtime"]["db_state"] == "missing"
    assert data["queue"] == {"queued": 0, "running": 0, "completed": 0, "failed": 0, "cancelled": 0}
    assert data["secrets_present"]["SILICONFLOW_API_KEY"] is True
    assert data["secrets_present"]["BILI_SESSDATA"] is False
    assert data["inputs"]["local_file"] is True
    assert data["backends"]["output_formats"] == ["transcript", "summary", "both"]

    pretty = run_cli(["doctor", "--pretty"], env)
    pretty_data = ok_data(pretty, "doctor")
    assert pretty_data["runtime"]["db_exists"] is False
    assert "\n  " in pretty.stdout and pretty.stdout.count("\n") > 3
    pretty_doc = json.loads(pretty.stdout)
    assert pretty_doc["ok"] is True
    assert db_path.exists() is False

    # flags before the subcommand are accepted too
    global_pretty = run_cli(["--pretty", "doctor"], env)
    assert ok_data(global_pretty, "doctor")["contract_version"] == "1"
    assert db_path.exists() is False


def test_cli_version_and_help_paths(tmp_path: Path) -> None:
    env = make_env(tmp_path)
    version = run_cli(["--version"], env)
    data = ok_data(version, "version")
    assert data["contract_version"] == "1"
    assert data["agent_contract"] == "vivid-agent-contract/1"
    assert data["package_version"]

    help_result = run_cli(["--help"], env)
    assert help_result.returncode == 0
    assert "usage:" in help_result.stdout.lower()
    assert "doctor" in help_result.stdout and "submit" in help_result.stdout
    assert not (tmp_path / "data" / "agent").exists()

    sub_help = run_cli(["submit", "--help"], env)
    assert sub_help.returncode == 0
    assert "--idempotency-key" in sub_help.stdout
    for forbidden in ("--bili-cookie", "--sessdata", "--vision-api-key", "--summary-api-key"):
        assert forbidden not in sub_help.stdout

    unknown = run_cli(["definitely-not-a-command"], env)
    err_envelope(unknown, "unknown", "usage_error", 2)
    assert unknown.stderr == "" or "usage" not in unknown.stderr.lower()

    no_command = run_cli([], env)
    err_envelope(no_command, "unknown", "usage_error", 2)

    bad_flag = run_cli(["doctor", "--not-a-real-flag"], env)
    err_envelope(bad_flag, "doctor", "usage_error", 2)

    bad_enum = run_cli(["submit", "fake://ok", "--format", "everything"], env)
    err_envelope(bad_enum, "submit", "usage_error", 2)

    missing_job_id = run_cli(["status"], env)
    err_envelope(missing_job_id, "status", "usage_error", 2)


def test_legacy_human_cli_and_control_cli_help_still_work(tmp_path: Path) -> None:
    env = make_env(tmp_path)
    for module in ("app.cli", "app.control_cli"):
        completed = subprocess.run(
            [sys.executable, "-m", module, "--help"],
            cwd=str(REPO_ROOT),
            env=env,
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=60,
        )
        assert completed.returncode == 0, completed.stderr
        assert "usage:" in completed.stdout.lower()


# --------------------------------------------------------------------------- full lifecycle
def test_cli_full_lifecycle_commands_with_fake_ok(tmp_path: Path) -> None:
    db = tmp_path / "state" / "agent.db"
    env = make_env(tmp_path, db=db)
    g = ["--db", str(db)]

    submit_env = run_cli([*g, "submit", "fake://ok", "--project-name", "CLI Project", "--format", "both", "--idempotency-key", "cli-key"], env)
    submitted = ok_data(submit_env, "submit")
    assert submitted["created"] is True
    job_id = submitted["job"]["job_id"]
    assert submitted["job"]["idempotency_key"] == "cli-key"

    duplicate_env = run_cli([*g, "submit", "fake://ok", "--project-name", "CLI Project", "--format", "both", "--idempotency-key", "cli-key"], env)
    duplicate = ok_data(duplicate_env, "submit")
    assert duplicate["created"] is False and duplicate["job"]["job_id"] == job_id

    conflict_env = run_cli([*g, "submit", "fake://ok", "--project-name", "Other Project", "--idempotency-key", "cli-key"], env)
    conflict = err_envelope(conflict_env, "submit", "idempotency_conflict", 4)
    assert conflict["details"] == {"existing_job_id": job_id}

    waited = ok_data(run_cli([*g, "wait", job_id, "--timeout", "60"], env), "wait")
    assert waited["timed_out"] is False
    assert waited["job"]["status"] == "completed"
    assert waited["waited_ms"] >= 0
    assert waited["job"]["title"] == "CLI Project"

    status = ok_data(run_cli([*g, "status", job_id, "--events", "2"], env), "status")
    assert status["job"]["status"] == "completed"
    assert len(status["events"]) == 2
    assert status["events"][-1]["stage"] == "completed"

    listed = ok_data(run_cli([*g, "list", "--limit", "5"], env), "list")
    assert [job["job_id"] for job in listed["jobs"]] == [job_id]
    assert listed["next_cursor"] is None
    assert listed["stats"]["completed"] == 1
    filtered = ok_data(run_cli([*g, "list", "--status", "failed"], env), "list")
    assert filtered["jobs"] == []
    bad_list = run_cli([*g, "list", "--status", "bogus"], env)
    err_envelope(bad_list, "list", "usage_error", 2)

    events = ok_data(run_cli([*g, "events", job_id, "--after-seq", "0", "--limit", "500"], env), "events")
    assert events["next_after_seq"] is None
    stages = [event["stage"] for event in events["events"]]
    assert "queued" in stages and "preparing" in stages and "completed" in stages
    first_page = ok_data(run_cli([*g, "events", job_id, "--limit", "2"], env), "events")
    assert len(first_page["events"]) == 2 and first_page["next_after_seq"] == first_page["events"][-1]["seq"]
    next_page = ok_data(
        run_cli([*g, "events", job_id, "--after-seq", str(first_page["next_after_seq"]), "--limit", "500"], env), "events"
    )
    assert all(event["seq"] > first_page["next_after_seq"] for event in next_page["events"])

    result_default = ok_data(run_cli([*g, "result", job_id], env), "result")
    assert result_default["job"]["status"] == "completed"
    assert "transcript" not in result_default["result"] and "rendered" not in result_default["result"]
    assert result_default["result"]["degradation"]["legacy"] is False
    result_full = ok_data(
        run_cli([*g, "result", job_id, "--include-transcript", "--include-rendered"], env), "result"
    )
    assert result_full["result"]["transcript"]["text"]
    assert result_full["result"]["rendered"].startswith("# ")

    transcript = ok_data(run_cli([*g, "transcript", job_id, "--include-segments", "--limit", "1"], env), "transcript")
    assert transcript["segments_total"] == 2 and len(transcript["segments"]) == 1
    assert transcript["next_segment_offset"] == 1
    assert transcript["timeline"]["status"] == "available"
    transcript_plain = ok_data(run_cli([*g, "transcript", job_id], env), "transcript")
    assert transcript_plain["segments"] == []

    summary = ok_data(run_cli([*g, "summary", job_id], env), "summary")
    assert summary["summary"]["degradation"]["legacy"] is False
    assert summary["calibration"]["provider"] == "fake-provider"

    segments = ok_data(run_cli([*g, "segments", job_id, "--offset", "1", "--limit", "1"], env), "segments")
    assert segments["total"] == 2 and len(segments["segments"]) == 1 and segments["next_offset"] is None

    artifacts = ok_data(run_cli([*g, "artifacts", job_id], env), "artifacts")
    names = {item["name"]: item for item in artifacts["artifacts"]}
    assert "summary_json" in names and "thumbnail_png" in names

    inline = ok_data(run_cli([*g, "artifact", job_id, "summary_json", "--max-bytes", "65536"], env), "artifact")
    assert inline["truncated"] is False and inline["encoding"] == "utf-8"
    assert json.loads(inline["content"])["provider"] == "fake-provider"
    clipped = ok_data(run_cli([*g, "artifact", job_id, "summary_json", "--max-bytes", "16"], env), "artifact")
    assert clipped["truncated"] is True and len(clipped["content"].encode("utf-8")) <= 16

    out_path = tmp_path / "out" / "quickread.md"
    exported = ok_data(run_cli([*g, "artifact", job_id, "quickread_markdown", "--out", str(out_path)], env), "artifact")
    assert out_path.is_file()
    assert exported["saved_to"] == str(out_path.resolve())
    assert exported["bytes"] == out_path.stat().st_size
    assert "content" not in exported
    out_path.write_text("keep me", encoding="utf-8")
    exists_err = err_envelope(
        run_cli([*g, "artifact", job_id, "quickread_markdown", "--out", str(out_path)], env), "artifact", "artifact_exists", 4
    )
    assert exists_err["details"]["path"] == str(out_path)
    assert out_path.read_text(encoding="utf-8") == "keep me"
    overwritten = ok_data(
        run_cli([*g, "artifact", job_id, "quickread_markdown", "--out", str(out_path), "--overwrite"], env), "artifact"
    )
    assert overwritten["saved_to"] == str(out_path.resolve())
    assert out_path.read_text(encoding="utf-8").startswith("# ")

    binary_error = err_envelope(run_cli([*g, "artifact", job_id, "thumbnail_png"], env), "artifact", "artifact_not_text", 2)
    assert binary_error["details"] == {"name": "thumbnail_png"}
    dir_error = err_envelope(run_cli([*g, "artifact", job_id, "artifacts_dir"], env), "artifact", "artifact_not_file", 2)
    assert dir_error["details"] == {"name": "artifacts_dir"}
    traversal_error = err_envelope(run_cli([*g, "artifact", job_id, "../escape"], env), "artifact", "artifact_outside_workdir", 2)
    assert traversal_error["details"] == {"name": "../escape"}
    missing_artifact = err_envelope(run_cli([*g, "artifact", job_id, "never_written"], env), "artifact", "artifact_not_found", 3)
    assert "summary_json" in missing_artifact["details"]["available"]
    bad_max = run_cli([*g, "artifact", job_id, "summary_json", "--max-bytes", "0"], env)
    err_envelope(bad_max, "artifact", "invalid_argument", 2)

    resumed = ok_data(run_cli([*g, "resume", job_id, "--stage", "summarize"], env), "resume")
    assert resumed["created"] is True and resumed["parent_job_id"] == job_id
    resumed_job = resumed["job"]
    assert resumed_job["relation"] == {"kind": "resume", "parent_job_id": job_id, "resume_stage": "summarize"}
    assert ok_data(run_cli([*g, "wait", resumed_job["job_id"], "--timeout", "60"], env), "wait")["job"]["status"] == "completed"
    bad_resume_stage = run_cli([*g, "resume", job_id, "--stage", "download"], env)
    err_envelope(bad_resume_stage, "resume", "usage_error", 2)

    retried = ok_data(run_cli([*g, "retry", job_id], env), "retry")
    assert retried["created"] is True and retried["parent_job_id"] == job_id
    assert retried["job"]["relation"] == {"kind": "retry", "parent_job_id": job_id}
    assert ok_data(run_cli([*g, "wait", retried["job"]["job_id"], "--timeout", "60"], env), "wait")["job"]["status"] == "completed"

    # cancel a terminal completed job -> job_not_cancellable
    not_cancellable = err_envelope(run_cli([*g, "cancel", job_id], env), "cancel", "job_not_cancellable", 4)
    assert not_cancellable["details"] == {"status": "completed"}


# --------------------------------------------------------------------------- run / failure / timeout
def test_cli_run_success_failure_timeout_and_cancellation(tmp_path: Path) -> None:
    db = tmp_path / "state" / "agent.db"
    env = make_env(tmp_path, db=db)
    g = ["--db", str(db)]

    success = ok_data(run_cli([*g, "run", "fake://ok", "--timeout", "60"], env), "run")
    assert success["job"]["status"] == "completed"
    assert success["job"]["result_available"] is True

    fail_started = time.monotonic()
    failed = run_cli([*g, "run", "fake://fail", "--timeout", "60"], env)
    assert time.monotonic() - fail_started < 60
    error = err_envelope(failed, "run", "job_failed", 5)
    assert error["details"]["job"]["status"] == "failed"
    assert error["details"]["job"]["error"]["code"] == "pipeline_failed"
    failed_id = error["details"]["job"]["job_id"]
    # non-completed jobs cannot return results
    not_completed = err_envelope(run_cli([*g, "result", failed_id], env), "result", "job_not_completed", 4)
    assert not_completed["details"] == {"status": "failed"}
    transcript_err = err_envelope(run_cli([*g, "transcript", failed_id], env), "transcript", "job_not_completed", 4)
    assert transcript_err["details"] == {"status": "failed"}
    listed = ok_data(run_cli([*g, "wait", failed_id, "--timeout", "5"], env), "wait")
    assert listed["job"]["status"] == "failed" and listed["timed_out"] is False

    timed_out = run_cli([*g, "run", "fake://slow", "--timeout", "1"], env)
    timeout_error = err_envelope(timed_out, "run", "wait_timeout", 6)
    slow_job = timeout_error["details"]["job"]
    assert slow_job["status"] in {"queued", "running"}
    slow_id = slow_job["job_id"]
    # the job keeps running after the CLI exits; cancel it explicitly
    still_running = ok_data(run_cli([*g, "wait", slow_id, "--timeout", "0"], env), "wait")
    assert still_running["job"]["status"] in {"queued", "running"}
    assert still_running["timed_out"] is True
    cancelled = ok_data(run_cli([*g, "cancel", slow_id], env), "cancel")
    assert cancelled["changed"] is True and cancelled["job"]["status"] == "cancelled"
    again = ok_data(run_cli([*g, "cancel", slow_id], env), "cancel")
    assert again["changed"] is False and again["job"]["status"] == "cancelled"
    wait0 = ok_data(run_cli([*g, "wait", slow_id, "--timeout", "0"], env), "wait")
    assert wait0["timed_out"] is False and wait0["job"]["status"] == "cancelled"

    negative_timeout = run_cli([*g, "run", "fake://ok", "--timeout", "-1"], env)
    err_envelope(negative_timeout, "run", "invalid_argument", 2)


def test_cli_not_found_conflicts_and_runtime_errors(tmp_path: Path) -> None:
    db = tmp_path / "state" / "agent.db"
    env = make_env(tmp_path, db=db)
    g = ["--db", str(db)]
    for command_args, command in (
        (["status", "job_does_not_exist"], "status"),
        (["wait", "job_does_not_exist", "--timeout", "0"], "wait"),
        (["events", "job_does_not_exist"], "events"),
        (["result", "job_does_not_exist"], "result"),
        (["transcript", "job_does_not_exist"], "transcript"),
        (["summary", "job_does_not_exist"], "summary"),
        (["segments", "job_does_not_exist"], "segments"),
        (["artifacts", "job_does_not_exist"], "artifacts"),
        (["artifact", "job_does_not_exist", "summary_json"], "artifact"),
        (["cancel", "job_does_not_exist"], "cancel"),
        (["resume", "job_does_not_exist"], "resume"),
        (["retry", "job_does_not_exist"], "retry"),
    ):
        error = err_envelope(run_cli([*g, *command_args], env), command, "job_not_found", 3)
        assert error["details"] == {"job_id": "job_does_not_exist"}

    # runtime_error (7) when the configured worker count is invalid
    bad_env = make_env(tmp_path, db=db, extra={"VIVID_AGENT_MAX_WORKERS": "0"})
    runtime = err_envelope(run_cli([*g, "list"], bad_env), "list", "runtime_error", 7)
    assert runtime["details"]["param"] == "VIVID_AGENT_MAX_WORKERS"
    bad_runner_env = make_env(tmp_path, db=db, extra={"VIVID_AGENT_RUNNER": "not-a-runner-spec"})
    runtime_runner = err_envelope(run_cli([*g, "list"], bad_runner_env), "list", "runtime_error", 7)
    assert runtime_runner["details"]["param"] == "VIVID_AGENT_RUNNER"

    # a failed job with a checkpoint: stage_unavailable / job_not_terminal / workdir checks
    failed_env = run_cli([*g, "run", "fake://fail", "--timeout", "60"], env)
    failed_job = err_envelope(failed_env, "run", "job_failed", 5)["details"]["job"]
    stage_error = err_envelope(run_cli([*g, "resume", failed_job["job_id"], "--stage", "artifacts"], env), "resume", "stage_unavailable", 4)
    assert "summarize" in stage_error["details"]["available_stages"]
    assert "artifacts" not in stage_error["details"]["available_stages"]

    lock_env = run_cli([*g, "run", "fake://lock", "--timeout", "60"], env)
    lock_job = err_envelope(lock_env, "run", "job_failed", 5)["details"]["job"]
    assert lock_job["error"]["code"] == "data_dir_busy"
    missing_workdir = err_envelope(run_cli([*g, "resume", lock_job["job_id"]], env), "resume", "workdir_missing", 4)

    slow_id = ok_data(run_cli([*g, "submit", "fake://slow"], env), "submit")["job"]["job_id"]
    deadline = time.monotonic() + 30
    while time.monotonic() < deadline:
        status = ok_data(run_cli([*g, "status", slow_id], env), "status")["job"]["status"]
        if status == "running":
            break
        time.sleep(0.1)
    assert status == "running"
    not_terminal = err_envelope(run_cli([*g, "resume", slow_id], env), "resume", "job_not_terminal", 4)
    assert not_terminal["details"] == {"status": "running"}
    not_terminal_retry = err_envelope(run_cli([*g, "retry", slow_id], env), "retry", "job_not_terminal", 4)
    assert not_terminal_retry["details"] == {"status": "running"}
    running_result = err_envelope(run_cli([*g, "result", slow_id], env), "result", "job_not_completed", 4)
    assert running_result["details"] == {"status": "running"}
    ok_data(run_cli([*g, "cancel", slow_id], env), "cancel")

    completed_id = ok_data(run_cli([*g, "submit", "fake://ok"], env), "submit")["job"]["job_id"]
    ok_data(run_cli([*g, "wait", completed_id, "--timeout", "60"], env), "wait")
    bad_offset = run_cli([*g, "segments", completed_id, "--offset", "-1"], env)
    err_envelope(bad_offset, "segments", "invalid_argument", 2)
    bad_events = run_cli([*g, "status", completed_id, "--events", "101"], env)
    err_envelope(bad_events, "status", "invalid_argument", 2)


def test_cli_data_dir_selects_default_db_and_pretty_is_single_document(tmp_path: Path) -> None:
    env = make_env(tmp_path)
    env.pop("VIVID_AGENT_DB", None)
    data_dir = tmp_path / "custom-data"
    data_dir.mkdir()
    submitted = ok_data(run_cli(["--data-dir", str(data_dir), "submit", "fake://ok"], env), "submit")
    job_id = submitted["job"]["job_id"]
    default_db = data_dir / "agent" / "agent.db"
    assert default_db.is_file()
    assert not (tmp_path / "data" / "agent" / "agent.db").exists()
    waited = ok_data(run_cli(["--data-dir", str(data_dir), "--pretty", "wait", job_id, "--timeout", "60"], env), "wait")
    assert waited["job"]["status"] == "completed"
    pretty_result = run_cli(["--data-dir", str(data_dir), "result", job_id, "--pretty"], env)
    data = ok_data(pretty_result, "result")
    assert data["result"]["summary"]["degradation"]["legacy"] is False
    assert "\n  " in pretty_result.stdout
    parsed = json.loads(pretty_result.stdout)
    assert parsed["command"] == "result"

    # explicit --db overrides the default location derived from --data-dir
    other_db = tmp_path / "elsewhere" / "other.db"
    override = ok_data(run_cli(["--data-dir", str(data_dir), "--db", str(other_db), "list"], env), "list")
    assert other_db.is_file()
    assert override["jobs"] == []
    assert len(ok_data(run_cli(["--data-dir", str(data_dir), "list"], env), "list")["jobs"]) == 1


# --------------------------------------------------------------------------- UTF-8 safe truncation (t11)
def test_cli_artifact_max_bytes_truncates_on_utf8_character_boundary(tmp_path: Path) -> None:
    db = tmp_path / "state" / "agent.db"
    env = make_env(tmp_path, db=db)
    g = ["--db", str(db)]
    data = ok_data(
        run_cli([*g, "run", "fake://ok", "--project-name", "中文标题CLI", "--timeout", "60"], env), "run"
    )
    job = data["job"]
    job_id = job["job_id"]
    workdir = Path(job["workdir"])
    raw = (workdir / "artifacts" / "summary.json").read_bytes()
    assert any(byte >= 0x80 for byte in raw)
    mid = next(n for n in range(1, len(raw)) if (raw[n] & 0xC0) == 0x80)
    with pytest.raises(UnicodeDecodeError):
        raw[:mid].decode("utf-8")

    completed = run_cli([*g, "artifact", job_id, "summary_json", "--max-bytes", str(mid)], env)
    bounded = ok_data(completed, "artifact")
    encoded = bounded["content"].encode("utf-8")
    assert len(encoded) <= mid < len(raw)
    assert raw[: len(encoded)] == encoded
    assert bounded["bytes"] == len(raw)
    assert bounded["truncated"] is True
    assert bounded["encoding"] == "utf-8"
    assert bounded["job_id"] == job_id and bounded["name"] == "summary_json"

    # a budget below the first 3-byte Chinese character returns an empty, correctly flagged prefix
    transcript_bytes = (workdir / "artifacts" / "transcript.txt").read_bytes()
    tiny = ok_data(run_cli([*g, "artifact", job_id, "transcript_text", "--max-bytes", "1"], env), "artifact")
    assert tiny["content"] == ""
    assert tiny["truncated"] is True
    assert tiny["bytes"] == len(transcript_bytes)
    assert tiny["encoding"] == "utf-8"

    # a binary media type still surfaces as the structured artifact_not_text error (exit 2)
    binary_err = err_envelope(run_cli([*g, "artifact", job_id, "thumbnail_png"], env), "artifact", "artifact_not_text", 2)
    assert binary_err["details"] == {"name": "thumbnail_png"}


# --------------------------------------------------------------------------- t43: DB health / forward schema / missing local path
def _agent_db(tmp_path: Path) -> Path:
    return tmp_path / "data" / "agent" / "agent.db"


def _new_agent_db(tmp_path: Path) -> Path:
    from app.agent.store import AgentStore

    db = _agent_db(tmp_path)
    AgentStore(db).initialize()
    return db


def test_cli_doctor_reports_corrupt_db_as_not_ready_with_explicit_queue_error_and_writes_nothing(tmp_path: Path) -> None:
    db = _new_agent_db(tmp_path)
    garbage = b"this is definitely not a sqlite database\n" * 64
    db.write_bytes(garbage)
    before = sorted(p.name for p in db.parent.iterdir())
    env = make_env(tmp_path)

    completed = run_cli(["doctor"], env)
    assert completed.returncode == 0, completed.stderr
    document = parse_envelope(completed, expected_command="doctor")
    assert document["ok"] is True
    data = document["data"]
    assert data["ready"] is False
    checks = {check["id"]: check for check in data["checks"]}
    assert checks["python"]["ok"] is True
    assert checks["db_readable"]["ok"] is False
    assert checks["db_integrity"]["ok"] is False
    assert checks["db_schema"]["ok"] is False
    assert data["runtime"]["db_exists"] is True
    assert data["runtime"]["db_state"] == "unreadable"
    assert data["runtime"]["db_readable"] is False
    assert data["runtime"]["db_schema"]["compatible"] is False
    # explicit queue error, not fabricated all-zero counts
    assert data["queue"]["available"] is False
    for key in ("queued", "running", "completed", "failed", "cancelled"):
        assert key not in data["queue"]
    error = data["queue"]["error"]
    assert error["code"] == "runtime_error" and error["retryable"] is False
    assert error["details"]["reason"] == "database_unreadable"
    # doctor is read-only: no repair, no sidecar files, bytes identical
    assert db.read_bytes() == garbage
    assert sorted(p.name for p in db.parent.iterdir()) == before

    # list on the same corrupt DB still fails with the structured runtime error (exit 7)
    listed = run_cli(["list"], env)
    list_error = err_envelope(listed, "list", "runtime_error", 7)
    assert list_error["details"]["reason"] == "database_error"
    assert db.read_bytes() == garbage


def test_cli_newer_schema_is_incompatible_for_doctor_and_rejected_by_list_and_submit(tmp_path: Path) -> None:
    import sqlite3

    db = _new_agent_db(tmp_path)
    conn = sqlite3.connect(str(db))
    try:
        conn.execute("INSERT INTO schema_migrations(version, applied_at) VALUES (999, '2099-01-01T00:00:00Z')")
        conn.commit()
    finally:
        conn.close()
    env = make_env(tmp_path)

    # doctor: exit 0 with ok envelope, but ready=false and an explicit incompatible-schema report
    doctor = run_cli(["doctor"], env)
    assert doctor.returncode == 0, doctor.stderr
    document = parse_envelope(doctor, expected_command="doctor")
    assert document["ok"] is True
    data = document["data"]
    assert data["ready"] is False
    checks = {check["id"]: check for check in data["checks"]}
    assert checks["db_readable"]["ok"] is True and checks["db_integrity"]["ok"] is True
    assert checks["db_schema"]["ok"] is False
    assert checks["db_schema"]["detail"]["state"] == "newer"
    assert checks["db_schema"]["detail"]["max_version"] == 999
    assert data["runtime"]["db_state"] == "schema_newer"
    assert data["runtime"]["db_schema"]["compatible"] is False
    assert data["runtime"]["db_schema"]["max_version"] == 999
    assert data["queue"]["available"] is False
    qerr = data["queue"]["error"]
    assert qerr["code"] == "runtime_error" and qerr["retryable"] is False
    assert qerr["details"]["reason"] == "schema_version_newer"
    assert qerr["details"]["database_schema_version"] == 999
    assert "queued" not in data["queue"]

    # list and submit refuse the forward-incompatible DB with the structured error (exit 7)
    list_error = err_envelope(run_cli(["list"], env), "list", "runtime_error", 7)
    assert list_error["retryable"] is False
    assert list_error["details"]["reason"] == "schema_version_newer"
    assert list_error["details"]["database_schema_version"] == 999
    assert list_error["details"]["supported_schema_version"] == 1
    submit_error = err_envelope(run_cli(["submit", "fake://ok"], env), "submit", "runtime_error", 7)
    assert submit_error["retryable"] is False
    assert submit_error["details"]["reason"] == "schema_version_newer"

    # DB unchanged: still versions [1, 999], no jobs, no migration to 999/1
    conn = sqlite3.connect(str(db))
    try:
        versions = [row[0] for row in conn.execute("SELECT version FROM schema_migrations ORDER BY version")]
        jobs = conn.execute("SELECT COUNT(*) FROM jobs").fetchone()[0]
    finally:
        conn.close()
    assert versions == [1, 999] and jobs == 0


def test_cli_doctor_missing_db_stays_ready_with_legit_zero_queue_and_creates_nothing(tmp_path: Path) -> None:
    env = make_env(tmp_path)
    db = _agent_db(tmp_path)
    data = ok_data(run_cli(["doctor"], env), "doctor")
    assert data["ready"] is True
    assert data["queue"] == {"queued": 0, "running": 0, "completed": 0, "failed": 0, "cancelled": 0}
    assert data["runtime"]["db_state"] == "missing"
    assert data["runtime"]["db_readable"] is True
    assert data["runtime"]["db_integrity"] == "missing"
    assert data["runtime"]["db_schema"]["compatible"] is True
    assert data["runtime"]["db_error"] is None
    assert db.exists() is False
    assert not db.parent.exists()


def test_cli_submit_missing_local_path_is_source_not_found_without_ytdlp(tmp_path: Path) -> None:
    # real orchestrator runner (not the fake runner): the worker must detect the local path,
    # fail before any yt-dlp attempt and record a non-retryable source_not_found error.
    missing = tmp_path / "no_such_dir" / "no_such_media_file.mp4"
    env = make_env(tmp_path, extra={"VIVID_AGENT_RUNNER": "app.pipeline.orchestrator:run_quickread"})

    submitted = ok_data(run_cli(["submit", str(missing)], env), "submit")
    job_id = submitted["job"]["job_id"]
    waited = ok_data(run_cli(["wait", job_id, "--timeout", "90"], env), "wait")
    assert waited["timed_out"] is False
    job = waited["job"]
    assert job["status"] == "failed"
    assert job["platform"] == "local"
    error = job["error"]
    assert error["code"] == "source_not_found"
    assert error["retryable"] is False
    assert "Local file does not exist" in error["message"]
    assert "no_such_media_file.mp4" in error["message"]
    assert "existing local media file" in error["message"]
    assert "Unsupported url scheme" not in error["message"]
    assert "yt-dlp" not in error["message"]

    # explicit --platform local takes the same non-retryable source_not_found path
    forced_source = tmp_path / "forced_missing_clip.mkv"
    forced = ok_data(run_cli(["submit", str(forced_source), "--platform", "local"], env), "submit")
    forced_waited = ok_data(run_cli(["wait", forced["job"]["job_id"], "--timeout", "90"], env), "wait")
    assert forced_waited["job"]["status"] == "failed"
    forced_error = forced_waited["job"]["error"]
    assert forced_error["code"] == "source_not_found"
    assert forced_error["retryable"] is False
    assert "Local file does not exist" in forced_error["message"]
    assert "Unsupported url scheme" not in forced_error["message"]
