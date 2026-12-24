"""Cross-module, offline end-to-end tests for the Vivid agent-native layer.

These tests drive the real ``python -m app.agent_cli`` and ``python -m app.mcp_server``
entry points as subprocesses against a temporary ``data_dir`` and a temporary SQLite
database.  The pipeline runner is replaced by the bundled offline fake runner
(``app.agent.testing:fake_run_quickread``) through ``VIVID_AGENT_RUNNER`` so nothing
here downloads media, calls a paid API, touches the network, or writes to the
repository ``data/`` directory.
"""

from __future__ import annotations

import json
import os
import queue
import subprocess
import sys
import threading
import time
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[1]
FAKE_RUNNER = "app.agent.testing:fake_run_quickread"
SECRET_VALUE = "sk-e2e-secret-value-must-never-leak-7f3a"

EXPECTED_TOOLS = [
    "vivid_doctor",
    "vivid_submit",
    "vivid_status",
    "vivid_list_jobs",
    "vivid_wait",
    "vivid_cancel",
    "vivid_resume",
    "vivid_retry",
    "vivid_result",
    "vivid_transcript",
    "vivid_summary",
    "vivid_segments",
    "vivid_artifacts",
    "vivid_read_artifact",
    "vivid_models_list",
    "vivid_models_resolve",
    "vivid_models_test",
]

EXPECTED_TEMPLATES = [
    "vivid://jobs/{job_id}/result",
    "vivid://jobs/{job_id}/transcript",
    "vivid://jobs/{job_id}/summary",
    "vivid://jobs/{job_id}/segments",
    "vivid://jobs/{job_id}/artifacts",
]

EXPECTED_CHECK_IDS = [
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

EXPECTED_ARTIFACTS = {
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
    "vector_source_dir",
    "thumbnail_png",
    "workdir",
    "artifacts_dir",
}

DEGRADATION_KEYS = {"degraded", "provider_fallback", "strategy", "truncated", "coverage", "reasons", "legacy"}
COVERAGE_KEYS = {"complete", "chunks_total", "chunks_used", "input_chars", "covered_chars"}
SEGMENT_KEYS = {"index", "start_ms", "end_ms", "text", "source", "chunk_index", "confidence"}


# --------------------------------------------------------------------------- helpers
def make_env(
    tmp_path: Path,
    *,
    workers: int = 1,
    stale_seconds: int = 30,
    extra: dict[str, str] | None = None,
) -> dict[str, str]:
    env = os.environ.copy()
    for name in (
        "VIVID_AGENT_DB",
        "VIVID_AGENT_RUNNER",
        "VIVID_AGENT_MAX_WORKERS",
        "VIVID_AGENT_STALE_SECONDS",
    ):
        env.pop(name, None)
    data = tmp_path / "data"
    data.mkdir(parents=True, exist_ok=True)
    env["VIVID_DATA_DIR"] = str(data)
    env["VIVID_AGENT_MAX_WORKERS"] = str(workers)
    env["VIVID_AGENT_STALE_SECONDS"] = str(stale_seconds)
    env["VIVID_AGENT_RUNNER"] = FAKE_RUNNER
    env["PYTHONIOENCODING"] = "utf-8"
    env["PYTHONUTF8"] = "1"
    if extra:
        env.update(extra)
    return env


def run_module(
    module: str,
    args: list[str],
    env: dict[str, str],
    *,
    timeout: float = 120.0,
) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        [sys.executable, "-m", module, *args],
        cwd=str(REPO_ROOT),
        env=env,
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        timeout=timeout,
    )


def run_cli(args: list[str], env: dict[str, str], *, timeout: float = 120.0) -> subprocess.CompletedProcess[str]:
    return run_module("app.agent_cli", args, env, timeout=timeout)


def parse_envelope(
    completed: subprocess.CompletedProcess[str],
    *,
    expected_command: str | None = None,
) -> dict[str, Any]:
    stdout = completed.stdout
    assert stdout.endswith("\n"), f"stdout must end with a newline; got {stdout!r} stderr={completed.stderr!r}"
    document = json.loads(stdout)  # fails if more than one JSON document was printed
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


def ok_data(
    completed: subprocess.CompletedProcess[str],
    command: str,
    *,
    single_line: bool = False,
) -> dict[str, Any]:
    assert completed.returncode == 0, (
        f"exit={completed.returncode} stdout={completed.stdout} stderr={completed.stderr}"
    )
    if single_line:
        assert completed.stdout.count("\n") == 1, f"compact output must be a single JSON line: {completed.stdout!r}"
    document = parse_envelope(completed, expected_command=command)
    assert document["ok"] is True, document
    return document["data"]


def err_envelope(
    completed: subprocess.CompletedProcess[str],
    command: str,
    code: str,
    exit_code: int,
) -> dict[str, Any]:
    assert completed.returncode == exit_code, (
        f"exit={completed.returncode} stdout={completed.stdout} stderr={completed.stderr}"
    )
    document = parse_envelope(completed, expected_command=command)
    assert document["ok"] is False
    assert document["error"]["code"] == code, document
    return document["error"]


def assert_utc_z(value: Any) -> None:
    assert isinstance(value, str) and value.endswith("Z"), value
    # YYYY-MM-DDTHH:MM:SS.mmmZ
    assert len(value) == 24 and value[4] == "-" and value[7] == "-" and value[10] == "T", value
    assert value[19] == "." and value[23] == "Z", value


def assert_degradation_shape(degradation: dict[str, Any]) -> None:
    assert set(degradation) == DEGRADATION_KEYS, degradation
    assert isinstance(degradation["degraded"], bool)
    assert isinstance(degradation["provider_fallback"], bool)
    assert isinstance(degradation["strategy"], str)
    assert degradation["truncated"] in (True, False, None)
    assert isinstance(degradation["legacy"], bool)
    assert isinstance(degradation["reasons"], list)
    assert set(degradation["coverage"]) == COVERAGE_KEYS, degradation["coverage"]
    for reason in degradation["reasons"]:
        assert isinstance(reason, dict) and isinstance(reason["code"], str) and reason["code"]


def assert_segment_shape(segment: dict[str, Any]) -> None:
    assert set(segment) == SEGMENT_KEYS, segment
    assert isinstance(segment["index"], int)
    assert isinstance(segment["start_ms"], int) and isinstance(segment["end_ms"], int)
    assert 0 <= segment["start_ms"] <= segment["end_ms"], segment
    assert isinstance(segment["text"], str) and segment["text"].strip()
    assert isinstance(segment["source"], str) and segment["source"]


class McpServerProcess:
    """Line-oriented JSON-RPC client for a real ``app.mcp_server --transport stdio`` child."""

    def __init__(self, env: dict[str, str], args: list[str] | None = None) -> None:
        self.args = args if args is not None else ["--transport", "stdio"]
        self.proc = subprocess.Popen(
            [sys.executable, "-m", "app.mcp_server", *self.args],
            cwd=str(REPO_ROOT),
            env=env,
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            encoding="utf-8",
            errors="replace",
            bufsize=1,
        )
        self._lines: "queue.Queue[str]" = queue.Queue()
        self.raw_stdout_lines: list[str] = []
        self.stderr_lines: list[str] = []
        self._stdout_thread = threading.Thread(target=self._pump_stdout, daemon=True)
        self._stderr_thread = threading.Thread(target=self._pump_stderr, daemon=True)
        self._stdout_thread.start()
        self._stderr_thread.start()
        self._next_id = 0

    def _pump_stdout(self) -> None:
        assert self.proc.stdout is not None
        for line in self.proc.stdout:
            self._lines.put(line)

    def _pump_stderr(self) -> None:
        assert self.proc.stderr is not None
        for line in self.proc.stderr:
            self.stderr_lines.append(line)

    def send_raw(self, line: str) -> None:
        assert self.proc.stdin is not None
        self.proc.stdin.write(line + "\n")
        self.proc.stdin.flush()

    def send(self, message: dict[str, Any]) -> None:
        self.send_raw(json.dumps(message, ensure_ascii=False))

    def notify(self, method: str, params: Any = None) -> None:
        message: dict[str, Any] = {"jsonrpc": "2.0", "method": method}
        if params is not None:
            message["params"] = params
        self.send(message)

    def read(self, timeout: float = 30.0) -> dict[str, Any]:
        deadline = time.monotonic() + timeout
        while True:
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                raise AssertionError(
                    f"no MCP response within {timeout}s; stderr={''.join(self.stderr_lines)!r}"
                )
            try:
                line = self._lines.get(timeout=remaining)
            except queue.Empty:
                continue
            self.raw_stdout_lines.append(line)
            assert line.endswith("\n"), f"stdout lines must be newline-delimited: {line!r}"
            parsed = json.loads(line)
            assert isinstance(parsed, dict), f"stdout must only carry JSON-RPC objects: {line!r}"
            assert parsed.get("jsonrpc") == "2.0", parsed
            return parsed

    def request(self, method: str, params: Any = None, *, timeout: float = 30.0) -> dict[str, Any]:
        self._next_id += 1
        request_id = self._next_id
        message: dict[str, Any] = {"jsonrpc": "2.0", "id": request_id, "method": method}
        if params is not None:
            message["params"] = params
        self.send(message)
        response = self.read(timeout=timeout)
        assert response.get("id") == request_id, response
        return response

    def rpc_result(self, method: str, params: Any = None, *, timeout: float = 30.0) -> Any:
        response = self.request(method, params, timeout=timeout)
        assert "error" not in response, response
        return response["result"]

    def rpc_error(self, method: str, params: Any = None, *, timeout: float = 30.0) -> dict[str, Any]:
        response = self.request(method, params, timeout=timeout)
        assert "result" not in response, response
        error = response.get("error")
        assert isinstance(error, dict) and isinstance(error.get("code"), int), response
        return error

    def call_tool(self, name: str, arguments: dict[str, Any] | None = None, *, timeout: float = 30.0) -> tuple[dict[str, Any], bool]:
        response = self.request("tools/call", {"name": name, "arguments": arguments or {}}, timeout=timeout)
        assert "result" in response, response
        result = response["result"]
        assert isinstance(result["content"], list) and result["content"][0]["type"] == "text"
        envelope = result["structuredContent"]
        assert json.loads(result["content"][0]["text"]) == envelope
        assert envelope["schema_version"] == "1"
        assert envelope["command"] == f"mcp.{name}"
        assert result["isError"] is (not envelope["ok"])
        return envelope, bool(result["isError"])

    def tool_ok(self, name: str, arguments: dict[str, Any] | None = None, *, timeout: float = 30.0) -> dict[str, Any]:
        envelope, is_error = self.call_tool(name, arguments, timeout=timeout)
        assert is_error is False, envelope
        assert envelope["ok"] is True and "data" in envelope
        return envelope["data"]

    def tool_err(self, name: str, arguments: dict[str, Any] | None = None, *, timeout: float = 30.0) -> dict[str, Any]:
        envelope, is_error = self.call_tool(name, arguments, timeout=timeout)
        assert is_error is True, envelope
        assert envelope["ok"] is False and "error" in envelope and "data" not in envelope
        return envelope["error"]

    def read_resource(self, uri: str) -> dict[str, Any]:
        result = self.rpc_result("resources/read", {"uri": uri})
        contents = result["contents"]
        assert isinstance(contents, list) and len(contents) == 1
        assert contents[0]["uri"] == uri
        assert contents[0]["mimeType"] == "application/json"
        payload = json.loads(contents[0]["text"])
        assert isinstance(payload, dict)
        return payload

    def close(self, *, check: bool = True) -> None:
        if self.proc.poll() is None and self.proc.stdin is not None:
            try:
                self.proc.stdin.close()
            except OSError:
                pass
        try:
            returncode = self.proc.wait(timeout=20)
        except subprocess.TimeoutExpired:
            self.proc.kill()
            self.proc.wait(timeout=10)
            if check:
                raise AssertionError(f"MCP server did not exit after stdin EOF; stderr={''.join(self.stderr_lines)!r}")
            return
        self._stdout_thread.join(timeout=5)
        self._stderr_thread.join(timeout=5)
        if check:
            assert returncode == 0, f"MCP server exit={returncode}; stderr={''.join(self.stderr_lines)!r}"
            for line in self.raw_stdout_lines:
                parsed = json.loads(line)
                assert isinstance(parsed, dict) and parsed.get("jsonrpc") == "2.0", line

    def __enter__(self) -> "McpServerProcess":
        return self

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> bool:
        if exc_type is not None:
            try:
                self.close(check=False)
            except Exception:  # noqa: BLE001 - never mask the original assertion failure
                pass
            return False
        self.close(check=True)
        return False


def cli_job_status(job_id: str, env: dict[str, str]) -> dict[str, Any]:
    data = ok_data(run_cli(["status", job_id], env), "status")
    assert data["job"]["job_id"] == job_id
    return data


def wait_for_cli_status(
    job_id: str,
    env: dict[str, str],
    expected: set[str],
    *,
    timeout: float = 30.0,
) -> dict[str, Any]:
    deadline = time.monotonic() + timeout
    last: dict[str, Any] | None = None
    while time.monotonic() < deadline:
        last = cli_job_status(job_id, env)["job"]
        if last["status"] in expected:
            return last
        time.sleep(0.1)
    raise AssertionError(f"job {job_id} did not reach {sorted(expected)} within {timeout}s; last={last}")


# --------------------------------------------------------------------------- 1. CLI full lifecycle
def test_cli_full_lifecycle_exposes_timeline_degradation_and_artifacts(tmp_path: Path) -> None:
    env = make_env(tmp_path, extra={"SILICONFLOW_API_KEY": SECRET_VALUE})

    # doctor is read-only: no DB and no agent directory are created, secrets are booleans only
    doctor = ok_data(run_cli(["doctor"], env), "doctor", single_line=True)
    assert SECRET_VALUE not in json.dumps(doctor, ensure_ascii=False)
    assert doctor["ready"] is True
    assert [check["id"] for check in doctor["checks"]] == EXPECTED_CHECK_IDS
    assert [check["id"] for check in doctor["checks"] if check["required"]] == [
        "python",
        "db_readable",
        "db_integrity",
        "db_schema",
    ]
    assert doctor["runtime"]["db_exists"] is False
    assert doctor["runtime"]["runner"] == {"module": "app.agent.testing", "callable": "fake_run_quickread"}
    assert doctor["queue"] == {"queued": 0, "running": 0, "completed": 0, "failed": 0, "cancelled": 0}
    assert doctor["secrets_present"]["SILICONFLOW_API_KEY"] is True
    assert set(doctor["secrets_present"]) == {
        "SILICONFLOW_API_KEY",
        "DASHSCOPE_API_KEY",
        "VIVID_VISION_API_KEY",
        "VIVID_BILI_COOKIE",
        "BILI_SESSDATA",
    }
    assert all(isinstance(value, bool) for value in doctor["secrets_present"].values())
    assert doctor["inputs"]["local_file"] is True
    assert doctor["backends"]["resume_stages"] == ["transcription", "summarize", "calibrate", "render", "artifacts"]
    db_path = tmp_path / "data" / "agent" / "agent.db"
    assert db_path.exists() is False

    # The native CLI is always JSON: there is no --json switch (argparse rejects it as usage_error)
    no_json_flag = run_cli(["doctor", "--json"], env)
    usage = err_envelope(no_json_flag, "doctor", "usage_error", 2)
    assert usage["retryable"] is False and "--json" in usage["message"]
    assert db_path.exists() is False

    # run: synchronous convenience over submit + wait, compact single-document stdout
    run_args = [
        "run",
        "fake://ok",
        "--format",
        "both",
        "--project-name",
        "E2E CLI Project",
        "--language",
        "zh",
        "--idempotency-key",
        "e2e-cli-key-1",
    ]
    run_data = ok_data(run_cli(run_args, env), "run", single_line=True)
    job = run_data["job"]
    job_id = job["job_id"]
    assert job_id.startswith("job_") and len(job_id) == 20
    assert job["status"] == "completed" and job["stage"] == "completed" and job["progress"] == 100
    assert job["title"] == "E2E CLI Project"
    assert job["source"] == "fake://ok" and job["platform"] == "fake"
    assert job["result_available"] is True and job["degraded"] is False and job["error"] is None
    assert job["idempotency_key"] == "e2e-cli-key-1"
    for field in ("created_at", "updated_at", "started_at", "finished_at"):
        assert_utc_z(job[field])
    assert job["workdir"] and Path(job["workdir"]).is_dir()
    assert job["resume"] == {
        "available": True,
        "stages": ["transcription", "summarize", "calibrate", "render", "artifacts"],
        "suggested_stage": "summarize",
    }
    assert db_path.exists() is True

    # idempotency: identical submit returns the same job (created=false); a different request conflicts
    duplicate = ok_data(run_cli(["submit", *run_args[1:]], env), "submit")
    assert duplicate["created"] is False and duplicate["job"]["job_id"] == job_id
    conflict_args = [
        "submit",
        "fake://ok",
        "--format",
        "both",
        "--project-name",
        "Different Project",
        "--idempotency-key",
        "e2e-cli-key-1",
    ]
    conflict = err_envelope(run_cli(conflict_args, env), "submit", "idempotency_conflict", 4)
    assert conflict["details"] == {"existing_job_id": job_id}

    # wait (timeout 0 = poll once)
    waited = ok_data(run_cli(["wait", job_id, "--timeout", "0"], env), "wait")
    assert waited["timed_out"] is False and waited["job"]["status"] == "completed"
    assert isinstance(waited["waited_ms"], int) and waited["waited_ms"] >= 0

    # status + event stream
    status = cli_job_status(job_id, env)
    events = cli_job_status_with_events(job_id, env, limit=100)
    assert len(events) >= 10
    assert status["events"] == events[-10:], "status default event_limit is the 10 most recent events"
    seqs = [event["seq"] for event in events]
    assert seqs == sorted(seqs) and len(seqs) == len(set(seqs))
    stages = [event["stage"] for event in events]
    assert stages[0] == "queued"
    for expected_stage in ("queued", "preparing", "summarize", "artifacts", "completed"):
        assert expected_stage in stages, stages
    assert stages[-1] == "completed"
    for event in events:
        assert set(event) == {"seq", "ts", "stage", "message", "data"}
        assert_utc_z(event["ts"])
        assert isinstance(event["message"], str)
        assert event["data"] is None or isinstance(event["data"], dict)
    assert cli_job_status_with_events(job_id, env, limit=0) == []
    recent = ok_data(run_cli(["status", job_id, "--events", "3"], env), "status")
    assert recent["events"] == events[-3:]

    # events pagination via after_seq
    collected: list[dict[str, Any]] = []
    after_seq = 0
    for _ in range(50):
        page = ok_data(run_cli(["events", job_id, "--after-seq", str(after_seq), "--limit", "3"], env), "events")
        assert len(page["events"]) <= 3
        assert [item["seq"] for item in page["events"]] == sorted(item["seq"] for item in page["events"])
        collected.extend(page["events"])
        if page["next_after_seq"] is None:
            break
        assert page["next_after_seq"] == page["events"][-1]["seq"]
        after_seq = page["next_after_seq"]
    else:  # pragma: no cover - defensive
        raise AssertionError("event pagination did not terminate")
    assert [item["seq"] for item in collected] == seqs

    # list / stats
    listed = ok_data(run_cli(["list", "--status", "completed", "--limit", "100"], env), "list")
    assert listed["next_cursor"] is None
    assert [item["job_id"] for item in listed["jobs"]] == [job_id]
    assert listed["stats"] == {"queued": 0, "running": 0, "completed": 1, "failed": 0, "cancelled": 0}
    failed_list = ok_data(run_cli(["list", "--status", "failed"], env), "list")
    assert failed_list["jobs"] == []

    # result projection: transcript/rendered are opt-in; degradation is structured
    result_data = ok_data(run_cli(["result", job_id], env), "result")
    result = result_data["result"]
    assert set(result) == {
        "source",
        "summary",
        "calibration",
        "degradation",
        "diagnostics",
        "failure_chain",
        "error_summary",
        "artifacts",
    }
    assert result["source"] == {"raw_source": "fake://ok", "platform": "fake", "title": "E2E CLI Project"}
    assert result["degradation"]["legacy"] is False
    assert_degradation_shape(result["degradation"]["summary"])
    assert_degradation_shape(result["degradation"]["calibration"])
    assert result["degradation"]["summary"]["degraded"] is False
    assert result["degradation"]["summary"]["provider_fallback"] is False
    assert result["degradation"]["summary"]["strategy"] == "single_pass"
    assert result["degradation"]["summary"]["truncated"] is False
    assert result["degradation"]["summary"]["coverage"]["complete"] is True
    assert result["degradation"]["summary"]["coverage"]["chunks_total"] == 1
    assert result["degradation"]["summary"]["coverage"]["chunks_used"] == 1
    assert result["degradation"]["summary"]["reasons"] == []
    assert result["summary"]["provider"] == "fake-provider"
    assert result["calibration"]["degradation"]["degraded"] is False
    assert result["error_summary"]["has_issues"] is False
    full_result = ok_data(
        run_cli(["result", job_id, "--include-transcript", "--include-rendered"], env), "result"
    )["result"]
    assert full_result["rendered"].startswith("# E2E CLI Project")
    assert full_result["transcript"]["text"].strip()
    assert full_result["transcript"]["timeline"]["status"] == "available"
    assert len(full_result["transcript"]["segments"]) == 2

    # transcript projection + segmentation
    transcript = ok_data(run_cli(["transcript", job_id], env), "transcript")
    assert transcript["job_id"] == job_id and transcript["status"] == "completed"
    assert transcript["acquisition_method"] == "fake"
    assert transcript["segments"] == [] and transcript["segments_total"] == 2
    assert transcript["next_segment_offset"] is None
    timeline = transcript["timeline"]
    assert timeline == {
        "unit": "milliseconds",
        "status": "available",
        "source": "whisper",
        "segment_count": 2,
        "covered_ms": 42000,
        "media_duration_ms": 42000,
        "reason": None,
        "legacy": False,
    }
    assert transcript["text"].strip()
    transcript_page = ok_data(
        run_cli(["transcript", job_id, "--include-segments", "--limit", "1"], env), "transcript"
    )
    assert [item["index"] for item in transcript_page["segments"]] == [0]
    assert transcript_page["next_segment_offset"] == 1
    assert_degradation_shape(result["degradation"]["summary"])  # untouched by transcript reads
    transcript_tail = ok_data(
        run_cli(["transcript", job_id, "--include-segments", "--offset", "1", "--limit", "1"], env),
        "transcript",
    )
    assert [item["index"] for item in transcript_tail["segments"]] == [1]
    assert transcript_tail["next_segment_offset"] is None
    transcript_all = ok_data(
        run_cli(["transcript", job_id, "--include-segments", "--limit", "500"], env), "transcript"
    )
    assert len(transcript_all["segments"]) == 2
    for index, segment in enumerate(transcript_all["segments"]):
        assert_segment_shape(segment)
        assert segment["index"] == index and segment["source"] == "whisper"
        assert segment["text"] in transcript["text"]
        if index:
            assert segment["start_ms"] >= transcript_all["segments"][index - 1]["end_ms"]

    segments_page = ok_data(run_cli(["segments", job_id, "--limit", "1"], env), "segments")
    assert segments_page["total"] == 2 and len(segments_page["segments"]) == 1
    assert segments_page["next_offset"] == 1
    assert segments_page["timeline"] == timeline
    segments_rest = ok_data(run_cli(["segments", job_id, "--offset", "1", "--limit", "10"], env), "segments")
    assert [item["index"] for item in segments_rest["segments"]] == [1]
    assert segments_rest["next_offset"] is None

    # summary/calibration projection
    summary = ok_data(run_cli(["summary", job_id], env), "summary")
    assert summary["job_id"] == job_id
    assert summary["summary"]["provider"] == "fake-provider"
    assert summary["summary"]["degradation"] == result["degradation"]["summary"]
    assert summary["calibration"]["provider"] == "fake-provider"
    assert summary["calibration"]["degradation"] == result["degradation"]["calibration"]

    # artifact listing and bounded reads/exports
    listing = ok_data(run_cli(["artifacts", job_id], env), "artifacts")
    assert listing["job_id"] == job_id and listing["workdir"] == job["workdir"]
    by_name = {item["name"]: item for item in listing["artifacts"]}
    assert EXPECTED_ARTIFACTS <= set(by_name), sorted(set(by_name))
    for name, item in by_name.items():
        assert set(item) == {"name", "kind", "path", "relative_path", "media_type", "exists", "bytes", "text"}, name
        assert item["name"] == name and item["exists"] is True
        assert item["kind"] in {"file", "dir"}
    assert by_name["thumbnail_png"]["text"] is False and by_name["thumbnail_png"]["kind"] == "file"
    assert by_name["artifacts_dir"]["kind"] == "dir" and by_name["artifacts_dir"]["text"] is False
    for text_name in ("summary_json", "transcript_segments_json", "quickread_markdown", "checkpoint_json"):
        assert by_name[text_name]["text"] is True, text_name

    inline = ok_data(run_cli(["artifact", job_id, "transcript_segments_json"], env), "artifact")
    assert set(inline) == {"job_id", "name", "path", "media_type", "bytes", "encoding", "truncated", "content"}
    assert inline["job_id"] == job_id and inline["name"] == "transcript_segments_json"
    assert inline["encoding"] == "utf-8" and inline["truncated"] is False
    assert inline["media_type"] == "application/json"
    segments_payload = json.loads(inline["content"])
    assert segments_payload["timeline"] == timeline
    assert segments_payload["segments"] == transcript_all["segments"]

    summary_inline = ok_data(run_cli(["artifact", job_id, "summary_json"], env), "artifact")
    summary_payload = json.loads(summary_inline["content"])
    assert summary_payload["degradation"]["degraded"] is False
    assert summary_payload["provider"] == "fake-provider"

    clipped = ok_data(
        run_cli(["artifact", job_id, "summary_json", "--max-bytes", "12"], env), "artifact"
    )
    assert clipped["truncated"] is True and len(clipped["content"].encode("utf-8")) <= 12

    binary = err_envelope(
        run_cli(["artifact", job_id, "thumbnail_png"], env), "artifact", "artifact_not_text", 2
    )
    assert binary["details"] == {"name": "thumbnail_png"}
    directory = err_envelope(
        run_cli(["artifact", job_id, "artifacts_dir"], env), "artifact", "artifact_not_file", 2
    )
    assert directory["details"] == {"name": "artifacts_dir"}
    escape = err_envelope(
        run_cli(["artifact", job_id, "../escape"], env), "artifact", "artifact_outside_workdir", 2
    )
    assert escape["details"]["name"] == "../escape"
    missing_artifact = err_envelope(
        run_cli(["artifact", job_id, "no_such_artifact"], env), "artifact", "artifact_not_found", 3
    )
    assert "summary_json" in missing_artifact["details"]["available"]

    export_path = tmp_path / "export" / "summary.json"
    exported = ok_data(
        run_cli(["artifact", job_id, "summary_json", "--out", str(export_path)], env), "artifact"
    )
    assert exported["saved_to"] == str(export_path.resolve())
    assert exported["bytes"] == export_path.stat().st_size
    assert json.loads(export_path.read_text(encoding="utf-8"))["provider"] == "fake-provider"
    exists_error = err_envelope(
        run_cli(["artifact", job_id, "summary_json", "--out", str(export_path)], env),
        "artifact",
        "artifact_exists",
        4,
    )
    assert exists_error["details"]["path"] == str(export_path)
    overwritten = ok_data(
        run_cli(["artifact", job_id, "summary_json", "--out", str(export_path), "--overwrite"], env),
        "artifact",
    )
    assert overwritten["bytes"] == export_path.stat().st_size
    assert SECRET_VALUE not in export_path.read_text(encoding="utf-8")

    # error envelopes and exit codes for missing/non-completed resources
    missing_job = err_envelope(run_cli(["status", "job_0000000000000000"], env), "status", "job_not_found", 3)
    assert missing_job["details"] == {"job_id": "job_0000000000000000"}
    err_envelope(run_cli(["result", "job_0000000000000000"], env), "result", "job_not_found", 3)
    bad_events = err_envelope(
        run_cli(["status", job_id, "--events", "101"], env), "status", "invalid_argument", 2
    )
    assert bad_events["details"]["param"] == "event_limit"


def cli_job_status_with_events(job_id: str, env: dict[str, str], *, limit: int) -> list[dict[str, Any]]:
    data = ok_data(run_cli(["status", job_id, "--events", str(limit)], env), "status")
    assert data["job"]["job_id"] == job_id
    return data["events"]


# --------------------------------------------------------------------------- 2. CLI + MCP shared state
def test_cli_and_mcp_share_database_and_degradation_diagnostics(tmp_path: Path) -> None:
    env = make_env(tmp_path, extra={"SILICONFLOW_API_KEY": SECRET_VALUE})
    submitted = ok_data(
        run_cli(
            [
                "submit",
                "fake://degraded",
                "--format",
                "both",
                "--project-name",
                "Degraded CLI Job",
                "--idempotency-key",
                "cli-degraded-1",
            ],
            env,
        ),
        "submit",
    )
    assert submitted["created"] is True
    job_id = submitted["job"]["job_id"]
    assert submitted["job"]["status"] in {"queued", "running", "completed"}

    with McpServerProcess(env) as server:
        init = server.rpc_result(
            "initialize",
            {
                "protocolVersion": "2025-06-18",
                "capabilities": {},
                "clientInfo": {"name": "vivid-e2e-test", "version": "0.1.0"},
            },
        )
        assert init["protocolVersion"] == "2025-06-18"
        assert init["capabilities"] == {
            "tools": {"listChanged": False},
            "resources": {"listChanged": False, "subscribe": False},
        }
        assert init["serverInfo"]["name"] == "vivid"
        assert isinstance(init["serverInfo"]["version"], str) and init["serverInfo"]["version"]
        assert "vivid_submit" in init["instructions"]
        fallback = server.rpc_result("initialize", {"protocolVersion": "1999-01-01"})
        assert fallback["protocolVersion"] == "2025-06-18"

        # notifications must produce no response; the next response belongs to the ping request
        server.notify("notifications/initialized", {})
        ping = server.request("ping")
        assert ping["result"] == {}
        assert server.rpc_result("resources/list") == {"resources": []}

        tools_result = server.rpc_result("tools/list")
        tools = tools_result["tools"]
        assert [tool["name"] for tool in tools] == EXPECTED_TOOLS
        for tool in tools:
            assert isinstance(tool["description"], str) and tool["description"]
            schema = tool["inputSchema"]
            assert schema["type"] == "object" and schema["additionalProperties"] is False
            assert isinstance(schema["required"], list)
            for key in schema["required"]:
                assert key in schema["properties"], (tool["name"], key)
            assert set(tool["annotations"]) == {
                "title",
                "readOnlyHint",
                "destructiveHint",
                "idempotentHint",
                "openWorldHint",
            }
        by_name = {tool["name"]: tool for tool in tools}
        assert by_name["vivid_submit"]["inputSchema"]["required"] == ["source"]
        assert by_name["vivid_submit"]["annotations"]["openWorldHint"] is True
        assert by_name["vivid_cancel"]["annotations"]["destructiveHint"] is True
        assert by_name["vivid_read_artifact"]["inputSchema"]["properties"]["name"]["pattern"] == "^[a-z0-9_]+$"
        assert "idempotency_key" in by_name["vivid_submit"]["inputSchema"]["properties"]

        templates = server.rpc_result("resources/templates/list")["resourceTemplates"]
        assert [template["uriTemplate"] for template in templates] == EXPECTED_TEMPLATES
        for template in templates:
            assert template["mimeType"] == "application/json"
            assert isinstance(template["name"], str) and template["name"]

        # MCP observes the job submitted by the CLI
        waited = server.tool_ok("vivid_wait", {"job_id": job_id, "timeout_s": 60}, timeout=90)
        assert waited["timed_out"] is False
        mcp_job = waited["job"]
        assert mcp_job["job_id"] == job_id and mcp_job["status"] == "completed"
        assert mcp_job["title"] == "Degraded CLI Job"
        assert mcp_job["degraded"] is True and mcp_job["result_available"] is True
        assert mcp_job["error"] is None
        status = server.tool_ok("vivid_status", {"job_id": job_id, "event_limit": 5})
        assert status["job"]["status"] == "completed"
        assert [item["seq"] for item in status["events"]] == sorted(item["seq"] for item in status["events"])
        assert status["events"][-1]["stage"] == "completed"

        # explicit degradation diagnostics for the rule-based fallback
        summary = server.tool_ok("vivid_summary", {"job_id": job_id})
        assert summary["summary"]["provider"] == "rule-based fallback"
        degradation = summary["summary"]["degradation"]
        assert_degradation_shape(degradation)
        assert degradation["degraded"] is True and degradation["provider_fallback"] is True
        assert degradation["strategy"] == "rule_based_fallback"
        assert degradation["truncated"] is False
        assert degradation["legacy"] is False
        assert degradation["coverage"]["complete"] is True
        assert degradation["coverage"]["input_chars"] == degradation["coverage"]["covered_chars"]
        assert [reason["code"] for reason in degradation["reasons"]] == ["summary_provider_not_configured"]
        calibration_degradation = summary["calibration"]["degradation"]
        assert_degradation_shape(calibration_degradation)
        assert calibration_degradation["degraded"] is True
        assert calibration_degradation["provider_fallback"] is True
        assert calibration_degradation["strategy"] == "rule_based_fallback"

        result = server.tool_ok("vivid_result", {"job_id": job_id})
        assert result["job"]["degraded"] is True
        assert result["result"]["degradation"]["legacy"] is False
        assert result["result"]["degradation"]["summary"] == degradation
        assert result["result"]["degradation"]["calibration"] == calibration_degradation
        assert "transcript" not in result["result"] and "rendered" not in result["result"]
        full = server.tool_ok(
            "vivid_result", {"job_id": job_id, "include_transcript": True, "include_rendered": True}
        )
        assert full["result"]["rendered"].startswith("# Degraded CLI Job")
        assert full["result"]["transcript"]["timeline"]["status"] == "available"

        # timeline / segments via MCP
        transcript = server.tool_ok("vivid_transcript", {"job_id": job_id})
        assert transcript["segments"] == [] and transcript["segments_total"] == 2
        assert transcript["timeline"]["status"] == "available"
        assert transcript["timeline"]["source"] == "whisper"
        assert transcript["timeline"]["unit"] == "milliseconds"
        transcript_segments = server.tool_ok(
            "vivid_transcript", {"job_id": job_id, "include_segments": True, "limit": 10}
        )
        assert transcript_segments["next_segment_offset"] is None
        assert len(transcript_segments["segments"]) == 2
        for index, segment in enumerate(transcript_segments["segments"]):
            assert_segment_shape(segment)
            assert segment["index"] == index
        segments = server.tool_ok("vivid_segments", {"job_id": job_id, "offset": 0, "limit": 1})
        assert segments["total"] == 2 and len(segments["segments"]) == 1
        assert segments["next_offset"] == 1
        assert segments["timeline"] == transcript["timeline"]

        # artifacts through MCP are read-only and stay inside the job workdir
        artifacts = server.tool_ok("vivid_artifacts", {"job_id": job_id})
        names = {item["name"] for item in artifacts["artifacts"]}
        assert {"summary_json", "transcript_segments_json", "thumbnail_png", "checkpoint_json"} <= names
        inline = server.tool_ok("vivid_read_artifact", {"job_id": job_id, "name": "summary_json"})
        inline_payload = json.loads(inline["content"])
        assert inline_payload["provider"] == "rule-based fallback"
        assert inline_payload["degradation"]["degraded"] is True
        assert inline_payload["degradation"]["legacy"] is False
        assert SECRET_VALUE not in inline["content"]
        not_text = server.tool_err("vivid_read_artifact", {"job_id": job_id, "name": "thumbnail_png"})
        assert not_text["code"] == "artifact_not_text"
        missing = server.tool_err("vivid_read_artifact", {"job_id": job_id, "name": "never_written"})
        assert missing["code"] == "artifact_not_found"
        assert "summary_json" in missing["details"]["available"]

        # protocol and schema errors
        bad_name = server.rpc_error(
            "tools/call", {"name": "vivid_read_artifact", "arguments": {"job_id": job_id, "name": "../escape"}}
        )
        assert bad_name["code"] == -32602 and bad_name["data"]["code"] == "invalid_argument"
        unknown_tool = server.rpc_error("tools/call", {"name": "vivid_not_a_tool", "arguments": {}})
        assert unknown_tool["code"] == -32602
        missing_arg = server.rpc_error("tools/call", {"name": "vivid_status", "arguments": {}})
        assert missing_arg["code"] == -32602 and missing_arg["data"]["code"] == "invalid_argument"
        extra_arg = server.rpc_error(
            "tools/call", {"name": "vivid_status", "arguments": {"job_id": job_id, "unknown": 1}}
        )
        assert extra_arg["code"] == -32602
        unknown_method = server.rpc_error("vivid/no_such_method")
        assert unknown_method["code"] == -32601
        job_not_found = server.tool_err("vivid_status", {"job_id": "job_missing"})
        assert job_not_found["code"] == "job_not_found" and job_not_found["retryable"] is False

        # resources mirror the tool views
        resource_result = server.read_resource(f"vivid://jobs/{job_id}/result")
        assert resource_result["job"]["job_id"] == job_id
        # the result resource is vivid_result's data.result plus the JobView
        assert resource_result["degradation"]["summary"] == degradation
        assert resource_result["source"]["title"] == "Degraded CLI Job"
        resource_transcript = server.read_resource(f"vivid://jobs/{job_id}/transcript")
        assert resource_transcript["timeline"]["status"] == "available"
        assert len(resource_transcript["segments"]) == 2
        resource_summary = server.read_resource(f"vivid://jobs/{job_id}/summary")
        assert resource_summary["summary"]["degradation"]["degraded"] is True
        resource_segments = server.read_resource(f"vivid://jobs/{job_id}/segments")
        assert resource_segments["total"] == 2
        resource_artifacts = server.read_resource(f"vivid://jobs/{job_id}/artifacts")
        assert any(item["name"] == "summary_json" for item in resource_artifacts["artifacts"])
        missing_resource = server.rpc_error("resources/read", {"uri": "vivid://jobs/job_missing/result"})
        assert missing_resource["code"] == -32002 and missing_resource["data"]["code"] == "job_not_found"
        bad_resource = server.rpc_error("resources/read", {"uri": "vivid://jobs/x/unknown"})
        assert bad_resource["code"] == -32002

        # reverse direction: submit via MCP, observe via CLI on the same database
        mcp_submit_args = {"source": "fake://ok", "project_name": "MCP Submitted Job", "idempotency_key": "mcp-e2e-1"}
        mcp_submitted = server.tool_ok("vivid_submit", mcp_submit_args)
        assert mcp_submitted["created"] is True
        mcp_job_id = mcp_submitted["job"]["job_id"]
        duplicate = server.tool_ok("vivid_submit", mcp_submit_args)
        assert duplicate["created"] is False and duplicate["job"]["job_id"] == mcp_job_id
        conflict = server.tool_err(
            "vivid_submit", {"source": "fake://ok", "project_name": "Other", "idempotency_key": "mcp-e2e-1"}
        )
        assert conflict["code"] == "idempotency_conflict"
        assert conflict["details"] == {"existing_job_id": mcp_job_id}
        mcp_done = server.tool_ok("vivid_wait", {"job_id": mcp_job_id, "timeout_s": 60}, timeout=90)
        assert mcp_done["timed_out"] is False and mcp_done["job"]["status"] == "completed"
        assert mcp_done["job"]["degraded"] is False

        cli_status = cli_job_status(mcp_job_id, env)
        assert cli_status["job"]["status"] == "completed"
        assert cli_status["job"]["title"] == "MCP Submitted Job"
        cli_summary = ok_data(run_cli(["summary", mcp_job_id], env), "summary")
        assert cli_summary["summary"]["provider"] == "fake-provider"
        assert cli_summary["summary"]["degradation"]["degraded"] is False
        assert cli_summary["summary"]["degradation"]["legacy"] is False
        cli_result = ok_data(run_cli(["result", mcp_job_id], env), "result")
        assert cli_result["result"]["source"]["title"] == "MCP Submitted Job"
        cli_list = ok_data(run_cli(["list", "--limit", "100"], env), "list")
        assert {item["job_id"] for item in cli_list["jobs"]} == {job_id, mcp_job_id}
        assert cli_list["stats"]["completed"] == 2

        # ping still works and EOF shuts the server down cleanly (checked by __exit__)
        assert server.rpc_result("ping") == {}


# --------------------------------------------------------------------------- 3. cancel / resume / retry
def test_cancel_resume_and_retry_lifecycle_across_cli_and_mcp(tmp_path: Path) -> None:
    env = make_env(tmp_path)

    with McpServerProcess(env) as server:
        server.rpc_result(
            "initialize",
            {"protocolVersion": "2025-06-18", "capabilities": {}, "clientInfo": {"name": "e2e", "version": "1"}},
        )
        server.notify("notifications/initialized", {})

        # --- cancel a running job -------------------------------------------------
        started = time.monotonic()
        slow_submit = ok_data(run_cli(["submit", "fake://slow", "--project-name", "Slow Job"], env), "submit")
        assert time.monotonic() - started < 15.0, "submit must return before the job finishes"
        slow_id = slow_submit["job"]["job_id"]
        assert slow_submit["job"]["status"] in {"queued", "running"}
        assert slow_submit["job"]["result_available"] is False

        running = wait_for_cli_status(slow_id, env, {"running"})
        assert running["status"] == "running" and running["finished_at"] is None
        assert running["progress"] < 100

        # resume/retry refuse non-terminal parents
        not_terminal_resume = err_envelope(
            run_cli(["resume", slow_id], env), "resume", "job_not_terminal", 4
        )
        assert not_terminal_resume["details"] == {"status": "running"}
        not_terminal_retry = err_envelope(run_cli(["retry", slow_id], env), "retry", "job_not_terminal", 4)
        assert not_terminal_retry["details"] == {"status": "running"}

        # wait is bounded and does not fail the job; timed_out is data, not an error
        waited = server.tool_ok("vivid_wait", {"job_id": slow_id, "timeout_s": 0.2})
        assert waited["timed_out"] is True and waited["job"]["status"] in {"queued", "running"}
        assert isinstance(waited["waited_ms"], int) and waited["waited_ms"] >= 100

        cancelled = server.tool_ok("vivid_cancel", {"job_id": slow_id})
        assert cancelled["changed"] is True
        cancelled_job = cancelled["job"]
        assert cancelled_job["status"] == "cancelled" and cancelled_job["error"] is None
        assert_utc_z(cancelled_job["finished_at"])

        # cancellation is idempotent and terminal
        again = server.tool_ok("vivid_cancel", {"job_id": slow_id})
        assert again["changed"] is False and again["job"]["status"] == "cancelled"
        wait_cli = ok_data(run_cli(["wait", slow_id, "--timeout", "5"], env), "wait")
        assert wait_cli["timed_out"] is False and wait_cli["job"]["status"] == "cancelled"
        event_stages = [event["stage"] for event in cli_job_status_with_events(slow_id, env, limit=100)]
        assert "cancel_requested" in event_stages and "cancelled" in event_stages
        not_completed = server.tool_err("vivid_result", {"job_id": slow_id})
        assert not_completed["code"] == "job_not_completed" and not_completed["details"] == {"status": "cancelled"}
        not_completed_resource = server.rpc_error("resources/read", {"uri": f"vivid://jobs/{slow_id}/result"})
        assert not_completed_resource["code"] == -32002
        assert not_completed_resource["data"]["code"] == "job_not_completed"
        # the cancelled fake://slow run never wrote a checkpoint, so there is nothing to resume from
        slow_after_cancel = cli_job_status(slow_id, env)["job"]
        assert slow_after_cancel["resume"] == {"available": False, "stages": [], "suggested_stage": None}
        if slow_after_cancel["workdir"] and Path(slow_after_cancel["workdir"]).is_dir():
            no_stage = err_envelope(run_cli(["resume", slow_id], env), "resume", "stage_unavailable", 4)
            assert no_stage["details"]["available_stages"] == []
        else:
            no_workdir = err_envelope(run_cli(["resume", slow_id], env), "resume", "workdir_missing", 4)
            assert no_workdir["details"]["workdir"] in (None, "")
        # a cancelled job is terminal, so retry is allowed and starts a fresh child
        retried_cancelled = server.tool_ok("vivid_retry", {"job_id": slow_id})
        assert retried_cancelled["created"] is True and retried_cancelled["parent_job_id"] == slow_id
        retried_cancelled_job = retried_cancelled["job"]
        assert retried_cancelled_job["status"] in {"queued", "running"}
        assert retried_cancelled_job["relation"] == {"kind": "retry", "parent_job_id": slow_id}
        cancelled_child_id = retried_cancelled_job["job_id"]
        cancelled_child = server.tool_ok("vivid_cancel", {"job_id": cancelled_child_id})
        assert cancelled_child["job"]["status"] == "cancelled"
        parent_after_retry = cli_job_status(slow_id, env)["job"]
        assert parent_after_retry["status"] == "cancelled" and parent_after_retry["relation"] is None

        # --- failed job -> resume validation, dedupe and execution ---------------
        fail_submit = ok_data(run_cli(["submit", "fake://fail", "--project-name", "Failing Job"], env), "submit")
        fail_id = fail_submit["job"]["job_id"]
        fail_waited = server.tool_ok("vivid_wait", {"job_id": fail_id, "timeout_s": 60}, timeout=90)
        assert fail_waited["timed_out"] is False
        failed_job = fail_waited["job"]
        assert failed_job["status"] == "failed"
        assert failed_job["error"]["code"] == "pipeline_failed"
        assert failed_job["error"]["retryable"] is True
        assert "fake pipeline failure" in failed_job["error"]["message"]
        assert failed_job["degraded"] is None and failed_job["result_available"] is False
        assert failed_job["workdir"] and Path(failed_job["workdir"]).is_dir()
        assert failed_job["resume"]["available"] is True
        assert "summarize" in failed_job["resume"]["stages"]
        assert failed_job["resume"]["suggested_stage"] == "summarize"
        assert "artifacts" not in failed_job["resume"]["stages"]

        fail_not_completed = server.tool_err("vivid_result", {"job_id": fail_id})
        assert fail_not_completed["code"] == "job_not_completed"
        fail_not_cancellable = server.tool_err("vivid_cancel", {"job_id": fail_id})
        assert fail_not_cancellable["code"] == "job_not_cancellable"
        assert fail_not_cancellable["details"] == {"status": "failed"}

        unavailable = err_envelope(
            run_cli(["resume", fail_id, "--stage", "artifacts"], env), "resume", "stage_unavailable", 4
        )
        assert unavailable["details"]["available_stages"] == failed_job["resume"]["stages"]
        assert unavailable["details"]["suggested_stage"] == "summarize"

        resume_args = ["resume", fail_id, "--stage", "summarize", "--idempotency-key", "resume-e2e-key"]
        resumed = ok_data(run_cli(resume_args, env), "resume")
        assert resumed["created"] is True and resumed["parent_job_id"] == fail_id
        resumed_job = resumed["job"]
        assert resumed_job["parent_job_id"] == fail_id
        assert resumed_job["relation"] == {"kind": "resume", "parent_job_id": fail_id, "resume_stage": "summarize"}
        resumed_again = ok_data(run_cli(resume_args, env), "resume")
        assert resumed_again["created"] is False and resumed_again["job"]["job_id"] == resumed_job["job_id"]
        resumed_id = resumed_job["job_id"]
        resumed_done = server.tool_ok("vivid_wait", {"job_id": resumed_id, "timeout_s": 60}, timeout=90)
        assert resumed_done["timed_out"] is False
        # fake://fail keeps failing by design, but it must run from the parent workdir
        assert resumed_done["job"]["status"] == "failed"
        assert Path(resumed_done["job"]["workdir"]).resolve() == Path(failed_job["workdir"]).resolve()
        resumed_events = cli_job_status_with_events(resumed_id, env, limit=100)
        assert any(event["stage"] == "prepare" for event in resumed_events)
        assert [event["seq"] for event in resumed_events] == sorted(event["seq"] for event in resumed_events)
        assert resumed_events[0]["stage"] == "queued"
        assert cli_job_status(fail_id, env)["job"]["status"] == "failed"
        fail_retry = server.tool_ok("vivid_retry", {"job_id": fail_id})
        assert fail_retry["created"] is True and fail_retry["job"]["relation"] == {
            "kind": "retry",
            "parent_job_id": fail_id,
        }
        retry_done = server.tool_ok("vivid_wait", {"job_id": fail_retry["job"]["job_id"], "timeout_s": 60}, timeout=90)
        assert retry_done["job"]["status"] == "failed"

        # --- completed parent -> resume creates a working child, parent unchanged -
        ok_job_id = ok_data(
            run_cli(["run", "fake://ok", "--project-name", "Resume Parent"], env), "run"
        )["job"]["job_id"]
        parent_before = cli_job_status_with_events(ok_job_id, env, limit=100)
        parent_view_before = cli_job_status(ok_job_id, env)["job"]
        assert parent_view_before["status"] == "completed"
        assert parent_before[-1]["stage"] == "completed"

        resumed_ok = server.tool_ok("vivid_resume", {"job_id": ok_job_id, "stage": "summarize"})
        assert resumed_ok["created"] is True and resumed_ok["parent_job_id"] == ok_job_id
        resumed_ok_job = resumed_ok["job"]
        assert resumed_ok_job["relation"] == {
            "kind": "resume",
            "parent_job_id": ok_job_id,
            "resume_stage": "summarize",
        }
        resumed_ok_done = server.tool_ok("vivid_wait", {"job_id": resumed_ok_job["job_id"], "timeout_s": 60}, timeout=90)
        assert resumed_ok_done["job"]["status"] == "completed"
        assert Path(resumed_ok_done["job"]["workdir"]).resolve() == Path(parent_view_before["workdir"]).resolve()
        assert resumed_ok_done["job"]["title"] == "Resume Parent"
        assert resumed_ok_done["job"]["degraded"] is False
        child_result = server.tool_ok("vivid_result", {"job_id": resumed_ok_job["job_id"]})
        assert child_result["result"]["degradation"]["summary"]["degraded"] is False

        # retry runs from scratch (fresh workdir) and records only the retry relation
        retried_ok = server.tool_ok("vivid_retry", {"job_id": ok_job_id})
        assert retried_ok["created"] is True and retried_ok["parent_job_id"] == ok_job_id
        retried_job = retried_ok["job"]
        assert retried_job["relation"] == {"kind": "retry", "parent_job_id": ok_job_id}
        retried_done = server.tool_ok("vivid_wait", {"job_id": retried_job["job_id"], "timeout_s": 60}, timeout=90)
        assert retried_done["job"]["status"] == "completed"
        assert retried_done["job"]["title"] == "Resume Parent"
        assert Path(retried_done["job"]["workdir"]).resolve() != Path(parent_view_before["workdir"]).resolve()
        retried_result = server.tool_ok("vivid_result", {"job_id": retried_job["job_id"]})
        assert retried_result["result"]["degradation"]["summary"]["degraded"] is False
        assert retried_result["result"]["summary"]["provider"] == "fake-provider"

        # the parent job is immutable across resume/retry
        parent_after = cli_job_status_with_events(ok_job_id, env, limit=100)
        assert parent_after == parent_before
        assert cli_job_status_with_events(ok_job_id, env, limit=100) == parent_before
        assert cli_job_status(ok_job_id, env)["job"] == parent_view_before

        # --- cursor pagination covers every job in the database ------------------
        expected_ids = {
            slow_id,
            cancelled_child_id,
            fail_id,
            resumed_id,
            fail_retry["job"]["job_id"],
            ok_job_id,
            resumed_ok_job["job_id"],
            retried_job["job_id"],
        }
        seen: list[str] = []
        cursor: str | None = None
        pages = 0
        while True:
            args = ["list", "--limit", "2"]
            if cursor is not None:
                args += ["--cursor", cursor]
            page = ok_data(run_cli(args, env), "list")
            assert len(page["jobs"]) <= 2
            seen.extend(item["job_id"] for item in page["jobs"])
            cursor = page["next_cursor"]
            pages += 1
            assert pages <= 20, "list pagination did not terminate"
            if cursor is None:
                break
        assert len(seen) == len(set(seen))
        assert set(seen) == expected_ids
        assert page["stats"] == {"queued": 0, "running": 0, "completed": 3, "failed": 3, "cancelled": 2}

        bad_cursor = err_envelope(run_cli(["list", "--cursor", "not-a-cursor"], env), "list", "invalid_argument", 2)
        assert bad_cursor["details"]["param"] == "cursor"


# --------------------------------------------------------------------------- 4. projection compatibility
def test_projection_preserves_hierarchical_degradation_and_legacy_payloads(tmp_path: Path) -> None:
    env = make_env(tmp_path)
    run_data = ok_data(run_cli(["run", "fake://ok", "--project-name", "Projection Job"], env), "run")
    job_id = run_data["job"]["job_id"]
    data_dir = tmp_path / "data"
    result_path = data_dir / "agent" / "jobs" / job_id / "result.json"
    assert result_path.is_file()
    workdir = Path(run_data["job"]["workdir"])

    payload = json.loads(result_path.read_text(encoding="utf-8"))
    assert payload["ok"] is True and payload["schema_version"] == "1"
    hierarchical = {
        "degraded": True,
        "provider_fallback": False,
        "strategy": "hierarchical",
        "truncated": True,
        "coverage": {
            "complete": False,
            "chunks_total": 5,
            "chunks_used": 3,
            "input_chars": 50000,
            "covered_chars": 30000,
        },
        "reasons": [{"code": "summary_provider_partial", "message": "3 of 5 chunks contributed"}],
        "legacy": False,
    }
    calibration_degradation = {
        "degraded": True,
        "provider_fallback": False,
        "strategy": "single_pass",
        "truncated": True,
        "coverage": {
            "complete": False,
            "chunks_total": 1,
            "chunks_used": 1,
            "input_chars": 12000,
            "covered_chars": 6000,
        },
        "reasons": [{"code": "legacy_truncation", "message": "prefix only"}],
        "legacy": False,
    }
    payload["result"]["summary"]["degradation"] = hierarchical
    payload["result"]["calibration"]["degradation"] = calibration_degradation
    result_path.write_text(json.dumps(payload, ensure_ascii=False), encoding="utf-8")

    # CLI sees the explicit hierarchical/truncated metadata unchanged and flips the job flag
    summary = ok_data(run_cli(["summary", job_id], env), "summary")
    assert summary["summary"]["degradation"] == hierarchical
    assert summary["calibration"]["degradation"] == calibration_degradation
    result = ok_data(run_cli(["result", job_id], env), "result")
    assert result["result"]["degradation"]["legacy"] is False
    assert result["result"]["degradation"]["summary"] == hierarchical
    assert result["result"]["degradation"]["calibration"] == calibration_degradation
    assert result["job"]["degraded"] is True
    status = cli_job_status(job_id, env)
    assert status["job"]["degraded"] is True
    assert ok_data(run_cli(["list"], env), "list")["jobs"][0]["degraded"] is True

    with McpServerProcess(env) as server:
        server.rpc_result("initialize", {"protocolVersion": "2025-06-18"})
        mcp_summary = server.tool_ok("vivid_summary", {"job_id": job_id})
        assert mcp_summary["summary"]["degradation"] == hierarchical
        assert mcp_summary["calibration"]["degradation"] == calibration_degradation
        mcp_result = server.tool_ok("vivid_result", {"job_id": job_id})
        assert mcp_result["result"]["degradation"]["summary"] == hierarchical
        assert mcp_result["job"]["degraded"] is True
        assert server.tool_ok("vivid_status", {"job_id": job_id})["job"]["degraded"] is True

        # --- legacy payload: no degradation, no timeline/segments artifact --------
        payload = json.loads(result_path.read_text(encoding="utf-8"))
        payload["result"]["summary"].pop("degradation", None)
        payload["result"]["calibration"].pop("degradation", None)
        payload["result"]["summary"]["provider"] = "rule-based fallback"
        payload["result"]["calibration"]["provider"] = "legacy-provider"
        legacy_transcript = payload["result"]["transcript"]
        legacy_transcript.pop("timeline", None)
        legacy_transcript.pop("segments", None)
        legacy_transcript.pop("schema_version", None)
        payload["result"]["files"].pop("transcript_segments_json", None)
        result_path.write_text(json.dumps(payload, ensure_ascii=False), encoding="utf-8")
        segments_artifact = workdir / "artifacts" / "transcript.segments.json"
        if segments_artifact.exists():
            segments_artifact.unlink()

        legacy_summary = ok_data(run_cli(["summary", job_id], env), "summary")
        summary_legacy = legacy_summary["summary"]["degradation"]
        assert_degradation_shape(summary_legacy)
        assert summary_legacy["legacy"] is True
        assert summary_legacy["degraded"] is True and summary_legacy["provider_fallback"] is True
        assert summary_legacy["strategy"] == "rule_based_fallback"
        assert summary_legacy["truncated"] is None
        assert summary_legacy["coverage"]["complete"] is None
        assert [reason["code"] for reason in summary_legacy["reasons"]] == ["legacy_payload"]
        calibration_legacy = legacy_summary["calibration"]["degradation"]
        assert calibration_legacy["legacy"] is True and calibration_legacy["degraded"] is False
        assert calibration_legacy["provider_fallback"] is False
        assert calibration_legacy["strategy"] == "unknown"
        assert calibration_legacy["truncated"] is None
        assert [reason["code"] for reason in calibration_legacy["reasons"]] == ["legacy_payload"]

        legacy_result = ok_data(run_cli(["result", job_id], env), "result")
        assert legacy_result["result"]["degradation"]["legacy"] is True
        assert legacy_result["result"]["degradation"]["summary"] == summary_legacy
        assert legacy_result["result"]["degradation"]["calibration"] == calibration_legacy
        assert legacy_result["job"]["degraded"] is True

        legacy_transcript_cli = ok_data(run_cli(["transcript", job_id], env), "transcript")
        assert legacy_transcript_cli["segments"] == [] and legacy_transcript_cli["segments_total"] == 0
        assert legacy_transcript_cli["text"].strip(), "the authoritative text must be preserved"
        assert legacy_transcript_cli["timeline"] == {
            "unit": "milliseconds",
            "status": "unavailable",
            "source": "none",
            "segment_count": 0,
            "covered_ms": None,
            "media_duration_ms": None,
            "reason": "legacy_payload",
            "legacy": True,
        }
        legacy_segments_cli = ok_data(run_cli(["segments", job_id], env), "segments")
        assert legacy_segments_cli["segments"] == [] and legacy_segments_cli["total"] == 0
        assert legacy_segments_cli["next_offset"] is None
        assert legacy_segments_cli["timeline"]["status"] == "unavailable"

        # the same legacy payload is projected consistently through MCP
        mcp_legacy_summary = server.tool_ok("vivid_summary", {"job_id": job_id})
        assert mcp_legacy_summary["summary"]["degradation"] == summary_legacy
        assert mcp_legacy_summary["calibration"]["degradation"] == calibration_legacy
        mcp_legacy_segments = server.tool_ok("vivid_segments", {"job_id": job_id})
        assert mcp_legacy_segments["total"] == 0 and mcp_legacy_segments["segments"] == []
        assert mcp_legacy_segments["timeline"]["legacy"] is True
        assert mcp_legacy_segments["timeline"]["reason"] == "legacy_payload"
        mcp_legacy_result = server.tool_ok("vivid_result", {"job_id": job_id})
        assert mcp_legacy_result["result"]["degradation"]["legacy"] is True
        assert mcp_legacy_result["job"]["degraded"] is True


# --------------------------------------------------------------------------- 5. legacy entry points
def test_legacy_cli_entrypoints_still_work_offline(tmp_path: Path) -> None:
    env = make_env(tmp_path)

    # legacy human CLI keeps its parser and its --json flag
    legacy_help = run_module("app.cli", ["--help"], env)
    assert legacy_help.returncode == 0, legacy_help.stderr
    assert "Video URL or local file path" in legacy_help.stdout
    assert "--json" in legacy_help.stdout
    assert "Video URL or local file path" not in legacy_help.stderr

    # legacy --json still prints the old [error] line on a missing local source and exits 1
    legacy_data = tmp_path / "legacy-data"
    missing_source = tmp_path / "definitely-missing.mp4"
    legacy_run = run_module(
        "app.cli",
        [str(missing_source), "--json", "--platform", "local", "--data-dir", str(legacy_data)],
        env,
    )
    assert legacy_run.returncode == 1, legacy_run.stdout + legacy_run.stderr
    assert legacy_run.stdout.startswith("[error]")
    assert "Local file does not exist" in legacy_run.stdout
    assert not (legacy_data / "agent").exists(), "legacy CLI must not create the agent database"

    # control CLI help and its JSON paths payload are untouched
    control_help = run_module("app.control_cli", ["--help"], env)
    assert control_help.returncode == 0, control_help.stderr
    assert "paths" in control_help.stdout and "doctor" in control_help.stdout
    control_paths = run_module("app.control_cli", ["paths"], env)
    assert control_paths.returncode == 0, control_paths.stderr
    paths_payload = json.loads(control_paths.stdout)
    assert paths_payload["action"] == "paths"
    assert Path(paths_payload["repo_root"]).resolve() == REPO_ROOT
    assert Path(paths_payload["data"]["default_root"]).resolve() == (tmp_path / "data").resolve()
    assert paths_payload["runtime"]["default_model"]
    assert Path(paths_payload["scripts"]["vivid_tool_ps1"]).is_file()

    # the legacy entries never created an agent task database in the temp data dir
    assert not (tmp_path / "data" / "agent" / "agent.db").exists()


# --------------------------------------------------------------------------- 6. docs / examples consistency
def test_docs_and_examples_match_the_actual_cli_and_mcp_surface() -> None:
    """Guards that docs/agent-native.md and examples/agent-native/ only promise what the code exposes."""
    from app.agent_cli import COMMANDS, build_parser
    from app.mcp_server import RESOURCE_TEMPLATES, TOOLS

    docs_path = REPO_ROOT / "docs" / "agent-native.md"
    examples_dir = REPO_ROOT / "examples" / "agent-native"
    assert docs_path.is_file() and examples_dir.is_dir()
    docs = docs_path.read_text(encoding="utf-8")
    examples_readme = (examples_dir / "README.md").read_text(encoding="utf-8")
    readme = (REPO_ROOT / "README.md").read_text(encoding="utf-8")

    # README entry points
    assert "docs/agent-native.md" in readme and "examples/agent-native/" in readme
    assert "python -m app.agent_cli" in readme and "python -m app.mcp_server --transport stdio" in readme

    # every CLI command and every long option actually defined by the parser is documented
    for command in COMMANDS:
        assert f"`{command}" in docs, f"CLI command {command!r} is not documented"
    parser = build_parser()
    subparsers = next(action for action in parser._actions if hasattr(action, "choices") and action.dest == "command")
    parsers = [parser, *subparsers.choices.values()]
    option_strings: set[str] = set()
    for current in parsers:
        for action in current._actions:
            for option in action.option_strings:
                if option.startswith("--"):
                    option_strings.add(option)
    assert "--json" not in option_strings, "the native CLI intentionally has no --json switch"
    for option in sorted(option_strings):
        assert option in docs, f"CLI option {option!r} is not documented"
    # the legacy --json flag is documented on the old entry point instead
    assert "python -m app.cli" in docs and "--json" in docs
    assert "**没有** `--json` 开关" in docs

    # MCP tools and resource templates are documented with their exact names
    assert [tool["name"] for tool in TOOLS] == EXPECTED_TOOLS
    for tool in TOOLS:
        assert f"`{tool['name']}`" in docs, f"MCP tool {tool['name']!r} is not documented"
    for template in RESOURCE_TEMPLATES:
        assert template["uriTemplate"] in docs, f"resource template {template['uriTemplate']!r} is not documented"

    # documented lifecycle / diagnostic vocabulary is present
    for phrase in (
        "queued",
        "running",
        "completed",
        "failed",
        "cancelled",
        "cancel_requested",
        "resume",
        "retry",
        "transcript_segments_json",
        "summary_provider_partial",
        "partial_input_coverage",
        "input_exceeds_single_pass_budget",
        "rule_based_fallback",
        "degradation",
        "timeline",
        "vivid://jobs/{job_id}/result",
        "stdio",
        "已知限制",
    ):
        assert phrase in docs, f"docs/agent-native.md is missing {phrase!r}"

    # example MCP configs are valid JSON, use stdio, carry no secrets, and only reference the real entry points
    for name, python_fragment in (
        ("mcp.json", ".venv\\Scripts\\python.exe"),
        ("mcp.posix.json", ".venv/bin/python"),
    ):
        raw = (examples_dir / name).read_text(encoding="utf-8")
        config = json.loads(raw)
        server = config["mcpServers"]["vivid"]
        assert server["command"].endswith(python_fragment), server["command"]
        args = server["args"]
        assert args[:3] == ["-m", "app.mcp_server", "--transport"] and args[3] == "stdio"
        assert "--db" in args and "--data-dir" in args
        assert "PYTHONPATH" in server["env"] and "VIVID_DATA_DIR" in server["env"]
        assert SECRET_VALUE not in raw
        assert "SILICONFLOW_API_KEY" not in raw and "sk-" not in raw
        assert server["command"].startswith("C:\\path\\to\\Vivid") or server["command"].startswith("/path/to/Vivid")
        assert name in examples_readme

    env_example = (examples_dir / "env.example").read_text(encoding="utf-8")
    for variable in ("VIVID_DATA_DIR", "VIVID_AGENT_MAX_WORKERS", "VIVID_AGENT_STALE_SECONDS"):
        assert variable in env_example
    # every non-comment assignment in env.example is a non-secret runtime variable or empty
    for line in env_example.splitlines():
        stripped = line.strip()
        if not stripped or stripped.startswith("#"):
            continue
        key, _, value = stripped.partition("=")
        assert key in {
            "VIVID_DATA_DIR",
            "VIVID_AGENT_MAX_WORKERS",
            "VIVID_AGENT_STALE_SECONDS",
            "VIVID_AGENT_RUNNER",
        }, key
        assert value in {"", "./data", "1", "30", "app.agent.testing:fake_run_quickread"}, value

    smoke = (examples_dir / "offline_smoke.ps1").read_text(encoding="utf-8")
    for token in (
        "app.agent_cli",
        '"doctor"',
        '"submit"',
        '"fake://ok"',
        '"fake://degraded"',
        '"fake://slow"',
        '"cancel"',
        "VIVID_AGENT_RUNNER",
        "app.agent.testing:fake_run_quickread",
    ):
        assert token in smoke, f"offline_smoke.ps1 is missing {token!r}"
    assert "--json" not in smoke
    assert "examples/agent-native/offline_smoke.ps1" in docs
    assert "offline_smoke.ps1" in examples_readme
    for file_name in ("mcp.json", "mcp.posix.json", "env.example", "offline_smoke.ps1", "README.md"):
        assert f"examples/agent-native/{file_name}" in docs
