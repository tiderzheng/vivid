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

import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
FAKE_RUNNER = "app.agent.testing:fake_run_quickread"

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

EXPECTED_ANNOTATIONS = {
    "vivid_doctor": (True, False, True, False),
    "vivid_submit": (False, False, True, True),
    "vivid_status": (True, False, True, False),
    "vivid_list_jobs": (True, False, True, False),
    "vivid_wait": (True, False, True, False),
    "vivid_cancel": (False, True, True, False),
    "vivid_resume": (False, False, True, True),
    "vivid_retry": (False, False, True, True),
    "vivid_result": (True, False, True, False),
    "vivid_transcript": (True, False, True, False),
    "vivid_summary": (True, False, True, False),
    "vivid_segments": (True, False, True, False),
    "vivid_artifacts": (True, False, True, False),
    "vivid_read_artifact": (True, False, True, False),
    "vivid_models_list": (True, False, True, False),
    "vivid_models_resolve": (True, False, True, False),
    "vivid_models_test": (False, False, True, True),
}


def make_env(tmp_path: Path, *, db: Path | None = None, extra: dict[str, str] | None = None) -> dict[str, str]:
    env = os.environ.copy()
    for name in ("VIVID_AGENT_DB", "VIVID_AGENT_RUNNER", "VIVID_AGENT_MAX_WORKERS", "VIVID_AGENT_STALE_SECONDS"):
        env.pop(name, None)
    env.pop("CNKI_API_KEY", None)
    env["DSH_HOME"] = str(tmp_path / ".isolated-dsh-home")
    data = tmp_path / "data"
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


class McpProcess:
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
        self._queue: "queue.Queue[str]" = queue.Queue()
        self.stdout_lines: list[str] = []
        self.stderr_lines: list[str] = []
        self._stdout_thread = threading.Thread(target=self._read_stdout, daemon=True)
        self._stderr_thread = threading.Thread(target=self._read_stderr, daemon=True)
        self._stdout_thread.start()
        self._stderr_thread.start()
        self._next_id = 0

    def _read_stdout(self) -> None:
        assert self.proc.stdout is not None
        for line in self.proc.stdout:
            self._queue.put(line)

    def _read_stderr(self) -> None:
        assert self.proc.stderr is not None
        for line in self.proc.stderr:
            self.stderr_lines.append(line)

    def send_raw(self, line: str) -> None:
        assert self.proc.stdin is not None
        self.proc.stdin.write(line + "\n")
        self.proc.stdin.flush()

    def send(self, obj: Any) -> None:
        self.send_raw(json.dumps(obj, ensure_ascii=False))

    def read(self, timeout: float = 30.0) -> dict[str, Any]:
        deadline = time.monotonic() + timeout
        while True:
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                raise AssertionError(
                    f"no MCP response within {timeout}s; stderr={''.join(self.stderr_lines)!r}"
                )
            try:
                line = self._queue.get(timeout=remaining)
            except queue.Empty:
                continue
            self.stdout_lines.append(line)
            assert line.endswith("\n"), f"stdout lines must be newline-delimited: {line!r}"
            parsed = json.loads(line)
            assert isinstance(parsed, dict), f"stdout must only carry JSON-RPC objects: {line!r}"
            assert parsed.get("jsonrpc") == "2.0", parsed
            assert "id" in parsed, parsed
            return parsed

    def call(self, method: str, params: Any = None, *, timeout: float = 30.0) -> dict[str, Any]:
        self._next_id += 1
        request_id = self._next_id
        message: dict[str, Any] = {"jsonrpc": "2.0", "id": request_id, "method": method}
        if params is not None:
            message["params"] = params
        self.send(message)
        response = self.read(timeout=timeout)
        assert response.get("id") == request_id, response
        return response

    def notify(self, method: str, params: Any = None) -> None:
        message: dict[str, Any] = {"jsonrpc": "2.0", "method": method}
        if params is not None:
            message["params"] = params
        self.send(message)

    def initialize(self, protocol_version: str = "2025-06-18") -> dict[str, Any]:
        response = self.call(
            "initialize",
            {
                "protocolVersion": protocol_version,
                "capabilities": {},
                "clientInfo": {"name": "vivid-test", "version": "1.0.0"},
            },
        )
        self.notify("notifications/initialized")
        return response["result"]

    def tool_ok(self, name: str, arguments: dict[str, Any], *, timeout: float = 60.0) -> dict[str, Any]:
        response = self.call("tools/call", {"name": name, "arguments": arguments}, timeout=timeout)
        assert "result" in response, response
        result = response["result"]
        assert set(result) == {"content", "structuredContent", "isError"}
        assert result["isError"] is False, result
        structured = result["structuredContent"]
        assert result["content"][0]["type"] == "text"
        assert json.loads(result["content"][0]["text"]) == structured
        assert structured["ok"] is True
        assert structured["command"] == f"mcp.{name}"
        assert structured["schema_version"] == "1"
        assert isinstance(structured["request_id"], str) and len(structured["request_id"]) == 32
        assert set(structured["meta"]) == {"elapsed_ms", "contract_version"}
        assert "data" in structured and "error" not in structured
        return structured["data"]

    def tool_err(self, name: str, arguments: dict[str, Any], *, timeout: float = 60.0) -> dict[str, Any]:
        response = self.call("tools/call", {"name": name, "arguments": arguments}, timeout=timeout)
        assert "result" in response, response
        result = response["result"]
        assert result["isError"] is True, result
        structured = result["structuredContent"]
        assert result["content"][0]["type"] == "text"
        assert json.loads(result["content"][0]["text"]) == structured
        assert structured["ok"] is False
        assert structured["command"] == f"mcp.{name}"
        assert "error" in structured and "data" not in structured
        assert set(structured["error"]) == {"code", "message", "retryable", "details"}
        return structured["error"]

    def close_stdin(self) -> int:
        assert self.proc.stdin is not None
        self.proc.stdin.close()
        code = self.proc.wait(timeout=20)
        self._stdout_thread.join(timeout=5)
        self._stderr_thread.join(timeout=5)
        return code

    def kill(self) -> None:
        if self.proc.poll() is None:
            self.proc.kill()
            self.proc.wait(timeout=10)


@pytest.fixture()
def server_factory(tmp_path: Path):
    started: list[McpProcess] = []

    def start(*, db: Path | None = None, extra: dict[str, str] | None = None) -> tuple[McpProcess, dict[str, str]]:
        env = make_env(tmp_path, db=db, extra=extra)
        args = ["--transport", "stdio"]
        if db is not None:
            args += ["--db", str(db)]
        process = McpProcess(env, args)
        started.append(process)
        return process, env

    yield start
    for process in started:
        process.kill()


# --------------------------------------------------------------------------- handshake & tool surface
def test_mcp_initialize_ping_tools_list_and_templates(server_factory) -> None:
    server, _env = server_factory()
    init = server.initialize("2025-06-18")
    assert init["protocolVersion"] == "2025-06-18"
    assert init["capabilities"] == {
        "tools": {"listChanged": False},
        "resources": {"listChanged": False, "subscribe": False},
    }
    assert init["serverInfo"]["name"] == "vivid"
    assert init["serverInfo"]["title"] == "Vivid video understanding layer"
    assert isinstance(init["serverInfo"]["version"], str) and init["serverInfo"]["version"]
    assert isinstance(init.get("instructions"), str)

    # older supported version is echoed; unknown version negotiates to the latest
    older = server.call(
        "initialize", {"protocolVersion": "2024-11-05", "capabilities": {}, "clientInfo": {"name": "t", "version": "1"}}
    )
    assert older["result"]["protocolVersion"] == "2024-11-05"
    unknown = server.call("initialize", {"protocolVersion": "1999-01-01"}, timeout=10)
    assert unknown["result"]["protocolVersion"] == "2025-06-18"

    # no response for notifications: next frame belongs to the ping request
    server.notify("notifications/initialized")
    server.notify("notifications/cancelled", {"requestId": 42})
    ping = server.call("ping")
    assert ping["result"] == {}

    tools_response = server.call("tools/list")
    tools = tools_response["result"]["tools"]
    assert [tool["name"] for tool in tools] == EXPECTED_TOOLS
    assert len(tools) == 17
    for tool in tools:
        assert set(tool) == {"name", "description", "inputSchema", "annotations"}
        assert isinstance(tool["description"], str) and len(tool["description"]) > 20
        assert "outputSchema" not in tool
        schema = tool["inputSchema"]
        assert schema["type"] == "object"
        assert schema["additionalProperties"] is False
        assert isinstance(schema["properties"], dict)
        assert isinstance(schema["required"], list)
        assert set(schema["required"]) <= set(schema["properties"])
        for required_field in schema["required"]:
            assert schema["properties"][required_field]["type"] in {"string", "integer", "number", "boolean", "object"}
        annotations = tool["annotations"]
        assert set(annotations) == {"title", "readOnlyHint", "destructiveHint", "idempotentHint", "openWorldHint"}
        assert (
            annotations["readOnlyHint"],
            annotations["destructiveHint"],
            annotations["idempotentHint"],
            annotations["openWorldHint"],
        ) == EXPECTED_ANNOTATIONS[tool["name"]], tool["name"]
    by_name = {tool["name"]: tool for tool in tools}
    submit_schema = by_name["vivid_submit"]["inputSchema"]
    assert submit_schema["required"] == ["source"]
    assert set(submit_schema["properties"]) == {
        "source",
        "project_name",
        "output_format",
        "whisper_model",
        "platform",
        "acquisition_mode",
        "transcription_backend",
        "vision_backend",
        "language",
        "transcription_preset_id",
        "summary_prompt_id",
        "summary_system_prompt",
        "summary_user_prompt",
        "vision_api_config_id",
        "vision_prompt_id",
        "vision_prompt",
        "vision_system_prompt",
        "vision_sample_ms",
        "vision_min_duration_ms",
        "transcribe_timeout",
        "ocr_timeout",
        "llm_max_chars",
        "summary_model_ref",
        "calibration_model_ref",
        "vision_model_ref",
        "summary_reasoning",
        "calibration_reasoning",
        "vision_reasoning",
        "no_keep_files",
        "idempotency_key",
    }
    assert "idempotency_key" not in json.dumps(submit_schema["properties"]["source"])
    for secret_field in ("bili_cookie", "sessdata", "summary_api_key", "vision_api_key", "authorization", "api_key"):
        assert secret_field not in submit_schema["properties"]
    doctor_schema = by_name["vivid_doctor"]["inputSchema"]
    assert doctor_schema["properties"] == {} and doctor_schema["required"] == []
    read_schema = by_name["vivid_read_artifact"]["inputSchema"]
    assert read_schema["required"] == ["job_id", "name"]
    assert read_schema["properties"]["name"]["pattern"] == "^[a-z0-9_]+$"
    assert read_schema["properties"]["max_bytes"]["maximum"] == 1048576
    wait_schema = by_name["vivid_wait"]["inputSchema"]
    assert wait_schema["properties"]["timeout_s"]["maximum"] == 120
    resume_schema = by_name["vivid_resume"]["inputSchema"]
    assert resume_schema["properties"]["stage"]["enum"] == [
        "transcription",
        "summarize",
        "calibrate",
        "render",
        "artifacts",
    ]
    list_schema = by_name["vivid_list_jobs"]["inputSchema"]
    assert list_schema["properties"]["status"]["enum"] == ["queued", "running", "completed", "failed", "cancelled"]

    templates = server.call("resources/templates/list")["result"]["resourceTemplates"]
    assert [item["uriTemplate"] for item in templates] == EXPECTED_TEMPLATES
    for item in templates:
        assert set(item) == {"uriTemplate", "name", "mimeType", "description"}
        assert item["mimeType"] == "application/json"
    assert server.call("resources/list")["result"] == {"resources": []}

    # the server never created a database just by answering handshake/tools/list
    assert not (Path(_env["VIVID_DATA_DIR"]) / "agent" / "agent.db").exists()
    assert server.close_stdin() == 0


def test_mcp_transport_unsupported_exits_without_stdout(tmp_path: Path) -> None:
    env = make_env(tmp_path)
    for transport in ("sse", "http", "websocket"):
        completed = subprocess.run(
            [sys.executable, "-m", "app.mcp_server", "--transport", transport],
            cwd=str(REPO_ROOT),
            env=env,
            stdin=subprocess.DEVNULL,
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=60,
        )
        assert completed.returncode == 2
        assert completed.stdout == ""
        assert completed.stderr.strip() != ""
    assert not (tmp_path / "data" / "agent" / "agent.db").exists()


def test_mcp_protocol_errors_and_schema_validation(server_factory) -> None:
    server, _env = server_factory()
    server.initialize()

    server.send_raw("{this is not json")
    parse_error = server.read()
    assert parse_error["id"] is None and parse_error["error"]["code"] == -32700

    server.send_raw(json.dumps([{"jsonrpc": "2.0", "id": 1, "method": "ping"}]))
    batch_error = server.read()
    assert batch_error["error"]["code"] == -32600

    server.send({"id": 77, "method": "ping"})
    assert server.read()["error"]["code"] == -32600

    server.send({"jsonrpc": "2.0", "id": 78})
    assert server.read()["error"]["code"] == -32600

    unknown_method = server.call("does/not/exist")
    assert unknown_method["error"]["code"] == -32601

    unknown_tool = server.call("tools/call", {"name": "vivid_nope", "arguments": {}})
    assert unknown_tool["error"]["code"] == -32602
    assert unknown_tool["error"]["data"]["code"] == "invalid_argument"

    missing_source = server.call("tools/call", {"name": "vivid_submit", "arguments": {"project_name": "x"}})
    assert missing_source["error"]["code"] == -32602
    assert missing_source["error"]["data"]["code"] == "invalid_argument"
    assert any(item["param"] == "source" for item in missing_source["error"]["data"]["details"])

    extra_property = server.call("tools/call", {"name": "vivid_submit", "arguments": {"source": "fake://ok", "bili_cookie": "x"}})
    assert extra_property["error"]["code"] == -32602
    assert any(item["param"] == "bili_cookie" for item in extra_property["error"]["data"]["details"])

    wrong_type = server.call("tools/call", {"name": "vivid_status", "arguments": {"job_id": "job_x", "event_limit": "many"}})
    assert wrong_type["error"]["code"] == -32602
    assert any(item["param"] == "event_limit" for item in wrong_type["error"]["data"]["details"])

    too_large = server.call("tools/call", {"name": "vivid_wait", "arguments": {"job_id": "job_x", "timeout_s": 121}})
    assert too_large["error"]["code"] == -32602

    bad_pattern = server.call("tools/call", {"name": "vivid_read_artifact", "arguments": {"job_id": "job_x", "name": "../x"}})
    assert bad_pattern["error"]["code"] == -32602
    assert any(item["param"] == "name" for item in bad_pattern["error"]["data"]["details"])

    bad_enum = server.call("tools/call", {"name": "vivid_resume", "arguments": {"job_id": "job_x", "stage": "download"}})
    assert bad_enum["error"]["code"] == -32602

    bad_arguments = server.call("tools/call", {"name": "vivid_doctor", "arguments": ["not", "an", "object"]})
    assert bad_arguments["error"]["code"] == -32602

    missing_params = server.call("tools/call", {"name": "vivid_doctor", "arguments": {}})
    assert "result" in missing_params

    # notification suppression: only the ping after the notification yields a frame
    server.notify("notifications/initialized")
    server.notify("unknown/notification", {"x": 1})
    ping = server.call("ping")
    assert ping["result"] == {}
    assert all(entry.get("error", {}).get("code") != -32601 for entry in [ping])

    # malformed line didn't kill the session; server still exits cleanly at EOF
    assert server.close_stdin() == 0
    # every stdout frame was valid JSON-RPC (validated in read()); nothing else leaked to stdout
    assert all(line.strip().startswith("{") for line in server.stdout_lines)


# --------------------------------------------------------------------------- lifecycle through MCP
def test_mcp_tool_lifecycle_and_cli_shared_database(server_factory, tmp_path: Path) -> None:
    db = tmp_path / "state" / "agent.db"
    server, env = server_factory(db=db)
    server.initialize()

    doctor = server.tool_ok("vivid_doctor", {})
    assert doctor["contract_version"] == "1"
    assert doctor["runtime"]["db_exists"] is False
    assert [check["id"] for check in doctor["checks"]][0] == "python"
    assert set(doctor["secrets_present"]) == {
        "SILICONFLOW_API_KEY",
        "DASHSCOPE_API_KEY",
        "VIVID_VISION_API_KEY",
        "VIVID_BILI_COOKIE",
        "BILI_SESSDATA",
    }

    started = time.monotonic()
    submitted = server.tool_ok(
        "vivid_submit",
        {"source": "fake://ok", "project_name": "MCP Project", "output_format": "both", "idempotency_key": "mcp-1"},
    )
    assert time.monotonic() - started < 10
    assert submitted["created"] is True
    ok_job_id = submitted["job"]["job_id"]
    assert submitted["job"]["idempotency_key"] == "mcp-1"

    duplicate = server.tool_ok(
        "vivid_submit",
        {"source": "fake://ok", "project_name": "MCP Project", "output_format": "both", "idempotency_key": "mcp-1"},
    )
    assert duplicate["created"] is False and duplicate["job"]["job_id"] == ok_job_id
    conflict = server.tool_err(
        "vivid_submit", {"source": "fake://ok", "project_name": "Different", "idempotency_key": "mcp-1"}
    )
    assert conflict["code"] == "idempotency_conflict"
    assert conflict["details"] == {"existing_job_id": ok_job_id}

    # submit is non-blocking for a long-running job: returns immediately, wait is bounded
    slow_started = time.monotonic()
    slow = server.tool_ok("vivid_submit", {"source": "fake://slow"})
    assert time.monotonic() - slow_started < 10
    slow_id = slow["job"]["job_id"]
    assert slow["job"]["status"] in {"queued", "running"}
    assert not slow["job"]["result_available"]
    waited_briefly = server.tool_ok("vivid_wait", {"job_id": slow_id, "timeout_s": 0.2})
    assert waited_briefly["timed_out"] is True
    assert waited_briefly["waited_ms"] >= 100
    assert waited_briefly["job"]["status"] in {"queued", "running"}
    cancelled = server.tool_ok("vivid_cancel", {"job_id": slow_id})
    assert cancelled["changed"] is True and cancelled["job"]["status"] == "cancelled"
    assert server.tool_ok("vivid_cancel", {"job_id": slow_id})["changed"] is False

    finished = server.tool_ok("vivid_wait", {"job_id": ok_job_id, "timeout_s": 60}, timeout=90)
    assert finished["timed_out"] is False
    assert finished["job"]["status"] == "completed"
    assert finished["job"]["title"] == "MCP Project"
    assert finished["job"]["result_available"] is True
    assert finished["job"]["degraded"] is False
    assert finished["job"]["finished_at"].endswith("Z")

    status = server.tool_ok("vivid_status", {"job_id": ok_job_id, "event_limit": 3})
    assert status["job"]["status"] == "completed"
    assert len(status["events"]) == 3 and status["events"][-1]["stage"] == "completed"
    status_zero = server.tool_ok("vivid_status", {"job_id": ok_job_id, "event_limit": 0})
    assert status_zero["events"] == []
    not_found = server.tool_err("vivid_status", {"job_id": "job_missing"})
    assert not_found["code"] == "job_not_found" and not_found["retryable"] is False
    assert not_found["details"] == {"job_id": "job_missing"}

    result_default = server.tool_ok("vivid_result", {"job_id": ok_job_id})
    assert result_default["job"]["status"] == "completed"
    assert "transcript" not in result_default["result"] and "rendered" not in result_default["result"]
    assert result_default["result"]["degradation"]["legacy"] is False
    assert result_default["result"]["source"]["title"] == "MCP Project"
    assert result_default["result"]["error_summary"]["has_issues"] is False
    result_full = server.tool_ok("vivid_result", {"job_id": ok_job_id, "include_transcript": True, "include_rendered": True})
    assert result_full["result"]["transcript"]["text"]
    assert result_full["result"]["rendered"].startswith("# ")

    transcript = server.tool_ok("vivid_transcript", {"job_id": ok_job_id, "include_segments": True, "limit": 1})
    assert transcript["status"] == "completed"
    assert transcript["segments_total"] == 2 and len(transcript["segments"]) == 1
    assert transcript["next_segment_offset"] == 1
    assert transcript["timeline"]["status"] == "available"
    transcript_plain = server.tool_ok("vivid_transcript", {"job_id": ok_job_id})
    assert transcript_plain["segments"] == [] and transcript_plain["segments_total"] == 2

    summary = server.tool_ok("vivid_summary", {"job_id": ok_job_id})
    assert summary["summary"]["degradation"]["legacy"] is False
    assert summary["summary"]["provider"] == "fake-provider"
    assert summary["calibration"]["provider"] == "fake-provider"

    segments = server.tool_ok("vivid_segments", {"job_id": ok_job_id, "offset": 1, "limit": 1})
    assert segments["total"] == 2 and len(segments["segments"]) == 1 and segments["next_offset"] is None
    assert segments["timeline"]["status"] == "available"

    artifacts = server.tool_ok("vivid_artifacts", {"job_id": ok_job_id})
    names = {item["name"]: item for item in artifacts["artifacts"]}
    assert "summary_json" in names and names["summary_json"]["exists"] is True
    assert names["thumbnail_png"]["text"] is False
    assert names["artifacts_dir"]["kind"] == "dir"

    inline = server.tool_ok("vivid_read_artifact", {"job_id": ok_job_id, "name": "summary_json", "max_bytes": 65536})
    assert inline["truncated"] is False and inline["encoding"] == "utf-8"
    assert json.loads(inline["content"])["provider"] == "fake-provider"
    clipped = server.tool_ok("vivid_read_artifact", {"job_id": ok_job_id, "name": "summary_json", "max_bytes": 16})
    assert clipped["truncated"] is True and len(clipped["content"].encode("utf-8")) <= 16
    not_text = server.tool_err("vivid_read_artifact", {"job_id": ok_job_id, "name": "thumbnail_png"})
    assert not_text["code"] == "artifact_not_text"
    missing_artifact = server.tool_err("vivid_read_artifact", {"job_id": ok_job_id, "name": "never_written"})
    assert missing_artifact["code"] == "artifact_not_found"
    assert "summary_json" in missing_artifact["details"]["available"]

    failed_job_id = server.tool_ok("vivid_submit", {"source": "fake://fail"})["job"]["job_id"]
    failed_wait = server.tool_ok("vivid_wait", {"job_id": failed_job_id, "timeout_s": 60}, timeout=90)
    assert failed_wait["timed_out"] is False
    assert failed_wait["job"]["status"] == "failed"
    assert failed_wait["job"]["error"]["code"] == "pipeline_failed"
    not_completed = server.tool_err("vivid_result", {"job_id": failed_job_id})
    assert not_completed["code"] == "job_not_completed"
    assert not_completed["details"] == {"status": "failed"}
    failed_cancel = server.tool_err("vivid_cancel", {"job_id": failed_job_id})
    assert failed_cancel["code"] == "job_not_cancellable"

    resumed = server.tool_ok("vivid_resume", {"job_id": failed_job_id, "stage": "summarize"})
    assert resumed["created"] is True and resumed["parent_job_id"] == failed_job_id
    resumed_job = resumed["job"]
    assert resumed_job["relation"] == {"kind": "resume", "parent_job_id": failed_job_id, "resume_stage": "summarize"}
    resumed_wait = server.tool_ok("vivid_wait", {"job_id": resumed_job["job_id"], "timeout_s": 60}, timeout=90)
    assert resumed_wait["job"]["status"] == "failed"
    resumed_record = server.tool_ok("vivid_status", {"job_id": resumed_job["job_id"]})
    assert resumed_record["job"]["parent_job_id"] == failed_job_id

    retried = server.tool_ok("vivid_retry", {"job_id": ok_job_id})
    assert retried["created"] is True and retried["parent_job_id"] == ok_job_id
    assert retried["job"]["relation"] == {"kind": "retry", "parent_job_id": ok_job_id}
    retried_done = server.tool_ok("vivid_wait", {"job_id": retried["job"]["job_id"], "timeout_s": 60}, timeout=90)
    assert retried_done["job"]["status"] == "completed"

    # pagination over the jobs table
    collected: list[str] = []
    cursor: str | None = None
    pages = 0
    while True:
        args: dict[str, Any] = {"limit": 1}
        if cursor is not None:
            args["cursor"] = cursor
        page = server.tool_ok("vivid_list_jobs", args)
        assert len(page["jobs"]) == 1
        collected.append(page["jobs"][0]["job_id"])
        cursor = page["next_cursor"]
        pages += 1
        if cursor is None or pages > 20:
            break
    assert len(collected) == len(set(collected))
    assert set(collected) == {ok_job_id, slow_id, failed_job_id, resumed_job["job_id"], retried["job"]["job_id"]}
    assert page["stats"] == {"queued": 0, "running": 0, "completed": 2, "failed": 2, "cancelled": 1}
    bad_cursor = server.tool_err("vivid_list_jobs", {"cursor": "bad-cursor"})
    assert bad_cursor["code"] == "invalid_argument"

    # CLI and MCP share the same database/service state
    cli_view = subprocess.run(
        [sys.executable, "-m", "app.agent_cli", "--db", str(db), "status", ok_job_id],
        cwd=str(REPO_ROOT),
        env=env,
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        timeout=60,
    )
    assert cli_view.returncode == 0, cli_view.stderr
    cli_document = json.loads(cli_view.stdout)
    assert cli_document["ok"] is True and cli_document["command"] == "status"
    assert cli_document["data"]["job"]["job_id"] == ok_job_id
    assert cli_document["data"]["job"]["status"] == "completed"

    cli_submit = subprocess.run(
        [sys.executable, "-m", "app.agent_cli", "--db", str(db), "submit", "fake://ok", "--project-name", "From CLI"],
        cwd=str(REPO_ROOT),
        env=env,
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        timeout=60,
    )
    assert cli_submit.returncode == 0, cli_submit.stderr
    cli_job_id = json.loads(cli_submit.stdout)["data"]["job"]["job_id"]
    cli_job_done = server.tool_ok("vivid_wait", {"job_id": cli_job_id, "timeout_s": 60}, timeout=90)
    assert cli_job_done["job"]["status"] == "completed"
    assert cli_job_done["job"]["title"] == "From CLI"

    # a failing service call surfaces as structured isError, not a JSON-RPC protocol error
    dir_artifact = server.tool_err("vivid_read_artifact", {"job_id": ok_job_id, "name": "artifacts_dir"})
    assert dir_artifact["code"] == "artifact_not_file"
    assert dir_artifact["details"] == {"name": "artifacts_dir"}
    assert dir_artifact["retryable"] is False
    assert server.close_stdin() == 0


# --------------------------------------------------------------------------- resources
def test_mcp_resources_read_and_errors(server_factory, tmp_path: Path) -> None:
    db = tmp_path / "state" / "agent.db"
    server, _env = server_factory(db=db)
    server.initialize()

    ok_job_id = server.tool_ok("vivid_submit", {"source": "fake://ok"})["job"]["job_id"]
    slow_id = server.tool_ok("vivid_submit", {"source": "fake://slow"})["job"]["job_id"]
    assert server.tool_ok("vivid_wait", {"job_id": ok_job_id, "timeout_s": 60}, timeout=90)["job"]["status"] == "completed"
    server.tool_ok("vivid_cancel", {"job_id": slow_id})

    templates = server.call("resources/templates/list")["result"]["resourceTemplates"]
    assert [item["uriTemplate"] for item in templates] == EXPECTED_TEMPLATES
    assert server.call("resources/list")["result"] == {"resources": []}

    def read(uri: str) -> dict[str, Any]:
        response = server.call("resources/read", {"uri": uri})
        assert "result" in response, response
        contents = response["result"]["contents"]
        assert len(contents) == 1
        assert contents[0]["uri"] == uri
        assert contents[0]["mimeType"] == "application/json"
        return json.loads(contents[0]["text"])

    result_payload = read(f"vivid://jobs/{ok_job_id}/result")
    assert result_payload["job"]["job_id"] == ok_job_id and result_payload["job"]["status"] == "completed"
    assert result_payload["summary"]["provider"] == "fake-provider"
    assert result_payload["degradation"]["legacy"] is False
    assert "transcript" not in result_payload and "rendered" not in result_payload
    for key in ("source", "summary", "calibration", "degradation", "diagnostics", "failure_chain", "error_summary", "artifacts"):
        assert key in result_payload, key

    transcript_payload = read(f"vivid://jobs/{ok_job_id}/transcript")
    assert transcript_payload["job_id"] == ok_job_id
    assert transcript_payload["segments_total"] == 2 and len(transcript_payload["segments"]) == 2
    assert transcript_payload["timeline"]["status"] == "available"
    assert transcript_payload["next_segment_offset"] is None

    summary_payload = read(f"vivid://jobs/{ok_job_id}/summary")
    assert summary_payload["job_id"] == ok_job_id
    assert summary_payload["summary"]["degradation"]["legacy"] is False
    assert summary_payload["calibration"]["provider"] == "fake-provider"

    segments_payload = read(f"vivid://jobs/{ok_job_id}/segments")
    assert segments_payload["total"] == 2 and len(segments_payload["segments"]) == 2
    assert segments_payload["next_offset"] is None
    assert segments_payload["timeline"]["unit"] == "milliseconds"

    artifacts_payload = read(f"vivid://jobs/{ok_job_id}/artifacts")
    assert artifacts_payload["job_id"] == ok_job_id
    assert any(item["name"] == "summary_json" and item["exists"] for item in artifacts_payload["artifacts"])

    for bad_uri in (
        f"vivid://jobs/{ok_job_id}/unknown",
        f"vivid://jobs/{ok_job_id}/result/extra",
        f"vivid://jobs/{ok_job_id}",
        "vivid://other/result",
        "https://example.com/x",
        f"vivid://jobs/{ok_job_id}/summary?x=1",
    ):
        response = server.call("resources/read", {"uri": bad_uri})
        assert response["error"]["code"] == -32002, (bad_uri, response)

    missing = server.call("resources/read", {"uri": "vivid://jobs/job_missing/result"})
    assert missing["error"]["code"] == -32002
    assert missing["error"]["data"]["code"] == "job_not_found"
    assert missing["error"]["data"]["job_id"] == "job_missing"

    for kind in ("result", "transcript", "summary", "segments", "artifacts"):
        not_completed = server.call("resources/read", {"uri": f"vivid://jobs/{slow_id}/{kind}"})
        assert not_completed["error"]["code"] == -32002, (kind, not_completed)
        assert not_completed["error"]["data"]["code"] == "job_not_completed"

    missing_uri = server.call("resources/read", {})
    assert missing_uri["error"]["code"] == -32602

    # unknown resource method still reports method not found
    assert server.call("resources/subscribe", {"uri": f"vivid://jobs/{ok_job_id}/result"})["error"]["code"] == -32601
    assert server.close_stdin() == 0


def test_mcp_stdin_eof_exits_zero_and_stdout_has_no_logs(tmp_path: Path) -> None:
    db = tmp_path / "state" / "agent.db"
    env = make_env(tmp_path, db=db)
    completed = subprocess.run(
        [sys.executable, "-m", "app.mcp_server", "--transport", "stdio", "--db", str(db)],
        cwd=str(REPO_ROOT),
        env=env,
        input="",
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        timeout=60,
    )
    assert completed.returncode == 0
    assert completed.stdout == ""
    assert not db.exists(), "handshake-only server with empty input must not create the database"


# --------------------------------------------------------------------------- UTF-8 safe truncation (t11)
def test_mcp_read_artifact_max_bytes_truncates_on_utf8_character_boundary(server_factory, tmp_path: Path) -> None:
    db = tmp_path / "state" / "agent.db"
    server, _env = server_factory(db=db)
    server.initialize()
    submitted = server.tool_ok("vivid_submit", {"source": "fake://ok", "project_name": "中文标题MCP"})
    job_id = submitted["job"]["job_id"]
    done = server.tool_ok("vivid_wait", {"job_id": job_id, "timeout_s": 60}, timeout=90)
    assert done["job"]["status"] == "completed"
    workdir = Path(done["job"]["workdir"])
    raw = (workdir / "artifacts" / "summary.json").read_bytes()
    assert any(byte >= 0x80 for byte in raw)
    mid = next(n for n in range(1, len(raw)) if (raw[n] & 0xC0) == 0x80)
    with pytest.raises(UnicodeDecodeError):
        raw[:mid].decode("utf-8")

    inline = server.tool_ok("vivid_read_artifact", {"job_id": job_id, "name": "summary_json", "max_bytes": mid})
    encoded = inline["content"].encode("utf-8")
    assert len(encoded) <= mid < len(raw)
    assert raw[: len(encoded)] == encoded
    assert inline["bytes"] == len(raw)
    assert inline["truncated"] is True
    assert inline["encoding"] == "utf-8"

    tiny = server.tool_ok("vivid_read_artifact", {"job_id": job_id, "name": "transcript_text", "max_bytes": 1})
    assert tiny["content"] == ""
    assert tiny["truncated"] is True
    assert tiny["bytes"] == (workdir / "artifacts" / "transcript.txt").stat().st_size

    whole = server.tool_ok(
        "vivid_read_artifact", {"job_id": job_id, "name": "summary_json", "max_bytes": len(raw)}
    )
    assert whole["truncated"] is False and whole["content"] == raw.decode("utf-8")
    assert server.close_stdin() == 0


# --------------------------------------------------------------------------- t43: DB health through MCP
def test_mcp_doctor_reports_corrupt_db_and_list_jobs_fails_explicitly(server_factory, tmp_path: Path) -> None:
    from app.agent.store import AgentStore

    db = tmp_path / "state" / "agent.db"
    AgentStore(db).initialize()
    garbage = b"this is definitely not a sqlite database\n" * 64
    db.write_bytes(garbage)
    before = sorted(p.name for p in db.parent.iterdir())

    server, _env = server_factory(db=db)
    server.initialize()
    doctor = server.tool_ok("vivid_doctor", {})
    assert doctor["ready"] is False
    checks = {check["id"]: check for check in doctor["checks"]}
    assert checks["db_readable"]["ok"] is False
    assert checks["db_integrity"]["ok"] is False
    assert checks["db_schema"]["ok"] is False
    assert doctor["runtime"]["db_exists"] is True
    assert doctor["runtime"]["db_state"] == "unreadable"
    assert doctor["runtime"]["db_schema"]["compatible"] is False
    assert doctor["queue"]["available"] is False
    assert "completed" not in doctor["queue"]
    assert doctor["queue"]["error"]["details"]["reason"] == "database_unreadable"
    # MCP doctor did not repair or create anything
    assert db.read_bytes() == garbage
    assert sorted(p.name for p in db.parent.iterdir()) == before

    error = server.tool_err("vivid_list_jobs", {})
    assert error["code"] == "runtime_error"
    assert error["details"]["reason"] == "database_error"
    assert db.read_bytes() == garbage


def test_mcp_doctor_reports_newer_schema_as_incompatible(server_factory, tmp_path: Path) -> None:
    import sqlite3

    from app.agent.store import AgentStore

    db = tmp_path / "state" / "agent.db"
    AgentStore(db).initialize()
    conn = sqlite3.connect(str(db))
    try:
        conn.execute("INSERT INTO schema_migrations(version, applied_at) VALUES (999, '2099-01-01T00:00:00Z')")
        conn.commit()
    finally:
        conn.close()

    server, _env = server_factory(db=db)
    server.initialize()
    doctor = server.tool_ok("vivid_doctor", {})
    assert doctor["ready"] is False
    checks = {check["id"]: check for check in doctor["checks"]}
    assert checks["db_readable"]["ok"] is True and checks["db_integrity"]["ok"] is True
    assert checks["db_schema"]["ok"] is False
    assert checks["db_schema"]["detail"]["state"] == "newer"
    assert doctor["runtime"]["db_state"] == "schema_newer"
    assert doctor["runtime"]["db_schema"]["max_version"] == 999
    assert doctor["queue"]["available"] is False
    assert doctor["queue"]["error"]["details"]["reason"] == "schema_version_newer"

    error = server.tool_err("vivid_list_jobs", {})
    assert error["code"] == "runtime_error"
    assert error["retryable"] is False
    assert error["details"]["reason"] == "schema_version_newer"
    error = server.tool_err("vivid_submit", {"source": "fake://ok"})
    assert error["code"] == "runtime_error"
    assert error["details"]["reason"] == "schema_version_newer"
