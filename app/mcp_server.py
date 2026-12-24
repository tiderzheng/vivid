from __future__ import annotations

import argparse
import importlib.metadata
import json
import math
import re
import sys
import time
import traceback
from typing import Any, Callable

from .agent.envelope import make_envelope, new_request_id
from .agent.errors import (
    RESUME_STAGES,
    VALID_STATUSES,
    AgentError,
)
from .agent.service import AgentService

SUPPORTED_PROTOCOL_VERSIONS = ("2024-11-05", "2025-03-26", "2025-06-18")
LATEST_PROTOCOL_VERSION = "2025-06-18"

_RESOURCE_URI_RE = re.compile(r"^vivid://jobs/([^/]+)/(result|transcript|summary|segments|artifacts)$")


def _package_version() -> str:
    try:
        return importlib.metadata.version("vivid-quickread") or "0.1.0"
    except Exception:  # noqa: BLE001
        return "0.1.0"


def _idempotency_schema() -> dict[str, Any]:
    return {"type": "string", "minLength": 1, "maxLength": 200}


def _build_tools() -> list[dict[str, Any]]:
    submit_properties: dict[str, Any] = {
        "source": {"type": "string", "minLength": 1, "maxLength": 4096},
        "project_name": {"type": "string", "maxLength": 200},
        "output_format": {"type": "string", "enum": ["transcript", "summary", "both"]},
        "whisper_model": {"type": "string", "minLength": 1},
        "platform": {"type": "string", "enum": ["bilibili", "douyin", "youtube", "generic", "local"]},
        "acquisition_mode": {"type": "string", "enum": ["auto", "smart", "prefer_ocr", "force_ocr"]},
        "transcription_backend": {"type": "string", "enum": ["auto", "internal", "ears4_api"]},
        "vision_backend": {"type": "string", "enum": ["auto", "internal", "eyes_api"]},
        "language": {"type": "string", "maxLength": 32},
        "transcription_preset_id": {"type": "string", "maxLength": 200},
        "summary_prompt_id": {"type": "string", "maxLength": 200},
        "summary_system_prompt": {"type": "string"},
        "summary_user_prompt": {"type": "string"},
        "vision_api_config_id": {"type": "string", "maxLength": 200},
        "vision_prompt_id": {"type": "string", "maxLength": 200},
        "vision_prompt": {"type": "string"},
        "vision_system_prompt": {"type": "string"},
        "vision_sample_ms": {"type": "integer", "minimum": 0},
        "vision_min_duration_ms": {"type": "integer", "minimum": 0},
        "transcribe_timeout": {"type": "integer", "minimum": 1},
        "ocr_timeout": {"type": "integer", "minimum": 1},
        "llm_max_chars": {"type": "integer", "minimum": 0},
        "summary_model_ref": {"type": "string", "maxLength": 200, "pattern": "^[a-z0-9][a-z0-9_-]{0,63}/.+$"},
        "calibration_model_ref": {"type": "string", "maxLength": 200, "pattern": "^[a-z0-9][a-z0-9_-]{0,63}/.+$"},
        "vision_model_ref": {"type": "string", "maxLength": 200, "pattern": "^[a-z0-9][a-z0-9_-]{0,63}/.+$"},
        "summary_reasoning": {"type": "string", "enum": ["off", "low", "medium", "high", "xhigh", "max"]},
        "calibration_reasoning": {"type": "string", "enum": ["off", "low", "medium", "high", "xhigh", "max"]},
        "vision_reasoning": {"type": "string", "enum": ["off", "low", "medium", "high", "xhigh", "max"]},
        "no_keep_files": {"type": "boolean"},
        "idempotency_key": _idempotency_schema(),
    }

    def tool(
        name: str,
        title: str,
        description: str,
        properties: dict[str, Any],
        required: list[str],
        *,
        read_only: bool,
        destructive: bool = False,
        idempotent: bool = True,
        open_world: bool = False,
    ) -> dict[str, Any]:
        return {
            "name": name,
            "description": description,
            "inputSchema": {
                "type": "object",
                "additionalProperties": False,
                "required": list(required),
                "properties": properties,
            },
            "annotations": {
                "title": title,
                "readOnlyHint": read_only,
                "destructiveHint": destructive,
                "idempotentHint": idempotent,
                "openWorldHint": open_world,
            },
        }

    job_id = {"type": "string", "minLength": 1}

    return [
        tool(
            "vivid_doctor",
            "Vivid capability diagnostics",
            "Read-only, offline capability diagnostics for Vivid (dependencies, configs, queue counts). Never installs or downloads anything and never returns secret values.",
            {},
            [],
            read_only=True,
        ),
        tool(
            "vivid_submit",
            "Submit video understanding job",
            "Enqueue an asynchronous Vivid video understanding job and return its job_id immediately. Poll with vivid_wait/vivid_status; read output with vivid_result/vivid_transcript/vivid_summary/vivid_segments/vivid_artifacts/vivid_read_artifact. Optional idempotency_key deduplicates identical submissions.",
            submit_properties,
            ["source"],
            read_only=False,
            open_world=True,
        ),
        tool(
            "vivid_status",
            "Job status",
            "Return the current JobView plus the most recent job events in ascending order.",
            {"job_id": job_id, "event_limit": {"type": "integer", "minimum": 0, "maximum": 100, "default": 10}},
            ["job_id"],
            read_only=True,
        ),
        tool(
            "vivid_list_jobs",
            "List jobs",
            "List jobs newest first with optional status filter and cursor pagination. Returns jobs, next_cursor and queue stats.",
            {
                "status": {"type": "string", "enum": list(VALID_STATUSES)},
                "limit": {"type": "integer", "minimum": 1, "maximum": 100, "default": 20},
                "cursor": {"type": "string"},
            },
            [],
            read_only=True,
        ),
        tool(
            "vivid_wait",
            "Wait for job",
            "Wait up to timeout_s seconds for a job to reach a terminal state. This is the only potentially blocking tool (timeout_s max 120). Failed/cancelled jobs and timeouts still return isError=false; inspect job.status and timed_out.",
            {
                "job_id": job_id,
                "timeout_s": {"type": "number", "minimum": 0, "maximum": 120, "default": 30},
            },
            ["job_id"],
            read_only=True,
        ),
        tool(
            "vivid_cancel",
            "Cancel job",
            "Cancel a queued or running job. Running jobs have their local worker process tree terminated; already-issued remote ASR/LLM/OCR requests may still complete and bill remotely.",
            {"job_id": job_id},
            ["job_id"],
            read_only=False,
            destructive=True,
        ),
        tool(
            "vivid_resume",
            "Resume job from checkpoint",
            "Create a new job that resumes a terminal parent job from its run_state.json checkpoint. Omit stage to use the suggested stage.",
            {
                "job_id": job_id,
                "stage": {"type": "string", "enum": list(RESUME_STAGES)},
                "idempotency_key": _idempotency_schema(),
            },
            ["job_id"],
            read_only=False,
            open_world=True,
        ),
        tool(
            "vivid_retry",
            "Retry job",
            "Create a new job that retries a terminal parent job from scratch (no resume checkpoint fields).",
            {"job_id": job_id, "idempotency_key": _idempotency_schema()},
            ["job_id"],
            read_only=False,
            open_world=True,
        ),
        tool(
            "vivid_result",
            "Job result",
            "Return the projected result for a completed job, including summary, calibration, degradation metadata, diagnostics, failure chain and artifacts. Large transcript/rendered text is opt-in.",
            {
                "job_id": job_id,
                "include_transcript": {"type": "boolean", "default": False},
                "include_rendered": {"type": "boolean", "default": False},
            },
            ["job_id"],
            read_only=True,
        ),
        tool(
            "vivid_transcript",
            "Job transcript",
            "Return the transcript text, timeline metadata and optionally a page of timed segments.",
            {
                "job_id": job_id,
                "include_segments": {"type": "boolean", "default": False},
                "offset": {"type": "integer", "minimum": 0, "default": 0},
                "limit": {"type": "integer", "minimum": 1, "maximum": 500, "default": 100},
            },
            ["job_id"],
            read_only=True,
        ),
        tool(
            "vivid_summary",
            "Job summary",
            "Return the summary and calibration projections, each carrying explicit degradation metadata (legacy payloads are flagged).",
            {"job_id": job_id},
            ["job_id"],
            read_only=True,
        ),
        tool(
            "vivid_segments",
            "Job transcript segments",
            "Return a page of timed transcript segments plus timeline metadata. When the timeline is unavailable, segments is empty and total is zero.",
            {
                "job_id": job_id,
                "offset": {"type": "integer", "minimum": 0, "default": 0},
                "limit": {"type": "integer", "minimum": 1, "maximum": 1000, "default": 200},
            },
            ["job_id"],
            read_only=True,
        ),
        tool(
            "vivid_artifacts",
            "Job artifacts",
            "List the artifacts of a completed job with kind, path, media type, existence, size and whether they are text-readable.",
            {"job_id": job_id},
            ["job_id"],
            read_only=True,
        ),
        tool(
            "vivid_read_artifact",
            "Read job artifact",
            "Read a UTF-8 text artifact (bounded by max_bytes) from inside the job workdir. Binary artifacts are rejected; paths cannot escape the workdir.",
            {
                "job_id": job_id,
                "name": {"type": "string", "pattern": "^[a-z0-9_]+$"},
                "max_bytes": {"type": "integer", "minimum": 1, "maximum": 1048576, "default": 65536},
            },
            ["job_id", "name"],
            read_only=True,
        ),
        tool(
            "vivid_models_list",
            "List model catalog",
            "Read-only, offline view of the Vivid model catalog: providers, models with context window / output limits / input modalities / reasoning levels, selected roles, resolved budgets and validation issues. Credentials are reported as booleans and source names only, never values.",
            {
                "provider": {"type": "string", "maxLength": 64},
                "role": {"type": "string", "enum": ["summary", "calibration", "vision"]},
            },
            [],
            read_only=True,
        ),
        tool(
            "vivid_models_resolve",
            "Resolve model role",
            "Read-only, offline resolution of one role (summary, calibration or vision) against the catalog: model_ref, protocol, reasoning wire, credential status (no secrets) and the BudgetPlan preview for the requested reasoning level and llm_max_chars override.",
            {
                "role": {"type": "string", "enum": ["summary", "calibration", "vision"]},
                "reasoning": {"type": "string", "enum": ["off", "low", "medium", "high", "xhigh", "max"]},
                "llm_max_chars": {"type": "integer", "minimum": 0},
            },
            ["role"],
            read_only=True,
        ),
        tool(
            "vivid_models_test",
            "Test selected model",
            "Send ONE minimal provider request to verify connectivity for a role (summary sends a tiny text prompt; vision sends one tiny inline PNG). This is the only model tool that is open-world: it may contact the configured provider and consume a small amount of quota. Secrets come from the server environment/secret store only and are never returned.",
            {
                "role": {"type": "string", "enum": ["summary", "vision"]},
                "model_ref": {"type": "string", "maxLength": 200, "pattern": "^[a-z0-9][a-z0-9_-]{0,63}/.+$"},
                "reasoning": {"type": "string", "enum": ["off", "low", "medium", "high", "xhigh", "max"]},
                "timeout_seconds": {"type": "number", "minimum": 1, "maximum": 120},
            },
            ["role"],
            read_only=False,
            destructive=False,
            idempotent=True,
            open_world=True,
        ),
    ]


TOOLS: list[dict[str, Any]] = _build_tools()
TOOL_SCHEMAS: dict[str, dict[str, Any]] = {tool["name"]: tool["inputSchema"] for tool in TOOLS}

RESOURCE_TEMPLATES: list[dict[str, Any]] = [
    {
        "uriTemplate": "vivid://jobs/{job_id}/result",
        "name": "job_result",
        "mimeType": "application/json",
        "description": "Projected result of a completed job (same as vivid_result data.result plus the JobView).",
    },
    {
        "uriTemplate": "vivid://jobs/{job_id}/transcript",
        "name": "job_transcript",
        "mimeType": "application/json",
        "description": "Transcript projection including timeline and the first page of segments.",
    },
    {
        "uriTemplate": "vivid://jobs/{job_id}/summary",
        "name": "job_summary",
        "mimeType": "application/json",
        "description": "Summary and calibration projections with degradation metadata.",
    },
    {
        "uriTemplate": "vivid://jobs/{job_id}/segments",
        "name": "job_segments",
        "mimeType": "application/json",
        "description": "Timed transcript segments projection.",
    },
    {
        "uriTemplate": "vivid://jobs/{job_id}/artifacts",
        "name": "job_artifacts",
        "mimeType": "application/json",
        "description": "Artifact listing for a completed job.",
    },
]


# --------------------------------------------------------------------------- schema validation
def validate_arguments(schema: dict[str, Any], value: Any, path: str = "arguments") -> list[dict[str, str]]:
    """Validate a JSON value against the MCP tool input schema subset we use."""
    errors: list[dict[str, str]] = []
    expected = schema.get("type")
    if expected == "object":
        if not isinstance(value, dict):
            return [{"param": path, "message": "must be an object"}]
        properties = schema.get("properties") or {}
        required = schema.get("required") or []
        for key in required:
            if key not in value or value[key] is None:
                errors.append({"param": str(key), "message": "is required"})
        if schema.get("additionalProperties") is False:
            for key in value:
                if key not in properties:
                    errors.append({"param": str(key), "message": "is not an accepted property"})
        for key, item in value.items():
            if key in properties:
                child_path = str(key) if path in {"arguments", ""} else f"{path}.{key}"
                errors.extend(validate_arguments(properties[key], item, child_path))
        return errors
    if expected == "string":
        if not isinstance(value, str):
            return [{"param": path, "message": "must be a string"}]
        if "minLength" in schema and len(value) < int(schema["minLength"]):
            errors.append({"param": path, "message": f"must be at least {schema['minLength']} characters"})
        if "maxLength" in schema and len(value) > int(schema["maxLength"]):
            errors.append({"param": path, "message": f"must be at most {schema['maxLength']} characters"})
        if "pattern" in schema and re.search(schema["pattern"], value) is None:
            errors.append({"param": path, "message": f"must match pattern {schema['pattern']}"})
        if "enum" in schema and value not in schema["enum"]:
            errors.append({"param": path, "message": f"must be one of: {', '.join(map(str, schema['enum']))}"})
        return errors
    if expected in {"integer", "number"}:
        is_integer = isinstance(value, int) and not isinstance(value, bool)
        is_number = isinstance(value, (int, float)) and not isinstance(value, bool)
        if expected == "integer" and not is_integer:
            return [{"param": path, "message": "must be an integer"}]
        if expected == "number" and (not is_number or not math.isfinite(float(value))):
            return [{"param": path, "message": "must be a finite number"}]
        if "minimum" in schema and value < schema["minimum"]:
            errors.append({"param": path, "message": f"must be >= {schema['minimum']}"})
        if "maximum" in schema and value > schema["maximum"]:
            errors.append({"param": path, "message": f"must be <= {schema['maximum']}"})
        if "enum" in schema and value not in schema["enum"]:
            errors.append({"param": path, "message": "is not an allowed value"})
        return errors
    if expected == "boolean":
        if not isinstance(value, bool):
            return [{"param": path, "message": "must be a boolean"}]
        return []
    if "enum" in schema and value not in schema["enum"]:
        errors.append({"param": path, "message": "is not an allowed value"})
    return errors


# --------------------------------------------------------------------------- tool handlers
def _h_doctor(service: AgentService, args: dict[str, Any]) -> dict[str, Any]:
    return service.doctor(include_queue=True)


def _h_submit(service: AgentService, args: dict[str, Any]) -> dict[str, Any]:
    payload = dict(args)
    idempotency_key = payload.pop("idempotency_key", None)
    request: dict[str, Any] = {}
    for key, value in payload.items():
        if value is None:
            continue
        if key == "platform":
            request["forced_platform"] = value
        else:
            request[key] = value
    return service.submit(request, idempotency_key=idempotency_key)


def _h_status(service: AgentService, args: dict[str, Any]) -> dict[str, Any]:
    return service.get_job(args["job_id"], event_limit=args.get("event_limit", 10))


def _h_list_jobs(service: AgentService, args: dict[str, Any]) -> dict[str, Any]:
    return service.list_jobs(
        status=args.get("status"), limit=args.get("limit", 20), cursor=args.get("cursor")
    )


def _h_wait(service: AgentService, args: dict[str, Any]) -> dict[str, Any]:
    return service.wait(args["job_id"], timeout_s=args.get("timeout_s", 30))


def _h_cancel(service: AgentService, args: dict[str, Any]) -> dict[str, Any]:
    return service.cancel(args["job_id"])


def _h_resume(service: AgentService, args: dict[str, Any]) -> dict[str, Any]:
    return service.resume(
        args["job_id"], stage=args.get("stage"), idempotency_key=args.get("idempotency_key")
    )


def _h_retry(service: AgentService, args: dict[str, Any]) -> dict[str, Any]:
    return service.retry(args["job_id"], idempotency_key=args.get("idempotency_key"))


def _h_result(service: AgentService, args: dict[str, Any]) -> dict[str, Any]:
    return service.result(
        args["job_id"],
        include_transcript=bool(args.get("include_transcript", False)),
        include_rendered=bool(args.get("include_rendered", False)),
    )


def _h_transcript(service: AgentService, args: dict[str, Any]) -> dict[str, Any]:
    return service.transcript(
        args["job_id"],
        include_segments=bool(args.get("include_segments", False)),
        offset=args.get("offset", 0),
        limit=args.get("limit", 100),
    )


def _h_summary(service: AgentService, args: dict[str, Any]) -> dict[str, Any]:
    return service.summary(args["job_id"])


def _h_segments(service: AgentService, args: dict[str, Any]) -> dict[str, Any]:
    return service.segments(args["job_id"], offset=args.get("offset", 0), limit=args.get("limit", 200))


def _h_artifacts(service: AgentService, args: dict[str, Any]) -> dict[str, Any]:
    return service.artifacts(args["job_id"])


def _h_read_artifact(service: AgentService, args: dict[str, Any]) -> dict[str, Any]:
    return service.read_artifact(
        args["job_id"], args["name"], max_bytes=args.get("max_bytes", 65536)
    )


def _h_models_list(service: AgentService, args: dict[str, Any]) -> dict[str, Any]:
    return service.models_list(provider=args.get("provider"), role=args.get("role"))


def _h_models_resolve(service: AgentService, args: dict[str, Any]) -> dict[str, Any]:
    return service.models_resolve(
        args["role"], reasoning=args.get("reasoning"), llm_max_chars=args.get("llm_max_chars")
    )


def _h_models_test(service: AgentService, args: dict[str, Any]) -> dict[str, Any]:
    return service.models_test(
        args["role"],
        model_ref=args.get("model_ref"),
        reasoning=args.get("reasoning"),
        timeout_seconds=args.get("timeout_seconds"),
    )


TOOL_HANDLERS: dict[str, Callable[[AgentService, dict[str, Any]], dict[str, Any]]] = {
    "vivid_doctor": _h_doctor,
    "vivid_submit": _h_submit,
    "vivid_status": _h_status,
    "vivid_list_jobs": _h_list_jobs,
    "vivid_wait": _h_wait,
    "vivid_cancel": _h_cancel,
    "vivid_resume": _h_resume,
    "vivid_retry": _h_retry,
    "vivid_result": _h_result,
    "vivid_transcript": _h_transcript,
    "vivid_summary": _h_summary,
    "vivid_segments": _h_segments,
    "vivid_artifacts": _h_artifacts,
    "vivid_read_artifact": _h_read_artifact,
    "vivid_models_list": _h_models_list,
    "vivid_models_resolve": _h_models_resolve,
    "vivid_models_test": _h_models_test,
}


# --------------------------------------------------------------------------- JSON-RPC server
def _rpc_result(request_id: Any, result: Any) -> dict[str, Any]:
    return {"jsonrpc": "2.0", "id": request_id, "result": result}


def _rpc_error(request_id: Any, code: int, message: str, data: Any = None) -> dict[str, Any]:
    error: dict[str, Any] = {"code": int(code), "message": str(message)}
    if data is not None:
        error["data"] = data
    return {"jsonrpc": "2.0", "id": request_id, "error": error}


class ResourceError(Exception):
    def __init__(self, code: int, message: str, data: Any = None) -> None:
        super().__init__(message)
        self.code = code
        self.message = message
        self.data = data


class McpServer:
    def __init__(self, service: AgentService) -> None:
        self.service = service

    # -- protocol entry -------------------------------------------------------
    def handle(self, obj: Any) -> dict[str, Any] | None:
        if isinstance(obj, list):
            return _rpc_error(None, -32600, "Invalid Request: batch requests are not supported")
        if not isinstance(obj, dict):
            return _rpc_error(None, -32600, "Invalid Request: expected a JSON object")
        if obj.get("jsonrpc") != "2.0" or not isinstance(obj.get("method"), str):
            request_id = obj.get("id") if isinstance(obj.get("id"), (str, int, type(None))) else None
            return _rpc_error(request_id, -32600, "Invalid Request: jsonrpc must be '2.0' and method a string")
        if "id" not in obj:
            # Notifications (including notifications/initialized and notifications/cancelled) never respond.
            return None
        request_id = obj.get("id")
        if not isinstance(request_id, (str, int, type(None))) or isinstance(request_id, bool):
            return _rpc_error(None, -32600, "Invalid Request: id must be a string, integer or null")
        method = obj["method"]
        params = obj.get("params")
        if params is None:
            params = {}
        try:
            if method == "initialize":
                return _rpc_result(request_id, self._initialize(params))
            if method == "ping":
                return _rpc_result(request_id, {})
            if method == "tools/list":
                return _rpc_result(request_id, {"tools": TOOLS})
            if method == "tools/call":
                return self._tools_call(request_id, params)
            if method == "resources/templates/list":
                return _rpc_result(request_id, {"resourceTemplates": RESOURCE_TEMPLATES})
            if method == "resources/list":
                return _rpc_result(request_id, {"resources": []})
            if method == "resources/read":
                return self._resources_read(request_id, params)
            return _rpc_error(request_id, -32601, f"Method not found: {method}")
        except ResourceError as exc:
            return _rpc_error(request_id, exc.code, exc.message, exc.data)
        except Exception:  # noqa: BLE001
            traceback.print_exc(file=sys.stderr)
            return _rpc_error(request_id, -32603, "Internal error")

    def _initialize(self, params: Any) -> dict[str, Any]:
        if not isinstance(params, dict):
            raise ResourceError(-32602, "Invalid params: initialize params must be an object")
        requested = params.get("protocolVersion")
        negotiated = (
            requested if requested in SUPPORTED_PROTOCOL_VERSIONS else LATEST_PROTOCOL_VERSION
        )
        return {
            "protocolVersion": negotiated,
            "capabilities": {
                "tools": {"listChanged": False},
                "resources": {"listChanged": False, "subscribe": False},
            },
            "serverInfo": {
                "name": "vivid",
                "title": "Vivid video understanding layer",
                "version": _package_version(),
            },
            "instructions": (
                "Vivid turns video sources into transcripts, summaries and artifacts. "
                "Call vivid_submit with a source to enqueue an async job, then use vivid_wait/vivid_status "
                "and vivid_result, vivid_transcript, vivid_summary, vivid_segments, vivid_artifacts or "
                "vivid_read_artifact. All timestamps are UTC; secrets are read from the server environment only."
            ),
        }

    def _tools_call(self, request_id: Any, params: Any) -> dict[str, Any]:
        if not isinstance(params, dict):
            return _rpc_error(
                request_id,
                -32602,
                "Invalid params",
                {"code": "invalid_argument", "details": [{"param": "params", "message": "must be an object"}]},
            )
        name = params.get("name")
        if not isinstance(name, str) or name not in TOOL_HANDLERS:
            return _rpc_error(
                request_id,
                -32602,
                "Invalid params: unknown tool",
                {
                    "code": "invalid_argument",
                    "details": [{"param": "name", "message": f"Unknown tool: {name!r}"}],
                },
            )
        arguments = params.get("arguments")
        if arguments is None:
            arguments = {}
        errors = validate_arguments(TOOL_SCHEMAS[name], arguments)
        if errors:
            return _rpc_error(
                request_id,
                -32602,
                "Invalid params: tool arguments failed schema validation",
                {"code": "invalid_argument", "details": errors},
            )
        return _rpc_result(request_id, self._call_tool(name, arguments))

    def _call_tool(self, name: str, arguments: dict[str, Any]) -> dict[str, Any]:
        started = time.monotonic()
        request_id = new_request_id()
        command = f"mcp.{name}"
        try:
            data = TOOL_HANDLERS[name](self.service, arguments)
            envelope = make_envelope(
                command,
                data=data,
                request_id=request_id,
                elapsed_ms=int((time.monotonic() - started) * 1000),
            )
        except AgentError as exc:
            envelope = make_envelope(
                command,
                error=exc.to_dict(),
                request_id=request_id,
                elapsed_ms=int((time.monotonic() - started) * 1000),
            )
        except Exception:  # noqa: BLE001
            traceback.print_exc(file=sys.stderr)
            envelope = make_envelope(
                command,
                error={
                    "code": "internal_error",
                    "message": "Unexpected internal error",
                    "retryable": False,
                    "details": {},
                },
                request_id=request_id,
                elapsed_ms=int((time.monotonic() - started) * 1000),
            )
        return {
            "content": [{"type": "text", "text": json.dumps(envelope, ensure_ascii=False)}],
            "structuredContent": envelope,
            "isError": not bool(envelope.get("ok")),
        }

    def _resources_read(self, request_id: Any, params: Any) -> dict[str, Any]:
        if not isinstance(params, dict) or not isinstance(params.get("uri"), str):
            return _rpc_error(
                request_id,
                -32602,
                "Invalid params: uri is required",
                {"code": "invalid_argument", "details": [{"param": "uri", "message": "is required"}]},
            )
        uri = params["uri"]
        match = _RESOURCE_URI_RE.fullmatch(uri)
        if match is None:
            return _rpc_error(
                request_id,
                -32002,
                "Resource not found",
                {"code": "artifact_not_found", "message": f"Unknown resource URI: {uri}"},
            )
        job_id, kind = match.group(1), match.group(2)
        try:
            if kind == "result":
                data = self.service.result(job_id)
                payload: Any = {**data["result"], "job": data["job"]}
            elif kind == "transcript":
                payload = self.service.transcript(
                    job_id, include_segments=True, offset=0, limit=100
                )
            elif kind == "summary":
                payload = self.service.summary(job_id)
            elif kind == "segments":
                payload = self.service.segments(job_id, offset=0, limit=200)
            else:
                payload = self.service.artifacts(job_id)
        except AgentError as exc:
            error_data: dict[str, Any] = {"code": exc.code, "message": exc.message}
            if exc.code == "job_not_found":
                error_data["job_id"] = job_id
            return _rpc_error(request_id, -32002, "Resource not found", error_data)
        return _rpc_result(
            request_id,
            {
                "contents": [
                    {
                        "uri": uri,
                        "mimeType": "application/json",
                        "text": json.dumps(payload, ensure_ascii=False),
                    }
                ]
            },
        )


# --------------------------------------------------------------------------- stdio transport
def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="python -m app.mcp_server",
        description="Vivid MCP server over newline-delimited JSON-RPC 2.0 on stdio.",
    )
    parser.add_argument("--transport", default="stdio", help="Transport to use (only 'stdio' is supported)")
    parser.add_argument("--db", default=None, help="Path to the agent SQLite database")
    parser.add_argument("--data-dir", default=None, help="Vivid data directory")
    return parser


def _configure_streams() -> None:
    for stream in (sys.stdin, sys.stdout, sys.stderr):
        try:
            stream.reconfigure(encoding="utf-8", errors="replace")  # type: ignore[union-attr]
        except (AttributeError, ValueError):
            pass


def serve_stdio(service: AgentService) -> int:
    server = McpServer(service)
    while True:
        try:
            raw_line = sys.stdin.readline()
        except KeyboardInterrupt:
            return 130
        if raw_line == "":
            return 0
        line = raw_line.strip()
        if not line:
            continue
        try:
            obj = json.loads(line)
        except json.JSONDecodeError:
            response: dict[str, Any] | None = _rpc_error(None, -32700, "Parse error")
        else:
            try:
                response = server.handle(obj)
            except Exception:  # noqa: BLE001
                traceback.print_exc(file=sys.stderr)
                response = _rpc_error(None, -32603, "Internal error")
        if response is not None:
            sys.stdout.write(json.dumps(response, ensure_ascii=False, separators=(",", ":")) + "\n")
            sys.stdout.flush()


def main(argv: list[str] | None = None) -> int:
    _configure_streams()
    parser = build_arg_parser()
    args = parser.parse_args(argv)
    if args.transport != "stdio":
        print(
            f"Error: unsupported transport '{args.transport}'; only 'stdio' is supported.",
            file=sys.stderr,
        )
        return 2
    try:
        service = AgentService(
            None,
            data_dir=args.data_dir,
            db_path=args.db,
        )
    except AgentError as exc:
        print(f"Error: {exc.message}", file=sys.stderr)
        return exc.exit_code
    try:
        return serve_stdio(service)
    finally:
        service.close()


if __name__ == "__main__":
    raise SystemExit(main())
