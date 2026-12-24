from __future__ import annotations

import argparse
import importlib.metadata
import json
import math
import sys
import time
import traceback
from pathlib import Path
from typing import Any

from .agent.envelope import make_envelope, new_request_id
from .agent.errors import (
    ACQUISITION_MODES,
    CONTRACT_VERSION,
    OUTPUT_FORMATS,
    PLATFORMS,
    RESUME_STAGES,
    TERMINAL_STATUSES,
    TRANSCRIPTION_BACKENDS,
    VALID_STATUSES,
    VISION_BACKENDS,
    AgentError,
)
from .agent.service import AgentService


class UsageError(Exception):
    """Raised by the custom argument parser instead of exiting immediately."""


class AgentArgumentParser(argparse.ArgumentParser):
    def error(self, message: str) -> None:  # type: ignore[override]
        raise UsageError(message)


COMMANDS: tuple[str, ...] = (
    "doctor",
    "submit",
    "run",
    "list",
    "status",
    "wait",
    "events",
    "result",
    "transcript",
    "summary",
    "segments",
    "artifacts",
    "artifact",
    "cancel",
    "resume",
    "retry",
    "models",
)


def _configure_streams() -> None:
    for stream in (sys.stdout, sys.stderr):
        try:
            stream.reconfigure(encoding="utf-8", errors="replace")  # type: ignore[union-attr]
        except (AttributeError, ValueError):
            pass


def _add_global_options(parser: argparse.ArgumentParser, *, suppress: bool = False) -> None:
    default = argparse.SUPPRESS if suppress else None
    parser.add_argument("--db", dest="db", default=default, help="Path to the agent SQLite database")
    parser.add_argument(
        "--data-dir", dest="data_dir", default=default, help="Vivid data directory (default from settings)"
    )
    if suppress:
        parser.add_argument(
            "--pretty", dest="pretty", action="store_true", default=argparse.SUPPRESS, help=argparse.SUPPRESS
        )
    else:
        parser.add_argument(
            "--pretty", dest="pretty", action="store_true", default=False, help="Pretty-print JSON output"
        )


def _add_source_options(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("source", metavar="SOURCE", help="Video URL, local file path, or fake:// source")
    parser.add_argument("--format", dest="format", choices=list(OUTPUT_FORMATS), default=None)
    parser.add_argument("--project-name", dest="project_name", default=None)
    parser.add_argument("--platform", dest="platform", choices=list(PLATFORMS), default=None)
    parser.add_argument("--model", dest="model", default=None)
    parser.add_argument("--acquisition-mode", dest="acquisition_mode", choices=list(ACQUISITION_MODES), default=None)
    parser.add_argument(
        "--transcription-backend", dest="transcription_backend", choices=list(TRANSCRIPTION_BACKENDS), default=None
    )
    parser.add_argument("--vision-backend", dest="vision_backend", choices=list(VISION_BACKENDS), default=None)
    parser.add_argument("--language", dest="language", default=None)
    parser.add_argument("--transcription-preset-id", dest="transcription_preset_id", default=None)
    parser.add_argument("--summary-prompt-id", dest="summary_prompt_id", default=None)
    parser.add_argument("--summary-system-prompt", dest="summary_system_prompt", default=None)
    parser.add_argument("--summary-user-prompt", dest="summary_user_prompt", default=None)
    parser.add_argument("--vision-api-config-id", dest="vision_api_config_id", default=None)
    parser.add_argument("--vision-prompt-id", dest="vision_prompt_id", default=None)
    parser.add_argument("--vision-prompt", dest="vision_prompt", default=None)
    parser.add_argument("--vision-system-prompt", dest="vision_system_prompt", default=None)
    parser.add_argument("--vision-sample-ms", dest="vision_sample_ms", type=int, default=None)
    parser.add_argument("--vision-min-duration-ms", dest="vision_min_duration_ms", type=int, default=None)
    parser.add_argument("--llm-max-chars", dest="llm_max_chars", type=int, default=None)
    parser.add_argument("--summary-model-ref", dest="summary_model_ref", default=None)
    parser.add_argument("--calibration-model-ref", dest="calibration_model_ref", default=None)
    parser.add_argument("--vision-model-ref", dest="vision_model_ref", default=None)
    parser.add_argument("--summary-reasoning", dest="summary_reasoning", choices=["off", "low", "medium", "high", "xhigh", "max"], default=None)
    parser.add_argument("--calibration-reasoning", dest="calibration_reasoning", choices=["off", "low", "medium", "high", "xhigh", "max"], default=None)
    parser.add_argument("--vision-reasoning", dest="vision_reasoning", choices=["off", "low", "medium", "high", "xhigh", "max"], default=None)
    parser.add_argument("--transcribe-timeout", dest="transcribe_timeout", type=int, default=None)
    parser.add_argument("--ocr-timeout", dest="ocr_timeout", type=int, default=None)
    parser.add_argument("--no-keep-files", dest="no_keep_files", action="store_true")
    parser.add_argument("--idempotency-key", dest="idempotency_key", default=None)


def build_parser() -> AgentArgumentParser:
    parser = AgentArgumentParser(
        prog="python -m app.agent_cli",
        description="Vivid agent-native, machine-readable CLI (JSON envelope on stdout, logs on stderr).",
    )
    _add_global_options(parser)
    parser.add_argument("--version", dest="version", action="store_true", help="Print contract/package version envelope")
    sub = parser.add_subparsers(dest="command", metavar="COMMAND")

    def add(name: str, help_text: str) -> AgentArgumentParser:
        child = sub.add_parser(name, help=help_text)
        _add_global_options(child, suppress=True)
        return child  # type: ignore[return-value]

    add("doctor", "Read-only capability diagnostics (offline, no installs)")

    submit = add("submit", "Enqueue an asynchronous video understanding job")
    _add_source_options(submit)

    run = add("run", "Enqueue and wait for a job to finish")
    _add_source_options(run)
    run.add_argument("--timeout", dest="timeout", type=float, default=0.0)

    list_parser = add("list", "List jobs")
    list_parser.add_argument("--status", dest="status", choices=list(VALID_STATUSES), default=None)
    list_parser.add_argument("--limit", dest="limit", type=int, default=20)
    list_parser.add_argument("--cursor", dest="cursor", default=None)

    status = add("status", "Show job status and recent events")
    status.add_argument("job_id", metavar="JOB_ID")
    status.add_argument("--events", dest="events", type=int, default=10)

    wait = add("wait", "Wait for a job to reach a terminal state")
    wait.add_argument("job_id", metavar="JOB_ID")
    wait.add_argument("--timeout", dest="timeout", type=float, default=30.0)

    events = add("events", "Read job events after a sequence number")
    events.add_argument("job_id", metavar="JOB_ID")
    events.add_argument("--after-seq", dest="after_seq", type=int, default=0)
    events.add_argument("--limit", dest="limit", type=int, default=100)

    result = add("result", "Read the projected finished result")
    result.add_argument("job_id", metavar="JOB_ID")
    result.add_argument("--include-transcript", dest="include_transcript", action="store_true")
    result.add_argument("--include-rendered", dest="include_rendered", action="store_true")

    transcript = add("transcript", "Read the transcript projection")
    transcript.add_argument("job_id", metavar="JOB_ID")
    transcript.add_argument("--include-segments", dest="include_segments", action="store_true")
    transcript.add_argument("--offset", dest="offset", type=int, default=0)
    transcript.add_argument("--limit", dest="limit", type=int, default=100)

    summary = add("summary", "Read summary and calibration with degradation metadata")
    summary.add_argument("job_id", metavar="JOB_ID")

    segments = add("segments", "Read transcript segments")
    segments.add_argument("job_id", metavar="JOB_ID")
    segments.add_argument("--offset", dest="offset", type=int, default=0)
    segments.add_argument("--limit", dest="limit", type=int, default=200)

    artifacts = add("artifacts", "List job artifacts")
    artifacts.add_argument("job_id", metavar="JOB_ID")

    artifact = add("artifact", "Read or export one artifact")
    artifact.add_argument("job_id", metavar="JOB_ID")
    artifact.add_argument("name", metavar="NAME")
    artifact.add_argument("--max-bytes", dest="max_bytes", type=int, default=65536)
    artifact.add_argument("--out", dest="out", default=None)
    artifact.add_argument("--overwrite", dest="overwrite", action="store_true")

    cancel = add("cancel", "Cancel a queued or running job")
    cancel.add_argument("job_id", metavar="JOB_ID")

    resume = add("resume", "Start a new job resumed from a parent job's checkpoint")
    resume.add_argument("job_id", metavar="JOB_ID")
    resume.add_argument("--stage", dest="stage", choices=list(RESUME_STAGES), default=None)
    resume.add_argument("--idempotency-key", dest="idempotency_key", default=None)

    retry = add("retry", "Start a new job retrying a terminal parent job")
    retry.add_argument("job_id", metavar="JOB_ID")
    retry.add_argument("--idempotency-key", dest="idempotency_key", default=None)

    models = add("models", "Inspect, validate and select models from the shared catalog (models test is the only network probe)")
    models_sub = models.add_subparsers(dest="models_command", metavar="ACTION", parser_class=AgentArgumentParser)

    def add_models_action(name: str, help_text: str) -> AgentArgumentParser:
        child = models_sub.add_parser(name, help=help_text)
        _add_global_options(child, suppress=True)
        return child  # type: ignore[return-value]

    m_list = add_models_action("list", "List the model catalog (read-only, offline)")
    m_list.add_argument("--provider", dest="provider", default=None)
    m_list.add_argument("--role", dest="role", choices=["summary", "calibration", "vision"], default=None)

    m_show = add_models_action("show", "Show one model and its resolved preview")
    m_show.add_argument("model_ref", metavar="MODEL_REF")

    m_resolve = add_models_action("resolve", "Resolve a role to model, protocol, reasoning wire and BudgetPlan")
    m_resolve.add_argument("--role", dest="role", required=True, choices=["summary", "calibration", "vision"])
    m_resolve.add_argument("--reasoning", dest="reasoning", choices=["off", "low", "medium", "high", "xhigh", "max"], default=None)
    m_resolve.add_argument("--llm-max-chars", dest="llm_max_chars", type=int, default=None)

    m_validate = add_models_action("validate", "Validate the catalog file (read-only)")
    m_validate.add_argument("--strict", dest="strict", action="store_true")

    m_select = add_models_action("select", "Write a role selection into the catalog (atomic, revision checked)")
    m_select.add_argument("--role", dest="role", required=True, choices=["summary", "calibration", "vision"])
    m_select.add_argument("--model", dest="model", default=None)
    m_select.add_argument("--reasoning", dest="reasoning", choices=["off", "low", "medium", "high", "xhigh", "max"], default=None)
    m_select.add_argument("--fallback", dest="fallback", action="append", default=None, help="Fallback model ref (repeatable; optional ':level' suffix)")
    m_select.add_argument("--clear", dest="clear", action="store_true")
    m_select.add_argument("--expected-revision", dest="expected_revision", type=int, default=None)

    m_test = add_models_action("test", "Run one minimal open-world diagnostic request using the selected/overridden model")
    m_test.add_argument("--role", dest="test_role", required=True, choices=["summary", "vision"])
    m_test.add_argument("--model", dest="model", default=None)
    m_test.add_argument("--reasoning", dest="reasoning", choices=["off", "low", "medium", "high", "xhigh", "max"], default=None)
    m_test.add_argument("--timeout", dest="timeout", type=float, default=None)

    return parser


def _request_from_args(args: argparse.Namespace) -> dict[str, Any]:
    options = {
        "project_name": getattr(args, "project_name", None),
        "output_format": getattr(args, "format", None),
        "whisper_model": getattr(args, "model", None),
        "forced_platform": getattr(args, "platform", None),
        "acquisition_mode": getattr(args, "acquisition_mode", None),
        "transcription_backend": getattr(args, "transcription_backend", None),
        "vision_backend": getattr(args, "vision_backend", None),
        "language": getattr(args, "language", None),
        "transcription_preset_id": getattr(args, "transcription_preset_id", None),
        "transcribe_timeout": getattr(args, "transcribe_timeout", None),
        "ocr_timeout": getattr(args, "ocr_timeout", None),
        "llm_max_chars": getattr(args, "llm_max_chars", None),
        "summary_prompt_id": getattr(args, "summary_prompt_id", None),
        "summary_system_prompt": getattr(args, "summary_system_prompt", None),
        "summary_user_prompt": getattr(args, "summary_user_prompt", None),
        "vision_api_config_id": getattr(args, "vision_api_config_id", None),
        "vision_prompt_id": getattr(args, "vision_prompt_id", None),
        "vision_prompt": getattr(args, "vision_prompt", None),
        "vision_system_prompt": getattr(args, "vision_system_prompt", None),
        "vision_sample_ms": getattr(args, "vision_sample_ms", None),
        "vision_min_duration_ms": getattr(args, "vision_min_duration_ms", None),
        "summary_model_ref": getattr(args, "summary_model_ref", None),
        "calibration_model_ref": getattr(args, "calibration_model_ref", None),
        "vision_model_ref": getattr(args, "vision_model_ref", None),
        "summary_reasoning": getattr(args, "summary_reasoning", None),
        "calibration_reasoning": getattr(args, "calibration_reasoning", None),
        "vision_reasoning": getattr(args, "vision_reasoning", None),
    }
    request: dict[str, Any] = {"source": args.source}
    for key, value in options.items():
        if value is not None:
            request[key] = value
    if getattr(args, "no_keep_files", False):
        request["no_keep_files"] = True
    return request


def _run_command(args: argparse.Namespace, service: AgentService) -> dict[str, Any]:
    timeout = float(args.timeout)
    if not math.isfinite(timeout) or timeout < 0:
        raise AgentError(
            "invalid_argument",
            "timeout must be a non-negative finite number",
            details={"param": "timeout"},
        )
    submitted = service.submit(_request_from_args(args), idempotency_key=args.idempotency_key)
    job_id = submitted["job"]["job_id"]
    if timeout == 0:
        while True:
            waited = service.wait(job_id, timeout_s=30.0)
            if not waited["timed_out"]:
                break
    else:
        deadline = time.monotonic() + timeout
        while True:
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                waited = service.wait(job_id, timeout_s=0.0)
                break
            waited = service.wait(job_id, timeout_s=remaining)
            if not waited["timed_out"]:
                break
    job = waited["job"]
    if waited["timed_out"]:
        raise AgentError(
            "wait_timeout",
            "Timed out waiting for the job to finish; the job keeps running",
            details={"job": job},
        )
    status = job.get("status")
    if status == "completed":
        return {"job": job}
    if status == "failed":
        error = job.get("error") or {}
        raise AgentError(
            "job_failed",
            str(error.get("message") or "Job failed"),
            details={"job": job},
        )
    if status == "cancelled":
        raise AgentError("job_cancelled", "Job was cancelled", details={"job": job})
    return {"job": job}


def _parse_fallbacks(values: list[str] | None) -> list[dict[str, Any]] | None:
    if not values:
        return None
    fallbacks: list[dict[str, Any]] = []
    for raw in values:
        text = str(raw).strip()
        if not text:
            raise AgentError("invalid_argument", "fallback model reference must be non-empty", details={"param": "fallback"})
        if ":" in text:
            model, level = text.rsplit(":", 1)
            fallbacks.append({"model": model.strip(), "reasoning": level.strip()})
        else:
            fallbacks.append({"model": text})
    return fallbacks


def _execute_models(args: argparse.Namespace, service: AgentService) -> dict[str, Any]:
    action = getattr(args, "models_command", None)
    if action == "list":
        return service.models_list(provider=args.provider, role=args.role)
    if action == "show":
        return service.models_show(args.model_ref)
    if action == "resolve":
        return service.models_resolve(args.role, reasoning=args.reasoning, llm_max_chars=args.llm_max_chars)
    if action == "validate":
        data = service.models_validate(strict=bool(args.strict))
        validation = data["validation"]
        if not validation["ok"]:
            first = validation["errors"][0] if validation["errors"] else {"code": "model_config_invalid", "message": "Catalog validation failed"}
            raise AgentError(
                "model_config_invalid",
                f"Catalog validation failed: {first.get('code')}: {first.get('message')}",
                details={"validation": validation},
                exit_code=4,
            )
        return data
    if action == "select":
        if args.clear and args.model:
            raise UsageError("models select: --model cannot be combined with --clear")
        if not args.clear and not args.model:
            raise UsageError("models select: --model is required unless --clear is used")
        return service.models_select(
            args.role,
            None if args.clear else args.model,
            reasoning=args.reasoning,
            fallbacks=_parse_fallbacks(args.fallback),
            clear=bool(args.clear),
            expected_revision=args.expected_revision,
        )
    if action == "test":
        return service.models_test(
            args.test_role,
            model_ref=args.model,
            reasoning=args.reasoning,
            timeout_seconds=args.timeout,
        )
    raise UsageError("models requires an action: list, show, resolve, validate, select or test")


def _execute(args: argparse.Namespace, service: AgentService) -> dict[str, Any]:
    command = args.command
    if command == "models":
        return _execute_models(args, service)
    if command == "doctor":
        return service.doctor()
    if command == "submit":
        return service.submit(_request_from_args(args), idempotency_key=args.idempotency_key)
    if command == "run":
        return _run_command(args, service)
    if command == "list":
        return service.list_jobs(status=args.status, limit=args.limit, cursor=args.cursor)
    if command == "status":
        return service.get_job(args.job_id, event_limit=args.events)
    if command == "wait":
        return service.wait(args.job_id, timeout_s=args.timeout)
    if command == "events":
        return service.events(args.job_id, after_seq=args.after_seq, limit=args.limit)
    if command == "result":
        return service.result(
            args.job_id,
            include_transcript=args.include_transcript,
            include_rendered=args.include_rendered,
        )
    if command == "transcript":
        return service.transcript(
            args.job_id,
            include_segments=args.include_segments,
            offset=args.offset,
            limit=args.limit,
        )
    if command == "summary":
        return service.summary(args.job_id)
    if command == "segments":
        return service.segments(args.job_id, offset=args.offset, limit=args.limit)
    if command == "artifacts":
        return service.artifacts(args.job_id)
    if command == "artifact":
        if args.out:
            return service.export_artifact(
                args.job_id, args.name, args.out, overwrite=bool(args.overwrite)
            )
        return service.read_artifact(args.job_id, args.name, max_bytes=args.max_bytes)
    if command == "cancel":
        return service.cancel(args.job_id)
    if command == "resume":
        return service.resume(args.job_id, stage=args.stage, idempotency_key=args.idempotency_key)
    if command == "retry":
        return service.retry(args.job_id, idempotency_key=args.idempotency_key)
    raise UsageError(f"unknown command: {command}")


def _package_version() -> str:
    try:
        return importlib.metadata.version("vivid-quickread") or "0.1.0"
    except Exception:  # noqa: BLE001
        return "0.1.0"


def _guess_command(argv: list[str]) -> str:
    for token in argv:
        if token in COMMANDS:
            return token
    if "--version" in argv:
        return "version"
    return "unknown"


def _write_envelope(envelope: dict[str, Any], *, pretty: bool) -> None:
    if pretty:
        text = json.dumps(envelope, ensure_ascii=False, indent=2)
    else:
        text = json.dumps(envelope, ensure_ascii=False, separators=(",", ":"))
    sys.stdout.write(text + "\n")
    sys.stdout.flush()


def main(argv: list[str] | None = None) -> int:
    _configure_streams()
    raw_argv = list(sys.argv[1:] if argv is None else argv)
    request_id = new_request_id()
    started = time.monotonic()
    command = _guess_command(raw_argv)
    pretty = "--pretty" in raw_argv

    def elapsed_ms() -> int:
        return int((time.monotonic() - started) * 1000)

    try:
        parser = build_parser()
        args = parser.parse_args(raw_argv)
        pretty = bool(getattr(args, "pretty", False))
        command = getattr(args, "command", None) or command
        if command == "models":
            models_action = getattr(args, "models_command", None) or "unknown"
            command = f"models.{models_action}"
        if getattr(args, "version", False) and not getattr(args, "command", None):
            command = "version"
            envelope = make_envelope(
                "version",
                data={
                    "contract_version": CONTRACT_VERSION,
                    "package_version": _package_version(),
                    "agent_contract": "vivid-agent-contract/1",
                },
                request_id=request_id,
                elapsed_ms=elapsed_ms(),
            )
            _write_envelope(envelope, pretty=pretty)
            return 0
        if not getattr(args, "command", None):
            raise UsageError("a command is required (use --help for usage)")
        data_dir = getattr(args, "data_dir", None)
        db_path = getattr(args, "db", None)
        service = AgentService(
            None,
            data_dir=Path(data_dir) if data_dir else None,
            db_path=Path(db_path) if db_path else None,
        )
        try:
            data = _execute(args, service)
        finally:
            service.close()
        envelope = make_envelope(
            command, data=data, request_id=request_id, elapsed_ms=elapsed_ms()
        )
        _write_envelope(envelope, pretty=pretty)
        return 0
    except UsageError as exc:
        envelope = make_envelope(
            command,
            error={
                "code": "usage_error",
                "message": str(exc),
                "retryable": False,
                "details": {"hint": "Use --help to see available commands and options."},
            },
            request_id=request_id,
            elapsed_ms=elapsed_ms(),
        )
        _write_envelope(envelope, pretty=pretty)
        return 2
    except AgentError as exc:
        envelope = make_envelope(
            command, error=exc.to_dict(), request_id=request_id, elapsed_ms=elapsed_ms()
        )
        _write_envelope(envelope, pretty=pretty)
        return exc.exit_code
    except KeyboardInterrupt:
        print("[agent_cli] interrupted", file=sys.stderr)
        return 130
    except SystemExit:
        raise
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
            elapsed_ms=elapsed_ms(),
        )
        _write_envelope(envelope, pretty=pretty)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
