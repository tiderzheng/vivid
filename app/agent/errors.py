from __future__ import annotations

import sqlite3
from typing import Any, Mapping

CONTRACT_VERSION = "1"
SCHEMA_VERSION = 1

# AgentError error codes -> CLI exit codes (contract §2.8)
EXIT_CODES: dict[str, int] = {
    "internal_error": 1,
    "usage_error": 2,
    "invalid_argument": 2,
    "unsupported_transport": 2,
    "artifact_not_file": 2,
    "artifact_not_text": 2,
    "artifact_outside_workdir": 2,
    "job_not_found": 3,
    "artifact_not_found": 3,
    "job_not_completed": 4,
    "job_not_cancellable": 4,
    "job_not_terminal": 4,
    "stage_unavailable": 4,
    "workdir_missing": 4,
    "idempotency_conflict": 4,
    "result_unavailable": 4,
    "artifact_exists": 4,
    "job_failed": 5,
    "job_cancelled": 5,
    "wait_timeout": 6,
    "runtime_error": 7,
}

RETRYABLE_CODES: frozenset[str] = frozenset(
    {
        "runtime_error",
        "wait_timeout",
        "pipeline_failed",
        "pipeline_timeout",
        "data_dir_busy",
        "interrupted_after_restart",
    }
)

JOB_ERROR_CODES: frozenset[str] = frozenset(
    {
        "data_dir_busy",
        "invalid_argument",
        "source_not_found",
        "pipeline_timeout",
        "pipeline_failed",
        "worker_spawn_failed",
        "interrupted_after_restart",
    }
)

MAX_ERROR_MESSAGE = 2000


class AgentError(Exception):
    """Structured error exposed by the shared agent service."""

    def __init__(
        self,
        code: str,
        message: str,
        *,
        details: Mapping[str, Any] | None = None,
        retryable: bool | None = None,
        exit_code: int | None = None,
    ) -> None:
        super().__init__(message)
        self.code = code
        self.message = str(message)
        safe_details = dict(details) if details else {}
        self.details: dict[str, Any] = safe_details
        self.retryable = (
            bool(retryable) if retryable is not None else code in RETRYABLE_CODES
        )
        self.exit_code = (
            int(exit_code) if exit_code is not None else EXIT_CODES.get(code, 1)
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "code": self.code,
            "message": self.message,
            "retryable": self.retryable,
            "details": self.details,
        }


def truncate_message(message: str, limit: int = MAX_ERROR_MESSAGE) -> str:
    text = str(message or "")
    if len(text) <= limit:
        return text
    return text[: max(0, limit - 15)] + "... [truncated]"


def map_worker_exception(exc: BaseException, *, stage: str) -> dict[str, Any]:
    """Map an exception raised while executing a job into `job.error` shape."""
    from .envelope import redact_secrets

    last_stage = str(stage or "preparing")
    details: dict[str, Any] = {}
    if isinstance(exc, sqlite3.Error):
        code = "pipeline_failed"
        retryable = True
        message = truncate_message(redact_secrets(f"SQLite error: {exc}", max_string=MAX_ERROR_MESSAGE))
        details = {"error_type": type(exc).__name__}
    else:
        # Lazy import avoids a hard dependency cycle at module import time.
        from ..services.quickread_lock import QuickreadLockBusyError

        if isinstance(exc, QuickreadLockBusyError):
            code = "data_dir_busy"
            retryable = True
            message = truncate_message(redact_secrets(str(exc), max_string=MAX_ERROR_MESSAGE))
            details = exc.holder_details()
        elif isinstance(exc, ValueError):
            code = "invalid_argument"
            retryable = False
            message = truncate_message(
                redact_secrets(str(exc) or "Invalid pipeline options", max_string=MAX_ERROR_MESSAGE)
            )
        elif isinstance(exc, FileNotFoundError):
            code = "source_not_found"
            retryable = False
            message = truncate_message(redact_secrets(str(exc) or "Source not found", max_string=MAX_ERROR_MESSAGE))
        elif isinstance(exc, TimeoutError):
            code = "pipeline_timeout"
            retryable = True
            message = truncate_message(redact_secrets(str(exc) or "Pipeline timed out", max_string=MAX_ERROR_MESSAGE))
        else:
            code = "pipeline_failed"
            retryable = True
            message = truncate_message(
                redact_secrets(str(exc) or type(exc).__name__, max_string=MAX_ERROR_MESSAGE)
            )
            details = {"error_type": type(exc).__name__}
    return {
        "code": code,
        "message": message,
        "retryable": retryable,
        "stage": last_stage,
        "details": details,
    }


def job_error(
    code: str,
    message: str,
    *,
    stage: str,
    retryable: bool | None = None,
    details: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    return {
        "code": code,
        "message": truncate_message(message),
        "retryable": bool(retryable) if retryable is not None else code in RETRYABLE_CODES,
        "stage": str(stage or "queued"),
        "details": dict(details) if details else {},
    }


# Re-exported constants used by validators.
VALID_STATUSES: tuple[str, ...] = (
    "queued",
    "running",
    "completed",
    "failed",
    "cancelled",
)
TERMINAL_STATUSES: frozenset[str] = frozenset({"completed", "failed", "cancelled"})
RESUME_STAGES: tuple[str, ...] = (
    "transcription",
    "summarize",
    "calibrate",
    "render",
    "artifacts",
)
OUTPUT_FORMATS: tuple[str, ...] = ("transcript", "summary", "both")
ACQUISITION_MODES: tuple[str, ...] = ("auto", "smart", "prefer_ocr", "force_ocr")
TRANSCRIPTION_BACKENDS: tuple[str, ...] = ("auto", "internal", "ears4_api")
VISION_BACKENDS: tuple[str, ...] = ("auto", "internal", "eyes_api")
PLATFORMS: tuple[str, ...] = ("bilibili", "douyin", "youtube", "generic", "local")
