from __future__ import annotations

import base64
import functools
import hashlib
import json
import math
import os
import re
import shutil
import sqlite3
import threading
import time
import uuid
from pathlib import Path
from typing import Any, Callable, Mapping

from ..config import Settings, load_settings
from ..model_config.admin import AdminError
from ..services.run_state import (
    available_resume_stages,
    load_run_state,
    suggested_resume_stage,
)
from ..utils.source_policy import normalize_source
from .capabilities import build_doctor_payload
from .envelope import jsonable, utc_now
from .errors import (
    ACQUISITION_MODES,
    OUTPUT_FORMATS,
    PLATFORMS,
    RESUME_STAGES,
    TERMINAL_STATUSES,
    TRANSCRIPTION_BACKENDS,
    VALID_STATUSES,
    VISION_BACKENDS,
    AgentError,
    job_error,
)
from .models import JobRecord
from .proc import pid_alive, spawn_worker, terminate_process_tree, wait_for_pid_exit
from .projection import (
    artifact_files,
    artifacts_view,
    build_job_view,
    build_result_view,
    default_result_path,
    read_artifact_view,
    resolve_artifact,
    result_workdir,
    segments_view,
    summary_view,
    transcript_projection,
    transcript_view,
)
from .store import AgentStore, heartbeat_expired, heartbeat_is_fresh

REQUEST_WHITELIST: tuple[str, ...] = (
    "source",
    "project_name",
    "output_format",
    "whisper_model",
    "forced_platform",
    "acquisition_mode",
    "transcription_backend",
    "vision_backend",
    "language",
    "transcription_preset_id",
    "transcribe_timeout",
    "ocr_timeout",
    "llm_max_chars",
    "summary_prompt_id",
    "summary_system_prompt",
    "summary_user_prompt",
    "vision_api_config_id",
    "vision_prompt_id",
    "vision_prompt",
    "vision_system_prompt",
    "vision_sample_ms",
    "vision_min_duration_ms",
    "no_keep_files",
    "resume_workdir",
    "resume_stage",
    "summary_model_ref",
    "calibration_model_ref",
    "vision_model_ref",
    "summary_reasoning",
    "calibration_reasoning",
    "vision_reasoning",
)

# Catalog reasoning levels accepted as per-role overrides (contract §5.4 / §6.4).
MODEL_REASONING_LEVELS: tuple[str, ...] = ("off", "low", "medium", "high", "xhigh", "max")
_MODEL_REF_RE = re.compile(r"^[a-z0-9][a-z0-9_-]{0,63}/.+$")
_MODEL_REF_FIELDS: tuple[str, ...] = ("summary_model_ref", "calibration_model_ref", "vision_model_ref")
_REASONING_FIELDS: tuple[str, ...] = ("summary_reasoning", "calibration_reasoning", "vision_reasoning")

_ENUM_FIELDS: dict[str, tuple[str, ...]] = {
    "output_format": OUTPUT_FORMATS,
    "forced_platform": PLATFORMS,
    "acquisition_mode": ACQUISITION_MODES,
    "transcription_backend": TRANSCRIPTION_BACKENDS,
    "vision_backend": VISION_BACKENDS,
    "summary_reasoning": MODEL_REASONING_LEVELS,
    "calibration_reasoning": MODEL_REASONING_LEVELS,
    "vision_reasoning": MODEL_REASONING_LEVELS,
}

_INT_FIELDS: dict[str, int] = {
    "vision_sample_ms": 0,
    "vision_min_duration_ms": 0,
    "transcribe_timeout": 1,
    "ocr_timeout": 1,
    "llm_max_chars": 0,  # 0 = auto (token budget only)
}

_STRING_FIELDS: dict[str, int] = {
    "source": 4096,
    "project_name": 200,
    "whisper_model": 200,
    "language": 32,
    "transcription_preset_id": 200,
    "summary_prompt_id": 200,
    "vision_api_config_id": 200,
    "vision_prompt_id": 200,
    "summary_model_ref": 200,
    "calibration_model_ref": 200,
    "vision_model_ref": 200,
}

_PROMPT_FIELDS: tuple[str, ...] = (
    "summary_system_prompt",
    "summary_user_prompt",
    "vision_prompt",
    "vision_system_prompt",
)
_PROMPT_MAX_CHARS = 200000

_ARTIFACT_NAME_RE = re.compile(r"^[a-z0-9_]+$")
_SECRET_FIELD_NAMES = frozenset(
    {
        "bili_cookie",
        "sessdata",
        "authorization",
        "cookie",
        "cookies",
        "password",
        "token",
        "access_token",
        "refresh_token",
        "secret",
    }
)
DEFAULT_RUNNER = "app.pipeline.orchestrator:run_quickread"


def _is_secret_key(name: str) -> bool:
    lower = str(name).strip().lower()
    if lower in _SECRET_FIELD_NAMES:
        return True
    if lower.endswith("api_key") or lower.endswith("_apikey") or "api_key" in lower:
        return True
    if lower.endswith("secret") or lower.endswith("password"):
        return True
    return False


def _invalid(param: str, message: str, **extra: Any) -> AgentError:
    details = {"param": param}
    details.update(extra)
    return AgentError("invalid_argument", message, details=details)


def _is_int(value: Any) -> bool:
    return isinstance(value, int) and not isinstance(value, bool)


def _is_number(value: Any) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool)


def validate_request(request: Mapping[str, Any]) -> dict[str, Any]:
    """Validate and whitelist-normalise a submit/resume/retry request."""
    if not isinstance(request, Mapping):
        raise _invalid("request", "Request must be an object")
    normalized: dict[str, Any] = {}
    for raw_key, value in request.items():
        if not isinstance(raw_key, str) or not raw_key:
            raise _invalid("request", "Request keys must be non-empty strings")
        key = raw_key
        if _is_secret_key(key):
            raise _invalid(
                key,
                f"Sensitive fields are not accepted; configure secrets via environment variables: {key}",
            )
        if key not in REQUEST_WHITELIST:
            raise _invalid(key, f"Unsupported request field: {key}")
        if value is None:
            continue
        if key in _STRING_FIELDS:
            if isinstance(value, Path):
                value = str(value)
            if not isinstance(value, str):
                raise _invalid(key, f"{key} must be a string")
            text = value.strip() if key != "source" else value.strip()
            if key == "source":
                if not text:
                    raise _invalid(key, "source is required and must be a non-empty string")
                text = normalize_source(text)
                if len(text) > _STRING_FIELDS[key]:
                    raise _invalid(key, f"source exceeds {_STRING_FIELDS[key]} characters")
                normalized[key] = text
            else:
                if not text:
                    continue
                if len(text) > _STRING_FIELDS[key]:
                    raise _invalid(key, f"{key} exceeds {_STRING_FIELDS[key]} characters")
                if key in _MODEL_REF_FIELDS and _MODEL_REF_RE.match(text) is None:
                    raise _invalid(
                        key,
                        f"{key} must be a model reference '<provider_id>/<model_id>' "
                        "(lowercase provider id, 1-64 chars, followed by '/' and the model id)",
                    )
                normalized[key] = text
            continue
        if key in _ENUM_FIELDS:
            allowed = _ENUM_FIELDS[key]
            if not isinstance(value, str) or value not in allowed:
                raise _invalid(key, f"{key} must be one of: {', '.join(allowed)}", allowed=list(allowed))
            normalized[key] = value
            continue
        if key in _INT_FIELDS:
            if not _is_int(value):
                raise _invalid(key, f"{key} must be an integer")
            minimum = _INT_FIELDS[key]
            if value < minimum:
                raise _invalid(key, f"{key} must be >= {minimum}", minimum=minimum)
            normalized[key] = int(value)
            continue
        if key == "no_keep_files":
            if not isinstance(value, bool):
                raise _invalid(key, "no_keep_files must be a boolean")
            if value:
                normalized[key] = True
            continue
        if key in _PROMPT_FIELDS:
            if not isinstance(value, str):
                raise _invalid(key, f"{key} must be a string")
            if not value.strip():
                continue
            if len(value) > _PROMPT_MAX_CHARS:
                raise _invalid(key, f"{key} exceeds {_PROMPT_MAX_CHARS} characters")
            normalized[key] = value
            continue
        if key == "resume_workdir":
            if isinstance(value, Path):
                value = str(value)
            if not isinstance(value, str) or not value.strip():
                raise _invalid(key, "resume_workdir must be a non-empty path string")
            if len(value) > 4096:
                raise _invalid(key, "resume_workdir is too long")
            normalized[key] = value.strip()
            continue
        if key == "resume_stage":
            if not isinstance(value, str) or value not in RESUME_STAGES:
                raise _invalid(
                    key,
                    f"resume_stage must be one of: {', '.join(RESUME_STAGES)}",
                    allowed=list(RESUME_STAGES),
                )
            normalized[key] = value
            continue
        raise _invalid(key, f"Unsupported request field: {key}")
    if "source" not in normalized:
        raise _invalid("source", "source is required")
    return normalized


def validate_idempotency_key(value: Any) -> str | None:
    if value is None:
        return None
    if not isinstance(value, str):
        raise _invalid("idempotency_key", "idempotency_key must be a string")
    if len(value) < 1 or len(value) > 200:
        raise _invalid("idempotency_key", "idempotency_key must be 1-200 characters")
    return value


def _fingerprint(request: dict[str, Any], relation: dict[str, Any] | None) -> str:
    canonical = json.dumps(
        {"request": request, "relation": relation},
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=False,
    )
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


def _encode_cursor(created_at: str, rowid: int) -> str:
    raw = json.dumps([created_at, int(rowid)], separators=(",", ":")).encode("utf-8")
    return base64.urlsafe_b64encode(raw).decode("ascii")


def _decode_cursor(cursor: str) -> tuple[str, int]:
    try:
        raw = base64.urlsafe_b64decode(cursor.encode("ascii"))
        value = json.loads(raw.decode("utf-8"))
        if (
            isinstance(value, list)
            and len(value) == 2
            and isinstance(value[0], str)
            and isinstance(value[1], int)
            and not isinstance(value[1], bool)
        ):
            return value[0], value[1]
    except Exception as exc:  # noqa: BLE001
        raise _invalid("cursor", "cursor is not valid") from exc
    raise _invalid("cursor", "cursor is not valid")


def _parse_runner_spec(spec: str | None) -> tuple[str, str]:
    text = (spec or "").strip() or DEFAULT_RUNNER
    if ":" not in text:
        raise AgentError(
            "runtime_error",
            "VIVID_AGENT_RUNNER must have the form module:callable",
            details={"param": "VIVID_AGENT_RUNNER"},
        )
    module_name, callable_name = text.split(":", 1)
    module_name, callable_name = module_name.strip(), callable_name.strip()
    if not module_name or not callable_name:
        raise AgentError(
            "runtime_error",
            "VIVID_AGENT_RUNNER must have the form module:callable",
            details={"param": "VIVID_AGENT_RUNNER"},
        )
    return module_name, callable_name


def _translate_errors(method: Callable[..., Any]) -> Callable[..., Any]:
    @functools.wraps(method)
    def wrapper(self: "AgentService", *args: Any, **kwargs: Any) -> Any:
        try:
            return method(self, *args, **kwargs)
        except AgentError:
            raise
        except sqlite3.Error as exc:
            raise AgentError(
                "runtime_error",
                f"Agent database error: {type(exc).__name__}",
                details={"reason": "database_error"},
            ) from exc
        except OSError as exc:
            raise AgentError(
                "runtime_error",
                f"Agent runtime I/O error: {type(exc).__name__}",
                details={"reason": "io_error"},
            ) from exc

    return wrapper


class AgentService:
    """The single shared application service used by CLI, MCP and tests."""

    def __init__(
        self,
        settings: Settings | None = None,
        *,
        data_dir: Path | None = None,
        db_path: Path | None = None,
        max_workers: int | None = None,
        runner: str | None = None,
    ) -> None:
        self.settings = settings or load_settings()
        if data_dir is not None:
            self.data_dir = Path(data_dir).expanduser().resolve()
        else:
            self.data_dir = Path(self.settings.data_dir).expanduser().resolve()
        env_db = os.environ.get("VIVID_AGENT_DB")
        if db_path is not None:
            self.db_path = Path(db_path).expanduser().resolve()
        elif env_db and env_db.strip():
            self.db_path = Path(env_db).expanduser().resolve()
        else:
            self.db_path = self.data_dir / "agent" / "agent.db"
        if max_workers is not None:
            if not _is_int(max_workers) or int(max_workers) < 1:
                raise AgentError(
                    "runtime_error",
                    "max_workers must be an integer >= 1",
                    details={"param": "max_workers"},
                )
            self.max_workers = int(max_workers)
        else:
            raw_workers = (os.environ.get("VIVID_AGENT_MAX_WORKERS") or "1").strip() or "1"
            try:
                parsed_workers = int(raw_workers)
            except ValueError as exc:
                raise AgentError(
                    "runtime_error",
                    "VIVID_AGENT_MAX_WORKERS must be an integer >= 1",
                    details={"param": "VIVID_AGENT_MAX_WORKERS"},
                ) from exc
            if parsed_workers < 1:
                raise AgentError(
                    "runtime_error",
                    "VIVID_AGENT_MAX_WORKERS must be an integer >= 1",
                    details={"param": "VIVID_AGENT_MAX_WORKERS"},
                )
            self.max_workers = parsed_workers
        raw_stale = (os.environ.get("VIVID_AGENT_STALE_SECONDS") or "30").strip() or "30"
        try:
            parsed_stale = float(raw_stale)
        except ValueError as exc:
            raise AgentError(
                "runtime_error",
                "VIVID_AGENT_STALE_SECONDS must be a positive number",
                details={"param": "VIVID_AGENT_STALE_SECONDS"},
            ) from exc
        if not math.isfinite(parsed_stale) or parsed_stale <= 0:
            raise AgentError(
                "runtime_error",
                "VIVID_AGENT_STALE_SECONDS must be a positive number",
                details={"param": "VIVID_AGENT_STALE_SECONDS"},
            )
        self.stale_seconds = parsed_stale
        self.runner_spec = runner if runner is not None else (os.environ.get("VIVID_AGENT_RUNNER") or None)
        self.runner_module, self.runner_callable = _parse_runner_spec(self.runner_spec)
        self.store = AgentStore(self.db_path)
        self._recovered = False
        self._closed = False

    # ------------------------------------------------------------------ internals
    def _ensure_db(self) -> None:
        self.store.initialize()

    def _ensure_recovered(self) -> None:
        if not self._recovered:
            self.recover()

    def _spawn(self, job_id: str) -> int:
        return spawn_worker(
            db_path=self.db_path,
            data_dir=self.data_dir,
            job_id=job_id,
            runner=self.runner_spec,
            max_workers=self.max_workers,
            repo_root=self.settings.repo_root,
        )

    def _require_job(self, job_id: Any) -> JobRecord:
        if not isinstance(job_id, str) or not job_id.strip():
            raise _invalid("job_id", "job_id must be a non-empty string")
        job = self.store.get_job(job_id)
        if job is None:
            raise AgentError("job_not_found", f"Job not found: {job_id}", details={"job_id": job_id})
        return job

    def _view(self, record: JobRecord) -> dict[str, Any]:
        return build_job_view(record, self.data_dir)

    # ------------------------------------------------------------------ model catalog (read-only + select/diagnostic)
    def models_list(self, *, provider: str | None = None, role: str | None = None) -> dict[str, Any]:
        return models_catalog_payload(self.settings, provider=provider, role=role)

    def models_show(self, model_ref: str) -> dict[str, Any]:
        return models_show_payload(self.settings, model_ref)

    def models_resolve(self, role: str, *, reasoning: str | None = None, llm_max_chars: int | None = None) -> dict[str, Any]:
        return models_resolve_payload(self.settings, role, reasoning=reasoning, llm_max_chars=llm_max_chars)

    def models_validate(self, *, strict: bool = False) -> dict[str, Any]:
        return models_validate_payload(self.settings, strict=strict)

    def models_select(
        self,
        role: str,
        model: str | None = None,
        *,
        reasoning: str | None = None,
        fallbacks: list[dict[str, Any]] | None = None,
        clear: bool = False,
        expected_revision: int | None = None,
    ) -> dict[str, Any]:
        return models_select_payload(
            self.settings, role, model, reasoning=reasoning, fallbacks=fallbacks, clear=clear, expected_revision=expected_revision
        )

    def models_test(
        self,
        purpose: str,
        *,
        model_ref: str | None = None,
        reasoning: str | None = None,
        timeout_seconds: float | None = None,
        gateway: Any = None,
    ) -> dict[str, Any]:
        return models_test_payload(
            self.settings, purpose, model_ref=model_ref, reasoning=reasoning, timeout_seconds=timeout_seconds, gateway=gateway
        )

    def close(self) -> None:
        self._closed = True

    # ------------------------------------------------------------------ read-only
    @_translate_errors
    def doctor(self, *, include_queue: bool = True) -> dict[str, Any]:
        if not isinstance(include_queue, bool):
            raise _invalid("include_queue", "include_queue must be a boolean")
        # Read-only health probe over the existing DB file (PRAGMA quick_check + schema_migrations).
        # Doctor never creates, upgrades or repairs the database.
        probe = self.store.probe_readonly()
        counts: dict[str, int] = {}
        queue_error: dict[str, Any] | None = None
        if include_queue:
            if probe.get("state") == "missing":
                counts = self.store.queue_stats_readonly()  # legitimately empty; file stays absent
            elif probe.get("state") == "ok":
                try:
                    counts = self.store.queue_stats_readonly()
                except AgentError as exc:
                    queue_error = exc.to_dict()
                except (sqlite3.Error, OSError) as exc:
                    queue_error = AgentError(
                        "runtime_error",
                        f"Agent database is corrupt or unreadable ({type(exc).__name__}); queue counts are unavailable. "
                        "Restore the database from a backup or use a different data directory.",
                        details={"reason": "database_unreadable", "error_type": type(exc).__name__},
                        retryable=False,
                    ).to_dict()
            else:
                # corrupt / unreadable / schema_newer / schema_incompatible: explicit queue error
                queue_error = dict(probe.get("error") or {})
                if not queue_error:
                    queue_error = AgentError(
                        "runtime_error",
                        "Agent database is unavailable; queue counts cannot be read.",
                        details={"reason": "database_unavailable", "state": probe.get("state")},
                        retryable=False,
                    ).to_dict()
        return build_doctor_payload(
            self.settings,
            data_dir=self.data_dir,
            db_path=self.db_path,
            max_workers=self.max_workers,
            runner_module=self.runner_module,
            runner_callable=self.runner_callable,
            queue_counts=counts,
            include_queue=include_queue,
            db_probe=probe,
            queue_error=queue_error,
        )

    @_translate_errors
    def get_job(self, job_id: str, *, event_limit: int = 10) -> dict[str, Any]:
        if not _is_int(event_limit) or event_limit < 0 or event_limit > 100:
            raise _invalid("event_limit", "event_limit must be an integer between 0 and 100", minimum=0, maximum=100)
        if not isinstance(job_id, str) or not job_id.strip():
            raise _invalid("job_id", "job_id must be a non-empty string")
        self._ensure_recovered()
        job = self._require_job(job_id)
        events = self.store.latest_events(job_id, int(event_limit))
        return {"job": self._view(job), "events": [event.to_view() for event in events]}

    @_translate_errors
    def list_jobs(
        self, *, status: str | None = None, limit: int = 20, cursor: str | None = None
    ) -> dict[str, Any]:
        if status is not None and status not in VALID_STATUSES:
            raise _invalid(
                "status",
                f"status must be one of: {', '.join(VALID_STATUSES)}",
                allowed=list(VALID_STATUSES),
            )
        if not _is_int(limit) or limit < 1 or limit > 100:
            raise _invalid("limit", "limit must be an integer between 1 and 100", minimum=1, maximum=100)
        cursor_tuple: tuple[str, int] | None = None
        if cursor is not None:
            if not isinstance(cursor, str) or not cursor:
                raise _invalid("cursor", "cursor must be a non-empty string")
            cursor_tuple = _decode_cursor(cursor)
        self._ensure_recovered()
        rows, has_more = self.store.list_jobs(status=status, limit=int(limit), cursor=cursor_tuple)
        next_cursor = None
        if has_more and rows:
            last = rows[-1]
            assert last.rowid is not None
            next_cursor = _encode_cursor(last.created_at, last.rowid)
        return {
            "jobs": [self._view(row) for row in rows],
            "next_cursor": next_cursor,
            "stats": self.store.stats(),
        }

    @_translate_errors
    def events(self, job_id: str, *, after_seq: int = 0, limit: int = 100) -> dict[str, Any]:
        if not isinstance(job_id, str) or not job_id.strip():
            raise _invalid("job_id", "job_id must be a non-empty string")
        if not _is_int(after_seq) or after_seq < 0:
            raise _invalid("after_seq", "after_seq must be an integer >= 0", minimum=0)
        if not _is_int(limit) or limit < 1 or limit > 500:
            raise _invalid("limit", "limit must be an integer between 1 and 500", minimum=1, maximum=500)
        self._ensure_recovered()
        self._require_job(job_id)
        rows, has_more = self.store.events_after(job_id, int(after_seq), int(limit))
        next_after_seq = rows[-1].seq if has_more and rows else None
        return {"events": [event.to_view() for event in rows], "next_after_seq": next_after_seq}

    @_translate_errors
    def wait(self, job_id: str, *, timeout_s: float = 30.0) -> dict[str, Any]:
        if not isinstance(job_id, str) or not job_id.strip():
            raise _invalid("job_id", "job_id must be a non-empty string")
        if not _is_number(timeout_s) or not math.isfinite(float(timeout_s)) or float(timeout_s) < 0:
            raise _invalid("timeout_s", "timeout_s must be a non-negative number", minimum=0)
        timeout = float(timeout_s)
        self._ensure_recovered()
        self._require_job(job_id)
        started = time.monotonic()
        while True:
            job = self.store.get_job(job_id)
            if job is None:
                raise AgentError("job_not_found", f"Job not found: {job_id}", details={"job_id": job_id})
            elapsed = time.monotonic() - started
            view = self._view(job)
            if job.status in TERMINAL_STATUSES:
                return {"job": view, "timed_out": False, "waited_ms": int(elapsed * 1000)}
            remaining = timeout - elapsed
            if remaining <= 0:
                return {"job": view, "timed_out": True, "waited_ms": int(elapsed * 1000)}
            time.sleep(min(0.08, remaining))

    def _require_completed(self, job_id: Any) -> JobRecord:
        if not isinstance(job_id, str) or not job_id.strip():
            raise _invalid("job_id", "job_id must be a non-empty string")
        self._ensure_recovered()
        job = self._require_job(job_id)
        if job.status != "completed":
            raise AgentError(
                "job_not_completed",
                f"Job is not completed (status: {job.status})",
                details={"status": job.status},
            )
        return job

    def _load_result(self, job: JobRecord) -> dict[str, Any]:
        path = Path(job.result_path) if job.result_path else default_result_path(self.data_dir, job.job_id)
        if not path.is_file():
            raise AgentError(
                "result_unavailable",
                "Completed job has no readable result.json",
                details={"reason": "result_file_missing", "job_id": job.job_id},
            )
        try:
            payload = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, ValueError) as exc:
            raise AgentError(
                "result_unavailable",
                "Completed job result.json is unreadable or corrupt",
                details={"reason": "invalid_json", "job_id": job.job_id},
            ) from exc
        if not isinstance(payload, dict) or not isinstance(payload.get("result"), dict):
            raise AgentError(
                "result_unavailable",
                "Completed job result.json has an unexpected shape",
                details={"reason": "invalid_result_payload", "job_id": job.job_id},
            )
        return payload

    @_translate_errors
    def result(
        self,
        job_id: str,
        *,
        include_transcript: bool = False,
        include_rendered: bool = False,
    ) -> dict[str, Any]:
        if not isinstance(include_transcript, bool):
            raise _invalid("include_transcript", "include_transcript must be a boolean")
        if not isinstance(include_rendered, bool):
            raise _invalid("include_rendered", "include_rendered must be a boolean")
        job = self._require_completed(job_id)
        payload = self._load_result(job)
        view = self._view(job)
        result_view = build_result_view(
            view,
            payload,
            include_transcript=include_transcript,
            include_rendered=include_rendered,
        )
        return {"job": view, "result": result_view}

    @_translate_errors
    def transcript(
        self,
        job_id: str,
        *,
        include_segments: bool = False,
        offset: int = 0,
        limit: int = 100,
    ) -> dict[str, Any]:
        if not isinstance(include_segments, bool):
            raise _invalid("include_segments", "include_segments must be a boolean")
        if not _is_int(offset) or offset < 0:
            raise _invalid("offset", "offset must be an integer >= 0", minimum=0)
        if not _is_int(limit) or limit < 1 or limit > 500:
            raise _invalid("limit", "limit must be an integer between 1 and 500", minimum=1, maximum=500)
        job = self._require_completed(job_id)
        payload = self._load_result(job)
        workdir = result_workdir(payload["result"], job.workdir)
        transcript = transcript_projection(payload["result"], workdir)
        return transcript_view(
            job_id,
            transcript,
            include_segments=include_segments,
            offset=int(offset),
            limit=int(limit),
        )

    @_translate_errors
    def summary(self, job_id: str) -> dict[str, Any]:
        job = self._require_completed(job_id)
        payload = self._load_result(job)
        return summary_view(job_id, payload["result"])

    @_translate_errors
    def segments(self, job_id: str, *, offset: int = 0, limit: int = 200) -> dict[str, Any]:
        if not _is_int(offset) or offset < 0:
            raise _invalid("offset", "offset must be an integer >= 0", minimum=0)
        if not _is_int(limit) or limit < 1 or limit > 1000:
            raise _invalid("limit", "limit must be an integer between 1 and 1000", minimum=1, maximum=1000)
        job = self._require_completed(job_id)
        payload = self._load_result(job)
        workdir = result_workdir(payload["result"], job.workdir)
        transcript = transcript_projection(payload["result"], workdir)
        return segments_view(job_id, transcript, offset=int(offset), limit=int(limit))

    @_translate_errors
    def artifacts(self, job_id: str) -> dict[str, Any]:
        job = self._require_completed(job_id)
        payload = self._load_result(job)
        return artifacts_view(payload["result"], job_id, job.workdir)

    def _validate_artifact_name(self, name: Any) -> str:
        if not isinstance(name, str) or not name:
            raise _invalid("name", "name must be a non-empty string")
        return name

    @_translate_errors
    def read_artifact(self, job_id: str, name: str, *, max_bytes: int = 65536) -> dict[str, Any]:
        if not _is_int(max_bytes) or max_bytes < 1 or max_bytes > 1048576:
            raise _invalid("max_bytes", "max_bytes must be an integer between 1 and 1048576", minimum=1, maximum=1048576)
        job_id = job_id  # validated in _require_completed
        if not isinstance(job_id, str) or not job_id.strip():
            raise _invalid("job_id", "job_id must be a non-empty string")
        name = self._validate_artifact_name(name)
        job = self._require_completed(job_id)
        payload = self._load_result(job)
        result = payload["result"]
        if "/" in name or "\\" in name or ".." in name or os.path.isabs(name) or ":" in name:
            raise AgentError(
                "artifact_outside_workdir",
                "Artifact path escapes the job workdir",
                details={"name": name},
            )
        if not _ARTIFACT_NAME_RE.fullmatch(name):
            workdir = result_workdir(result, job.workdir)
            available = sorted(artifact_files(result, workdir))
            raise AgentError(
                "artifact_not_found",
                f"Artifact not found: {name}",
                details={"name": name, "available": available},
            )
        return read_artifact_view(
            result,
            job_id=job_id,
            name=name,
            max_bytes=int(max_bytes),
            record_workdir=job.workdir,
        )

    @_translate_errors
    def export_artifact(
        self,
        job_id: str,
        name: str,
        destination: str | Path,
        *,
        overwrite: bool = False,
    ) -> dict[str, Any]:
        if not isinstance(overwrite, bool):
            raise _invalid("overwrite", "overwrite must be a boolean")
        if not isinstance(destination, (str, Path)) or not str(destination).strip():
            raise _invalid("destination", "destination must be a non-empty path")
        if not isinstance(job_id, str) or not job_id.strip():
            raise _invalid("job_id", "job_id must be a non-empty string")
        name = self._validate_artifact_name(name)
        job = self._require_completed(job_id)
        payload = self._load_result(job)
        result = payload["result"]
        if "/" in name or "\\" in name or ".." in name or os.path.isabs(name) or ":" in name:
            raise AgentError(
                "artifact_outside_workdir",
                "Artifact path escapes the job workdir",
                details={"name": name},
            )
        if not _ARTIFACT_NAME_RE.fullmatch(name):
            workdir = result_workdir(result, job.workdir)
            available = sorted(artifact_files(result, workdir))
            raise AgentError(
                "artifact_not_found",
                f"Artifact not found: {name}",
                details={"name": name, "available": available},
            )
        resolved, _workdir, _files = resolve_artifact(
            result, name=name, record_workdir=job.workdir, for_export=True
        )
        target = Path(destination).expanduser()
        if target.exists():
            if target.is_dir():
                raise AgentError(
                    "artifact_exists",
                    "Export destination exists and is a directory",
                    details={"path": str(target)},
                )
            if not overwrite:
                raise AgentError(
                    "artifact_exists",
                    "Export destination already exists (use --overwrite)",
                    details={"path": str(target)},
                )
        target.parent.mkdir(parents=True, exist_ok=True)
        resolved_target = target.resolve()
        if resolved_target != resolved:
            shutil.copyfile(resolved, target)
            resolved_target = target.resolve()
        return {
            "job_id": job_id,
            "name": name,
            "path": str(resolved),
            "saved_to": str(resolved_target),
            "bytes": int(resolved_target.stat().st_size),
        }

    # ------------------------------------------------------------------ mutations
    def _enqueue(
        self,
        normalized: dict[str, Any],
        *,
        relation: dict[str, Any] | None,
        parent_job_id: str | None,
        idempotency_key: str | None,
    ) -> dict[str, Any]:
        request_json = json.dumps(
            normalized, ensure_ascii=False, sort_keys=True, separators=(",", ":")
        )
        fingerprint = _fingerprint(normalized, relation)
        job_id = "job_" + uuid.uuid4().hex[:16]
        job, created, conflict = self.store.create_job(
            job_id=job_id,
            source=str(normalized["source"]),
            request=normalized,
            request_json=request_json,
            fingerprint=fingerprint,
            idempotency_key=idempotency_key,
            relation=relation,
            parent_job_id=parent_job_id,
        )
        if conflict is not None:
            raise AgentError(
                "idempotency_conflict",
                "Idempotency key was already used with a different request",
                details={"existing_job_id": conflict},
            )
        if not created:
            return {"job": self._view(job), "created": False}
        try:
            pid = self._spawn(job.job_id)
        except Exception as exc:  # noqa: BLE001 - convert any spawn error to a stable error
            error = job_error(
                "worker_spawn_failed",
                f"Failed to spawn worker process: {type(exc).__name__}",
                stage="queued",
                retryable=True,
                details={"error_type": type(exc).__name__},
            )
            self.store.mark_spawn_failed(job.job_id, error)
            raise AgentError(
                "runtime_error",
                "Failed to start worker process",
                details={"job_id": job.job_id, "reason": "worker_spawn_failed"},
            ) from exc
        self.store.attach_spawned_pid(job.job_id, pid)
        fresh = self.store.get_job(job.job_id) or job
        return {"job": self._view(fresh), "created": True}

    @_translate_errors
    def submit(
        self, request: Mapping[str, Any], *, idempotency_key: str | None = None
    ) -> dict[str, Any]:
        normalized = validate_request(request)
        idem = validate_idempotency_key(idempotency_key)
        self._ensure_recovered()
        return self._enqueue(normalized, relation=None, parent_job_id=None, idempotency_key=idem)

    @_translate_errors
    def cancel(self, job_id: str) -> dict[str, Any]:
        if not isinstance(job_id, str) or not job_id.strip():
            raise _invalid("job_id", "job_id must be a non-empty string")
        self._ensure_recovered()
        job = self._require_job(job_id)
        if job.status == "cancelled":
            return {"job": self._view(job), "changed": False}
        if job.status in {"completed", "failed"}:
            raise AgentError(
                "job_not_cancellable",
                f"Job is not cancellable (status: {job.status})",
                details={"status": job.status},
            )
        if job.status == "queued":
            old_pid = job.worker_pid
            updated = self.store.cancel_queued(job_id)
            if updated is None:
                raise AgentError("job_not_found", f"Job not found: {job_id}", details={"job_id": job_id})
            if updated.status == "cancelled":
                if old_pid and old_pid > 0 and old_pid != os.getpid():
                    # Give the waiting worker a moment to observe the cancellation and exit.
                    wait_for_pid_exit(old_pid, 1.5)
                return {"job": self._view(updated), "changed": True}
            if updated.status in {"completed", "failed"}:
                raise AgentError(
                    "job_not_cancellable",
                    f"Job is not cancellable (status: {updated.status})",
                    details={"status": updated.status},
                )
            job = updated  # status is already cancelled or raced into running; fall through
        if job.status == "running":
            requested = self.store.request_cancel_running(job_id) or job
            if requested.status != "running":
                return {"job": self._view(requested), "changed": False}
            pid = requested.worker_pid
            if pid is not None and pid > 0:
                terminate_process_tree(pid, timeout_s=5.0)
            for _ in range(5):
                current = self.store.get_job(job_id)
                if current is None or current.status in TERMINAL_STATUSES:
                    break
                time.sleep(0.05)
            updated, changed = self.store.force_cancel_running(job_id)
            if updated is None:
                raise AgentError("job_not_found", f"Job not found: {job_id}", details={"job_id": job_id})
            return {"job": self._view(updated), "changed": bool(changed)}
        return {"job": self._view(job), "changed": False}

    @_translate_errors
    def resume(
        self,
        job_id: str,
        *,
        stage: str | None = None,
        idempotency_key: str | None = None,
    ) -> dict[str, Any]:
        if not isinstance(job_id, str) or not job_id.strip():
            raise _invalid("job_id", "job_id must be a non-empty string")
        idem = validate_idempotency_key(idempotency_key)
        if stage is not None and (not isinstance(stage, str) or stage not in RESUME_STAGES):
            raise _invalid(
                "stage",
                f"stage must be one of: {', '.join(RESUME_STAGES)}",
                allowed=list(RESUME_STAGES),
            )
        self._ensure_recovered()
        job = self._require_job(job_id)
        if job.status not in TERMINAL_STATUSES:
            raise AgentError(
                "job_not_terminal",
                f"Job is not terminal (status: {job.status})",
                details={"status": job.status},
            )
        if not job.workdir:
            raise AgentError(
                "workdir_missing",
                "Parent job has no workdir to resume from",
                details={"workdir": job.workdir},
            )
        workdir = Path(job.workdir)
        if not workdir.is_dir():
            raise AgentError(
                "workdir_missing",
                "Parent job workdir does not exist",
                details={"workdir": job.workdir},
            )
        checkpoint = load_run_state(workdir)
        stages = available_resume_stages(checkpoint)
        suggested = suggested_resume_stage(checkpoint, failed_stage=job.stage)
        if not stages:
            raise AgentError(
                "stage_unavailable",
                "No resume stage is available for this job",
                details={"available_stages": [], "suggested_stage": suggested},
            )
        selected = stage if stage is not None else suggested
        if selected not in stages:
            raise AgentError(
                "stage_unavailable",
                f"Resume stage is not available: {selected}",
                details={"available_stages": stages, "suggested_stage": suggested},
            )
        request = dict(job.request)
        request["resume_workdir"] = str(workdir.expanduser().resolve())
        request["resume_stage"] = selected
        normalized = validate_request(request)
        relation = {"kind": "resume", "parent_job_id": job.job_id, "resume_stage": selected}
        result = self._enqueue(
            normalized, relation=relation, parent_job_id=job.job_id, idempotency_key=idem
        )
        result["parent_job_id"] = job.job_id
        return result

    @_translate_errors
    def retry(self, job_id: str, *, idempotency_key: str | None = None) -> dict[str, Any]:
        if not isinstance(job_id, str) or not job_id.strip():
            raise _invalid("job_id", "job_id must be a non-empty string")
        idem = validate_idempotency_key(idempotency_key)
        self._ensure_recovered()
        job = self._require_job(job_id)
        if job.status not in TERMINAL_STATUSES:
            raise AgentError(
                "job_not_terminal",
                f"Job is not terminal (status: {job.status})",
                details={"status": job.status},
            )
        request = {
            key: value
            for key, value in job.request.items()
            if key not in {"resume_workdir", "resume_stage"}
        }
        normalized = validate_request(request)
        relation = {"kind": "retry", "parent_job_id": job.job_id}
        result = self._enqueue(
            normalized, relation=relation, parent_job_id=job.job_id, idempotency_key=idem
        )
        result["parent_job_id"] = job.job_id
        return result

    # ------------------------------------------------------------------ recovery
    @_translate_errors
    def recover(self) -> dict[str, Any]:
        self._ensure_db()
        now = utc_now()
        summary: dict[str, Any] = {
            "interrupted": [],
            "cancelled": [],
            "redispatched": [],
            "spawn_failed": [],
            "alive": [],
        }
        for job in self.store.list_active_jobs():
            if job.status == "running":
                alive = pid_alive(job.worker_pid)
                expired = heartbeat_expired(
                    job.heartbeat_at, stale_seconds=self.stale_seconds, now=now
                )
                if (not job.worker_pid) or (not alive) or expired:
                    error = job_error(
                        "interrupted_after_restart",
                        "任务进程已中断，可从断点续跑",
                        stage=job.stage,
                        retryable=True,
                        details={},
                    )
                    if self.store.recover_mark_failed(job.job_id, error):
                        summary["interrupted"].append(job.job_id)
                else:
                    summary["alive"].append(job.job_id)
                continue
            if job.status != "queued":
                continue
            if job.cancel_requested:
                if self.store.recover_cancel_queued(job.job_id):
                    summary["cancelled"].append(job.job_id)
                continue
            alive = pid_alive(job.worker_pid) if job.worker_pid and job.worker_pid > 0 else False
            expired = heartbeat_expired(job.heartbeat_at, stale_seconds=self.stale_seconds, now=now)
            fresh = heartbeat_is_fresh(job.heartbeat_at, stale_seconds=self.stale_seconds, now=now)
            if job.worker_pid == -1 and fresh:
                continue  # dispatch already in flight (placeholder with fresh heartbeat)
            if alive and not expired:
                continue  # queued worker is alive (heartbeat present and fresh, or not yet recorded)
            if not self.store.recover_claim_queued(job.job_id, job.worker_pid):
                continue
            try:
                pid = self._spawn(job.job_id)
            except Exception as exc:  # noqa: BLE001
                error = job_error(
                    "worker_spawn_failed",
                    f"Failed to respawn worker process: {type(exc).__name__}",
                    stage="queued",
                    retryable=True,
                    details={"error_type": type(exc).__name__},
                )
                self.store.recover_mark_spawn_failed(job.job_id, error)
                summary["spawn_failed"].append(job.job_id)
            else:
                self.store.attach_spawned_pid(job.job_id, pid)
                summary["redispatched"].append(job.job_id)
        self._recovered = True
        return summary


# =========================================================================== model catalog surface
# Shared by Web (/api/models/*), Agent CLI (`models ...`) and MCP (vivid_models_*).
# All functions are offline except ``models_test_payload`` (the single open-world
# diagnostic). Secret values are only ever read in memory by the credential layer
# and never returned/logged.

MODEL_ROLES: tuple[str, ...] = ("summary", "calibration", "vision")
CFG_REASONING_LEVELS: tuple[str, ...] = MODEL_REASONING_LEVELS
_DIAGNOSTIC_LOCK = threading.Lock()
_DIAGNOSTIC_PNG_BASE64 = (
    "iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAQAAAC1HAwCAAAAC0lEQVR42mP8/x8AAwMCAO+/p9sAAAAASUVORK5CYII="
)
_DIAGNOSTIC_PURPOSES: dict[str, tuple[str, str]] = {
    "summary": ("summary", "text"),
    "calibration": ("calibration", "text"),
    "vision": ("vision_ocr", "image"),
    "vision_ocr": ("vision_ocr", "image"),
}


def _models_admin(settings: Any):
    from ..model_config.admin import AdminService

    catalog_path = getattr(settings, "models_config_path", None)
    if catalog_path is None:
        catalog_path = Path(getattr(settings, "repo_root", ".")) / "configs" / "models" / "catalog.json"
    return AdminService(repo_root=getattr(settings, "repo_root", None), catalog_path=catalog_path, environ=os.environ)


def _agent_error_from_admin(exc: Any) -> AgentError:
    status = int(getattr(exc, "status", 400) or 400)
    exit_code = {400: 2, 404: 3, 409: 4}.get(status, 2)
    details = dict(getattr(exc, "details", None) or {})
    return AgentError(getattr(exc, "code", "invalid_argument") or "invalid_argument", str(exc), details=details, exit_code=exit_code)


def _models_llm_max_chars(settings: Any, value: Any = None) -> int:
    if value is None:
        value = getattr(settings, "llm_max_chars", 8000)
    if isinstance(value, bool) or not isinstance(value, int):
        raise _invalid("llm_max_chars", "llm_max_chars must be an integer >= 0 (0 = auto)")
    if value < 0:
        raise _invalid("llm_max_chars", "llm_max_chars must be >= 0 (0 = auto)")
    return int(value)


def _normalize_model_role(role: Any) -> str:
    if not isinstance(role, str):
        raise _invalid("role", "role must be one of: summary, calibration, vision")
    key = role.strip().lower()
    if key == "vision_ocr":
        key = "vision"
    if key not in MODEL_ROLES:
        raise _invalid("role", "role must be one of: summary, calibration, vision", allowed=list(MODEL_ROLES))
    return key


def _normalize_model_reasoning(value: Any, *, param: str = "reasoning") -> str | None:
    if value is None:
        return None
    if not isinstance(value, str):
        raise _invalid(param, f"{param} must be one of: {', '.join(CFG_REASONING_LEVELS)}", allowed=list(CFG_REASONING_LEVELS))
    text = value.strip().lower()
    if not text:
        return None
    if text not in CFG_REASONING_LEVELS:
        raise _invalid(param, f"{param} must be one of: {', '.join(CFG_REASONING_LEVELS)}", allowed=list(CFG_REASONING_LEVELS))
    return text


def _model_ref_filter(provider_id: Any, role: str, view: dict[str, Any]) -> list[dict[str, Any]]:
    providers = list(view.get("providers") or [])
    if provider_id is not None:
        providers = [item for item in providers if item.get("id") == provider_id]
    if role is not None:
        selected = (view.get("selected") or {}).get(role) or {}
        refs: set[str] = set()
        if isinstance(selected, dict):
            if selected.get("model"):
                refs.add(str(selected["model"]))
            for fallback in selected.get("fallbacks") or []:
                if isinstance(fallback, dict) and fallback.get("model"):
                    refs.add(str(fallback["model"]))
        filtered: list[dict[str, Any]] = []
        for provider in providers:
            models = [m for m in provider.get("models", []) if m.get("model_ref") in refs]
            if models:
                filtered.append({**provider, "models": models})
        providers = filtered
    return providers


def models_catalog_payload(settings: Any, *, provider: str | None = None, role: str | None = None, llm_max_chars: int | None = None) -> dict[str, Any]:
    """Catalog view (same source as GET /api/models/catalog). Read-only, offline."""
    normalized_role = _normalize_model_role(role) if role is not None else None
    llm = _models_llm_max_chars(settings, llm_max_chars)
    try:
        view = _models_admin(settings).catalog_view(llm_max_chars=llm)
    except AdminError as exc:  # pragma: no cover - catalog_view is defensive
        raise _agent_error_from_admin(exc) from exc
    view["ok"] = True
    view["providers"] = _model_ref_filter(provider, normalized_role, view) if (provider is not None or normalized_role is not None) else view.get("providers", [])
    return view


def models_validate_payload(settings: Any, *, strict: bool = False) -> dict[str, Any]:
    try:
        result = _models_admin(settings).validate(strict=bool(strict))
    except AdminError as exc:
        raise _agent_error_from_admin(exc) from exc
    validation = {"ok": bool(result.get("ok")), "errors": list(result.get("errors") or []), "warnings": list(result.get("warnings") or [])}
    return {
        "validation": validation,
        "path": result.get("path"),
        "exists": result.get("exists"),
        "mode": result.get("mode"),
        "revision": result.get("revision"),
    }


def models_resolve_payload(settings: Any, role: str, *, reasoning: str | None = None, llm_max_chars: int | None = None, model: str | None = None) -> dict[str, Any]:
    normalized_role = _normalize_model_role(role)
    llm = _models_llm_max_chars(settings, llm_max_chars)
    normalized_reasoning = _normalize_model_reasoning(reasoning)
    admin = _models_admin(settings)
    try:
        if normalized_reasoning is None:
            return admin.resolve_role(normalized_role, model=model, reasoning=None, llm_max_chars=llm)
        # Reasoning override without an explicit model: apply the override to the catalog selection
        # (keeping its fallbacks) through W1 resolve_selection, rather than ignoring it.
        if model is None:
            from ..model_config.resolve import resolve_selection
            from ..model_config.schema import Selection, Selection as _Selection

            loaded = admin.load()
            if loaded.mode == "catalog" and loaded.catalog is not None:
                catalog = loaded.catalog
                role_key = "vision" if normalized_role == "vision" else normalized_role
                chosen = (catalog.selected or {}).get(role_key)
                source = "catalog.selection"
                if chosen is None and role_key == "calibration":
                    chosen = (catalog.selected or {}).get("summary")
                    source = "catalog.inherited_calibration"
                if chosen is not None:
                    override = Selection(model=chosen.model, reasoning=normalized_reasoning, fallbacks=list(chosen.fallbacks))
                    resolved_role = resolve_selection(
                        catalog,
                        normalized_role,
                        selection=override,
                        selection_source=source,
                        defaults=catalog.defaults,
                        llm_max_chars=llm,
                        repo_root=getattr(settings, "repo_root", None),
                        environ=os.environ,
                    )
                    if resolved_role.resolved:
                        return resolved_role.to_public_dict()
                    return {
                        "role": normalized_role,
                        "resolved": False,
                        "mode": resolved_role.mode,
                        "selection_source": source,
                        "model_ref": resolved_role.model_ref,
                        "selection_errors": resolved_role.selection_errors,
                        "warnings": resolved_role.warnings,
                    }
        resolved = admin.resolve_role(normalized_role, model=model, reasoning=normalized_reasoning, llm_max_chars=llm)
    except AdminError as exc:
        raise _agent_error_from_admin(exc) from exc
    return resolved


def models_show_payload(settings: Any, model_ref: str, *, llm_max_chars: int | None = None) -> dict[str, Any]:
    from ..model_config.schema import parse_model_ref

    if not isinstance(model_ref, str) or parse_model_ref(model_ref.strip()) is None:
        raise _invalid("model_ref", "model_ref must be '<provider_id>/<model_id>'")
    ref = model_ref.strip()
    provider_id, model_id = parse_model_ref(ref) or ("", "")
    view = models_catalog_payload(settings, llm_max_chars=llm_max_chars)
    provider = next((p for p in view.get("providers", []) if p.get("id") == provider_id), None)
    if provider is None:
        raise AgentError("unknown_provider", f"Unknown provider: {provider_id}", exit_code=3, details={"param": "model_ref", "provider_id": provider_id})
    model = next((m for m in provider.get("models", []) if m.get("model_ref") == ref or m.get("id") == model_id), None)
    if model is None:
        raise AgentError("unknown_model", f"Unknown model: {ref}", exit_code=3, details={"param": "model_ref", "model_ref": ref})
    llm = _models_llm_max_chars(settings, llm_max_chars)
    try:
        preview = _models_admin(settings).resolve_role("summary", model=ref, llm_max_chars=llm)
    except AdminError as exc:
        raise _agent_error_from_admin(exc) from exc
    return {"model": model, "provider": {k: v for k, v in provider.items() if k != "models"}, "resolved_preview": preview}


def models_select_payload(
    settings: Any,
    role: str,
    model: str | None = None,
    *,
    reasoning: str | None = None,
    fallbacks: list[dict[str, Any]] | None = None,
    clear: bool = False,
    expected_revision: int | None = None,
) -> dict[str, Any]:
    normalized_role = _normalize_model_role(role)
    normalized_reasoning = _normalize_model_reasoning(reasoning)
    if clear or model is None:
        if not clear and model is None:
            raise _invalid("model", "model is required unless --clear is used")
        target = None
    else:
        if not isinstance(model, str) or not model.strip():
            raise _invalid("model", "model must be '<provider_id>/<model_id>'")
        target = model.strip()
    if expected_revision is not None and (isinstance(expected_revision, bool) or not isinstance(expected_revision, int) or expected_revision < 0):
        raise _invalid("expected_revision", "expected_revision must be a non-negative integer")
    import copy as _copy

    safe_fallbacks = _copy.deepcopy(fallbacks) if fallbacks else None
    try:
        result = _models_admin(settings).select(
            normalized_role,
            target,
            reasoning=normalized_reasoning,
            fallbacks=safe_fallbacks,
            expected_revision=expected_revision,
        )
    except AdminError as exc:
        raise _agent_error_from_admin(exc) from exc
    return {
        "revision": result.get("revision"),
        "role": result.get("role", normalized_role),
        "selected": result.get("selected"),
        "resolved": result.get("resolved"),
        "selection_errors": result.get("selection_errors") or [],
    }


def models_test_payload(
    settings: Any,
    purpose: str,
    *,
    model_ref: str | None = None,
    reasoning: str | None = None,
    timeout_seconds: float | None = None,
    api_key: str | None = None,
    use_selected: bool = True,
    gateway: Any = None,
) -> dict[str, Any]:
    """The single open-world model diagnostic (minimal request through ChatGateway).

    Never raises for provider failures: returns ``{"ok": False, "error": {...}}``.
    The optional ``api_key`` is write-only and only passed in memory to the
    credential resolver; it is never echoed or logged.
    """
    key = str(purpose or "").strip().lower()
    if key not in _DIAGNOSTIC_PURPOSES:
        raise _invalid("purpose", "purpose must be one of: summary, vision")
    role, probe = _DIAGNOSTIC_PURPOSES[key]
    normalized_reasoning = _normalize_model_reasoning(reasoning)
    if timeout_seconds is None:
        timeout = 20.0
    else:
        if isinstance(timeout_seconds, bool) or not isinstance(timeout_seconds, (int, float)) or not math.isfinite(float(timeout_seconds)):
            raise _invalid("timeout_seconds", "timeout_seconds must be a number between 1 and 120")
        timeout = float(timeout_seconds)
        if timeout < 1 or timeout > 120:
            raise _invalid("timeout_seconds", "timeout_seconds must be between 1 and 120", minimum=1, maximum=120)
    ref = None
    if model_ref is not None:
        if not isinstance(model_ref, str) or "/" not in model_ref.strip():
            raise _invalid("model_ref", "model_ref must be '<provider_id>/<model_id>'")
        ref = model_ref.strip()
    if not use_selected:
        raise _invalid("use_selected", "use_selected=false requires an explicit model_ref and is treated as model_ref only")
    if not _DIAGNOSTIC_LOCK.acquire(blocking=False):
        return {
            "ok": False,
            "purpose": "vision" if probe == "image" else "summary",
            "probe": probe,
            "error": {"code": "diagnostic_busy", "message": "Another model diagnostic is already running.", "retryable": True, "http_status": None, "protocol": None},
        }
    started = time.monotonic()
    try:
        from ..model_config.credentials import resolve_provider_credential
        from ..model_config.resolve import resolve_selection
        from ..model_config.schema import Selection
        from ..model_config.store import load_catalog

        admin = _models_admin(settings)
        loaded = load_catalog(admin.catalog_path)
        base_payload: dict[str, Any] = {
            "ok": False,
            "purpose": "vision" if probe == "image" else "summary",
            "role": role,
            "probe": probe,
            "model_ref": ref,
            "protocol": None,
            "reasoning": normalized_reasoning,
            "latency_ms": 0,
            "text_preview": None,
            "usage": None,
        }

        def fail(code: str, message: str, *, retryable: bool = False, http_status: int | None = None, protocol: str | None = None, **extra: Any) -> dict[str, Any]:
            payload = dict(base_payload)
            payload.update(extra)
            payload["latency_ms"] = int((time.monotonic() - started) * 1000)
            payload["error"] = {
                "code": code,
                "message": message,
                "retryable": bool(retryable),
                "http_status": http_status,
                "protocol": protocol if protocol is not None else payload.get("protocol"),
            }
            return payload

        if loaded.mode == "error" or loaded.catalog is None:
            if loaded.mode == "error":
                first = loaded.errors[0] if loaded.errors else None
                return fail(first.code if first else "model_config_parse_error", first.message if first else "Invalid models catalog")
            return fail("no_model_selected", "No models catalog is configured; select a catalog model before running a diagnostic.")
        catalog = loaded.catalog
        if ref is not None:
            selection = Selection(model=ref, reasoning=normalized_reasoning)
            selection_source = "explicit"
        else:
            role_key = "vision" if role == "vision_ocr" else role
            chosen = (catalog.selected or {}).get(role_key)
            if chosen is None and role_key == "calibration":
                chosen = (catalog.selected or {}).get("summary")
            if chosen is None:
                return fail("no_model_selected", f"No catalog model is selected for role '{role_key}'.")
            selection = Selection(
                model=chosen.model,
                reasoning=normalized_reasoning if normalized_reasoning is not None else chosen.reasoning,
                fallbacks=[],
            )
            selection_source = "catalog.selection"
        resolved = resolve_selection(
            catalog,
            role,
            selection=selection,
            selection_source=selection_source,
            defaults=catalog.defaults,
            llm_max_chars=max(1, int(getattr(settings, "llm_max_chars", 8000) or 8000)),
            repo_root=getattr(settings, "repo_root", None),
            explicit_key=api_key,
            environ=os.environ,
            system_prompt="",
            prompt_template="",
            vision_timeout=timeout,
        )
        candidate = resolved.candidate
        if candidate is not None:
            base_payload["model_ref"] = candidate.model_ref
            base_payload["protocol"] = candidate.api
            base_payload["reasoning"] = candidate.reasoning_level
        if not resolved.ok or candidate is None:
            errors = list(resolved.selection_errors or (candidate.errors if candidate is not None else []))
            first = errors[0] if errors else {"code": "model_config_invalid", "message": "Model selection could not be resolved"}
            if candidate is not None and (not candidate.errors) and candidate.budget is None and resolved.resolved:
                # resolved but budget missing is not expected; treat as configuration error
                pass
            return fail(str(first.get("code") or "model_config_invalid"), str(first.get("message") or "Model selection could not be resolved"))
        if not candidate.credential.configured:
            message = candidate.credential.error or "The selected provider has no configured credential."
            return fail("configuration_error", message)
        from ..adapters.gateway import ChatGateway, ChatMessage, ChatRequest, ImageInput
        from ..adapters.drivers import ProviderFailure

        if probe == "image":
            messages = [ChatMessage(role="user", text="Reply with OK.", images=[ImageInput(media_type="image/png", data_base64=_DIAGNOSTIC_PNG_BASE64)])]
        else:
            messages = [ChatMessage(role="user", text="Reply with OK only.")]
        budget = candidate.budget
        request = ChatRequest(
            purpose="diagnostic",
            model=candidate,
            system=None,
            messages=messages,
            stream=None,
            temperature=None,
            max_tokens=(budget.request_max_tokens if budget is not None else None),
            reasoning=None,
            timeout_seconds=timeout,
            allow_empty=False,
        )
        try:
            active_gateway = gateway if gateway is not None else ChatGateway()
            response = active_gateway.complete(request)
        except ProviderFailure as exc:
            return fail(exc.code, exc.message, retryable=exc.retryable, http_status=exc.http_status, protocol=exc.protocol or candidate.api)
        except Exception as exc:  # noqa: BLE001 - diagnostics never crash the caller or leak stacks
            return fail("provider_error", f"{type(exc).__name__}: model diagnostic failed")
        elapsed_ms = int((time.monotonic() - started) * 1000)
        # SEC-05: text_preview is model-controlled output.  A misbehaving or
        # hostile gateway can echo credentials it received (Authorization
        # header, api_key query parameter, ...).  Redact with the very same
        # sanitizer that scrubs error messages (known key values + Bearer /
        # sk- / api_key= / token= / authorization patterns + URL query
        # strings), then bound the preview length.
        from ..adapters.llm import _sanitize_message

        raw_preview = str(getattr(response, "text", "") or "").strip()
        credential = getattr(candidate, "credential", None)
        known_secrets = (api_key, getattr(credential, "value", None))
        preview = _sanitize_message(raw_preview, secrets=known_secrets)[:200]
        return {
            "ok": True,
            "purpose": "vision" if probe == "image" else "summary",
            "role": role,
            "model_ref": candidate.model_ref,
            "protocol": getattr(response, "protocol", None) or candidate.api,
            "reasoning": candidate.reasoning_level,
            "latency_ms": int(getattr(response, "elapsed_ms", 0) or elapsed_ms),
            "text_preview": preview,
            "usage": getattr(response, "usage", None),
            "probe": probe,
        }
    finally:
        _DIAGNOSTIC_LOCK.release()


def _role_selected_label(view: dict[str, Any], role: str) -> str | None:
    selected = (view.get("selected") or {}).get(role)
    resolved = (view.get("resolved") or {}).get(role)
    if not isinstance(selected, dict):
        if (
            role == "calibration"
            and isinstance(resolved, dict)
            and resolved.get("selection_source") == "catalog.inherited_calibration"
            and resolved.get("model_ref")
        ):
            return f"{resolved.get('model_ref')}@{resolved.get('reasoning_level') or 'off'}(inherited)"
        return None
    model = selected.get("model")
    if not model:
        return None
    level = None
    if isinstance(resolved, dict):
        level = resolved.get("reasoning_level")
    if not level:
        level = selected.get("reasoning") or "off"
    label = f"{model}@{level}"
    if role == "calibration" and isinstance(resolved, dict) and resolved.get("selection_source") == "catalog.inherited_calibration":
        label += "(inherited)"
    return label


def models_doctor_summary(settings: Any) -> dict[str, Any]:
    """Secret-free, offline model capability summary for doctor payloads."""
    try:
        llm = max(1, int(getattr(settings, "llm_max_chars", 8000) or 8000))
        view = _models_admin(settings).catalog_view(llm_max_chars=llm)
        validation = view.get("validation") or {"ok": False, "errors": [], "warnings": []}
        resolved_views = view.get("resolved") or {}
        resolved_summary: dict[str, Any] = {}
        for role in MODEL_ROLES:
            item = resolved_views.get(role)
            if not isinstance(item, dict):
                resolved_summary[role] = None
                continue
            resolved_summary[role] = {
                "mode": item.get("mode"),
                "protocol": item.get("protocol"),
                "model_ref": item.get("model_ref"),
                "reasoning_level": item.get("reasoning_level"),
                "selection_source": item.get("selection_source"),
                "budget": item.get("budget"),
                "warnings": list(item.get("warnings") or []),
            }
        providers = []
        for provider in view.get("providers") or []:
            credential = provider.get("credential") or {}
            providers.append(
                {
                    "id": provider.get("id"),
                    "api": provider.get("api"),
                    "enabled": bool(provider.get("enabled", True)),
                    "credential": {"configured": bool(credential.get("configured")), "source": credential.get("source")},
                    "models": [m.get("id") for m in provider.get("models") or []],
                }
            )
        return {
            "catalog": {
                "exists": bool(view.get("exists")),
                "path": view.get("path"),
                "mode": view.get("mode"),
                "revision": view.get("revision"),
                "validation_ok": bool(validation.get("ok")),
                "error_count": len(validation.get("errors") or []),
                "warning_count": len(validation.get("warnings") or []),
            },
            "selected": {role: _role_selected_label(view, role) for role in MODEL_ROLES},
            "resolved": resolved_summary,
            "providers": providers,
        }
    except Exception as exc:  # noqa: BLE001 - doctor must stay read-only and never fail on config issues
        return {
            "catalog": {"exists": False, "path": str(getattr(settings, "models_config_path", "") or ""), "revision": None, "validation_ok": False, "error_count": 0, "warning_count": 0},
            "selected": {"summary": None, "calibration": None, "vision": None},
            "resolved": {"summary": None, "calibration": None, "vision": None},
            "providers": [],
            "error": {"code": "models_summary_unavailable", "message": type(exc).__name__},
        }


def legacy_summary_preview(settings: Any, role: str, llm_max_chars: int | None = None) -> dict[str, Any] | None:
    """Best-effort legacy (no catalog) preview for GET /api/models/catalog and CLI models list."""
    try:
        from ..model_config.budget import legacy_budget
        from ..runtime_factory import build_runtime_options
        from ..subsystems.summary.resolver import build_summary_provider_configs

        llm = int(llm_max_chars if llm_max_chars is not None else getattr(settings, "llm_max_chars", 8000))
        options = build_runtime_options(settings, {})
        providers = build_summary_provider_configs(options)
        if not providers:
            return None
        provider = providers[0]
        normalized_role = "calibration" if role == "calibration" else "summary"
        reasoning = getattr(provider, "reasoning", None)
        protocol = getattr(provider, "protocol", None) or "openai_chat"
        plan = legacy_budget(normalized_role, protocol, reasoning or "off", max(0, llm), model_ref="legacy")
        return {
            "role": normalized_role,
            "resolved": True,
            "mode": "legacy",
            "selection_source": "legacy_store",
            "model_ref": None,
            "provider_id": getattr(provider, "provider_id", None),
            "model_id": getattr(provider, "model", None),
            "api": plan.protocol,
            "protocol": plan.protocol,
            "reasoning_level": plan.reasoning_level,
            "credential": {"configured": bool(getattr(provider, "api_key", None)), "source": None},
            "budget": plan.to_dict(),
            "warnings": ["using_legacy_profile"],
        }
    except Exception:  # noqa: BLE001 - preview only
        return None


def legacy_vision_preview(settings: Any, llm_max_chars: int | None = None) -> dict[str, Any] | None:
    try:
        from ..model_config.budget import legacy_budget
        from ..runtime_factory import build_runtime_options
        from ..subsystems.vision.resolver import build_vision_request_config

        llm = int(llm_max_chars if llm_max_chars is not None else getattr(settings, "llm_max_chars", 8000))
        options = build_runtime_options(settings, {})
        config = build_vision_request_config(options)
        if not getattr(config, "model", None):
            return None
        reasoning = getattr(config, "reasoning", None)
        protocol = getattr(config, "protocol", None) or "openai_chat"
        plan = legacy_budget("vision_ocr", protocol, reasoning or "off", max(0, llm), model_ref="legacy", vision_timeout=getattr(config, "timeout", None))
        return {
            "role": "vision_ocr",
            "resolved": True,
            "mode": "legacy",
            "selection_source": "legacy_store",
            "model_ref": None,
            "model_id": getattr(config, "model", None),
            "api": plan.protocol,
            "protocol": plan.protocol,
            "reasoning_level": plan.reasoning_level,
            "credential": {"configured": bool(getattr(config, "api_key", None)), "source": None},
            "budget": plan.to_dict(),
            "warnings": list(getattr(config, "warnings", None) or []) + ["using_legacy_profile"],
        }
    except Exception:  # noqa: BLE001 - preview only
        return None
