from __future__ import annotations

import asyncio
import inspect
import json
import os
import re
import signal
import shutil
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict, dataclass, replace
from datetime import datetime
from pathlib import Path
from threading import Lock
from typing import Any
from urllib.parse import urlsplit
from uuid import uuid4
from zipfile import ZIP_DEFLATED, ZipFile

import requests
from fastapi import FastAPI, HTTPException, Query, Request, UploadFile
from fastapi.responses import FileResponse, HTMLResponse, JSONResponse, StreamingResponse
from starlette.concurrency import run_in_threadpool
from fastapi.staticfiles import StaticFiles

from .config import Settings, load_settings
from .constants import DEFAULT_SILICONFLOW_BASE, MEDIA_EXTS
from .pipeline.orchestrator import OrchestratorResult, run_quickread
from .runtime_factory import build_runtime_options
from .services.bili_auth import (
    BiliQrCodeExpiredError,
    BiliQrCodePending,
    BiliQrCodeWaitingForConfirmation,
    generate_bili_qrcode,
    get_bili_login_status,
    logout_bili,
    poll_bili_qrcode,
)
from .services.bili_cookie_store import save_bili_cookie
from .services.dependency_bootstrap import ensure_opencv_dependency
from .services.diagnostics import build_error_summary, extract_failure_chain
from .services.runtime_temp import project_temp_env
from .services.run_state import (
    available_resume_stages as checkpoint_available_resume_stages,
    load_run_state,
    suggested_resume_stage as checkpoint_suggested_resume_stage,
)
from .subsystems.summary.store import load_summary_provider_store
from .subsystems.summary.resolver import build_summary_provider_configs
from .subsystems.transcription.catalog import TRANSCRIPTION_MODEL_INFO, TRANSCRIPTION_MODELS
from .subsystems.transcription.store import load_transcription_store
from .subsystems.vision.resolver import build_vision_request_config
from .subsystems.vision.store import load_vision_store
from .utils.openai_compat import chat_completions_url, chat_response_content
from .web_models import models_summary_for_bootstrap
from .web_models import router as models_router
from .web_ui import router as ui_router
from .web_ui_static import assets_dir as ui_assets_dir, has_built_ui, index_path as ui_index_path, spa_index_response

TERMINAL_JOB_STATUSES = {"completed", "failed", "cancelled"}
SENSITIVE_JOB_KEYS = {
    "bili_cookie",
    "sessdata",
    "summary_api_key",
    "vision_api_key",
}
SENSITIVE_SETTINGS_KEYS = {
    "bili_cookie",
    "sessdata",
    "siliconflow_api_key",
    "dashscope_api_key",
    "vision_api_key",
}

# ---------------------------------------------------------------------------
# Same-origin write guard (CSRF, SEC-01) + Host allowlist (DNS rebinding,
# SEC-R2-01).
#
# Host check (every HTTP request, reads included): the ``Host`` header hostname
# must be a loopback name (``127.0.0.1`` / ``localhost`` / ``::1``) or a
# hostname the operator configured through ``VIVID_WEB_ALLOWED_HOSTS`` (comma
# separated; ``*.suffix`` wildcards and ``host:port`` entries are accepted;
# ``VIVID_WEB_HOST`` / ``VIVID_WEB_UI_HOST`` are honoured as listen-host
# aliases).  Without this a DNS-rebinding page could make its own domain
# resolve to 127.0.0.1 and then present ``Host`` + ``Origin`` of that domain,
# which the origin-only comparison below would accept as "same origin".
# Missing, duplicated or malformed Host headers are refused with 400.
#
# Write guard: every state-changing request (anything except GET/HEAD/OPTIONS)
# must either come from this very origin (browser ``Origin``/``Referer``
# matches the request ``Host``), or carry no browser provenance header at all
# (curl, TestClient, CLI, MCP).  Cross-origin browser requests are rejected,
# and so are "simple" CORS requests whose body is ``text/plain`` (a browser
# can send those cross-site without a preflight; JSON APIs must use
# ``application/json``).  The Vite dev server (loopback:5173) is accepted as a
# same-machine development origin, nothing else is.
# ---------------------------------------------------------------------------
_SAFE_HTTP_METHODS = frozenset({"GET", "HEAD", "OPTIONS"})
_LOOPBACK_HOSTNAMES = frozenset({"127.0.0.1", "localhost", "::1"})
_DEV_UI_ORIGINS = frozenset({"http://127.0.0.1:5173", "http://localhost:5173"})
_CSRF_ERROR_CODE = "cross_origin_write_forbidden"
_TEXT_PLAIN_ERROR_CODE = "text_plain_write_forbidden"
_HOST_NOT_ALLOWED_CODE = "host_not_allowed"
_HOST_HEADER_INVALID_CODE = "host_header_invalid"
_ALLOWED_HOSTS_ENV = "VIVID_WEB_ALLOWED_HOSTS"
_LISTEN_HOST_ENVS = ("VIVID_WEB_HOST", "VIVID_WEB_UI_HOST")
# A refused request never reaches a route handler, but its body may already be in
# flight.  Answering and closing the socket with unread request data makes Windows
# send a TCP RST that races the 403/400 response (clients see ConnectionResetError;
# t57 F-CROSS-02 measured ~10% flaky on the real-host regression).  The rejection
# path therefore drains the request body (bounded in bytes, chunks and time) before
# replying and marks the reply ``Connection: close`` so the socket closes gracefully.
_REFUSED_BODY_DRAIN_MAX_BYTES = 1024 * 1024
_REFUSED_BODY_DRAIN_MAX_CHUNKS = 256
_REFUSED_BODY_DRAIN_MAX_SECONDS = 3.0


def _origin_parts(value: str) -> tuple[str, str, int] | None:
    """Return ``(scheme, hostname, port)`` for an Origin/Referer/URL value."""
    text = str(value or "").strip()
    if not text or text.lower() == "null":
        return None
    try:
        parts = urlsplit(text)
        scheme = (parts.scheme or "").lower()
        host = (parts.hostname or "").lower()
        port = parts.port
    except ValueError:
        return None
    if scheme not in {"http", "https"} or not host:
        return None
    if port is None:
        port = 443 if scheme == "https" else 80
    return scheme, host, int(port)


def _request_origin_parts(request: Request) -> tuple[str, str, int] | None:
    host_header = str(request.headers.get("host") or "").strip()
    if not host_header:
        return None
    scheme = str(getattr(request.url, "scheme", "") or "http").lower()
    return _origin_parts(f"{scheme}://{host_header}")


def _origin_matches_request(candidate: tuple[str, str, int] | None, own: tuple[str, str, int] | None) -> bool:
    if candidate is None or own is None:
        return False
    if candidate == own:
        return True
    # Local development: the Vite dev server proxies /api to this loopback
    # server; the browser's Origin is the dev server, the Host is loopback.
    if own[1] in _LOOPBACK_HOSTNAMES:
        return f"{candidate[0]}://{candidate[1]}:{candidate[2]}" in _DEV_UI_ORIGINS
    return False


def _parse_host_header_hostname(value: str) -> str | None:
    """Return the lowercase hostname carried by a ``Host`` header value, or ``None`` if malformed."""
    text = str(value or "").strip().lower()
    if not text or len(text) > 255:
        return None
    if any(ord(ch) < 0x21 or ord(ch) > 0x7E for ch in text):
        return None
    if any(ch in "/\\@?#%,; " for ch in text):
        return None
    if text.startswith("["):
        # Bracketed IPv6 literal, optionally followed by :port.
        end = text.find("]")
        if end < 0:
            return None
        rest = text[end + 1 :]
        if rest and not (rest.startswith(":") and rest[1:].isdigit()):
            return None
        hostname = text[1:end]
        if not hostname or any(ch not in "0123456789abcdef:." for ch in hostname):
            return None
        return hostname
    try:
        parts = urlsplit("http://" + text)
        hostname = parts.hostname
        _ = parts.port  # raises ValueError for a non-numeric / out-of-range port
    except ValueError:
        return None
    if not hostname or parts.username is not None or parts.password is not None:
        return None
    if parts.path or parts.query or parts.fragment:
        return None
    hostname = hostname.rstrip(".").lower()
    if not hostname or len(hostname) > 253:
        return None
    if any(ch not in "abcdefghijklmnopqrstuvwxyz0123456789.-_:" for ch in hostname):
        return None
    return hostname


def _add_allowed_host(entry: str, exact: set[str], wildcards: list[str]) -> None:
    text = str(entry or "").strip().lower()
    if not text:
        return
    if text.startswith("*."):
        suffix = _parse_host_header_hostname(text[2:])
        if suffix and ":" not in suffix and not suffix.startswith("."):
            wildcards.append(suffix)
        return
    if "://" in text:
        parsed = _origin_parts(text)
        if parsed is not None:
            exact.add(parsed[1])
        return
    hostname = _parse_host_header_hostname(text)
    if hostname:
        exact.add(hostname)


def _allowed_hostnames() -> tuple[frozenset[str], tuple[str, ...]]:
    """Hostnames accepted in the ``Host`` header: loopback names + configured operators' hosts."""
    exact: set[str] = set(_LOOPBACK_HOSTNAMES)
    wildcards: list[str] = []
    for item in re.split(r"[,;\s]+", os.environ.get(_ALLOWED_HOSTS_ENV, "")):
        _add_allowed_host(item, exact, wildcards)
    for env_name in _LISTEN_HOST_ENVS:
        _add_allowed_host(os.environ.get(env_name, ""), exact, wildcards)
    return frozenset(exact), tuple(sorted(set(wildcards)))


def _hostname_is_allowed(hostname: str, exact: frozenset[str], wildcards: tuple[str, ...]) -> bool:
    if hostname in exact:
        return True
    return any(hostname.endswith("." + suffix) for suffix in wildcards)


def _host_header_values(scope: dict[str, Any]) -> list[str]:
    values: list[str] = []
    for raw_name, raw_value in scope.get("headers") or []:
        name = raw_name.decode("latin-1").lower() if isinstance(raw_name, (bytes, bytearray)) else str(raw_name).lower()
        if name != "host":
            continue
        if isinstance(raw_value, (bytes, bytearray)):
            values.append(raw_value.decode("latin-1", "replace"))
        else:
            values.append(str(raw_value))
    return values


def _host_request_rejection(scope: dict[str, Any]) -> tuple[int, str, str] | None:
    """DNS-rebinding guard: ``(status, code, message)`` when the request Host is not acceptable."""
    values = _host_header_values(scope)
    if len(values) != 1:
        return (400, _HOST_HEADER_INVALID_CODE, "exactly one Host header is required")
    hostname = _parse_host_header_hostname(values[0])
    if hostname is None:
        return (400, _HOST_HEADER_INVALID_CODE, "the Host header is malformed")
    exact, wildcards = _allowed_hostnames()
    if not _hostname_is_allowed(hostname, exact, wildcards):
        return (
            403,
            _HOST_NOT_ALLOWED_CODE,
            "the Host header is not allowed: this server only accepts loopback hostnames "
            "(127.0.0.1, localhost, ::1) or hostnames configured via VIVID_WEB_ALLOWED_HOSTS",
        )
    return None


def _write_request_rejection(request: Request) -> tuple[str, str] | None:
    """Return ``(code, message)`` when an unsafe request must be refused."""
    method = str(getattr(request, "method", "GET") or "GET").upper()
    if method in _SAFE_HTTP_METHODS:
        return None
    headers = request.headers
    content_type = str(headers.get("content-type") or "").split(";", 1)[0].strip().lower()
    if content_type == "text/plain":
        return (
            _TEXT_PLAIN_ERROR_CODE,
            "text/plain is not accepted for state-changing requests; use application/json or multipart/form-data",
        )
    sec_fetch_site = str(headers.get("sec-fetch-site") or "").strip().lower()
    if sec_fetch_site == "cross-site":
        return (_CSRF_ERROR_CODE, "cross-site state-changing requests are not allowed")
    own = _request_origin_parts(request)
    origin_header = str(headers.get("origin") or "").strip()
    if origin_header:
        if not _origin_matches_request(_origin_parts(origin_header), own):
            return (_CSRF_ERROR_CODE, "request Origin is not allowed to change state on this server")
        return None
    referer_header = str(headers.get("referer") or "").strip()
    if referer_header:
        # A browser that sends Referer but no Origin is still held to same-origin.
        referer_origin = _origin_parts(referer_header)
        if referer_origin is None or not _origin_matches_request(referer_origin, own):
            return (_CSRF_ERROR_CODE, "request Referer is not allowed to change state on this server")
        return None
    # No browser provenance headers: non-browser local clients (tests, curl,
    # CLI, MCP) are allowed; the text/plain rejection above already ran.
    return None


async def _drain_refused_request_body(receive: Any) -> bool:
    """Read and discard the body of an already-refused HTTP request (bounded).

    Returns True when the whole body was consumed (``more_body`` false), False when
    the byte / chunk / time bound was reached, the client went away, or an unexpected
    ASGI message arrived.  The caller sends the normal 403/400 JSON response with
    ``Connection: close`` either way; draining first guarantees that a client which
    is still writing its (small) body receives the refusal instead of a TCP reset.
    """
    deadline = time.monotonic() + _REFUSED_BODY_DRAIN_MAX_SECONDS
    total = 0
    chunks = 0
    while chunks < _REFUSED_BODY_DRAIN_MAX_CHUNKS:
        remaining = deadline - time.monotonic()
        if remaining <= 0:
            return False
        try:
            message = await asyncio.wait_for(receive(), timeout=remaining)
        except asyncio.TimeoutError:
            return False
        except Exception:  # noqa: BLE001 - client disconnect / transport error: refuse anyway
            return False
        if not isinstance(message, dict) or message.get("type") != "http.request":
            # ``http.disconnect`` (client gone) or an unexpected message: nothing more to drain.
            return False
        body = message.get("body") or b""
        if not isinstance(body, (bytes, bytearray, memoryview)):
            return False
        total += len(body)
        chunks += 1
        if not message.get("more_body", False):
            return True
        if total >= _REFUSED_BODY_DRAIN_MAX_BYTES:
            return False
    return False


def _refusal_response(status_code: int, code: str, message: str) -> JSONResponse:
    """The structured 4xx refusal used by the guard middleware (always closes the connection)."""
    return JSONResponse(
        status_code=status_code,
        content={"ok": False, "detail": message, "error": {"code": code, "message": message}},
        headers={"Connection": "close"},
    )


class WriteOriginGuardMiddleware:
    """ASGI middleware enforcing the Host allowlist (all requests) and the same-origin write policy."""

    def __init__(self, inner_app: Any) -> None:
        self.app = inner_app

    async def __call__(self, scope: dict[str, Any], receive: Any, send: Any) -> None:
        scope_type = scope.get("type")
        if scope_type == "websocket":
            host_rejection = _host_request_rejection(scope)
            if host_rejection is not None:
                _status_code, code, _message = host_rejection
                await send({"type": "websocket.close", "code": 1008, "reason": code})
                return
        if scope_type == "http":
            host_rejection = _host_request_rejection(scope)
            if host_rejection is not None:
                status_code, code, message = host_rejection
                # Drain first (bounded) so the client's in-flight body does not turn the
                # refusal into a TCP reset, then answer and close gracefully (F-CROSS-02).
                await _drain_refused_request_body(receive)
                await _refusal_response(status_code, code, message)(scope, receive, send)
                return
            request = Request(scope)
            rejection = _write_request_rejection(request)
            if rejection is not None:
                code, message = rejection
                await _drain_refused_request_body(receive)
                await _refusal_response(403, code, message)(scope, receive, send)
                return
        await self.app(scope, receive, send)


app = FastAPI(title="Vivid Web UI")
app.include_router(models_router)
app.include_router(ui_router)
app.add_middleware(WriteOriginGuardMiddleware)
_ORIGINAL_RUN_QUICKREAD = run_quickread


@dataclass(slots=True)
class WebJobRecord:
    job_id: str
    status: str
    stage: str
    progress: int
    message: str
    created_at: str
    updated_at: str
    source: str
    request: dict[str, Any]
    project_name: str | None = None
    platform: str | None = None
    title: str | None = None
    started_at: str | None = None
    finished_at: str | None = None
    duration_seconds: float | None = None
    error: str | None = None
    result: dict[str, Any] | None = None
    events: list[dict[str, Any]] | None = None
    workdir: str | None = None
    data_paths: list[str] | None = None
    worker_pid: int | None = None

    def to_dict(
        self,
        *,
        queue_position: int | None = None,
        can_cancel: bool = False,
        can_retry: bool = False,
        can_continue: bool = False,
        available_resume_stages: list[str] | None = None,
        suggested_resume_stage: str | None = None,
        failure_chain: list[dict[str, Any]] | None = None,
        error_summary: dict[str, Any] | None = None,
        error_code: str | None = None,
        requires_user_input: bool = False,
        user_prompt: str | None = None,
        can_continue_without_sessdata: bool = False,
    ) -> dict[str, Any]:
        payload = asdict(self)
        payload["request"] = _public_request(payload.get("request") or {})
        payload["queue_position"] = queue_position
        payload["can_cancel"] = can_cancel
        payload["can_retry"] = can_retry
        payload["can_continue"] = can_continue
        payload["available_resume_stages"] = available_resume_stages or []
        payload["suggested_resume_stage"] = suggested_resume_stage
        payload["failure_chain"] = failure_chain or []
        payload["error_summary"] = error_summary or {"has_issues": False, "headline": "", "items": []}
        payload["error_code"] = error_code
        payload["requires_user_input"] = requires_user_input
        payload["user_prompt"] = user_prompt
        payload["can_continue_without_sessdata"] = can_continue_without_sessdata
        return payload


@dataclass(slots=True)
class SimpleSummaryDiagnosticConfig:
    base_url: str
    model: str
    api_key: str | None = None


@dataclass(slots=True)
class ManagedSummaryProvider:
    id: str
    name: str
    base_url: str
    model: str
    api_key: str = ""
    enabled: bool = True
    source: str = "preference"

    def to_payload(self, *, include_secret: bool = False) -> dict[str, Any]:
        payload = {
            "id": self.id,
            "name": self.name,
            "base_url": self.base_url,
            "model": self.model,
            "enabled": self.enabled,
            "source": self.source,
            "has_api_key": bool(self.api_key),
        }
        if include_secret:
            payload["api_key"] = self.api_key
        return payload


class WebJobManager:
    def __init__(self, history_path: Path, max_workers: int = 1) -> None:
        self.history_path = history_path
        self.lock = Lock()
        self.executor = ThreadPoolExecutor(max_workers=max(1, int(max_workers)), thread_name_prefix="vivid-web")
        self.records: dict[str, WebJobRecord] = {}
        self.order: list[str] = []
        self.running_processes: dict[str, subprocess.Popen] = {}
        self.secret_values: dict[str, dict[str, Any]] = {}
        self._load()

    def list_jobs(self, limit: int = 20) -> list[dict[str, Any]]:
        with self.lock:
            job_ids = list(reversed(self.order[-limit:]))
            return [self._record_to_dict(self.records[job_id]) for job_id in job_ids if job_id in self.records]

    def query_jobs(
        self,
        *,
        page: int = 1,
        page_size: int = 10,
        query: str | None = None,
        status_filter: str | None = None,
        sort: str = "created",
    ) -> dict[str, Any]:
        page = max(1, int(page or 1))
        page_size = min(100, max(1, int(page_size or 10)))
        keyword = (query or "").strip().lower()
        with self.lock:
            ordered_records = [
                self.records[job_id]
                for job_id in reversed(self.order)
                if job_id in self.records
            ]
            if keyword:
                ordered_records = [
                    record
                    for record in ordered_records
                    if _job_matches_query(record, keyword)
                ]
            if status_filter and status_filter != "all":
                ordered_records = [
                    record
                    for record in ordered_records
                    if _record_matches_ui_filter(record, status_filter)
                ]
            if sort == "updated":
                ordered_records.sort(key=lambda record: record.updated_at or "", reverse=True)
            total = len(ordered_records)
            total_pages = max(1, (total + page_size - 1) // page_size)
            page = min(page, total_pages)
            offset = (page - 1) * page_size
            page_records = ordered_records[offset : offset + page_size]
            return {
                "jobs": [self._record_to_dict(record) for record in page_records],
                "pagination": {
                    "page": page,
                    "page_size": page_size,
                    "total": total,
                    "total_pages": total_pages,
                    "has_prev": page > 1,
                    "has_next": page < total_pages,
                    "query": query or "",
                },
            }

    def get_job(self, job_id: str) -> dict[str, Any] | None:
        with self.lock:
            record = self.records.get(job_id)
            return self._record_to_dict(record) if record else None

    def stats(self) -> dict[str, int]:
        with self.lock:
            queued = sum(1 for record in self.records.values() if record.status == "queued")
            running = sum(1 for record in self.records.values() if record.status == "running")
            completed = sum(1 for record in self.records.values() if record.status == "completed")
            failed = sum(1 for record in self.records.values() if record.status == "failed")
            cancelled = sum(1 for record in self.records.values() if record.status == "cancelled")
            return {
                "queued": queued,
                "running": running,
                "completed": completed,
                "failed": failed,
                "cancelled": cancelled,
            }

    def submit(self, settings: Settings, values: dict[str, Any]) -> dict[str, Any]:
        values = dict(values)
        job = self._create_queued_job(values)
        job_id = str(job["job_id"])
        self.executor.submit(self._run_job, settings, job_id, values, _invoke_run_quickread, run_quickread)
        with self.lock:
            return self._record_to_dict(self.records[job_id])

    def submit_many(self, settings: Settings, payloads: list[dict[str, Any]]) -> list[dict[str, Any]]:
        if len(payloads) == 1:
            return [self.submit(settings, dict(payloads[0]))]
        jobs: list[dict[str, Any]] = []
        run_items: list[tuple[str, dict[str, Any]]] = []
        batch_count = len(payloads)
        for index, payload in enumerate(payloads, start=1):
            values = dict(payload)
            job = self._create_queued_job(
                values,
                batch_index=index if batch_count > 1 else None,
                batch_count=batch_count if batch_count > 1 else None,
            )
            jobs.append(job)
            run_items.append((str(job["job_id"]), values))
        if run_items:
            self.executor.submit(
                self._run_jobs_serial,
                settings,
                run_items,
                _invoke_run_quickread,
                run_quickread,
            )
        return jobs

    def _create_queued_job(
        self,
        values: dict[str, Any],
        *,
        batch_index: int | None = None,
        batch_count: int | None = None,
    ) -> dict[str, Any]:
        now = _now_iso()
        job_id = uuid4().hex[:12]
        source = str(values.get("source") or "")
        secret_values = _job_secret_values(values)
        event_data: dict[str, Any] = {"source": source}
        event_message = "任务已创建并进入队列"
        if batch_index is not None and batch_count is not None:
            event_data.update({"batch_index": batch_index, "batch_count": batch_count})
            event_message = f"批量任务已创建并进入队列（{batch_index}/{batch_count}）"
        record = WebJobRecord(
            job_id=job_id,
            status="queued",
            stage="queued",
            progress=5,
            message="任务已排队",
            created_at=now,
            updated_at=now,
            source=source,
            request=_stored_request(values),
            project_name=_text_or_none(values.get("project_name")),
            workdir=_text_or_none(values.get("resume_workdir")),
            events=[_build_event("queued", event_message, event_data)],
            data_paths=_job_data_paths_from_values(values),
        )
        with self.lock:
            self.records[job_id] = record
            if secret_values:
                self.secret_values[job_id] = secret_values
            self.order.append(job_id)
            self._save_locked()
            return self._record_to_dict(record)

    def _run_jobs_serial(
        self,
        settings: Settings,
        run_items: list[tuple[str, dict[str, Any]]],
        runner_invoker,
        runner,
    ) -> None:
        for job_id, values in run_items:
            self._run_job(settings, job_id, values, runner_invoker, runner)

    def retry(
        self,
        settings: Settings,
        job_id: str,
        overrides: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        with self.lock:
            record = self.records.get(job_id)
            if record is None:
                raise KeyError(job_id)
            if record.status not in TERMINAL_JOB_STATUSES:
                raise RuntimeError("job is not in terminal state")
            values = dict(record.request)
            values.update(self.secret_values.get(job_id, {}))
        values = _refresh_summary_provider_for_rerun(settings, values)
        if overrides:
            values.update(overrides)
        source = _text_or_none(values.get("source"))
        if not source:
            raise ValueError("job source is missing")
        source_path = Path(source).expanduser()
        if _looks_like_local_path(source) and not source_path.exists():
            raise FileNotFoundError(f"source not found: {source}")
        return self.submit(settings, values)

    def continue_job(self, settings: Settings, job_id: str, resume_stage: str | None = None) -> dict[str, Any]:
        with self.lock:
            record = self.records.get(job_id)
            if record is None:
                raise KeyError(job_id)
            if record.status not in TERMINAL_JOB_STATUSES:
                raise RuntimeError("job is not in terminal state")
            values = dict(record.request)
            values.update(self.secret_values.get(job_id, {}))
            workdir = self._resolve_record_workdir(record)
            resume_details = self._resume_details(record, workdir)
        values = _refresh_summary_provider_for_rerun(settings, values)
        if not workdir:
            raise ValueError("job workdir is missing")
        workdir_path = Path(workdir).expanduser()
        if not workdir_path.exists():
            raise FileNotFoundError(f"resume workdir not found: {workdir}")
        stage = resume_stage or resume_details["suggested_resume_stage"]
        if not stage:
            raise ValueError("no resumable stage found for this job")
        if stage not in (resume_details["available_resume_stages"] or []):
            raise ValueError(f"resume stage '{stage}' is unavailable for this job")
        values["resume_workdir"] = str(workdir_path)
        values["resume_stage"] = stage
        return self.submit(settings, values)

    def cancel(self, job_id: str) -> dict[str, Any]:
        process: subprocess.Popen | None = None
        worker_pid: int | None = None
        with self.lock:
            record = self.records.get(job_id)
            if record is None:
                raise KeyError(job_id)
            if record.status == "queued":
                self._mark_cancelled_locked(record, "任务已取消", "任务已从队列取消")
                self._save_locked()
                return self._record_to_dict(record)
            if record.status != "running":
                raise RuntimeError("job is not cancellable")
            worker_pid = record.worker_pid
            process = self.running_processes.get(job_id)
            if not worker_pid:
                raise RuntimeError("running job has no worker process to terminate")

        _terminate_process_tree(worker_pid, process=process)

        with self.lock:
            record = self.records.get(job_id)
            if record is None:
                raise KeyError(job_id)
            if record.status == "running":
                self._mark_cancelled_locked(record, "任务已终止", "任务进程已被终止", {"worker_pid": worker_pid})
                record.worker_pid = None
            self.running_processes.pop(job_id, None)
            self._save_locked()
            return self._record_to_dict(record)

    def delete(self, settings: Settings, job_id: str, delete_files: bool = False) -> dict[str, Any]:
        with self.lock:
            record = self.records.get(job_id)
            if record is None:
                raise KeyError(job_id)
            if record.status == "running":
                raise RuntimeError("running job cannot be deleted")
            self.records.pop(job_id, None)
            self.secret_values.pop(job_id, None)
            self.order = [item for item in self.order if item != job_id]
            self._save_locked()
        if delete_files:
            _delete_job_files(settings, record)
        # Internal temporary copies are never user output.  The worker scratch
        # directory and the uploaded-input copy are removed on *every* delete
        # (F-RS-01 / OBS-RS-1); ``delete_files=false`` keeps only the final
        # output workdir / artifacts.
        _delete_job_internal_copies(settings, record)
        return record.to_dict()

    def _run_job(
        self,
        settings: Settings,
        job_id: str,
        values: dict[str, Any],
        runner_invoker,
        runner,
    ) -> None:
        if _should_run_job_in_worker_process(runner_invoker, runner):
            self._run_job_subprocess(settings, job_id, values)
            return
        self._run_job_inline(settings, job_id, values, runner_invoker, runner)

    def _run_job_inline(
        self,
        settings: Settings,
        job_id: str,
        values: dict[str, Any],
        runner_invoker,
        runner,
    ) -> None:
        started_at = _now_iso()
        started_perf = time.perf_counter()
        with self.lock:
            record = self.records.get(job_id)
            if record is None or record.status == "cancelled":
                return
        self._update(
            job_id,
            status="running",
            stage="preparing",
            progress=15,
            message="正在准备执行环境",
            started_at=started_at,
            updated_at=started_at,
        )
        self._append_event(job_id, "preparing", "工作线程已接管任务")
        try:
            options = build_runtime_options(settings, values)
            self._update(
                job_id,
                status="running",
                stage="processing",
                progress=55,
                message="正在采集、转录和总结内容",
                updated_at=_now_iso(),
            )
            result = runner_invoker(runner, options, self._make_event_callback(job_id))
            if self._is_cancelled(job_id):
                return
            finished_at = _now_iso()
            self._update(
                job_id,
                status="completed",
                stage="completed",
                progress=100,
                message="任务完成",
                finished_at=finished_at,
                updated_at=finished_at,
                duration_seconds=round(time.perf_counter() - started_perf, 3),
                platform=result.source.platform,
                title=result.source.title,
                project_name=result.source.title,
                workdir=str(result.artifacts.workdir),
                data_paths=_job_data_paths_from_result(result, values),
                result=_serialize_result(result),
                error=None,
                worker_pid=None,
            )
            self._append_event(job_id, "completed", "任务执行完成")
        except Exception as exc:  # noqa: BLE001
            if self._is_cancelled(job_id):
                return
            finished_at = _now_iso()
            self._update(
                job_id,
                status="failed",
                stage="failed",
                progress=100,
                message="任务失败",
                finished_at=finished_at,
                updated_at=finished_at,
                duration_seconds=round(time.perf_counter() - started_perf, 3),
                error=str(exc),
                worker_pid=None,
            )
            self._append_event(job_id, "failed", f"任务失败：{exc}")

    def _run_job_subprocess(self, settings: Settings, job_id: str, values: dict[str, Any]) -> None:
        started_at = _now_iso()
        started_perf = time.perf_counter()
        with self.lock:
            record = self.records.get(job_id)
            if record is None or record.status == "cancelled":
                return

        worker_dir = settings.data_dir / "web_ui" / "workers" / job_id
        input_path = worker_dir / "input.json"
        events_path = worker_dir / "events.jsonl"
        result_path = worker_dir / "result.json"
        stdout_path = worker_dir / "stdout.log"
        stderr_path = worker_dir / "stderr.log"
        process: subprocess.Popen | None = None
        seen_events = 0
        try:
            worker_dir.mkdir(parents=True, exist_ok=True)
            worker_env = _build_worker_env(settings, values)
            _write_worker_input(input_path, settings, values)
            process = _start_worker_process(
                settings,
                input_path=input_path,
                events_path=events_path,
                result_path=result_path,
                stdout_path=stdout_path,
                stderr_path=stderr_path,
                env=worker_env,
            )
            with self.lock:
                record = self.records.get(job_id)
                if record is None:
                    _terminate_process_tree(process.pid, process=process)
                    return
                if record.status == "cancelled":
                    _terminate_process_tree(process.pid, process=process)
                    return
                record.status = "running"
                record.stage = "preparing"
                record.progress = 15
                record.message = "正在准备执行环境"
                record.started_at = started_at
                record.updated_at = started_at
                record.worker_pid = process.pid
                self.running_processes[job_id] = process
                self._save_locked()
            self._append_event(
                job_id,
                "preparing",
                "任务工作进程已启动",
                {"worker_pid": process.pid, "worker_dir": str(worker_dir)},
            )
            self._update(
                job_id,
                status="running",
                stage="processing",
                progress=55,
                message="正在采集、转录和总结内容",
                updated_at=_now_iso(),
            )

            while process.poll() is None:
                seen_events = self._drain_worker_events(job_id, events_path, seen_events)
                if self._is_cancelled(job_id):
                    return
                time.sleep(0.25)

            seen_events = self._drain_worker_events(job_id, events_path, seen_events)
            if self._is_cancelled(job_id):
                return

            payload = _read_worker_result(result_path)
            if payload.get("ok"):
                result_payload = payload.get("result") if isinstance(payload.get("result"), dict) else {}
                files = result_payload.get("files") if isinstance(result_payload.get("files"), dict) else {}
                source = result_payload.get("source") if isinstance(result_payload.get("source"), dict) else {}
                finished_at = _now_iso()
                self._update(
                    job_id,
                    status="completed",
                    stage="completed",
                    progress=100,
                    message="任务完成",
                    finished_at=finished_at,
                    updated_at=finished_at,
                    duration_seconds=round(time.perf_counter() - started_perf, 3),
                    platform=_text_or_none(source.get("platform")),
                    title=_text_or_none(source.get("title")),
                    project_name=_text_or_none(source.get("title")) or _text_or_none(values.get("project_name")),
                    workdir=_text_or_none(files.get("workdir")),
                    data_paths=_job_data_paths_from_result_payload(result_payload, values, worker_dir=worker_dir),
                    result=result_payload,
                    error=None,
                    worker_pid=None,
                )
                self._append_event(job_id, "completed", "任务执行完成")
                return

            finished_at = _now_iso()
            error = _worker_error_message(payload, stderr_path, process.returncode)
            self._update(
                job_id,
                status="failed",
                stage="failed",
                progress=100,
                message="任务失败",
                finished_at=finished_at,
                updated_at=finished_at,
                duration_seconds=round(time.perf_counter() - started_perf, 3),
                error=error,
                worker_pid=None,
            )
            self._append_event(job_id, "failed", f"任务失败：{error}")
        except Exception as exc:  # noqa: BLE001
            if self._is_cancelled(job_id):
                return
            finished_at = _now_iso()
            self._update(
                job_id,
                status="failed",
                stage="failed",
                progress=100,
                message="任务失败",
                finished_at=finished_at,
                updated_at=finished_at,
                duration_seconds=round(time.perf_counter() - started_perf, 3),
                error=str(exc),
                worker_pid=None,
            )
            self._append_event(job_id, "failed", f"任务失败：{exc}")
        finally:
            if process is not None and process.poll() is None:
                _terminate_process_tree(process.pid, process=process)
            with self.lock:
                self.running_processes.pop(job_id, None)

    def _drain_worker_events(self, job_id: str, events_path: Path, seen_events: int) -> int:
        if not events_path.exists():
            return seen_events
        try:
            lines = events_path.read_text(encoding="utf-8").splitlines()
        except OSError:
            return seen_events
        for line in lines[seen_events:]:
            try:
                payload = json.loads(line)
            except json.JSONDecodeError:
                break
            stage = str(payload.get("stage") or "processing")
            message = str(payload.get("message") or "")
            data = payload.get("data") if isinstance(payload.get("data"), dict) else None
            self._append_event(job_id, stage, message, data)
            seen_events += 1
        return seen_events

    def _update(self, job_id: str, **changes: Any) -> None:
        with self.lock:
            record = self.records[job_id]
            for key, value in changes.items():
                setattr(record, key, value)
            self._save_locked()

    def _is_cancelled(self, job_id: str) -> bool:
        with self.lock:
            record = self.records.get(job_id)
            return bool(record and record.status == "cancelled")

    def _mark_cancelled_locked(
        self,
        record: WebJobRecord,
        message: str,
        event_message: str,
        data: dict[str, Any] | None = None,
    ) -> None:
        now = _now_iso()
        record.status = "cancelled"
        record.stage = "cancelled"
        record.progress = 0
        record.message = message
        record.updated_at = now
        record.finished_at = now
        if record.events is None:
            record.events = []
        record.events.append(_build_event("cancelled", event_message, data))

    def _append_event(self, job_id: str, stage: str, message: str, data: dict[str, Any] | None = None) -> None:
        with self.lock:
            record = self.records[job_id]
            if record.events is None:
                record.events = []
            record.events.append(_build_event(stage, message, data))
            workdir = _text_or_none((data or {}).get("workdir")) if isinstance(data, dict) else None
            if workdir:
                record.workdir = workdir
            _append_record_data_paths(record, data)
            record.updated_at = _now_iso()
            record.stage = stage
            progress = _progress_for_stage(stage, record.progress)
            if progress is not None:
                record.progress = progress
            record.message = message
            if len(record.events) > 200:
                record.events = record.events[-200:]
            self._save_locked()

    def _make_event_callback(self, job_id: str):
        def callback(stage: str, message: str, data: dict[str, Any] | None = None) -> None:
            self._append_event(job_id, stage, message, data)

        return callback

    def _record_to_dict(self, record: WebJobRecord) -> dict[str, Any]:
        queue_position = self._queue_position_locked(record.job_id)
        workdir = self._resolve_record_workdir(record)
        resume_details = self._resume_details(record, workdir)
        error_code = _extract_job_error_code(record.events, record.error)
        return record.to_dict(
            queue_position=queue_position,
            can_cancel=record.status in {"queued", "running"},
            can_retry=record.status in TERMINAL_JOB_STATUSES,
            can_continue=resume_details["can_continue"],
            available_resume_stages=resume_details["available_resume_stages"],
            suggested_resume_stage=resume_details["suggested_resume_stage"],
            failure_chain=extract_failure_chain(record.events),
            error_summary=build_error_summary(record.events),
            error_code=error_code,
            requires_user_input=False,
            user_prompt=None,
            can_continue_without_sessdata=False,
        )

    def _resolve_record_workdir(self, record: WebJobRecord) -> str | None:
        if record.workdir:
            return record.workdir
        if record.result:
            files = record.result.get("files") or {}
            return _text_or_none(files.get("workdir"))
        return None

    def _resume_details(self, record: WebJobRecord, workdir: str | None) -> dict[str, Any]:
        if record.status not in TERMINAL_JOB_STATUSES or not workdir:
            return {"can_continue": False, "available_resume_stages": [], "suggested_resume_stage": None}
        checkpoint = load_run_state(Path(workdir).expanduser())
        if not checkpoint:
            return {"can_continue": False, "available_resume_stages": [], "suggested_resume_stage": None}
        stages = checkpoint_available_resume_stages(checkpoint)
        suggested = checkpoint_suggested_resume_stage(checkpoint, record.stage)
        return {
            "can_continue": bool(stages),
            "available_resume_stages": stages,
            "suggested_resume_stage": suggested,
        }

    def _queue_position_locked(self, job_id: str) -> int | None:
        queued_job_ids = [item for item in self.order if self.records.get(item) and self.records[item].status == "queued"]
        if job_id not in queued_job_ids:
            return None
        return queued_job_ids.index(job_id) + 1

    def _load(self) -> None:
        if not self.history_path.exists():
            return
        try:
            payload = json.loads(self.history_path.read_text(encoding="utf-8"))
        except json.JSONDecodeError:
            return
        if not isinstance(payload, list):
            return
        for item in payload:
            if not isinstance(item, dict):
                continue
            try:
                record = WebJobRecord(
                    job_id=str(item["job_id"]),
                    status=str(item.get("status", "unknown")),
                    stage=str(item.get("stage", item.get("status", "unknown"))),
                    progress=int(item.get("progress", 100 if item.get("status") in TERMINAL_JOB_STATUSES else 0)),
                    message=str(item.get("message", "")),
                    created_at=str(item.get("created_at", "")),
                    updated_at=str(item.get("updated_at", "")),
                    source=str(item.get("source", "")),
                    request=dict(item.get("request", {})),
                    project_name=_text_or_none(item.get("project_name")),
                    platform=_text_or_none(item.get("platform")),
                    title=_text_or_none(item.get("title")),
                    started_at=_text_or_none(item.get("started_at")),
                    finished_at=_text_or_none(item.get("finished_at")),
                    duration_seconds=item.get("duration_seconds"),
                    error=_text_or_none(item.get("error")),
                    result=item.get("result"),
                    events=list(item.get("events", []) or []),
                    workdir=_text_or_none(item.get("workdir")),
                    data_paths=_coerce_data_paths(item.get("data_paths")),
                    worker_pid=_int_or_none(item.get("worker_pid")),
                )
            except KeyError:
                continue
            if record.status in {"queued", "running"}:
                self._mark_interrupted_after_restart(record)
            self.records[record.job_id] = record
            self.order.append(record.job_id)

    def _save_locked(self) -> None:
        self.history_path.parent.mkdir(parents=True, exist_ok=True)
        data = [asdict(self.records[job_id]) for job_id in self.order if job_id in self.records]
        self.history_path.write_text(
            json.dumps(data, ensure_ascii=False, indent=2) + "\n",
            encoding="utf-8",
        )

    def _mark_interrupted_after_restart(self, record: WebJobRecord) -> None:
        if record.worker_pid:
            _terminate_process_tree(record.worker_pid)
        now = _now_iso()
        record.status = "failed"
        record.stage = "failed"
        record.progress = 100
        record.message = "服务重启，任务已中断"
        record.updated_at = now
        record.finished_at = record.finished_at or now
        record.error = record.error or "Web 服务重启，原任务进程已不可管理"
        record.worker_pid = None
        if record.events is None:
            record.events = []
        record.events.append(_build_event("failed", "服务重启，任务已标记为中断"))


_JOB_MANAGERS: dict[str, WebJobManager] = {}
_JOB_MANAGERS_LOCK = Lock()


def get_job_manager(settings: Settings) -> WebJobManager:
    history_path = (settings.data_dir / "web_ui" / "jobs.json").resolve()
    key = str(history_path)
    with _JOB_MANAGERS_LOCK:
        manager = _JOB_MANAGERS.get(key)
        if manager is None:
            manager = WebJobManager(history_path, max_workers=settings.web_max_workers)
            _JOB_MANAGERS[key] = manager
        return manager


@app.get("/")
async def index() -> Any:
    if has_built_ui():
        return spa_index_response()
    return HTMLResponse(_render_index())


@app.get("/api/health")
async def health() -> dict[str, Any]:
    settings = load_settings()
    return {
        "ok": True,
        "data_dir": str(settings.data_dir),
        "web_history": str(settings.data_dir / "web_ui" / "jobs.json"),
    }


@app.get("/api/bootstrap")
async def bootstrap() -> dict[str, Any]:
    settings = load_settings()
    manager = get_job_manager(settings)
    preferred_output_dir = load_preferred_output_dir(settings)
    preferred_vision_openai = load_preferred_vision_openai(settings)
    preferred_summary_openai = load_preferred_summary_openai(settings)
    dependency_status = ensure_opencv_dependency(raise_on_failure=False)
    return {
        "ok": True,
        "defaults": _settings_defaults(
            settings,
            preferred_output_dir,
            preferred_vision_openai,
            preferred_summary_openai,
        ),
        "options": _options_payload(settings),
        "dependencies": {"opencv": dependency_status},
        "models_summary": models_summary_for_bootstrap(settings),
        "stats": manager.stats(),
        **manager.query_jobs(page=1, page_size=10),
    }


@app.get("/api/ui/bootstrap")
async def ui_bootstrap() -> dict[str, Any]:
    """Secret-free bootstrap payload for the new SPA.

    Reuses the legacy defaults/options but removes every AI key value; the new
    UI reads secrets only through write-only endpoints and never renders them.
    """
    settings = load_settings()
    manager = get_job_manager(settings)
    preferred_output_dir = load_preferred_output_dir(settings)
    preferred_vision_openai = load_preferred_vision_openai(settings)
    preferred_summary_openai = load_preferred_summary_openai(settings)
    defaults = _settings_defaults(
        settings,
        preferred_output_dir,
        preferred_vision_openai,
        preferred_summary_openai,
    )
    for secret_key in ("summary_api_key", "vision_api_key", "bili_cookie", "sessdata", "siliconflow_api_key", "dashscope_api_key"):
        defaults.pop(secret_key, None)
    defaults["llm_max_chars"] = int(getattr(settings, "llm_max_chars", 8000) or 0)
    defaults["keep_files"] = True
    return {
        "ok": True,
        "defaults": defaults,
        "options": _options_payload(settings),
        "stats": manager.stats(),
        "models_summary": models_summary_for_bootstrap(settings),
    }


@app.get("/api/ui/jobs")
async def ui_list_jobs(
    q: str = Query("", max_length=200),
    filter: str = Query("all"),
    page: int = Query(1, ge=1),
    page_size: int = Query(20, ge=1, le=100),
    sort: str = Query("created"),
) -> dict[str, Any]:
    """UI task list: keyword search + status filter + pagination with stats."""
    settings = load_settings()
    manager = get_job_manager(settings)
    if filter not in {"all", "active", "done", "attention", "queued", "running", "completed", "failed", "cancelled"}:
        raise HTTPException(status_code=400, detail="invalid filter")
    if sort not in {"created", "updated"}:
        raise HTTPException(status_code=400, detail="invalid sort")
    payload = manager.query_jobs(
        page=page,
        page_size=page_size,
        query=q,
        status_filter=filter,
        sort=sort,
    )
    stats = manager.stats()
    with manager.lock:
        stats["attention"] = sum(
            1
            for record in manager.records.values()
            if record.status == "failed" or (record.status == "completed" and _record_is_degraded(record))
        )
    return {"ok": True, "filter": filter, "sort": sort, "stats": stats, **payload}


@app.get("/api/jobs")
async def list_jobs(
    limit: int | None = Query(None, ge=1, le=100),
    page: int = Query(1, ge=1),
    page_size: int = Query(10, ge=1, le=100),
    q: str = Query("", max_length=200),
) -> dict[str, Any]:
    settings = load_settings()
    manager = get_job_manager(settings)
    if limit is not None and not q and page == 1:
        jobs = manager.list_jobs(limit=limit)
        return {
            "ok": True,
            "jobs": jobs,
            "stats": manager.stats(),
            "pagination": {
                "page": 1,
                "page_size": limit,
                "total": len(jobs),
                "total_pages": 1,
                "has_prev": False,
                "has_next": False,
                "query": "",
            },
        }
    return {"ok": True, "stats": manager.stats(), **manager.query_jobs(page=page, page_size=page_size, query=q)}


@app.get("/api/jobs/{job_id}")
async def get_job(job_id: str) -> dict[str, Any]:
    settings = load_settings()
    manager = get_job_manager(settings)
    job = manager.get_job(job_id)
    if job is None:
        raise HTTPException(status_code=404, detail="job not found")
    return {"ok": True, "job": job}


@app.get("/api/jobs/{job_id}/events")
async def stream_job_events(job_id: str) -> StreamingResponse:
    settings = load_settings()
    manager = get_job_manager(settings)
    job = manager.get_job(job_id)
    if job is None:
        raise HTTPException(status_code=404, detail="job not found")

    async def event_stream():
        previous_signature = None
        while True:
            current = manager.get_job(job_id)
            if current is None:
                yield _format_sse("deleted", {"ok": False, "job_id": job_id})
                break
            signature = _job_signature(current)
            if signature != previous_signature:
                yield _format_sse("job", {"ok": True, "job": current})
                previous_signature = signature
            if current["status"] in TERMINAL_JOB_STATUSES:
                break
            await asyncio.sleep(0.4)

    return StreamingResponse(
        event_stream(),
        media_type="text/event-stream",
        headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
    )


@app.post("/api/jobs/{job_id}/retry")
async def retry_job(job_id: str, request: Request) -> dict[str, Any]:
    settings = load_settings()
    manager = get_job_manager(settings)
    try:
        job = manager.retry(settings, job_id, overrides=await _collect_retry_overrides(request, settings))
    except KeyError as exc:
        raise HTTPException(status_code=404, detail="job not found") from exc
    except FileNotFoundError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except RuntimeError as exc:
        raise HTTPException(status_code=409, detail=str(exc)) from exc
    return {"ok": True, "job": job}


@app.post("/api/jobs/{job_id}/continue")
async def continue_job(job_id: str, request: Request) -> dict[str, Any]:
    settings = load_settings()
    manager = get_job_manager(settings)
    form = await request.form()
    resume_stage = _clean_form_value(form.get("resume_stage"))
    try:
        job = manager.continue_job(settings, job_id, resume_stage)
    except KeyError as exc:
        raise HTTPException(status_code=404, detail="job not found") from exc
    except FileNotFoundError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except RuntimeError as exc:
        raise HTTPException(status_code=409, detail=str(exc)) from exc
    return {"ok": True, "job": job}


@app.post("/api/jobs/{job_id}/cancel")
async def cancel_job(job_id: str) -> dict[str, Any]:
    settings = load_settings()
    manager = get_job_manager(settings)
    try:
        job = manager.cancel(job_id)
    except KeyError as exc:
        raise HTTPException(status_code=404, detail="job not found") from exc
    except RuntimeError as exc:
        raise HTTPException(status_code=409, detail=str(exc)) from exc
    return {"ok": True, "job": job}


@app.delete("/api/jobs/{job_id}")
async def delete_job(job_id: str, delete_files: bool = Query(False)) -> dict[str, Any]:
    settings = load_settings()
    manager = get_job_manager(settings)
    try:
        job = manager.delete(settings, job_id, delete_files=delete_files)
    except KeyError as exc:
        raise HTTPException(status_code=404, detail="job not found") from exc
    except RuntimeError as exc:
        raise HTTPException(status_code=409, detail=str(exc)) from exc
    return {"ok": True, "job": job}


@app.post("/api/jobs")
async def create_job(request: Request) -> dict[str, Any]:
    settings = load_settings()
    payloads = await _collect_request_payloads(request, settings)
    manager = get_job_manager(settings)
    jobs = manager.submit_many(settings, payloads)
    return {
        "ok": True,
        "job": jobs[0],
        "jobs": jobs,
        "batch": {"count": len(jobs)},
    }


@app.post("/api/jobs/export")
async def export_jobs(request: Request) -> FileResponse:
    settings = load_settings()
    manager = get_job_manager(settings)
    job_ids = await _collect_export_job_ids(request)
    if not job_ids:
        raise HTTPException(status_code=400, detail="job_ids is required")
    try:
        archive_path = build_jobs_export_archive(settings, manager, job_ids)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    return FileResponse(
        archive_path,
        media_type="application/zip",
        filename=archive_path.name,
    )


@app.post("/api/quickread")
async def quickread(request: Request) -> JSONResponse:
    settings = load_settings()
    payloads = await _collect_request_payloads(request, settings)
    if len(payloads) != 1:
        raise HTTPException(status_code=400, detail="quickread endpoint does not support batch sources")
    values = payloads[0]
    temp_upload_path = _text_or_none(values.get("_temp_upload_path"))
    try:
        options = build_runtime_options(settings, values)
        result = run_quickread(options)
        payload = {"ok": True, **_serialize_result(result)}
        return JSONResponse(payload)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except Exception as exc:  # noqa: BLE001
        return JSONResponse({"ok": False, "error": str(exc)}, status_code=500)
    finally:
        if temp_upload_path:
            _delete_file_quietly(Path(temp_upload_path))


@app.post("/api/bilibili/auth/qrcode")
async def bilibili_auth_qrcode() -> dict[str, Any]:
    qrcode = generate_bili_qrcode()
    return {"ok": True, "qrcode": qrcode.to_public_dict()}


@app.get("/api/bilibili/auth/poll")
async def bilibili_auth_poll(qrcode_key: str = Query(...)) -> dict[str, Any]:
    settings = load_settings()
    try:
        result = poll_bili_qrcode(settings.repo_root, qrcode_key)
    except BiliQrCodePending as exc:
        return {"ok": False, "status": "waiting_for_scan", "message": str(exc)}
    except BiliQrCodeWaitingForConfirmation as exc:
        return {"ok": False, "status": "waiting_for_confirmation", "message": str(exc)}
    except BiliQrCodeExpiredError as exc:
        return {"ok": False, "status": "expired", "message": str(exc)}
    return {"ok": True, **result.to_public_dict()}


@app.get("/api/bilibili/auth/status")
async def bilibili_auth_status() -> dict[str, Any]:
    settings = load_settings()
    status = get_bili_login_status(settings.repo_root)
    return {"ok": True, "status": status.to_public_dict()}


@app.post("/api/bilibili/auth/logout")
async def bilibili_auth_logout() -> dict[str, Any]:
    settings = load_settings()
    result = logout_bili(settings.repo_root)
    payload = result.to_public_dict()
    return {"ok": bool(payload.get("ok")), "logout": payload}


# File types that are safe to render inline on the application origin.  Everything
# else (HTML/SVG/XML/scripts/CSS, executables and unknown extensions) is always
# served as a download with ``application/octet-stream`` + ``nosniff`` so that an
# uploaded or generated file can never execute script in the app's origin
# (SEC-02).  Markdown, JSON and transcripts are deliberately plain text.
_SAFE_INLINE_MEDIA_TYPES: dict[str, str] = {
    ".txt": "text/plain; charset=utf-8",
    ".md": "text/plain; charset=utf-8",
    ".markdown": "text/plain; charset=utf-8",
    ".json": "application/json",
    ".jsonl": "text/plain; charset=utf-8",
    ".csv": "text/plain; charset=utf-8",
    ".tsv": "text/plain; charset=utf-8",
    ".log": "text/plain; charset=utf-8",
    ".srt": "text/plain; charset=utf-8",
    ".vtt": "text/plain; charset=utf-8",
    ".yaml": "text/plain; charset=utf-8",
    ".yml": "text/plain; charset=utf-8",
    ".png": "image/png",
    ".jpg": "image/jpeg",
    ".jpeg": "image/jpeg",
    ".gif": "image/gif",
    ".webp": "image/webp",
    ".bmp": "image/bmp",
    ".mp4": "video/mp4",
    ".webm": "video/webm",
    ".mov": "video/quicktime",
    ".mkv": "video/x-matroska",
    ".mp3": "audio/mpeg",
    ".m4a": "audio/mp4",
    ".wav": "audio/wav",
    ".ogg": "audio/ogg",
    ".flac": "audio/flac",
}
_WINDOWS_DEVICE_NAME_RE = re.compile(r"(?i)^(con|prn|aux|nul|com[1-9]|lpt[1-9])(\..*)?$")
_FILE_RESPONSE_HEADERS = {"X-Content-Type-Options": "nosniff", "Cache-Control": "no-store"}


def _reject_unsafe_path_text(raw_path: str) -> str:
    """Validate the textual form of a caller supplied local path.

    UNC shares (``\\\\host\\share``), the Windows device/extended-length
    namespaces (``\\\\.\\``, ``\\\\?\\``), embedded NUL bytes and DOS device
    names (``CON``, ``NUL``...) are rejected with 400 before the filesystem is
    touched.
    """
    text = str(raw_path or "").strip()
    if not text:
        raise HTTPException(status_code=400, detail="path is required")
    if "\x00" in text or "\r" in text or "\n" in text:
        raise HTTPException(status_code=400, detail="invalid path")
    if text.startswith("\\\\") or text.startswith("//"):
        raise HTTPException(status_code=400, detail="UNC and device paths are not allowed")
    parts = re.split(r"[\\/]+", text)
    if any(_WINDOWS_DEVICE_NAME_RE.match(part) for part in parts if part):
        raise HTTPException(status_code=400, detail="device paths are not allowed")
    return text


def _resolve_path_within_data_dir(raw_path: str, data_dir: Path) -> Path:
    """Resolve ``raw_path`` (following symlinks/junctions) and require it inside ``data_dir``.

    ``Path.resolve`` / ``is_file`` / ``is_dir`` errors (for example an unreachable
    UNC host or a symlink loop) become 400 instead of an unhandled 500, and a
    symlink/junction that points outside the data directory resolves to its
    target and is then refused with 403.
    """
    text = _reject_unsafe_path_text(raw_path)
    try:
        data_root = data_dir.expanduser().resolve(strict=False)
        resolved = Path(text).expanduser().resolve(strict=False)
    except (OSError, ValueError, RuntimeError) as exc:
        raise HTTPException(status_code=400, detail="invalid path") from exc
    try:
        resolved.relative_to(data_root)
    except ValueError as exc:
        raise HTTPException(status_code=403, detail="forbidden path") from exc
    return resolved


@app.get("/files")
async def download_file(path: str) -> FileResponse:
    settings = load_settings()
    file_path = _resolve_path_within_data_dir(path, settings.data_dir)
    try:
        is_file = file_path.is_file()
    except OSError as exc:
        raise HTTPException(status_code=400, detail="invalid path") from exc
    if not is_file:
        raise HTTPException(status_code=404, detail="file not found")
    media_type = _SAFE_INLINE_MEDIA_TYPES.get(file_path.suffix.lower())
    if media_type:
        # Safe, non-executable types only: plain text / JSON / raster images / media.
        return FileResponse(
            file_path,
            media_type=media_type,
            filename=file_path.name,
            content_disposition_type="inline",
            headers=_FILE_RESPONSE_HEADERS,
        )
    # HTML, SVG, XML, JS, CSS, PDFs, executables and anything unknown: never inline.
    return FileResponse(
        file_path,
        media_type="application/octet-stream",
        filename=file_path.name,
        content_disposition_type="attachment",
        headers=_FILE_RESPONSE_HEADERS,
    )


@app.post("/api/open-folder")
async def open_folder(path: str) -> dict[str, Any]:
    settings = load_settings()
    folder_path = _resolve_path_within_data_dir(path, settings.data_dir)
    try:
        if folder_path.is_file():
            folder_path = folder_path.parent
        is_dir = folder_path.is_dir()
    except OSError as exc:
        raise HTTPException(status_code=400, detail="invalid path") from exc
    if not is_dir:
        raise HTTPException(status_code=404, detail="folder not found")
    try:
        folder_path.relative_to(settings.data_dir.expanduser().resolve(strict=False))
    except ValueError as exc:
        raise HTTPException(status_code=403, detail="forbidden path") from exc
    command = build_open_folder_command(folder_path)
    if not command:
        raise HTTPException(status_code=500, detail="no supported folder opener found on this platform")
    subprocess.Popen(command)
    return {"ok": True, "path": str(folder_path)}


@app.post("/api/preferences/output-dir")
async def set_default_output_dir(request: Request) -> dict[str, Any]:
    settings = load_settings()
    form = await request.form()
    path_text = _clean_form_value(form.get("data_dir"))
    if not path_text:
        raise HTTPException(status_code=400, detail="data_dir is required")
    try:
        path = ensure_output_dir(Path(path_text).expanduser())
    except OSError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    save_preferred_output_dir(settings, path)
    return {"ok": True, "data_dir": str(path)}


@app.post("/api/preferences/vision-openai")
async def set_default_vision_openai(request: Request) -> dict[str, Any]:
    settings = load_settings()
    form = await request.form()
    preferred_vision = load_preferred_vision_openai(settings)
    payload = {
        "vision_api_base": _clean_form_value(form.get("vision_api_base")),
        "vision_api_path": _clean_form_value(form.get("vision_api_path")) or "/v1/chat/completions",
        "vision_api_key": _clean_form_value(form.get("vision_api_key")),
        "vision_model": _clean_form_value(form.get("vision_model")),
        "vision_prompt": _clean_form_value(form.get("vision_prompt")),
        "vision_system_prompt": _clean_form_value(form.get("vision_system_prompt")),
        "vision_timeout": _clean_form_value(form.get("vision_timeout")),
    }
    if not payload["vision_api_base"]:
        raise HTTPException(status_code=400, detail="vision_api_base is required")
    # The legacy form no longer receives the stored key (SEC-04); a blank key
    # field means "keep the key that is already saved".
    if not payload["vision_api_key"]:
        payload["vision_api_key"] = _clean_form_value(preferred_vision.get("vision_api_key")) or None
    save_preferred_vision_openai(settings, payload)
    bridge = _catalog_bridge_vision(
        settings,
        api_base=payload.get("vision_api_base"),
        model=payload.get("vision_model"),
        protocol_value=_clean_form_value(form.get("vision_protocol")),
    )
    response_payload = {key: value for key, value in payload.items() if key != "vision_api_key"}
    response_payload["has_vision_api_key"] = bool(payload.get("vision_api_key"))
    return {"ok": True, **response_payload, **bridge}


@app.post("/api/preferences/summary-openai")
async def set_default_summary_openai(request: Request) -> dict[str, Any]:
    settings = load_settings()
    form = await request.form()
    preferred_summary = load_preferred_summary_openai(settings)
    payload = {
        "summary_provider_id": _clean_form_value(form.get("summary_provider_id")) or "manual",
        "summary_provider_name": _clean_form_value(form.get("summary_provider_name")) or "Manual provider",
        "summary_api_base": _clean_form_value(form.get("summary_api_base")),
        "summary_api_key": _clean_form_value(form.get("summary_api_key")),
        "summary_model": _clean_form_value(form.get("summary_model")),
    }
    if not payload["summary_api_base"]:
        raise HTTPException(status_code=400, detail="summary_api_base is required")
    if not payload["summary_model"]:
        raise HTTPException(status_code=400, detail="summary_model is required")
    # Blank key field = keep the already-saved key; keys are never echoed back.
    if not payload["summary_api_key"]:
        payload["summary_api_key"] = _clean_form_value(preferred_summary.get("summary_api_key")) or None
    save_preferred_summary_openai(settings, payload)
    bridge = _catalog_bridge_summary(
        settings,
        base_url=payload.get("summary_api_base"),
        model=payload.get("summary_model"),
        provider_id=payload.get("summary_provider_id"),
    )
    response_payload = {key: value for key, value in payload.items() if key != "summary_api_key"}
    response_payload["has_summary_api_key"] = bool(payload.get("summary_api_key"))
    return {"ok": True, **response_payload, **bridge}


@app.get("/api/preferences/summary-providers")
async def list_summary_providers() -> dict[str, Any]:
    settings = load_settings()
    return {"ok": True, **summary_provider_preferences_payload(settings)}


@app.post("/api/preferences/summary-providers")
async def save_summary_provider(request: Request) -> dict[str, Any]:
    settings = load_settings()
    form = await request.form()
    provider_id = _summary_provider_id(_clean_form_value(form.get("provider_id")) or _clean_form_value(form.get("name")) or "provider")
    provider = ManagedSummaryProvider(
        id=provider_id,
        name=_clean_form_value(form.get("name")) or provider_id,
        base_url=_clean_form_value(form.get("base_url")),
        model=_clean_form_value(form.get("model")),
        api_key=_clean_form_value(form.get("api_key")),
        enabled=not _bool_value(form.get("disabled")),
    )
    _validate_managed_summary_provider(provider)
    save_managed_summary_provider(settings, provider, select=_bool_value(form.get("select")))
    return {"ok": True, **summary_provider_preferences_payload(settings)}


@app.post("/api/preferences/summary-providers/select")
async def select_summary_provider(request: Request) -> dict[str, Any]:
    settings = load_settings()
    form = await request.form()
    provider_id = _clean_form_value(form.get("provider_id"))
    if not provider_id:
        raise HTTPException(status_code=400, detail="provider_id is required")
    provider = select_managed_summary_provider(settings, provider_id)
    if not provider:
        raise HTTPException(status_code=404, detail="provider not found")
    bridge = _catalog_bridge_summary(settings, base_url=provider.base_url, model=provider.model, provider_id=provider.id)
    return {"ok": True, "selected_id": provider.id, "selected": provider.to_payload(), **bridge}


@app.delete("/api/preferences/summary-providers/{provider_id}")
async def delete_summary_provider(provider_id: str) -> dict[str, Any]:
    settings = load_settings()
    removed = delete_managed_summary_provider(settings, provider_id)
    if not removed:
        raise HTTPException(status_code=404, detail="provider not found")
    return {"ok": True, **summary_provider_preferences_payload(settings)}


def _catalog_admin_for_bridges(settings: Settings):
    """Return an AdminService when a readable catalog file exists, else None."""
    path = getattr(settings, "models_config_path", None)
    if not path or not Path(path).exists():
        return None
    try:
        from .model_config.admin import AdminService

        admin = AdminService(repo_root=settings.repo_root, catalog_path=path, environ=os.environ)
        loaded = admin.load()
        if loaded.mode != "catalog" or loaded.catalog is None:
            return None
        return admin
    except Exception:  # noqa: BLE001 - bridges never break legacy endpoints
        return None


def _catalog_bridge_summary(settings: Settings, *, base_url: str | None, model: str | None, provider_id: str | None = None, reasoning: str | None = None) -> dict[str, Any]:
    admin = _catalog_admin_for_bridges(settings)
    if admin is None:
        return {"catalog_bridge": "not_configured"}
    catalog = admin.load().catalog
    if catalog is None:
        return {"catalog_bridge": "not_configured"}
    target = str(base_url or "").strip().rstrip("/")
    model_id = str(model or "").strip()
    match = None
    for provider in catalog.providers:
        if not provider.enabled or str(provider.base_url or "").strip().rstrip("/") != target:
            continue
        for item in provider.models:
            if item.enabled and item.id == model_id:
                match = (provider, item)
                break
        if match:
            break
    if match is None:
        return {"catalog_bridge": "unmatched"}
    provider_obj, model_obj = match
    ref = f"{provider_obj.id}/{model_obj.id}"
    level = reasoning or "off"
    try:
        result = admin.select("summary", ref, reasoning=level)
        return {"catalog_bridge": "updated", "model_ref": ref, "revision": result.get("revision")}
    except Exception as exc:  # noqa: BLE001
        return {"catalog_bridge": "error", "error_type": type(exc).__name__}


def _catalog_bridge_vision(settings: Settings, *, api_base: str | None, model: str | None, protocol_value: str | None = None) -> dict[str, Any]:
    admin = _catalog_admin_for_bridges(settings)
    if admin is None:
        return {"catalog_bridge": "not_configured"}
    catalog = admin.load().catalog
    if catalog is None:
        return {"catalog_bridge": "not_configured"}
    target = str(api_base or "").strip().rstrip("/")
    model_id = str(model or "").strip()
    wanted_protocol = None
    if isinstance(protocol_value, str) and protocol_value.strip():
        from .model_config.schema import canonical_protocol

        wanted_protocol = canonical_protocol(protocol_value)
    match = None
    for provider in catalog.providers:
        if not provider.enabled or str(provider.base_url or "").strip().rstrip("/") != target:
            continue
        if wanted_protocol is not None and provider.protocol != wanted_protocol:
            continue
        for item in provider.models:
            if item.enabled and item.id == model_id:
                match = (provider, item)
                break
        if match:
            break
    if match is None:
        return {"catalog_bridge": "unmatched"}
    provider_obj, model_obj = match
    ref = f"{provider_obj.id}/{model_obj.id}"
    try:
        result = admin.select("vision", ref, reasoning="off")
        return {"catalog_bridge": "updated", "model_ref": ref, "revision": result.get("revision")}
    except Exception as exc:  # noqa: BLE001
        return {"catalog_bridge": "error", "error_type": type(exc).__name__}


def _diagnose_via_models_gateway(settings: Settings, purpose: str) -> dict[str, Any] | None:
    """Use the catalog-selected model/protocol for the old diagnostics endpoints.

    Returns None when no catalog selection applies (legacy OpenAI-form path is kept).
    """
    admin = _catalog_admin_for_bridges(settings)
    if admin is None:
        return None
    try:
        from .agent.service import models_test_payload

        view = admin.catalog_view(llm_max_chars=int(getattr(settings, "llm_max_chars", 8000) or 8000))
        if not (view.get("resolved") or {}).get(purpose):
            return None
        result = models_test_payload(settings, purpose)
    except Exception:  # noqa: BLE001 - fall back to the legacy form path on surprises
        return None
    if not isinstance(result, dict):
        return None
    error = result.get("error") if isinstance(result.get("error"), dict) else {}
    if error.get("code") == "no_model_selected":
        return None
    ok = bool(result.get("ok"))
    message = str(result.get("text_preview") or "") if ok else str(error.get("message") or "model diagnostic failed")
    return {
        "ok": ok,
        "status_code": (200 if ok else error.get("http_status")),
        "elapsed_ms": int(result.get("latency_ms") or 0),
        "message": message,
        "protocol": result.get("protocol"),
        "model_ref": result.get("model_ref"),
        "reasoning": result.get("reasoning"),
        "latency_ms": int(result.get("latency_ms") or 0),
        "text_preview": result.get("text_preview"),
        "usage": result.get("usage"),
        "deprecated": True,
        "use": "/api/models/diagnostics",
        "diagnostic_path": "models_gateway",
    }


@app.post("/api/diagnostics/vision-openai")
async def diagnose_vision_openai(request: Request) -> dict[str, Any]:
    settings = load_settings()
    form = await request.form()
    explicit_legacy = any(
        _clean_form_value(form.get(key))
        for key in ("vision_api_base", "vision_api_path", "vision_model", "vision_api_key", "vision_api_config_id")
    )
    if not explicit_legacy:
        via_gateway = await run_in_threadpool(_diagnose_via_models_gateway, settings, "vision")
        if via_gateway is not None:
            return via_gateway
    # Explicit old-form fields (or the legacy fallback when no catalog selection applies) send the
    # legacy OpenAI-compatible shape using the form's own base/model/key - never catalog-injected.
    config = _diagnostic_vision_config(settings, form, pure_legacy=explicit_legacy)
    if not config.api_base:
        raise HTTPException(status_code=400, detail="vision_api_base is required")
    if not config.model:
        raise HTTPException(status_code=400, detail="vision_model is required")
    legacy_result = _diagnose_openai_chat(
        base_url=config.api_base,
        api_key=config.api_key,
        model=config.model,
        messages=[
            {
                "role": "user",
                "content": [
                    {"type": "text", "text": "Return OK if you can read this connectivity test."},
                    {
                        "type": "image_url",
                        "image_url": {"url": _DIAGNOSTIC_IMAGE_DATA_URL},
                    },
                ],
            }
        ],
        api_path=config.api_path or "/v1/chat/completions",
        timeout=config.timeout or 20,
    )
    return {
        **legacy_result,
        "deprecated": True,
        "use": "/api/models/diagnostics",
        "protocol": "openai_chat",
        "model_ref": None,
        "diagnostic_path": "legacy_openai_form" if explicit_legacy else "legacy_openai_default",
    }


@app.post("/api/diagnostics/summary-openai")
async def diagnose_summary_openai(request: Request) -> dict[str, Any]:
    settings = load_settings()
    form = await request.form()
    explicit_legacy = any(
        _clean_form_value(form.get(key))
        for key in ("summary_api_base", "summary_model", "summary_api_key", "summary_provider_id")
    )
    if not explicit_legacy:
        via_gateway = await run_in_threadpool(_diagnose_via_models_gateway, settings, "summary")
        if via_gateway is not None:
            return via_gateway
    # Explicit old-form fields are pure legacy OpenAI-compatible (their own base/model/key/protocol);
    # a catalog selection must not override them with another endpoint/model/protocol.
    config = _diagnostic_summary_config(settings, form, pure_legacy=explicit_legacy)
    if not config:
        raise HTTPException(status_code=400, detail="summary_api_base is required")
    legacy_result = _diagnose_openai_chat(
        base_url=config.base_url,
        api_key=config.api_key,
        model=config.model,
        messages=[
            {"role": "system", "content": "You are a connectivity checker. Reply with OK."},
            {"role": "user", "content": "Reply with OK only."},
        ],
        timeout=20,
    )
    return {
        **legacy_result,
        "deprecated": True,
        "use": "/api/models/diagnostics",
        "protocol": getattr(config, "protocol", "openai_chat") or "openai_chat",
        "model_ref": None,
        "diagnostic_path": "legacy_openai_form" if explicit_legacy else "legacy_openai_default",
    }


async def _collect_request_values(request: Request, settings: Settings) -> dict[str, Any]:
    payloads = await _collect_request_payloads(request, settings)
    if len(payloads) != 1:
        raise HTTPException(status_code=400, detail="multiple sources are not supported here")
    return payloads[0]


async def _collect_request_payloads(request: Request, settings: Settings) -> list[dict[str, Any]]:
    form = await request.form()
    values = _collect_base_request_values(form, settings)
    sources = _collect_sources_from_form(form)
    upload = form.get("media_file")
    if _is_upload(upload):
        if sources:
            raise HTTPException(status_code=400, detail="uploaded file cannot be combined with source URLs")
        upload_path = await _save_upload_file(settings, upload)
        values["source"] = str(upload_path)
        values["_temp_upload_path"] = str(upload_path)
        return [values]
    if not sources:
        raise HTTPException(status_code=400, detail="source is required")
    return [{**values, "source": source} for source in sources]


def _collect_base_request_values(form: Any, settings: Settings) -> dict[str, Any]:
    preferred_output_dir = load_preferred_output_dir(settings)
    preferred_vision_openai = load_preferred_vision_openai(settings)
    preferred_summary_openai = load_preferred_summary_openai(settings)
    job_summary_openai = _job_summary_openai_values(form, preferred_summary_openai, settings)
    _validate_summary_openai_values(job_summary_openai)
    bili_cookie = _clean_form_value(form.get("bili_cookie"))
    _persist_bili_cookie_if_present(settings.repo_root, bili_cookie, source="web")
    values = {
        "project_name": _clean_form_value(form.get("project_name")),
        "data_dir": _clean_form_value(form.get("data_dir")) or str(preferred_output_dir or settings.data_dir),
        "bili_cookie": bili_cookie,
        "output_format": _clean_form_value(form.get("output_format")),
        "whisper_model": _clean_form_value(form.get("whisper_model")),
        "forced_platform": _clean_form_value(form.get("platform")),
        "language": _clean_form_value(form.get("language")),
        "transcription_preset_id": _clean_form_value(form.get("transcription_preset_id")),
        "acquisition_mode": _clean_form_value(form.get("acquisition_mode")),
        "transcription_backend": _clean_form_value(form.get("transcription_backend")),
        "vision_backend": _clean_form_value(form.get("vision_backend")),
        "vision_api_config_id": _clean_form_value(form.get("vision_api_config_id")),
        "vision_prompt_id": _clean_form_value(form.get("vision_prompt_id")),
        "vision_api_base": _clean_form_value(form.get("vision_api_base")) or preferred_vision_openai.get("vision_api_base"),
        "vision_api_path": _clean_form_value(form.get("vision_api_path")) or preferred_vision_openai.get("vision_api_path"),
        "vision_api_key": _clean_form_value(form.get("vision_api_key")) or preferred_vision_openai.get("vision_api_key"),
        "vision_model": _clean_form_value(form.get("vision_model")) or preferred_vision_openai.get("vision_model"),
        "vision_prompt": _clean_form_value(form.get("vision_prompt")) or preferred_vision_openai.get("vision_prompt"),
        "vision_system_prompt": _clean_form_value(form.get("vision_system_prompt")) or preferred_vision_openai.get("vision_system_prompt"),
        "transcribe_timeout": _clean_form_value(form.get("transcribe_timeout")),
        "ocr_timeout": _clean_form_value(form.get("ocr_timeout")),
        "vision_timeout": _clean_form_value(form.get("vision_timeout")) or preferred_vision_openai.get("vision_timeout"),
        "vision_sample_ms": _clean_form_value(form.get("vision_sample_ms")),
        "vision_min_duration_ms": _clean_form_value(form.get("vision_min_duration_ms")),
        "llm_max_chars": _clean_form_value(form.get("llm_max_chars")),
        "summary_model_ref": _clean_form_value(form.get("summary_model_ref")),
        "calibration_model_ref": _clean_form_value(form.get("calibration_model_ref")),
        "vision_model_ref": _clean_form_value(form.get("vision_model_ref")),
        "summary_reasoning": _clean_form_value(form.get("summary_reasoning")),
        "calibration_reasoning": _clean_form_value(form.get("calibration_reasoning")),
        "vision_reasoning": _clean_form_value(form.get("vision_reasoning")),
        "summary_provider_id": job_summary_openai.get("summary_provider_id"),
        "summary_provider_name": job_summary_openai.get("summary_provider_name"),
        "summary_api_base": job_summary_openai.get("summary_api_base"),
        "summary_api_key": job_summary_openai.get("summary_api_key"),
        "summary_model": job_summary_openai.get("summary_model"),
        "prefer_ocr": _bool_value(form.get("prefer_ocr")),
        "force_ocr": _bool_value(form.get("force_ocr")),
        "no_keep_files": _checkbox_to_no_keep_files(form),
    }
    sessdata = _clean_form_value(form.get("sessdata"))
    if sessdata:
        values["sessdata"] = sessdata
    return values


def _job_summary_openai_values(
    form: Any,
    preferred_summary_openai: dict[str, Any],
    settings: Settings,
) -> dict[str, Any]:
    form_values = {
        "summary_api_base": _clean_form_value(form.get("summary_api_base")),
        "summary_api_key": _clean_form_value(form.get("summary_api_key")),
        "summary_model": _clean_form_value(form.get("summary_model")),
    }
    selected_provider_id = _clean_form_value(form.get("summary_provider_id"))
    if _summary_openai_has_any_value(form_values) and _bool_value(form.get("summary_provider_changed")):
        return _merge_selected_summary_provider_secret(settings, selected_provider_id, form_values)
    if selected_provider_id:
        provider = _find_summary_provider(settings, selected_provider_id)
        if not provider:
            raise HTTPException(status_code=400, detail="summary provider not found")
        return _summary_values_from_provider(provider)
    if _summary_openai_has_provider(preferred_summary_openai):
        return _clean_summary_openai_values(preferred_summary_openai)
    if _summary_openai_has_any_value(form_values) and not _summary_openai_matches_defaults(settings, form_values):
        return form_values
    return {}


def _summary_openai_has_any_value(payload: dict[str, Any]) -> bool:
    return any(
        _text_or_none(payload.get(key))
        for key in ("summary_provider_id", "summary_api_base", "summary_api_key", "summary_model")
    )


def _summary_openai_has_provider(payload: dict[str, Any]) -> bool:
    return bool(_text_or_none(payload.get("summary_api_base")) and _text_or_none(payload.get("summary_model")))


def _merge_selected_summary_provider_secret(
    settings: Settings,
    provider_id: str | None,
    values: dict[str, Any],
) -> dict[str, Any]:
    if _text_or_none(values.get("summary_api_key")) or not provider_id:
        return values
    provider = _find_summary_provider(settings, provider_id)
    if not provider or not provider.api_key:
        return values
    return {**values, "summary_api_key": provider.api_key}


def _summary_openai_matches_defaults(settings: Settings, payload: dict[str, Any]) -> bool:
    defaults = _default_summary_openai_values(settings)
    return (
        not _text_or_none(payload.get("summary_provider_id"))
        and not _text_or_none(payload.get("summary_api_key"))
        and _text_or_none(payload.get("summary_api_base")) == _text_or_none(defaults.get("summary_api_base"))
        and _text_or_none(payload.get("summary_model")) == _text_or_none(defaults.get("summary_model"))
    )


def _validate_summary_openai_values(payload: dict[str, Any]) -> None:
    if not _summary_openai_has_any_value(payload):
        return
    if not _text_or_none(payload.get("summary_api_base")):
        raise HTTPException(status_code=400, detail="summary_api_base is required")
    if not _text_or_none(payload.get("summary_model")):
        raise HTTPException(status_code=400, detail="summary_model is required")


async def _collect_retry_overrides(request: Request, settings: Settings | None = None) -> dict[str, Any]:
    content_type = request.headers.get("content-type", "")
    payload: Any
    if "application/json" in content_type:
        payload = await request.json()
    else:
        payload = await request.form()
    if not isinstance(payload, dict) and not hasattr(payload, "get"):
        return {}
    overrides: dict[str, Any] = {}
    bili_cookie = _clean_form_value(payload.get("bili_cookie"))
    if bili_cookie:
        overrides["bili_cookie"] = bili_cookie
        if settings is not None:
            _persist_bili_cookie_if_present(settings.repo_root, bili_cookie, source="web-retry")
    sessdata = _clean_form_value(payload.get("sessdata"))
    if sessdata:
        overrides["sessdata"] = sessdata
    if _bool_value(payload.get("no_sessdata")):
        overrides["no_sessdata"] = True
    return overrides


def _persist_bili_cookie_if_present(repo_root: Path, bili_cookie: str | None, *, source: str) -> None:
    if not bili_cookie:
        return
    try:
        save_bili_cookie(repo_root, bili_cookie, source=source)
    except (OSError, ValueError):
        return


def _collect_sources_from_form(form: Any) -> list[str]:
    candidates = [
        form.get("source"),
        form.get("source_url"),
        form.get("source_urls"),
    ]
    sources: list[str] = []
    seen: set[str] = set()
    for candidate in candidates:
        text = _clean_form_value(candidate)
        if not text:
            continue
        for item in text.splitlines():
            source = item.strip()
            if not source or source in seen:
                continue
            seen.add(source)
            sources.append(source)
    return sources


_UPLOAD_CHUNK_BYTES = 1024 * 1024
DEFAULT_MAX_UPLOAD_BYTES = 256 * 1024 * 1024  # 256 MiB; override with VIVID_WEB_UPLOAD_MAX_BYTES
_MAX_UPLOAD_FILENAME_CHARS = 120
# Only real video/audio files may be uploaded as task media (F-UI-05): the same
# set the pipeline recognises as media (``MEDIA_EXTS``) — mp4/mkv/mov/webm/avi/
# flv/m4v and mp3/wav/m4a/flac/aac/ogg.
_ALLOWED_UPLOAD_EXTENSIONS = frozenset(ext.lstrip(".").lower() for ext in MEDIA_EXTS)
# Web-active content is never accepted as an upload (SEC-02): the browser would
# otherwise have a same-origin file that it can be tricked into rendering.
_ACTIVE_UPLOAD_EXTENSIONS = frozenset(
    {
        ".html",
        ".htm",
        ".xhtml",
        ".xht",
        ".shtml",
        ".svg",
        ".svgz",
        ".xml",
        ".xsl",
        ".xslt",
        ".js",
        ".mjs",
        ".cjs",
        ".css",
        ".swf",
        ".hta",
        ".mhtml",
        ".mht",
    }
)
_ACTIVE_MARKUP_PREFIXES = (
    "<!doctype html",
    "<html",
    "<head",
    "<body",
    "<script",
    "<svg",
    "<?xml",
    "<iframe",
    "<object",
    "<embed",
    "<style",
    "<math",
    "<frameset",
    "<?php",
)


def _max_upload_bytes() -> int:
    """Configured upload ceiling in bytes (env override, otherwise the module default)."""
    raw = str(os.environ.get("VIVID_WEB_UPLOAD_MAX_BYTES", "") or "").strip()
    if raw:
        try:
            value = int(raw)
        except ValueError:
            value = 0
        if value > 0:
            return value
    return DEFAULT_MAX_UPLOAD_BYTES


def _looks_like_active_markup(sample: bytes) -> bool:
    """True when the first bytes look like HTML/SVG/XML/script markup."""
    if not sample:
        return False
    head = sample[:2048]
    if head.startswith(b"\xef\xbb\xbf"):
        head = head[3:]
    text = head.decode("utf-8", errors="ignore").lstrip("\x00\t\r\n\f \ufeff").lower()
    if not text.startswith("<"):
        return False
    return any(text.startswith(prefix) for prefix in _ACTIVE_MARKUP_PREFIXES)


def _discard_partial_upload(target: Path) -> None:
    try:
        target.unlink(missing_ok=True)
    except OSError:
        pass


async def _save_upload_file(settings: Settings, upload: UploadFile) -> Path:
    """Persist an uploaded file with a bounded size, safe name and no active content (SEC-02/SEC-07/F-UI-05).

    * The byte count is accumulated while streaming; exceeding the limit raises
      413 immediately and removes the partially written file.
    * Only real media extensions (``MEDIA_EXTS``: video/audio) are accepted; other
      extensions and empty (0 byte) files are rejected with 400 and explicit
      Chinese messages, and no file or job is left behind.
    * HTML/SVG/XML/script/CSS uploads are rejected by extension and by content
      sniffing of the first chunk (400) before they can be stored.
    * Filesystem errors (long names, disk errors, ...) become 400 after cleanup.
    """
    raw_name = str(upload.filename or "upload.bin")
    extension = Path(raw_name.replace("\\", "/").rsplit("/", 1)[-1]).suffix.lower()
    if extension in _ACTIVE_UPLOAD_EXTENSIONS:
        await upload.close()
        raise HTTPException(
            status_code=400,
            detail="不接受主动内容文件（HTML/SVG/XML/脚本/CSS 等 active content 上传）；请选择视频或音频文件。",
        )
    if extension.lstrip(".") not in _ALLOWED_UPLOAD_EXTENSIONS:
        await upload.close()
        shown = f".{extension.lstrip('.')}" if extension else "（无扩展名）"
        raise HTTPException(
            status_code=400,
            detail=(
                f"不支持的文件类型 {shown}：仅支持常见视频/音频格式"
                f"（{'、'.join(sorted(MEDIA_EXTS))}），请重新选择文件。"
            ),
        )
    filename = _safe_filename(raw_name)
    limit = _max_upload_bytes()
    declared_size = getattr(upload, "size", None)
    if isinstance(declared_size, int) and declared_size > limit:
        await upload.close()
        raise HTTPException(status_code=413, detail=f"uploaded file exceeds the {limit} byte limit")
    uploads_root = settings.data_dir / "web_ui" / "uploads"
    try:
        uploads_root.mkdir(parents=True, exist_ok=True)
    except OSError as exc:
        await upload.close()
        raise HTTPException(status_code=400, detail="upload directory is not writable") from exc
    target = uploads_root / f"{uuid4().hex[:12]}-{filename}"
    total = 0
    try:
        with target.open("wb") as stream:
            while True:
                chunk = await upload.read(_UPLOAD_CHUNK_BYTES)
                if not chunk:
                    break
                if total == 0 and _looks_like_active_markup(chunk):
                    raise HTTPException(
                        status_code=400,
                        detail="不接受主动内容文件（HTML/SVG/XML/脚本/CSS 等 active content 上传）；请选择视频或音频文件。",
                    )
                total += len(chunk)
                if total > limit:
                    raise HTTPException(status_code=413, detail=f"uploaded file exceeds the {limit} byte limit")
                stream.write(chunk)
        if total <= 0:
            raise HTTPException(
                status_code=400,
                detail="文件内容为空（0 字节），无法提交。请选择有效的视频或音频文件。",
            )
    except HTTPException:
        _discard_partial_upload(target)
        raise
    except OSError as exc:
        _discard_partial_upload(target)
        raise HTTPException(status_code=400, detail="uploaded file could not be saved") from exc
    finally:
        await upload.close()
    return target


def _settings_defaults(
    settings: Settings,
    preferred_output_dir: Path | None = None,
    preferred_vision_openai: dict[str, Any] | None = None,
    preferred_summary_openai: dict[str, Any] | None = None,
) -> dict[str, Any]:
    preferred_vision_openai = preferred_vision_openai or {}
    preferred_summary_openai = preferred_summary_openai or {}
    vision_store = load_vision_store(settings.vision_api_configs_path, settings.vision_prompts_path)
    selected_config = vision_store.get_api_config(settings.vision_api_config_id)
    selected_prompt = vision_store.get_prompt(settings.vision_prompt_id)
    default_summary_openai = _default_summary_openai_values(settings)
    # SEC-04: key values never leave the server through bootstrap/defaults.  The
    # legacy form only needs to know whether a key is already stored; it submits
    # a blank key field to keep using the saved one.
    has_vision_api_key = bool(_text_or_none(preferred_vision_openai.get("vision_api_key")) or _text_or_none(settings.vision_api_key))
    has_summary_api_key = bool(_text_or_none(preferred_summary_openai.get("summary_api_key")))
    return {
        "data_dir": str(preferred_output_dir or settings.data_dir),
        "output_format": settings.default_format,
        "whisper_model": settings.default_model,
        "language": settings.language,
        "acquisition_mode": settings.acquisition_mode,
        "transcription_backend": settings.transcription_backend,
        "transcription_preset_id": settings.transcription_preset_id,
        "vision_backend": settings.vision_backend,
        "vision_api_config_id": settings.vision_api_config_id,
        "vision_prompt_id": settings.vision_prompt_id,
        "vision_api_base": preferred_vision_openai.get("vision_api_base") or (selected_config.api_base if selected_config else settings.vision_api_base),
        "vision_api_path": preferred_vision_openai.get("vision_api_path") or (selected_config.api_path if selected_config else settings.vision_api_path) or "/v1/chat/completions",
        "has_vision_api_key": has_vision_api_key,
        "vision_model": preferred_vision_openai.get("vision_model") or (selected_config.model if selected_config else settings.vision_model),
        "transcribe_timeout": settings.transcribe_timeout,
        "ocr_timeout": settings.ocr_timeout,
        "vision_timeout": preferred_vision_openai.get("vision_timeout") or (selected_config.timeout if selected_config else settings.vision_timeout),
        "vision_prompt": preferred_vision_openai.get("vision_prompt") or (selected_prompt.content if selected_prompt else None) or (selected_config.prompt if selected_config else settings.vision_prompt),
        "vision_system_prompt": preferred_vision_openai.get("vision_system_prompt") or (selected_config.system_prompt if selected_config else settings.vision_system_prompt),
        "vision_sample_ms": settings.vision_sample_ms,
        "vision_min_duration_ms": settings.vision_min_duration_ms,
        "summary_provider_id": preferred_summary_openai.get("summary_provider_id") or default_summary_openai.get("summary_provider_id"),
        "summary_provider_name": preferred_summary_openai.get("summary_provider_name") or default_summary_openai.get("summary_provider_name"),
        "summary_api_base": preferred_summary_openai.get("summary_api_base") or default_summary_openai.get("summary_api_base"),
        "has_summary_api_key": has_summary_api_key,
        "summary_model": preferred_summary_openai.get("summary_model") or default_summary_openai.get("summary_model"),
        "keep_files": True,
    }


def _default_summary_openai_values(settings: Settings) -> dict[str, str | None]:
    selected_provider = _selected_managed_summary_provider(settings)
    if selected_provider:
        return _summary_values_from_provider(selected_provider)
    selected_summary_provider = _selected_summary_provider_defaults(settings)
    summary_api_base = selected_summary_provider.get("summary_api_base")
    summary_model = selected_summary_provider.get("summary_model")
    if settings.siliconflow_base_url != DEFAULT_SILICONFLOW_BASE:
        summary_api_base = settings.siliconflow_base_url
        summary_model = settings.siliconflow_model or summary_model
    return {
        "summary_provider_id": selected_summary_provider.get("summary_provider_id"),
        "summary_provider_name": selected_summary_provider.get("summary_provider_name"),
        "summary_api_base": summary_api_base or settings.siliconflow_base_url,
        "summary_model": settings.siliconflow_model or summary_model,
    }


def _selected_summary_provider_defaults(settings: Settings) -> dict[str, str]:
    store = load_summary_provider_store(settings.summary_providers_path)
    providers = store.get_providers()
    if not providers:
        return {}
    provider = providers[0]
    return {
        "summary_provider_id": provider.id,
        "summary_provider_name": provider.name,
        "summary_api_base": provider.base_url,
        "summary_model": provider.model,
    }


def _options_payload(settings: Settings) -> dict[str, Any]:
    vision_store = load_vision_store(settings.vision_api_configs_path, settings.vision_prompts_path)
    transcription_store = load_transcription_store(settings.transcription_presets_path)
    return {
        "whisper_models": TRANSCRIPTION_MODELS,
        "whisper_model_info": TRANSCRIPTION_MODEL_INFO,
        "platforms": ["", "local", "douyin", "bilibili", "youtube", "generic"],
        "output_formats": ["transcript", "summary", "both"],
        "acquisition_modes": ["auto", "smart", "prefer_ocr", "force_ocr"],
        "transcription_backends": ["auto", "internal", "ears4_api"],
        "vision_backends": ["auto", "internal", "eyes_api"],
        "vision_api_configs": vision_store.to_api_payload(),
        "vision_prompts": vision_store.to_prompt_payload(),
        "transcription_presets": transcription_store.to_payload(),
        "summary_providers": summary_provider_preferences_payload(settings),
        "model_reasoning_levels": ["off", "low", "medium", "high", "xhigh", "max"],
        "models_summary": models_summary_for_bootstrap(settings).get("summary"),
    }


def _serialize_result(result: OrchestratorResult) -> dict[str, Any]:
    payload = result.to_dict()
    payload["files"] = {
        "workdir": str(result.artifacts.workdir),
        "artifacts_dir": str(result.artifacts.artifacts_dir),
        "quickread_markdown": str(result.artifacts.quickread_markdown),
        "transcript_text": str(result.artifacts.transcript_text),
        "vector_source_dir": str(result.artifacts.vector_source_dir) if result.artifacts.vector_source_dir else None,
        "vector_document_json": str(result.artifacts.vector_document_json) if result.artifacts.vector_document_json else None,
        "vector_chunks_jsonl": str(result.artifacts.vector_chunks_jsonl) if result.artifacts.vector_chunks_jsonl else None,
        "vector_manifest_json": str(result.artifacts.vector_manifest_json) if result.artifacts.vector_manifest_json else None,
        "summary_markdown": str(result.artifacts.summary_markdown),
        "summary_json": str(result.artifacts.summary_json),
        "metadata_json": str(result.artifacts.metadata_json),
        "checkpoint_json": str(result.artifacts.checkpoint_json) if result.artifacts.checkpoint_json else None,
        "calibrated_cn_markdown": str(result.artifacts.calibrated_cn_markdown) if result.artifacts.calibrated_cn_markdown else None,
        "calibrated_en_markdown": str(result.artifacts.calibrated_en_markdown) if result.artifacts.calibrated_en_markdown else None,
    }
    payload["diagnostics"] = result.diagnostics
    payload["failure_chain"] = extract_failure_chain(result.diagnostics)
    payload["error_summary"] = build_error_summary(result.diagnostics)
    return payload


def _job_data_paths_from_result(result: OrchestratorResult, values: dict[str, Any]) -> list[str]:
    paths: list[str] = []
    files = _serialize_result(result).get("files") or {}
    for value in files.values():
        if value:
            paths.append(str(value))
    _append_upload_source_data_path(paths, values)
    return _dedupe_text(paths)


def _job_data_paths_from_result_payload(
    result: dict[str, Any],
    values: dict[str, Any],
    *,
    worker_dir: Path | str | None = None,
) -> list[str]:
    paths: list[str] = []
    files = result.get("files") if isinstance(result.get("files"), dict) else {}
    for value in files.values():
        if value:
            paths.append(str(value))
    _append_upload_source_data_path(paths, values)
    # The per-job worker scratch directory (input/events/result/stdout/stderr)
    # is internal temporary state, not a result file: keep it in the recorded
    # deletion set so a successful job is cleaned exactly like a failed one
    # (previously this overwrite dropped the worker_dir recorded by the
    # "preparing" event, leaving result.json — a full copy of the transcript
    # and summary — on disk after delete_files=true; F-RS-01).
    if worker_dir is not None and _text_or_none(str(worker_dir)):
        paths.append(str(worker_dir))
    return _dedupe_text(paths)


def _job_data_paths_from_values(values: dict[str, Any]) -> list[str]:
    paths: list[str] = []
    for key in ("resume_workdir", "_temp_upload_path"):
        value = _text_or_none(values.get(key))
        if value:
            paths.append(value)
    _append_upload_source_data_path(paths, values)
    return _dedupe_text(paths)


def _append_upload_source_data_path(paths: list[str], values: dict[str, Any]) -> None:
    temp_upload_path = _text_or_none(values.get("_temp_upload_path"))
    source = _text_or_none(values.get("source"))
    if temp_upload_path and source and Path(temp_upload_path).expanduser() == Path(source).expanduser():
        paths.append(source)


def _append_record_data_paths(record: WebJobRecord, data: dict[str, Any] | None) -> None:
    if not isinstance(data, dict):
        return
    paths = list(record.data_paths or [])
    for key, value in data.items():
        text = _text_or_none(value)
        if text and _should_record_data_path(record, key, text):
            paths.append(text)
    record.data_paths = _dedupe_text(paths)


def _should_record_data_path(record: WebJobRecord, key: str, value: str) -> bool:
    if key in {"workdir", "artifacts_dir"} or key.endswith("_dir"):
        return True
    if not key.endswith("_path"):
        return False
    if not record.workdir:
        return False
    return _is_path_under_or_equal(Path(value).expanduser(), Path(record.workdir).expanduser())


def _coerce_data_paths(value: Any) -> list[str]:
    if not isinstance(value, list):
        return []
    return _dedupe_text([str(item) for item in value if _text_or_none(item)])


def _int_or_none(value: Any) -> int | None:
    if value is None or value == "":
        return None
    try:
        return int(value)
    except (TypeError, ValueError):
        return None


def _dedupe_text(values: list[str]) -> list[str]:
    result: list[str] = []
    seen: set[str] = set()
    for value in values:
        text = _text_or_none(value)
        if not text or text in seen:
            continue
        seen.add(text)
        result.append(text)
    return result


def _public_request(values: dict[str, Any]) -> dict[str, Any]:
    keys = [
        "source",
        "data_dir",
        "project_name",
        "output_format",
        "whisper_model",
        "forced_platform",
        "language",
        "transcription_preset_id",
        "acquisition_mode",
        "transcription_backend",
        "vision_backend",
        "vision_api_config_id",
        "vision_prompt_id",
        "transcribe_timeout",
        "ocr_timeout",
        "vision_timeout",
        "vision_sample_ms",
        "vision_min_duration_ms",
        "llm_max_chars",
        "summary_model_ref",
        "calibration_model_ref",
        "vision_model_ref",
        "summary_reasoning",
        "calibration_reasoning",
        "vision_reasoning",
        "summary_provider_id",
        "summary_provider_name",
        "summary_api_base",
        "summary_model",
        "prefer_ocr",
        "force_ocr",
        "no_keep_files",
    ]
    return {key: values.get(key) for key in keys if values.get(key) not in {None, ""}}


def _stored_request(values: dict[str, Any]) -> dict[str, Any]:
    return _public_request(values)


def _job_matches_query(record: WebJobRecord, keyword: str) -> bool:
    haystack = [
        record.job_id,
        record.status,
        record.stage,
        record.message,
        record.source,
        record.platform,
        record.title,
        record.project_name,
        record.created_at,
        record.updated_at,
        record.error,
    ]
    request = record.request if isinstance(record.request, dict) else {}
    haystack.extend(
        str(request.get(key) or "")
        for key in ("source", "project_name", "forced_platform", "output_format", "whisper_model")
    )
    if isinstance(record.result, dict):
        source = record.result.get("source")
        if isinstance(source, dict):
            haystack.extend(str(source.get(key) or "") for key in ("title", "platform", "raw_source"))
        summary = record.result.get("summary")
        if isinstance(summary, dict):
            haystack.extend(str(summary.get(key) or "") for key in ("title", "one_line", "overview"))
    return keyword in " ".join(str(value or "").lower() for value in haystack)


def _record_is_degraded(record: WebJobRecord) -> bool:
    """Best-effort degraded flag from a completed Web job's result payload."""
    result = record.result if isinstance(record.result, dict) else {}
    summary = result.get("summary") if isinstance(result.get("summary"), dict) else {}
    degradation = summary.get("degradation") if isinstance(summary.get("degradation"), dict) else {}
    if not degradation:
        return str(summary.get("provider") or "").strip() == "rule-based fallback"
    return bool(degradation.get("degraded"))


def _record_matches_ui_filter(record: WebJobRecord, status_filter: str) -> bool:
    if status_filter == "active":
        return record.status in {"queued", "running"}
    if status_filter == "done":
        return record.status == "completed"
    if status_filter == "attention":
        return record.status == "failed" or (record.status == "completed" and _record_is_degraded(record))
    return record.status == status_filter


def _refresh_summary_provider_for_rerun(settings: Settings, values: dict[str, Any]) -> dict[str, Any]:
    refreshed = dict(values)
    for key in (
        "summary_provider_changed",
        "summary_provider_id",
        "summary_provider_name",
        "summary_api_base",
        "summary_api_key",
        "summary_model",
    ):
        refreshed.pop(key, None)
    selected_provider = _selected_managed_summary_provider(settings)
    if selected_provider:
        refreshed.update(_summary_values_from_provider(selected_provider))
        _validate_summary_openai_values(refreshed)
        return refreshed
    preferred_summary_openai = load_preferred_summary_openai(settings)
    if _summary_openai_has_provider(preferred_summary_openai):
        refreshed.update(_clean_summary_openai_values(preferred_summary_openai))
        _validate_summary_openai_values(refreshed)
    return refreshed


def _job_secret_values(values: dict[str, Any]) -> dict[str, Any]:
    return {
        key: value
        for key in SENSITIVE_JOB_KEYS
        if (value := _text_or_none(values.get(key)))
    }


def _diagnostic_vision_config(settings: Settings, form: Any, *, pure_legacy: bool = False):
    preferred_vision_openai = load_preferred_vision_openai(settings)
    selected_config_id = (
        _clean_form_value(form.get("vision_api_config_id"))
        or _text_or_none(preferred_vision_openai.get("vision_api_config_id"))
        or settings.vision_api_config_id
    )
    values = {
        "source": "__diagnostic__",
        "vision_api_config_id": selected_config_id,
        "vision_api_base": _clean_form_value(form.get("vision_api_base"))
        or preferred_vision_openai.get("vision_api_base"),
        "vision_api_path": _clean_form_value(form.get("vision_api_path"))
        or preferred_vision_openai.get("vision_api_path"),
        "vision_api_key": _clean_form_value(form.get("vision_api_key"))
        or preferred_vision_openai.get("vision_api_key"),
        "vision_model": _clean_form_value(form.get("vision_model"))
        or preferred_vision_openai.get("vision_model"),
        "vision_timeout": _clean_form_value(form.get("vision_timeout"))
        or preferred_vision_openai.get("vision_timeout"),
    }
    options = build_runtime_options(settings, values)
    if pure_legacy:
        # Explicit old-form diagnostics keep the legacy OpenAI-compatible path: the catalog
        # selection must never replace the form's own base/model/protocol/key.
        options.models_config_path = None
    return build_vision_request_config(options)


def _diagnostic_summary_config(settings: Settings, form: Any, *, pure_legacy: bool = False):
    preferred_summary_openai = load_preferred_summary_openai(settings)
    values = {"source": "__diagnostic__", **_diagnostic_summary_values(form, preferred_summary_openai, settings)}
    _validate_summary_openai_values(values)
    options = build_runtime_options(settings, values)
    if pure_legacy:
        # Explicit old-form diagnostics are pure legacy OpenAI-compatible configs; do not let a
        # catalog selection inject its base_url/model/protocol (F-A-16-LEGACY).
        options.models_config_path = None
    providers = build_summary_provider_configs(options)
    if providers:
        return providers[0]
    base_url = _text_or_none(values.get("summary_api_base"))
    model = _text_or_none(values.get("summary_model"))
    if not base_url or not model:
        return None
    return SimpleSummaryDiagnosticConfig(
        base_url=base_url,
        model=model,
        api_key=_text_or_none(values.get("summary_api_key")),
    )


def _diagnostic_summary_values(
    form: Any,
    preferred_summary_openai: dict[str, Any],
    settings: Settings,
) -> dict[str, Any]:
    form_values = {
        "summary_api_base": _clean_form_value(form.get("summary_api_base")),
        "summary_api_key": _clean_form_value(form.get("summary_api_key")),
        "summary_model": _clean_form_value(form.get("summary_model")),
    }
    selected_provider_id = _clean_form_value(form.get("summary_provider_id"))
    if _summary_openai_has_any_value(form_values) and _bool_value(form.get("summary_provider_changed")):
        return _merge_selected_summary_provider_secret(settings, selected_provider_id, form_values)
    if selected_provider_id:
        provider = _find_summary_provider(settings, selected_provider_id)
        if not provider:
            raise HTTPException(status_code=400, detail="summary provider not found")
        return _summary_values_from_provider(provider)
    if _summary_openai_has_any_value(form_values):
        return form_values
    if _summary_openai_has_provider(preferred_summary_openai):
        return _clean_summary_openai_values(preferred_summary_openai)
    return _default_summary_openai_values(settings)


_DIAGNOSTIC_IMAGE_DATA_URL = (
    "data:image/png;base64,"
    "iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAQAAAC1HAwCAAAAC0lEQVR42mP8/x8AAwMCAO+/p9sAAAAASUVORK5CYII="
)


def _diagnose_openai_chat(
    *,
    base_url: str,
    api_key: str | None,
    model: str,
    messages: list[dict[str, Any]],
    api_path: str | None = None,
    timeout: int = 20,
) -> dict[str, Any]:
    url = _join_openai_chat_url(base_url, api_path)
    headers = {"Content-Type": "application/json"}
    if api_key:
        headers["Authorization"] = f"Bearer {api_key}"
    started = time.perf_counter()
    try:
        response = _post_diagnostic_openai_chat(
            url=url,
            headers=headers,
            model=model,
            messages=messages,
            timeout=timeout,
            stream_response=True,
        )
        try:
            result, retry_non_stream = _diagnostic_result_from_response(
                response,
                elapsed_ms=round((time.perf_counter() - started) * 1000),
                allow_empty_stream_retry=True,
            )
        finally:
            _close_response(response)
        if not retry_non_stream:
            return result

        response = _post_diagnostic_openai_chat(
            url=url,
            headers=headers,
            model=model,
            messages=messages,
            timeout=timeout,
            stream_response=False,
        )
        try:
            result, _ = _diagnostic_result_from_response(
                response,
                elapsed_ms=round((time.perf_counter() - started) * 1000),
                allow_empty_stream_retry=False,
            )
            return result
        finally:
            _close_response(response)
    except requests.RequestException as exc:
        return {
            "ok": False,
            "status_code": None,
            "elapsed_ms": round((time.perf_counter() - started) * 1000),
            "message": str(exc),
        }


def _join_openai_chat_url(base_url: str, api_path: str | None = None) -> str:
    """Compose the OpenAI-compatible chat URL without duplicating shared path segments.

    Handles form defaults such as base ``http://host/v1`` + ``/v1/chat/completions`` and
    base ``http://host/v1/chat/completions`` + the same default path (previously produced
    ``/v1/v1/chat/completions`` or a doubled suffix in the legacy vision diagnostic).
    """
    path = (api_path or "").strip()
    if path.startswith("http://") or path.startswith("https://"):
        return path
    base = (base_url or "").rstrip("/")
    if not path:
        return chat_completions_url(base)
    path_clean = path.lstrip("/")
    if base.endswith("/" + path_clean):
        return chat_completions_url(base)
    base_path_only = base.split("://", 1)[-1]
    base_segments = base.split("/")
    path_segments = path_clean.split("/")
    overlap = 0
    for size in range(min(len(path_segments), len(base_segments) - 1), 0, -1):
        # Only overlap on the URL path portion (never swallow the scheme/host).
        tail = base_segments[-size:]
        if all("." not in seg or seg == path_segments[index] for index, seg in enumerate(tail)):
            if tail == path_segments[:size]:
                overlap = size
                break
    joined = base + ("/" + "/".join(path_segments[overlap:]) if overlap else "/" + path_clean)
    return chat_completions_url(joined)


def _post_diagnostic_openai_chat(
    *,
    url: str,
    headers: dict[str, str],
    model: str,
    messages: list[dict[str, Any]],
    timeout: int,
    stream_response: bool,
) -> requests.Response:
    payload: dict[str, Any] = {
        "model": model,
        "messages": messages,
        "temperature": 0,
        "max_tokens": 64,
    }
    if stream_response:
        payload["stream"] = True
    return requests.post(
        url,
        headers=headers,
        json=payload,
        timeout=max(1, int(timeout or 20)),
        stream=stream_response,
    )


def _diagnostic_result_from_response(
    response: requests.Response,
    *,
    elapsed_ms: int,
    allow_empty_stream_retry: bool,
) -> tuple[dict[str, Any], bool]:
    if response.status_code >= 400:
        return (
            {
                "ok": False,
                "status_code": response.status_code,
                "elapsed_ms": elapsed_ms,
                "message": _diagnostic_error_message(response),
            },
            False,
        )
    content, parse_error, parse_error_code = _diagnostic_response_content(response)
    if parse_error:
        if allow_empty_stream_retry and parse_error_code == "empty_streamed_response":
            return ({}, True)
        return (
            {
                "ok": False,
                "status_code": response.status_code,
                "elapsed_ms": elapsed_ms,
                "message": parse_error,
            },
            False,
        )
    if "ok" not in content.lower():
        return (
            {
                "ok": False,
                "status_code": response.status_code,
                "elapsed_ms": elapsed_ms,
                "message": f"模型有响应，但未返回 OK：{content[:200] or '空响应'}",
            },
            False,
        )
    return (
        {
            "ok": True,
            "status_code": response.status_code,
            "elapsed_ms": elapsed_ms,
            "message": content,
        },
        False,
    )


def _diagnostic_response_content(response: requests.Response) -> tuple[str, str | None, str | None]:
    try:
        content = chat_response_content(response)
    except ValueError as exc:
        detail = str(exc)
        if detail == "empty streamed response":
            return "", f"接口返回内容无法解析：{detail}", "empty_streamed_response"
        if detail != "non-JSON response":
            return "", f"接口返回内容无法解析：{detail}", None
        text = response.text.strip()
        return "", f"接口返回的不是有效 JSON：{text[:200] if text else '空响应'}", None
    text = content.strip()
    if not text:
        return "", "模型返回了空内容，无法确认 key/model 可用", None
    return text[:200], None, None


def _diagnostic_error_message(response: requests.Response) -> str:
    try:
        payload = response.json()
    except ValueError:
        text = response.text.strip()
        return text[:300] if text else f"HTTP {response.status_code}"
    error = payload.get("error") if isinstance(payload, dict) else None
    if isinstance(error, dict):
        message = _text_or_none(error.get("message"))
        if message:
            return message[:300]
    return str(payload)[:300]


def _close_response(response: requests.Response) -> None:
    close = getattr(response, "close", None)
    if callable(close):
        close()


def _diagnostic_timeout(value: Any) -> int:
    try:
        return max(1, min(60, int(value or 20)))
    except (TypeError, ValueError):
        return 20


def _render_index() -> str:
    return """<!doctype html>
<html lang="zh-CN">
<head>
  <meta charset="utf-8">
  <meta name="viewport" content="width=device-width, initial-scale=1">
  <title>Vivid Web UI</title>
  <style>
    :root { color-scheme: dark; --bg:#101214; --panel:#181b20; --panel-soft:#20242b; --field:#0f1115; --muted:#9ca3af; --line:#30363d; --text:#edf2f7; --accent:#2dd4bf; --accent-strong:#14b8a6; --ok:#22c55e; --warn:#f59e0b; --bad:#ef4444; }
    * { box-sizing:border-box; }
    body { margin:0; font-family:"Segoe UI",system-ui,sans-serif; background:var(--bg); color:var(--text); }
    .page { padding:20px; display:grid; grid-template-columns:minmax(380px,480px) minmax(0,1fr); gap:16px; min-height:100vh; }
    .panel { background:var(--panel); border:1px solid var(--line); border-radius:12px; padding:16px; overflow:auto; }
    .side-stack { display:grid; gap:16px; min-width:0; align-content:start; }
    .compose-panel { position:sticky; top:20px; max-height:calc(100vh - 40px); }
    h1,h2,h3 { margin:0 0 12px; }
    h1 { font-size:26px; line-height:1.15; }
    h2 { font-size:18px; }
    h3 { font-size:15px; }
    .muted { color:var(--muted); font-size:13px; }
    form { display:grid; gap:12px; }
    label { display:grid; gap:6px; font-size:13px; }
    input,select,textarea,button { width:100%; border-radius:8px; border:1px solid var(--line); background:var(--field); color:var(--text); padding:10px 12px; }
    textarea { min-height:92px; resize:vertical; }
    button { cursor:pointer; background:var(--accent-strong); border:none; font-weight:650; }
    button.secondary { background:#2b3139; }
    button:hover { filter:brightness(1.06); }
    .intro { display:grid; gap:6px; margin-bottom:16px; }
    .primary-flow { display:grid; gap:14px; }
    .section-heading { display:grid; gap:4px; }
    .section-heading h2 { margin-bottom:0; }
    .grid2 { display:grid; grid-template-columns:1fr 1fr; gap:10px; }
    .grid3 { display:grid; grid-template-columns:repeat(3,1fr); gap:10px; }
    .dropzone { border:1px dashed #6b7280; border-radius:10px; padding:14px; text-align:center; background:#12161c; }
    .dropzone.dragover { border-color:var(--accent); background:#10201f; }
    .source-grid { display:grid; grid-template-columns:1fr; gap:10px; }
    .quick-actions { display:grid; grid-template-columns:1fr 1fr; gap:10px; align-items:end; }
    .action-buttons { display:grid; grid-template-columns:1fr 1fr; gap:8px; }
    .diagnostic-message { min-height:18px; }
    .submit-row { display:grid; grid-template-columns:2fr 1fr; gap:10px; }
    .accordion-stack { display:grid; gap:8px; margin-top:2px; }
    details.accordion { border:1px solid var(--line); border-radius:10px; background:#14171c; }
    details.accordion[open] { background:#161a20; }
    details.accordion > summary { display:flex; justify-content:space-between; align-items:center; gap:10px; cursor:pointer; padding:12px; list-style:none; }
    details.accordion > summary::-webkit-details-marker { display:none; }
    details.accordion > summary::after { content:"展开"; color:var(--muted); font-size:12px; }
    details.accordion[open] > summary::after { content:"收起"; }
    .summary-title { display:grid; gap:2px; }
    .summary-title strong { font-size:13px; }
    .summary-title span { color:var(--muted); font-size:12px; }
    .accordion-body { display:grid; gap:12px; padding:0 12px 12px; }
    .compact-note { border:1px solid var(--line); border-radius:8px; padding:10px; background:#111419; }
    .row { display:flex; align-items:center; justify-content:space-between; gap:8px; }
    .status { display:inline-flex; border-radius:999px; padding:4px 10px; font-size:12px; font-weight:700; }
    .status.queued { background:rgba(245,158,11,.15); color:var(--warn); }
    .status.running { background:rgba(56,189,248,.15); color:var(--accent); }
    .status.completed { background:rgba(34,197,94,.15); color:var(--ok); }
    .status.failed { background:rgba(239,68,68,.15); color:var(--bad); }
    .status.cancelled { background:rgba(148,163,184,.15); color:var(--muted); }
    .list { display:grid; gap:10px; }
    .job-card { border:1px solid var(--line); border-radius:8px; padding:12px; background:#13171d; cursor:pointer; min-width:0; }
    .job-card.active { border-color:var(--accent); }
    .job-card.disabled { opacity:.7; }
    .job-card > .row { min-width:0; }
    .job-card .status { flex-shrink:0; }
    .job-actions { display:flex; flex-wrap:wrap; gap:8px; margin-top:8px; }
    .job-actions button { width:auto; padding:6px 10px; font-size:12px; }
    .job-title-row { justify-content:flex-start; gap:10px; min-width:0; flex:1; }
    .job-title { display:block; min-width:0; flex:1; overflow:hidden; text-overflow:ellipsis; white-space:nowrap; }
    .truncate { overflow:hidden; text-overflow:ellipsis; white-space:nowrap; }
    .pre { white-space:pre-wrap; word-break:break-word; border:1px solid var(--line); border-radius:8px; padding:12px; background:#111419; }
    .links { display:flex; flex-wrap:wrap; gap:8px; }
    .links a { color:var(--accent); text-decoration:none; }
    .hint { font-size:12px; color:var(--muted); }
    .toolbar { display:flex; flex-wrap:wrap; gap:8px; align-items:center; margin:10px 0; }
    .toolbar button { width:auto; padding:8px 12px; }
    .history-controls { display:grid; grid-template-columns:minmax(0,1fr) auto; gap:8px; margin-bottom:10px; align-items:end; }
    .history-controls label { min-width:120px; }
    .pagination { display:flex; flex-wrap:wrap; gap:8px; align-items:center; justify-content:space-between; margin-top:10px; }
    .pagination .page-actions { display:flex; gap:8px; align-items:center; }
    .pagination button { width:auto; padding:8px 12px; }
    .check { width:auto; margin:0; }
    .auth-panel { border:1px solid var(--line); border-radius:10px; padding:12px; background:#111419; display:grid; gap:10px; }
    .auth-actions { display:grid; grid-template-columns:1fr 1fr; gap:8px; }
    .qrcode { width:100%; min-height:160px; display:grid; place-items:center; border:1px solid var(--line); border-radius:8px; background:#fff; color:#0f172a; overflow:hidden; }
    .qrcode svg { width:150px; height:150px; }
    .stats { display:grid; grid-template-columns:repeat(5,minmax(0,1fr)); gap:8px; margin-bottom:12px; }
    .stat { border:1px solid var(--line); border-radius:8px; padding:10px; background:#13171d; }
    .stat strong { display:block; font-size:18px; }
    .progress { width:100%; height:10px; background:#111419; border:1px solid var(--line); border-radius:999px; overflow:hidden; }
    .progress > span { display:block; height:100%; background:linear-gradient(90deg,var(--accent),var(--ok)); }
    .events { display:grid; gap:8px; max-height:240px; overflow:auto; }
    .event { border:1px solid var(--line); border-radius:8px; padding:10px; background:#13171d; }
    .event .row { align-items:flex-start; }
    @media (max-width: 1180px) {
      .page { grid-template-columns:1fr; }
      .compose-panel { position:static; max-height:none; }
    }
    @media (max-width: 680px) {
      .page { padding:12px; }
      .grid2,.grid3,.quick-actions,.action-buttons,.submit-row,.auth-actions,.history-controls { grid-template-columns:1fr; }
      .stats { grid-template-columns:repeat(2,minmax(0,1fr)); }
    }
  </style>
</head>
<body>
  <div class="page">
    <section class="panel compose-panel">
      <div class="intro">
        <h1>Vivid Web UI</h1>
        <p class="muted">放入视频链接或本地文件，确认处理方式后提交任务。</p>
      </div>
      <form id="quickread-form">
        <div class="primary-flow">
          <div class="section-heading">
            <h2>1. 来源</h2>
            <div class="muted">粘贴单个链接、批量链接，或选择本地视频/音频文件。</div>
          </div>
          <div class="source-grid">
            <label>视频链接
              <input name="source_url" placeholder="https://..." />
            </label>
            <label>批量 URL
              <textarea name="source_urls" placeholder="每行一个链接。批量模式下，同一套配置会应用到所有任务。"></textarea>
            </label>
            <div id="dropzone" class="dropzone">
              <div>拖入本地视频/音频文件，或点击选择</div>
              <div id="file-name" class="hint">未选择文件</div>
              <input id="media-file" name="media_file" type="file" accept="video/*,audio/*" style="margin-top:10px;" />
            </div>
          </div>

          <div class="section-heading">
            <h2>2. 处理方式</h2>
            <div class="muted">默认自动选择下载、转录或 OCR 路径；需要字幕识别时再切到 OCR。</div>
          </div>
          <div class="grid2">
            <label>采集策略<select name="acquisition_mode"></select></label>
            <label>输出格式<select name="output_format"></select></label>
          </div>

          <div class="section-heading">
            <h2>3. 输出</h2>
            <div class="muted">结果会写入输出目录，并出现在右侧任务详情和历史中。</div>
          </div>
          <div class="quick-actions">
            <label>输出目录
              <input name="data_dir" placeholder="./data" />
            </label>
            <button id="save-output-dir-btn" class="secondary" type="button">设为默认目录</button>
          </div>

          <div class="submit-row">
            <button type="submit">提交任务</button>
            <button id="refresh-btn" class="secondary" type="button">刷新历史</button>
          </div>
        </div>

        <div class="accordion-stack">
          <details class="accordion">
            <summary>
              <span class="summary-title">
                <strong>基础设置</strong>
                <span>项目命名、平台、语言和中间文件</span>
              </span>
            </summary>
            <div class="accordion-body">
              <div class="grid2">
                <label>项目名<input name="project_name" placeholder="可选" /></label>
                <label>平台<select name="platform"></select></label>
              </div>
              <div class="grid2">
                <label>语言<input name="language" placeholder="zh" /></label>
                <label>保留中间文件<select name="keep_files"><option value="true">保留</option><option value="false">清理</option></select></label>
              </div>
            </div>
          </details>

          <details class="accordion">
            <summary>
              <span class="summary-title">
                <strong>转录设置</strong>
                <span>Whisper 模型、预设和后端</span>
              </span>
            </summary>
            <div class="accordion-body">
              <div class="grid2">
                <label>Whisper 模型<select name="whisper_model"></select></label>
                <label>转录预设<select name="transcription_preset_id"></select></label>
              </div>
              <div id="whisper-model-info" class="compact-note hint"></div>
              <label>转录后端<select name="transcription_backend"></select></label>
            </div>
          </details>

          <details class="accordion">
            <summary>
              <span class="summary-title">
                <strong>OCR 设置</strong>
                <span>画面字幕识别和 OpenAI 兼容接口</span>
              </span>
            </summary>
            <div class="accordion-body">
              <div class="grid2">
                <label>OCR 后端<select name="vision_backend"></select></label>
                <label>OCR 配置<select name="vision_api_config_id"></select></label>
              </div>
              <div class="grid2">
                <label>OCR Prompt<select name="vision_prompt_id"></select></label>
                <label>OCR 模型
                  <input name="vision_model" placeholder="Qwen/Qwen2.5-VL-7B-Instruct" />
                </label>
              </div>
              <div class="grid2">
                <label>OCR API Base
                  <input name="vision_api_base" placeholder="https://api.example.com" />
                </label>
                <label>OCR API Path
                  <input name="vision_api_path" placeholder="/v1/chat/completions" />
                </label>
              </div>
              <label>OCR API Key
                <input name="vision_api_key" placeholder="sk-..." />
              </label>
              <label>OCR Prompt
                <textarea name="vision_prompt" placeholder="只返回画面中的可读字幕文本。"></textarea>
              </label>
              <label>OCR System Prompt
                <textarea name="vision_system_prompt" placeholder="可选"></textarea>
              </label>
              <div class="quick-actions">
                <div class="hint">OCR API 按 OpenAI 兼容格式配置：base + path + api_key + model。</div>
                <div class="action-buttons">
                  <button id="test-vision-openai-btn" class="secondary" type="button">检测 OCR API</button>
                  <button id="save-vision-openai-btn" class="secondary" type="button">设为默认 OCR API</button>
                </div>
              </div>
              <div id="vision-openai-diagnostic" class="hint diagnostic-message"></div>
            </div>
          </details>

          <details class="accordion">
            <summary>
              <span class="summary-title">
                <strong>总结/矫正 AI</strong>
                <span>总结和逐字稿矫正共用的 OpenAI 兼容接口</span>
              </span>
            </summary>
            <div class="accordion-body">
              <input type="hidden" name="summary_provider_id" value="" />
              <input type="hidden" name="summary_provider_name" value="" />
              <label>Provider
                <select id="summary-provider-select"></select>
              </label>
              <label>Provider 名称
                <input name="summary_provider_label" placeholder="SiliconFlow / OpenAI / 本地模型" />
              </label>
              <label>API Base
                <input type="hidden" name="summary_provider_changed" value="" />
                <input name="summary_api_base" placeholder="https://api.example.com/v1/chat/completions" />
              </label>
              <div class="grid2">
                <label>API Key
                  <input name="summary_api_key" placeholder="sk-..." />
                </label>
                <label>模型
                  <input name="summary_model" placeholder="deepseek-ai/DeepSeek-V4-Flash" />
                </label>
              </div>
              <div class="quick-actions">
                <div class="hint">这组配置同时用于总结 AI 和矫正 AI，会优先于默认 SiliconFlow 配置。</div>
                <div class="action-buttons">
                  <button id="test-summary-openai-btn" class="secondary" type="button">检测总结/矫正 AI</button>
                  <button id="save-summary-provider-btn" class="secondary" type="button">保存 Provider</button>
                  <button id="select-summary-provider-btn" class="secondary" type="button">设为当前 Provider</button>
                </div>
              </div>
              <div id="summary-openai-diagnostic" class="hint diagnostic-message"></div>
            </div>
          </details>

          <details class="accordion">
            <summary>
              <span class="summary-title">
                <strong>Bilibili 登录</strong>
                <span>扫码、Cookie 和 SESSDATA</span>
              </span>
            </summary>
            <div class="accordion-body">
              <label>Bilibili Cookie
                <textarea name="bili_cookie" rows="3" placeholder="SESSDATA=...; bili_jct=..."></textarea>
              </label>
              <label>兼容 SESSDATA（可选）
                <input name="sessdata" placeholder="只填 SESSDATA 值；完整 Cookie 优先" />
              </label>
              <div class="auth-panel">
                <div class="row">
                  <strong>扫码登录 Bilibili</strong>
                  <span id="bili-auth-status" class="status queued">未检测</span>
                </div>
                <div id="bili-qrcode" class="qrcode"><span class="muted">生成后用 Bilibili App 扫码</span></div>
                <div class="auth-actions">
                  <button id="bili-qrcode-btn" class="secondary" type="button">生成二维码</button>
                  <button id="bili-status-btn" class="secondary" type="button">校验登录态</button>
                  <button id="bili-logout-btn" class="secondary" type="button">注销清除</button>
                  <button id="bili-clear-qr-btn" class="secondary" type="button">清空二维码</button>
                </div>
                <div id="bili-auth-message" class="hint"></div>
              </div>
            </div>
          </details>

          <details class="accordion">
            <summary>
              <span class="summary-title">
                <strong>高级参数</strong>
                <span>超时、采样间隔和 OCR 字幕最小时长</span>
              </span>
            </summary>
            <div class="accordion-body">
              <div class="grid2">
                <label>转录超时（秒）<input name="transcribe_timeout" type="number" min="1" /></label>
                <label>OCR 超时（秒）<input name="ocr_timeout" type="number" min="1" /></label>
              </div>
              <div class="grid2">
                <label>Vision 超时（秒）<input name="vision_timeout" type="number" min="1" /></label>
                <label>采样间隔（毫秒）<input name="vision_sample_ms" type="number" min="1" /></label>
              </div>
              <label>最小时长（毫秒）<input name="vision_min_duration_ms" type="number" min="1" /></label>
            </div>
          </details>
        </div>
      </form>
      <p id="form-message" class="hint"></p>
    </section>
    <div class="side-stack">
      <section class="panel">
        <div class="row">
          <h2>任务详情</h2>
          <span id="job-status" class="status queued">未选择</span>
        </div>
        <div id="job-progress" class="progress" style="margin:12px 0;"><span style="width:0%"></span></div>
        <div id="job-detail" class="list">
          <div class="muted">提交后这里会显示状态、摘要、逐字稿和产物下载。</div>
        </div>
        <details class="accordion" style="margin-top:14px;">
          <summary>
            <span class="summary-title">
              <strong>任务日志</strong>
              <span>下载、转录、OCR、总结等事件</span>
            </span>
          </summary>
          <div class="accordion-body">
            <div id="job-events" class="events">
              <div class="muted">任务开始后会持续追加事件。</div>
            </div>
          </div>
        </details>
      </section>
      <section class="panel history">
        <div class="row">
          <h2>历史任务</h2>
          <span id="history-count" class="muted">0 条</span>
        </div>
        <div id="history-stats" class="stats"></div>
        <div class="history-controls">
          <input id="history-filter" placeholder="按标题、来源、状态、任务 ID 搜索" />
          <label>每页
            <select id="history-page-size">
              <option value="10">10 条</option>
              <option value="20">20 条</option>
              <option value="50">50 条</option>
              <option value="100">100 条</option>
            </select>
          </label>
        </div>
        <div class="toolbar">
          <span id="selection-count" class="hint">已选 0 条</span>
          <button id="select-visible-btn" class="secondary" type="button">选中当前筛选</button>
          <button id="clear-selection-btn" class="secondary" type="button">清空选择</button>
          <button id="export-selected-btn" class="secondary" type="button">导出选中任务</button>
        </div>
        <div id="job-history" class="list"></div>
        <div class="pagination">
          <span id="history-page-info" class="hint">第 1 / 1 页</span>
          <div class="page-actions">
            <button id="history-prev-page" class="secondary" type="button">上一页</button>
            <button id="history-next-page" class="secondary" type="button">下一页</button>
          </div>
        </div>
      </section>
    </div>
  </div>
  <script>
    const state = { bootstrap: null, activeJobId: null, pollTimer: null, eventSource: null, file: null, jobs: [], selectedJobIds: new Set(), history: { page: 1, pageSize: 10, query: "", total: 0, totalPages: 1 }, historySearchTimer: null, biliQrCodeKey: null, biliAuthTimer: null };
    const storageKey = "vivid-web-ui-form";
    const storageIgnoredFields = new Set([
      "bili_cookie",
      "sessdata",
      "summary_provider_changed",
      "summary_provider_id",
      "summary_provider_name",
      "summary_provider_label",
      "summary_api_base",
      "summary_api_key",
      "summary_model",
      "vision_api_base",
      "vision_api_path",
      "vision_api_key",
      "vision_model",
    ]);
    document.addEventListener("DOMContentLoaded", async () => {
      bindDropzone();
      bindProviderDirtyFields();
      document.getElementById("quickread-form").addEventListener("submit", submitJob);
      document.getElementById("refresh-btn").addEventListener("click", refreshHistory);
      document.getElementById("save-output-dir-btn").addEventListener("click", saveDefaultOutputDir);
      document.getElementById("save-vision-openai-btn").addEventListener("click", saveDefaultVisionOpenAi);
      document.getElementById("test-vision-openai-btn").addEventListener("click", testVisionOpenAi);
      document.getElementById("save-summary-provider-btn").addEventListener("click", saveSummaryProvider);
      document.getElementById("select-summary-provider-btn").addEventListener("click", selectSummaryProvider);
      document.getElementById("test-summary-openai-btn").addEventListener("click", testSummaryOpenAi);
      document.getElementById("media-file").addEventListener("change", onFilePicked);
      document.getElementById("history-filter").addEventListener("input", onHistorySearchInput);
      document.getElementById("history-page-size").addEventListener("change", onHistoryPageSizeChange);
      document.getElementById("history-prev-page").addEventListener("click", () => changeHistoryPage(-1));
      document.getElementById("history-next-page").addEventListener("click", () => changeHistoryPage(1));
      document.getElementById("select-visible-btn").addEventListener("click", selectVisibleJobs);
      document.getElementById("clear-selection-btn").addEventListener("click", clearSelectedJobs);
      document.getElementById("export-selected-btn").addEventListener("click", exportSelectedJobs);
      document.getElementById("bili-qrcode-btn").addEventListener("click", createBiliQrCode);
      document.getElementById("bili-status-btn").addEventListener("click", refreshBiliAuthStatus);
      document.getElementById("bili-logout-btn").addEventListener("click", logoutBiliAuth);
      document.getElementById("bili-clear-qr-btn").addEventListener("click", clearBiliQrCode);
      await loadBootstrap();
      restoreForm();
      await refreshBiliAuthStatus();
    });

    async function loadBootstrap() {
      const response = await fetch("/api/bootstrap");
      const payload = await response.json();
      state.bootstrap = payload;
      fillSelect("platform", payload.options.platforms);
      fillSelect("whisper_model", payload.options.whisper_models);
      fillSelect("output_format", payload.options.output_formats);
      fillSelect("acquisition_mode", payload.options.acquisition_modes);
      fillSelect("transcription_backend", payload.options.transcription_backends);
      fillSelect("vision_backend", payload.options.vision_backends);
      fillSelectFromItems("transcription_preset_id", payload.options.transcription_presets.items, payload.options.transcription_presets.selected_id);
      fillSelectFromItems("vision_api_config_id", payload.options.vision_api_configs.items, payload.options.vision_api_configs.selected_id);
      fillSelectFromItems("vision_prompt_id", payload.options.vision_prompts, payload.defaults.vision_prompt_id);
      renderSummaryProviders(payload.options.summary_providers || { items: [], selected_id: null });
      applyDefaults(payload.defaults);
      applySelectedSummaryProvider(payload.options.summary_providers || { items: [], selected_id: null });
      renderStats(payload.stats || {});
      state.jobs = payload.jobs || [];
      applyHistoryPagination(payload.pagination || {});
      pruneSelectedJobs();
      renderHistory(state.jobs);
      
      // 初始化Whisper模型信息展示
      setupWhisperModelInfo(payload.options.whisper_model_info);
    }
    
    function setupWhisperModelInfo(modelInfo) {
      const select = document.querySelector('[name="whisper_model"]');
      const infoDiv = document.getElementById('whisper-model-info');
      
      function updateInfo() {
        const model = select.value;
        const info = modelInfo[model];
        if (info) {
          infoDiv.innerHTML = `
            <strong>${model}</strong> 模型: ${info.size} | ${info.speed} | 准确度: ${info.accuracy} | 适用: ${info.best_for}
            <br><span style="color: #2dd4bf;">首次使用会自动下载模型文件，请确保网络畅通</span>
          `;
        }
      }
      
      select.addEventListener('change', updateInfo);
      updateInfo(); // 初始显示
    }

    function bindProviderDirtyFields() {
      for (const name of ["summary_provider_label", "summary_api_base", "summary_api_key", "summary_model"]) {
        const field = document.querySelector(`[name="${name}"]`);
        if (!field) continue;
        field.addEventListener("input", () => markSummaryProviderChanged());
        field.addEventListener("change", () => markSummaryProviderChanged());
      }
      const select = document.getElementById("summary-provider-select");
      if (select) {
        select.addEventListener("change", () => applySummaryProviderSelection(select.value));
      }
    }

    function markSummaryProviderChanged() {
      const field = document.querySelector('[name="summary_provider_changed"]');
      if (field) field.value = "true";
    }

    function fillSelect(name, items) {
      const select = document.querySelector(`[name="${name}"]`);
      select.innerHTML = "";
      for (const item of items) {
        const option = document.createElement("option");
        option.value = item;
        option.textContent = item || "自动";
        select.appendChild(option);
      }
    }

    function fillSelectFromItems(name, items, selectedId) {
      const select = document.querySelector(`[name="${name}"]`);
      select.innerHTML = '<option value="">自动</option>';
      for (const item of items || []) {
        const option = document.createElement("option");
        option.value = item.id;
        option.textContent = item.name || item.id;
        if (selectedId && item.id === selectedId) option.selected = true;
        select.appendChild(option);
      }
    }

    function renderSummaryProviders(payload) {
      const select = document.getElementById("summary-provider-select");
      if (!select) return;
      select.innerHTML = '<option value="">手动填写</option>';
      for (const item of payload.items || []) {
        const option = document.createElement("option");
        option.value = item.id;
        option.textContent = `${item.name || item.id}${item.has_api_key ? "" : "（未填 key）"}`;
        if (payload.selected_id && item.id === payload.selected_id) option.selected = true;
        select.appendChild(option);
      }
    }

    function applySelectedSummaryProvider(payload) {
      if (payload && payload.selected_id) applySummaryProviderSelection(payload.selected_id);
    }

    function applySummaryProviderSelection(providerId) {
      const providers = ((state.bootstrap || {}).options || {}).summary_providers || { items: [] };
      const provider = (providers.items || []).find((item) => item.id === providerId);
      const idField = document.querySelector('[name="summary_provider_id"]');
      const nameField = document.querySelector('[name="summary_provider_name"]');
      if (!provider) {
        if (idField) idField.value = "";
        if (nameField) nameField.value = "";
        return;
      }
      if (idField) idField.value = provider.id || "";
      if (nameField) nameField.value = provider.name || "";
      const label = document.querySelector('[name="summary_provider_label"]');
      const base = document.querySelector('[name="summary_api_base"]');
      const model = document.querySelector('[name="summary_model"]');
      if (label) label.value = provider.name || "";
      if (base) base.value = provider.base_url || "";
      if (model) model.value = provider.model || "";
      const changedField = document.querySelector('[name="summary_provider_changed"]');
      if (changedField) changedField.value = "";
    }

    function applyDefaults(defaults) {
      for (const [key, value] of Object.entries(defaults)) {
        const field = document.querySelector(`[name="${key}"]`);
        if (!field || value === null || value === undefined) continue;
        field.value = String(value);
      }
      // API keys are never sent to the browser (SEC-04); only whether one is stored.
      const visionKey = document.querySelector('[name="vision_api_key"]');
      if (visionKey) visionKey.placeholder = defaults.has_vision_api_key ? "已保存（留空沿用已存密钥）" : "sk-...";
      const summaryKey = document.querySelector('[name="summary_api_key"]');
      if (summaryKey) summaryKey.placeholder = defaults.has_summary_api_key ? "已保存（留空沿用已存密钥）" : "sk-...";
    }

    function bindDropzone() {
      const dropzone = document.getElementById("dropzone");
      const input = document.getElementById("media-file");
      ["dragenter", "dragover"].forEach((eventName) => {
        dropzone.addEventListener(eventName, (event) => {
          event.preventDefault();
          dropzone.classList.add("dragover");
        });
      });
      ["dragleave", "drop"].forEach((eventName) => {
        dropzone.addEventListener(eventName, (event) => {
          event.preventDefault();
          dropzone.classList.remove("dragover");
        });
      });
      dropzone.addEventListener("drop", (event) => {
        const file = event.dataTransfer.files[0];
        if (!file) return;
        const dt = new DataTransfer();
        dt.items.add(file);
        input.files = dt.files;
        state.file = file;
        renderPickedFile();
      });
    }

    function onFilePicked(event) {
      state.file = event.target.files[0] || null;
      renderPickedFile();
    }

    function renderPickedFile() {
      document.getElementById("file-name").textContent = state.file ? state.file.name : "未选择文件";
    }

    async function submitJob(event) {
      event.preventDefault();
      setFormMessage("提交中...");
      const form = document.getElementById("quickread-form");
      const formData = new FormData(form);
      const sources = collectSourceInputs(formData);
      if (state.file && sources.length) {
        setFormMessage("本地文件不能和链接批量一起提交。", true);
        return;
      }
      if (!state.file && !sources.length) {
        setFormMessage("需要填写视频链接或选择本地文件。", true);
        return;
      }
      persistForm();
      const response = await fetch("/api/jobs", { method: "POST", body: formData });
      const payload = await response.json();
      if (!response.ok || !payload.ok) {
        setFormMessage(payload.detail || payload.error || "提交失败", true);
        return;
      }
      const createdJobs = payload.jobs || (payload.job ? [payload.job] : []);
      if (!createdJobs.length) {
        setFormMessage("服务端未返回任务。", true);
        return;
      }
      state.activeJobId = createdJobs[0].job_id;
      if (createdJobs.length > 1) {
        setFormMessage(`批量任务已提交：${createdJobs.length} 条`);
      } else {
        setFormMessage(`任务已提交：${createdJobs[0].job_id}`);
      }
      await loadJob(createdJobs[0].job_id, true);
      await refreshHistory();
    }

    async function refreshHistory() {
      const params = new URLSearchParams({
        page: String(state.history.page || 1),
        page_size: String(state.history.pageSize || 10),
      });
      const query = String(state.history.query || "").trim();
      if (query) params.set("q", query);
      const response = await fetch(`/api/jobs?${params.toString()}`);
      const payload = await response.json();
      renderStats(payload.stats || buildStats(payload.jobs || []));
      state.jobs = payload.jobs || [];
      applyHistoryPagination(payload.pagination || {});
      pruneSelectedJobs();
      renderHistory(state.jobs);
    }

    function renderStats(stats) {
      const container = document.getElementById("history-stats");
      const ordered = [
        ["queued", "排队"],
        ["running", "运行"],
        ["completed", "完成"],
        ["failed", "失败"],
        ["cancelled", "取消"],
      ];
      container.innerHTML = ordered.map(([key, label]) => `
        <div class="stat">
          <div class="hint">${label}</div>
          <strong>${Number(stats[key] || 0)}</strong>
        </div>
      `).join("");
    }

    function buildStats(jobs) {
      const stats = { queued: 0, running: 0, completed: 0, failed: 0, cancelled: 0 };
      for (const job of jobs) {
        if (stats[job.status] !== undefined) stats[job.status] += 1;
      }
      return stats;
    }

    function applyHistoryPagination(pagination) {
      state.history.page = Number(pagination.page || state.history.page || 1);
      state.history.pageSize = Number(pagination.page_size || state.history.pageSize || 10);
      state.history.total = Number(pagination.total || 0);
      state.history.totalPages = Math.max(1, Number(pagination.total_pages || 1));
      state.history.query = String(pagination.query ?? state.history.query ?? "");
      const pageSize = document.getElementById("history-page-size");
      if (pageSize) pageSize.value = String(state.history.pageSize);
    }

    function renderHistoryPagination() {
      const page = Math.max(1, Number(state.history.page || 1));
      const totalPages = Math.max(1, Number(state.history.totalPages || 1));
      const total = Number(state.history.total || 0);
      const pageSize = Math.max(1, Number(state.history.pageSize || 10));
      const start = total ? ((page - 1) * pageSize) + 1 : 0;
      const end = Math.min(total, page * pageSize);
      const info = document.getElementById("history-page-info");
      if (info) info.textContent = total ? `第 ${page} / ${totalPages} 页 · ${start}-${end} / ${total}` : "第 1 / 1 页 · 0 条";
      const prev = document.getElementById("history-prev-page");
      const next = document.getElementById("history-next-page");
      if (prev) prev.disabled = page <= 1;
      if (next) next.disabled = page >= totalPages;
    }

    function onHistorySearchInput(event) {
      state.history.query = String(event.target.value || "").trim();
      state.history.page = 1;
      window.clearTimeout(state.historySearchTimer);
      state.historySearchTimer = window.setTimeout(() => refreshHistory(), 250);
    }

    function onHistoryPageSizeChange(event) {
      state.history.pageSize = Number(event.target.value || 10);
      state.history.page = 1;
      refreshHistory();
    }

    function changeHistoryPage(delta) {
      const totalPages = Math.max(1, Number(state.history.totalPages || 1));
      const nextPage = Math.min(totalPages, Math.max(1, Number(state.history.page || 1) + delta));
      if (nextPage === state.history.page) return;
      state.history.page = nextPage;
      refreshHistory();
    }

    function renderHistory(jobs) {
      const container = document.getElementById("job-history");
      const count = document.getElementById("history-count");
      const visibleJobs = Array.isArray(jobs) ? jobs : [];
      count.textContent = `${Number(state.history.total || visibleJobs.length)} 条`;
      updateSelectionCount(visibleJobs);
      renderHistoryPagination();
      container.innerHTML = "";
      if (!visibleJobs.length) {
        container.innerHTML = '<div class="muted">暂无历史任务。</div>';
        return;
      }
      for (const job of visibleJobs) {
        const exportable = isJobExportable(job);
        const checked = state.selectedJobIds.has(job.job_id);
        const item = document.createElement("div");
        item.className = `job-card ${state.activeJobId === job.job_id ? "active" : ""} ${exportable ? "" : "disabled"}`;
        item.innerHTML = `
          <div class="row">
            <div class="row job-title-row">
              <input class="check" type="checkbox" ${checked ? "checked" : ""} ${exportable ? "" : "disabled"} />
              <strong class="job-title">${escapeHtml(job.title || job.project_name || job.job_id)}</strong>
            </div>
            <span class="status ${job.status}">${escapeHtml(job.status)}</span>
          </div>
          <div class="hint">进度：${Number(job.progress || 0)}%${job.queue_position ? ` · 队列第 ${job.queue_position} 位` : ""}</div>
          <div class="hint truncate">${escapeHtml(job.source || "")}</div>
          <div class="hint">${escapeHtml(job.updated_at || "")}</div>
          <div class="job-actions">
            ${job.can_retry ? `<button type="button" class="secondary" data-job-action="retry">重跑</button>` : ""}
            ${job.status !== "running" ? `<button type="button" class="secondary" data-job-action="delete">删除数据</button>` : ""}
          </div>
        `;
        const checkbox = item.querySelector('input[type="checkbox"]');
        checkbox.addEventListener("click", (event) => event.stopPropagation());
        checkbox.addEventListener("change", (event) => {
          toggleSelectedJob(job.job_id, event.target.checked);
        });
        item.querySelectorAll("[data-job-action]").forEach((button) => {
          button.addEventListener("click", (event) => {
            event.stopPropagation();
            event.preventDefault();
            const action = button.dataset.jobAction;
            if (action === "retry") retryJob(job.job_id, collectRetryOverrides());
            else if (action === "delete") deleteJob(job.job_id);
          });
        });
        item.addEventListener("click", () => loadJob(job.job_id, true));
        container.appendChild(item);
      }
    }

    async function loadJob(jobId, autoPoll = false) {
      state.activeJobId = jobId;
      const response = await fetch(`/api/jobs/${jobId}`);
      const payload = await response.json();
      if (!payload.ok) return;
      renderJob(payload.job);
      await refreshHistory();
      subscribeJob(jobId, payload.job, autoPoll);
    }

    function renderJob(job) {
      const statusNode = document.getElementById("job-status");
      statusNode.className = `status ${job.status}`;
      statusNode.textContent = job.status;
      document.querySelector("#job-progress > span").style.width = `${Number(job.progress || 0)}%`;
      const container = document.getElementById("job-detail");
      const lines = [];
      lines.push(`<div class="hint">任务 ID：${escapeHtml(job.job_id)}</div>`);
      lines.push(`<div class="hint">来源：${escapeHtml(job.source || "")}</div>`);
      lines.push(`<div class="hint">阶段：${escapeHtml(job.stage || "")}</div>`);
      lines.push(`<div class="hint">进度：${Number(job.progress || 0)}%${job.queue_position ? ` · 队列第 ${job.queue_position} 位` : ""}</div>`);
      lines.push(`<div class="hint">状态说明：${escapeHtml(job.message || "")}</div>`);
      lines.push(`<div class="links">
        ${job.can_retry ? `<a href="#" data-job-action="retry" data-job-id="${escapeAttr(job.job_id)}">重试</a>` : ""}
        ${job.can_cancel ? `<a href="#" data-job-action="cancel" data-job-id="${escapeAttr(job.job_id)}">终止任务</a>` : ""}
        <a href="#" data-job-action="delete" data-job-id="${escapeAttr(job.job_id)}">删除历史和数据</a>
      </div>`);
      if (job.can_continue && (job.available_resume_stages || []).length) {
        const options = (job.available_resume_stages || [])
          .map((stage) => `<option value="${escapeAttr(stage)}" ${job.suggested_resume_stage === stage ? "selected" : ""}>${escapeHtml(stage)}</option>`)
          .join("");
        lines.push(`
          <div class="row" style="justify-content:flex-start; align-items:end; margin-top:8px;">
            <label style="min-width:180px;">继续阶段
              <select id="resume-stage-select">${options}</select>
            </label>
            <button type="button" class="secondary" style="width:auto;" data-job-action="continue" data-job-id="${escapeAttr(job.job_id)}">继续任务</button>
          </div>
        `);
      }
      if (job.error_summary && job.error_summary.has_issues) {
        lines.push(`<h3>错误摘要</h3>`);
        lines.push(`<div class="pre">${escapeHtml([job.error_summary.headline, ...(job.error_summary.items || []).map((item) => `- ${item}`)].join("\\n"))}</div>`);
      }
      if ((job.failure_chain || []).length) {
        lines.push(`<h3>失败链</h3>`);
        lines.push(`<div class="pre">${escapeHtml(job.failure_chain.map((item) => {
          const error = item.error ? ` | ${item.error}` : "";
          return `[${item.timestamp || ""}] ${item.stage || ""} - ${item.message || ""}${error}`;
        }).join("\\n"))}</div>`);
      }
      if (job.error) lines.push(`<div class="pre">${escapeHtml(job.error)}</div>`);
      if (job.result) {
        const result = job.result;
        const summary = result.summary || {};
        lines.push(`<h3>${escapeHtml(result.source.title || "未命名任务")}</h3>`);
        lines.push(`<div class="hint">平台：${escapeHtml(result.source.platform || "")}</div>`);
        lines.push(`<div class="pre">${escapeHtml([`标题：${summary.title || summary.one_line || ""}`, "", "内容概览", summary.overview || "", "", "核心观点", ...((summary.core_points || summary.key_points || []).map((item) => `- ${item}`)), "", "争议点", ...((summary.controversies || []).map((item) => `- ${item}`)), "", "行动建议", ...((summary.action_suggestions || []).map((item) => `- ${item}`)), "", "俏皮点评", summary.playful_comment || ""].join("\\n"))}</div>`);
        lines.push(`<div class="pre">${escapeHtml(result.transcript.text || "")}</div>`);
        const files = result.files || {};
        if (files.workdir) {
          lines.push(`<div class="links"><a href="#" data-job-action="open-folder" data-folder-path="${escapeAttr(files.workdir)}">打开输出目录</a></div>`);
        }
        const links = Object.entries(files)
          .filter(([, value]) => value)
          .map(([key, value]) => `<a href="/files?path=${encodeURIComponent(value)}" target="_blank">${escapeHtml(key)}</a>`)
          .join("");
        if (links) lines.push(`<div class="links">${links}</div>`);
      }
      container.innerHTML = lines.join("");
      bindJobDetailActions(container);
      renderEvents(job.events || []);
    }

    // All legacy job actions are bound with addEventListener and read their
    // arguments from data-* attributes (never from inline onclick JS strings),
    // so quotes, backslashes or control characters in ids/paths are inert data.
    function bindJobDetailActions(container) {
      container.querySelectorAll("[data-job-action]").forEach((trigger) => {
        trigger.addEventListener("click", (event) => {
          event.preventDefault();
          event.stopPropagation();
          const action = trigger.dataset.jobAction;
          const jobId = trigger.dataset.jobId || state.activeJobId;
          if (action === "retry") retryJob(jobId, collectRetryOverrides());
          else if (action === "cancel") cancelJob(jobId);
          else if (action === "delete") deleteJob(jobId);
          else if (action === "continue") continueJob(jobId);
          else if (action === "open-folder") openFolder(trigger.dataset.folderPath || "");
        });
      });
    }

    function renderEvents(events) {
      const container = document.getElementById("job-events");
      if (!events.length) {
        container.innerHTML = '<div class="muted">暂无事件日志。</div>';
        return;
      }
      container.innerHTML = events.slice().reverse().map((event) => `
        <div class="event">
          <div class="row">
            <strong>${escapeHtml(event.message || event.stage || "")}</strong>
            <span class="hint">${escapeHtml(event.timestamp || "")}</span>
          </div>
          <div class="hint">阶段：${escapeHtml(event.stage || "")}</div>
          ${event.data ? `<div class="hint">${escapeHtml(JSON.stringify(event.data, null, 2))}</div>` : ""}
        </div>
      `).join("");
    }

    function persistForm() {
      const form = document.getElementById("quickread-form");
      const data = {};
      for (const element of form.elements) {
        if (!element.name || element.type === "file" || storageIgnoredFields.has(element.name)) continue;
        data[element.name] = element.value;
      }
      localStorage.setItem(storageKey, JSON.stringify(data));
    }

    function restoreForm() {
      const text = localStorage.getItem(storageKey);
      if (!text) return;
      try {
        const data = JSON.parse(text);
        for (const [key, value] of Object.entries(data)) {
          if (storageIgnoredFields.has(key)) continue;
          const field = document.querySelector(`[name="${key}"]`);
          if (field && value !== null && value !== undefined && value !== "") {
            field.value = value;
          }
        }
      } catch (_) {}
    }

    function setFormMessage(message, isError = false) {
      const node = document.getElementById("form-message");
      node.textContent = message;
      node.style.color = isError ? "#ef4444" : "#94a3b8";
    }

    function collectRetryOverrides() {
      const form = document.getElementById("quickread-form");
      if (!form) return null;
      const overrides = {};
      for (const name of ["bili_cookie", "sessdata"]) {
        const field = form.querySelector(`[name="${name}"]`);
        const value = String(field?.value || "").trim();
        if (value) {
          overrides[name] = value;
        }
      }
      return Object.keys(overrides).length ? overrides : null;
    }

    async function retryJob(jobId, overrides = null) {
      const formData = new FormData();
      if (overrides) {
        for (const [key, value] of Object.entries(overrides)) {
          if (value === undefined || value === null) continue;
          formData.set(key, String(value));
        }
      }
      const response = await fetch(`/api/jobs/${jobId}/retry`, { method: "POST", body: formData });
      const payload = await response.json();
      if (!response.ok || !payload.ok) {
        setFormMessage(payload.detail || payload.error || "重试失败", true);
        return;
      }
      state.activeJobId = payload.job.job_id;
      setFormMessage(`已重新提交：${payload.job.job_id}`);
      await loadJob(payload.job.job_id, true);
    }

    async function cancelJob(jobId) {
      const response = await fetch(`/api/jobs/${jobId}/cancel`, { method: "POST" });
      const payload = await response.json();
      if (!response.ok || !payload.ok) {
        setFormMessage(payload.detail || payload.error || "取消失败", true);
        return;
      }
      setFormMessage(`任务已取消：${jobId}`);
      await loadJob(jobId, false);
      await refreshHistory();
    }

    async function continueJob(jobId) {
      const select = document.getElementById("resume-stage-select");
      const resumeStage = select ? String(select.value || "").trim() : "";
      const formData = new FormData();
      if (resumeStage) formData.set("resume_stage", resumeStage);
      const response = await fetch(`/api/jobs/${jobId}/continue`, { method: "POST", body: formData });
      const payload = await response.json();
      if (!response.ok || !payload.ok) {
        setFormMessage(payload.detail || payload.error || "继续任务失败", true);
        return;
      }
      state.activeJobId = payload.job.job_id;
      setFormMessage(`已继续任务：${payload.job.job_id}`);
      await loadJob(payload.job.job_id, true);
      await refreshHistory();
    }

    async function deleteJob(jobId) {
      if (!window.confirm("删除该任务历史，并清理该任务记录的数据文件？")) return;
      const response = await fetch(`/api/jobs/${jobId}?delete_files=true`, { method: "DELETE" });
      const payload = await response.json();
      if (!response.ok || !payload.ok) {
        setFormMessage(payload.detail || payload.error || "删除失败", true);
        return;
      }
      if (state.activeJobId === jobId) {
        closeJobStream();
        state.activeJobId = null;
        document.getElementById("job-detail").innerHTML = '<div class="muted">任务已删除。</div>';
        document.getElementById("job-events").innerHTML = '<div class="muted">任务已删除。</div>';
        document.getElementById("job-status").className = "status queued";
        document.getElementById("job-status").textContent = "未选择";
      }
      state.selectedJobIds.delete(jobId);
      setFormMessage("任务已删除");
      await refreshHistory();
    }

    async function openFolder(path) {
      const response = await fetch(`/api/open-folder?path=${encodeURIComponent(path)}`, { method: "POST" });
      const payload = await response.json();
      if (!response.ok || !payload.ok) {
        setFormMessage(payload.detail || payload.error || "打开目录失败", true);
        return;
      }
      setFormMessage(`已打开目录：${payload.path}`);
    }

    async function saveDefaultOutputDir() {
      const input = document.querySelector('[name="data_dir"]');
      const dataDir = String(input.value || "").trim();
      if (!dataDir) {
        setFormMessage("需要先填写输出目录。", true);
        return;
      }
      const formData = new FormData();
      formData.set("data_dir", dataDir);
      const response = await fetch("/api/preferences/output-dir", { method: "POST", body: formData });
      const payload = await response.json();
      if (!response.ok || !payload.ok) {
        setFormMessage(payload.detail || payload.error || "保存默认目录失败", true);
        return;
      }
      document.querySelector('[name="data_dir"]').value = payload.data_dir;
      persistForm();
      setFormMessage(`默认输出目录已保存：${payload.data_dir}`);
    }

    async function saveDefaultVisionOpenAi() {
      const formData = new FormData();
      for (const name of [
        "vision_api_base",
        "vision_api_path",
        "vision_api_key",
        "vision_model",
        "vision_prompt",
        "vision_system_prompt",
        "vision_timeout",
      ]) {
        const field = document.querySelector(`[name="${name}"]`);
        formData.set(name, field ? field.value : "");
      }
      const response = await fetch("/api/preferences/vision-openai", { method: "POST", body: formData });
      const payload = await response.json();
      if (!response.ok || !payload.ok) {
        setFormMessage(payload.detail || payload.error || "保存默认 OCR API 配置失败", true);
        return;
      }
      persistForm();
      setFormMessage("默认 OCR API 配置已保存");
    }

    async function testVisionOpenAi() {
      const button = document.getElementById("test-vision-openai-btn");
      const messageNode = document.getElementById("vision-openai-diagnostic");
      const formData = collectFields([
        "vision_api_config_id",
        "vision_api_base",
        "vision_api_path",
        "vision_api_key",
        "vision_model",
        "vision_timeout",
      ]);
      await runProviderDiagnostic({
        url: "/api/diagnostics/vision-openai",
        formData,
        button,
        messageNode,
        pendingText: "正在用 key 和 model 请求 OCR 模型...",
        successText: "OCR 模型请求成功",
        failureText: "OCR 模型请求失败",
      });
    }

    async function saveSummaryProvider() {
      const formData = new FormData();
      const providerId = document.querySelector('[name="summary_provider_id"]')?.value || "";
      const providerName = document.querySelector('[name="summary_provider_label"]')?.value || "";
      formData.set("provider_id", providerId);
      formData.set("name", providerName);
      formData.set("base_url", document.querySelector('[name="summary_api_base"]')?.value || "");
      formData.set("api_key", document.querySelector('[name="summary_api_key"]')?.value || "");
      formData.set("model", document.querySelector('[name="summary_model"]')?.value || "");
      formData.set("select", "true");
      const response = await fetch("/api/preferences/summary-providers", { method: "POST", body: formData });
      const payload = await response.json();
      if (!response.ok || !payload.ok) {
        setFormMessage(payload.detail || payload.error || "保存 AI Provider 失败", true);
        return;
      }
      state.bootstrap.options.summary_providers = { selected_id: payload.selected_id, items: payload.items || [] };
      renderSummaryProviders(state.bootstrap.options.summary_providers);
      applySelectedSummaryProvider(state.bootstrap.options.summary_providers);
      persistForm();
      const changedField = document.querySelector('[name="summary_provider_changed"]');
      if (changedField) changedField.value = "";
      setFormMessage("AI Provider 已保存并设为当前使用");
    }

    async function selectSummaryProvider() {
      const select = document.getElementById("summary-provider-select");
      const providerId = select ? String(select.value || "").trim() : "";
      if (!providerId) {
        setFormMessage("请选择一个 Provider。", true);
        return;
      }
      const formData = new FormData();
      formData.set("provider_id", providerId);
      const response = await fetch("/api/preferences/summary-providers/select", { method: "POST", body: formData });
      const payload = await response.json();
      if (!response.ok || !payload.ok) {
        setFormMessage(payload.detail || payload.error || "切换 AI Provider 失败", true);
        return;
      }
      state.bootstrap.options.summary_providers.selected_id = payload.selected_id;
      applySummaryProviderSelection(payload.selected_id);
      setFormMessage(`当前 AI Provider：${payload.selected?.name || payload.selected_id}`);
    }

    async function testSummaryOpenAi() {
      const button = document.getElementById("test-summary-openai-btn");
      const messageNode = document.getElementById("summary-openai-diagnostic");
      const formData = collectFields([
        "summary_provider_id",
        "summary_provider_name",
        "summary_api_base",
        "summary_api_key",
        "summary_model",
        "summary_provider_changed",
      ]);
      await runProviderDiagnostic({
        url: "/api/diagnostics/summary-openai",
        formData,
        button,
        messageNode,
        pendingText: "正在用 key 和 model 请求总结/矫正模型...",
        successText: "总结/矫正模型请求成功",
        failureText: "总结/矫正模型请求失败",
      });
    }

    function collectFields(names) {
      const formData = new FormData();
      for (const name of names) {
        const field = document.querySelector(`[name="${name}"]`);
        formData.set(name, field ? field.value : "");
      }
      return formData;
    }

    async function runProviderDiagnostic({ url, formData, button, messageNode, pendingText, successText, failureText }) {
      if (button) button.disabled = true;
      if (messageNode) {
        messageNode.textContent = pendingText;
        messageNode.style.color = "#94a3b8";
      }
      try {
        const response = await fetch(url, { method: "POST", body: formData });
        const payload = await response.json();
        const elapsed = payload.elapsed_ms ? ` · ${payload.elapsed_ms}ms` : "";
        const status = payload.status_code ? ` · HTTP ${payload.status_code}` : "";
        if (!response.ok || !payload.ok) {
          const message = payload.detail || payload.message || payload.error || failureText;
          if (messageNode) {
            messageNode.textContent = `${failureText}${status}${elapsed}：${message}`;
            messageNode.style.color = "#ef4444";
          }
          setFormMessage(message, true);
          return;
        }
        if (messageNode) {
          messageNode.textContent = `${successText}${status}${elapsed}`;
          messageNode.style.color = "#22c55e";
        }
        setFormMessage(successText);
      } catch (error) {
        const message = error && error.message ? error.message : failureText;
        if (messageNode) {
          messageNode.textContent = `${failureText}：${message}`;
          messageNode.style.color = "#ef4444";
        }
        setFormMessage(message, true);
      } finally {
        if (button) button.disabled = false;
      }
    }

    async function createBiliQrCode() {
      setBiliAuthMessage("正在生成二维码...");
      window.clearTimeout(state.biliAuthTimer);
      const response = await fetch("/api/bilibili/auth/qrcode", { method: "POST" });
      const payload = await response.json();
      if (!response.ok || !payload.ok) {
        setBiliAuthMessage(payload.detail || payload.error || "二维码生成失败", true);
        return;
      }
      const qrcode = payload.qrcode || {};
      state.biliQrCodeKey = qrcode.qrcode_key || null;
      const box = document.getElementById("bili-qrcode");
      if (qrcode.qrcode_svg) {
        box.innerHTML = qrcode.qrcode_svg;
      } else {
        box.innerHTML = `<a href="${escapeAttr(qrcode.url || "#")}" target="_blank">打开二维码链接</a>`;
      }
      setBiliAuthBadge("waiting_for_scan");
      setBiliAuthMessage("等待扫码...");
      scheduleBiliAuthPoll();
    }

    async function pollBiliAuth() {
      if (!state.biliQrCodeKey) return;
      const response = await fetch(`/api/bilibili/auth/poll?qrcode_key=${encodeURIComponent(state.biliQrCodeKey)}`);
      const payload = await response.json();
      if (!response.ok) {
        setBiliAuthMessage(payload.detail || payload.error || "二维码轮询失败", true);
        return;
      }
      setBiliAuthBadge(payload.status || (payload.ok ? "success" : ""));
      if (payload.ok) {
        setBiliAuthMessage("登录态已保存到项目 secret 文件");
        state.biliQrCodeKey = null;
        window.clearTimeout(state.biliAuthTimer);
        await refreshBiliAuthStatus();
        return;
      }
      if (payload.status === "expired") {
        setBiliAuthMessage(payload.message || "二维码已过期", true);
        state.biliQrCodeKey = null;
        return;
      }
      setBiliAuthMessage(payload.message || "等待扫码确认...");
      scheduleBiliAuthPoll();
    }

    function scheduleBiliAuthPoll() {
      window.clearTimeout(state.biliAuthTimer);
      state.biliAuthTimer = window.setTimeout(pollBiliAuth, 2000);
    }

    async function refreshBiliAuthStatus() {
      const response = await fetch("/api/bilibili/auth/status");
      const payload = await response.json();
      if (!response.ok || !payload.ok) {
        setBiliAuthMessage(payload.detail || payload.error || "登录态校验失败", true);
        return;
      }
      const status = payload.status || {};
      if (status.is_login) {
        setBiliAuthBadge("completed", status.uname ? `已登录：${status.uname}` : "已登录");
        setBiliAuthMessage(status.mid ? `mid: ${status.mid}` : "登录态有效");
      } else if (status.cookie_present) {
        setBiliAuthBadge("failed", "已失效");
        setBiliAuthMessage("本地存在 Bilibili cookie，但校验未登录", true);
      } else {
        setBiliAuthBadge("queued", "未登录");
        setBiliAuthMessage("未检测到本地 Bilibili 登录态");
      }
    }

    async function logoutBiliAuth() {
      window.clearTimeout(state.biliAuthTimer);
      const response = await fetch("/api/bilibili/auth/logout", { method: "POST" });
      const payload = await response.json();
      if (!response.ok || !payload.ok) {
        setBiliAuthMessage(payload.detail || payload.error || "注销失败", true);
        return;
      }
      clearBiliQrCode();
      setBiliAuthBadge("queued", "未登录");
      setBiliAuthMessage(payload.logout?.cleared ? "已注销并清除本地登录态" : "本地没有可清除的登录态");
    }

    function clearBiliQrCode() {
      window.clearTimeout(state.biliAuthTimer);
      state.biliQrCodeKey = null;
      document.getElementById("bili-qrcode").innerHTML = '<span class="muted">生成后用 Bilibili App 扫码</span>';
    }

    function setBiliAuthBadge(status, text = "") {
      const node = document.getElementById("bili-auth-status");
      const className = status === "success" || status === "completed" ? "completed" : status === "expired" || status === "failed" ? "failed" : status === "waiting_for_confirmation" ? "running" : "queued";
      node.className = `status ${className}`;
      node.textContent = text || status || "未检测";
    }

    function setBiliAuthMessage(message, isError = false) {
      const node = document.getElementById("bili-auth-message");
      node.textContent = message;
      node.style.color = isError ? "#ef4444" : "#94a3b8";
    }

    function collectSourceInputs(formData) {
      const sources = [];
      const seen = new Set();
      for (const key of ["source_url", "source_urls"]) {
        const text = String(formData.get(key) || "").trim();
        if (!text) continue;
        for (const line of text.split(/\\r?\\n/)) {
          const source = line.trim();
          if (!source || seen.has(source)) continue;
          seen.add(source);
          sources.push(source);
        }
      }
      return sources;
    }

    function getFilteredJobs(jobs) {
      return Array.isArray(jobs) ? jobs : [];
    }

    function isJobExportable(job) {
      return Boolean(job && job.result && job.result.files && job.result.files.artifacts_dir);
    }

    function toggleSelectedJob(jobId, checked) {
      if (checked) {
        state.selectedJobIds.add(jobId);
      } else {
        state.selectedJobIds.delete(jobId);
      }
      updateSelectionCount(state.jobs);
    }

    function pruneSelectedJobs() {
      const validIds = new Set(state.jobs.filter(isJobExportable).map((job) => job.job_id));
      state.selectedJobIds = new Set([...state.selectedJobIds].filter((jobId) => validIds.has(jobId)));
    }

    function updateSelectionCount(filteredJobs) {
      const filteredIds = new Set(filteredJobs.filter(isJobExportable).map((job) => job.job_id));
      const visibleSelected = [...state.selectedJobIds].filter((jobId) => filteredIds.has(jobId)).length;
      document.getElementById("selection-count").textContent = `已选 ${state.selectedJobIds.size} 条 · 当前筛选命中 ${visibleSelected} 条`;
    }

    function selectVisibleJobs() {
      const filteredJobs = state.jobs.filter(isJobExportable);
      for (const job of filteredJobs) {
        state.selectedJobIds.add(job.job_id);
      }
      renderHistory(state.jobs);
      setFormMessage(`已选中 ${filteredJobs.length} 条可导出任务`);
    }

    function clearSelectedJobs() {
      state.selectedJobIds.clear();
      renderHistory(state.jobs);
      setFormMessage("已清空批量选择");
    }

    async function exportSelectedJobs() {
      const jobIds = [...state.selectedJobIds];
      if (!jobIds.length) {
        setFormMessage("需要先选择要导出的任务。", true);
        return;
      }
      const response = await fetch("/api/jobs/export", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ job_ids: jobIds }),
      });
      if (!response.ok) {
        const contentType = response.headers.get("content-type") || "";
        let message = "批量导出失败";
        if (contentType.includes("application/json")) {
          const payload = await response.json();
          message = payload.detail || payload.error || message;
        }
        setFormMessage(message, true);
        return;
      }
      await downloadBlobResponse(response, "vivid-batch-export.zip");
      setFormMessage(`批量导出完成：${jobIds.length} 条任务`);
    }

    async function downloadBlobResponse(response, fallbackName) {
      const blob = await response.blob();
      const disposition = response.headers.get("content-disposition") || "";
      const match = disposition.match(/filename=\"?([^\";]+)\"?/i);
      const filename = match ? decodeURIComponent(match[1]) : fallbackName;
      const url = URL.createObjectURL(blob);
      const link = document.createElement("a");
      link.href = url;
      link.download = filename;
      document.body.appendChild(link);
      link.click();
      link.remove();
      window.setTimeout(() => URL.revokeObjectURL(url), 1000);
    }

    function subscribeJob(jobId, job, autoPoll) {
      closeJobStream();
      window.clearTimeout(state.pollTimer);
      if (!autoPoll || ["completed", "failed", "cancelled"].includes(job.status)) {
        return;
      }
      if (window.EventSource) {
        const source = new EventSource(`/api/jobs/${jobId}/events`);
        state.eventSource = source;
        source.addEventListener("job", async (event) => {
          const payload = JSON.parse(event.data);
          if (!payload.ok || payload.job.job_id !== state.activeJobId) return;
          renderJob(payload.job);
          await refreshHistory();
          if (["completed", "failed", "cancelled"].includes(payload.job.status)) {
            closeJobStream();
          }
        });
        source.addEventListener("deleted", () => {
          closeJobStream();
        });
        source.onerror = () => {
          closeJobStream();
          schedulePollFallback(jobId);
        };
        return;
      }
      schedulePollFallback(jobId);
    }

    function schedulePollFallback(jobId) {
      window.clearTimeout(state.pollTimer);
      state.pollTimer = window.setTimeout(() => loadJob(jobId, true), 2000);
    }

    function closeJobStream() {
      if (state.eventSource) {
        state.eventSource.close();
        state.eventSource = null;
      }
    }

    function escapeHtml(value) {
      return String(value || "")
        .replaceAll("&", "&amp;")
        .replaceAll("<", "&lt;")
        .replaceAll(">", "&gt;")
        .replaceAll('"', "&quot;");
    }

    function escapeAttr(value) {
      return escapeHtml(value).replaceAll("'", "&#39;");
    }
  </script>
</body>
</html>"""


_WINDOWS_RESERVED_DEVICE_NAMES = frozenset(
    {"con", "prn", "aux", "nul", "com1", "com2", "com3", "com4", "com5", "com6", "com7", "com8", "com9", "lpt1", "lpt2", "lpt3", "lpt4", "lpt5", "lpt6", "lpt7", "lpt8", "lpt9"}
)


def _safe_filename(filename: str, *, max_length: int = _MAX_UPLOAD_FILENAME_CHARS) -> str:
    """Reduce an arbitrary client filename to a short, inert basename (SEC-07).

    Path separators (both kinds) are stripped, characters outside
    ``[A-Za-z0-9_.-]`` (unicode word chars allowed) become underscores, DOS
    device names are prefixed, trailing dots/spaces are removed and the result
    is truncated to ``max_length`` characters while keeping the extension.
    """
    raw = str(filename or "")
    basename = raw.replace("\\", "/").rsplit("/", 1)[-1]
    cleaned = re.sub(r"[^\w.\-]+", "_", basename, flags=re.UNICODE).strip(" .") or ""
    if not cleaned:
        return "upload.bin"
    dot = cleaned.rfind(".")
    if dot > 0:
        stem, extension = cleaned[:dot], cleaned[dot:][:16]
    else:
        stem, extension = cleaned, ""
    if stem.lower() in _WINDOWS_RESERVED_DEVICE_NAMES or stem.lower().split(".")[0] in _WINDOWS_RESERVED_DEVICE_NAMES:
        stem = f"upload_{stem}"
    budget = max(1, int(max_length) - len(extension))
    stem = stem[:budget].rstrip(" .") or "upload"
    result = f"{stem}{extension}"
    return result or "upload.bin"


def _checkbox_to_no_keep_files(form: Any) -> bool:
    keep_files = form.get("keep_files")
    if keep_files is None:
        return False
    return not _bool_value(keep_files)


def _is_upload(value: Any) -> bool:
    return hasattr(value, "filename") and hasattr(value, "read") and bool(getattr(value, "filename", ""))


def _bool_value(value: Any) -> bool:
    if isinstance(value, bool):
        return value
    if value is None:
        return False
    return str(value).strip().lower() in {"1", "true", "yes", "on"}


def _clean_form_value(value: Any) -> str | None:
    if value is None:
        return None
    text = str(value).strip()
    return text or None


def _extract_job_error_code(events: list[dict[str, Any]] | None, error: str | None) -> str | None:
    for event in reversed(events or []):
        data = event.get("data") if isinstance(event.get("data"), dict) else None
        code = _text_or_none((data or {}).get("error_code"))
        if code:
            return code
    return None


def _text_or_none(value: Any) -> str | None:
    if value is None:
        return None
    text = str(value).strip()
    return text or None


def _now_iso() -> str:
    return datetime.now().isoformat(timespec="seconds")


def _delete_file_quietly(path: Path) -> None:
    try:
        if path.exists():
            path.unlink()
    except OSError:
        return


def _delete_job_files(settings: Settings, record: WebJobRecord) -> None:
    candidates = _record_data_path_candidates(record)
    for path in _dedupe_paths(candidates):
        _delete_job_path(settings, path)


def _job_worker_dir_path(settings: Settings, job_id: str) -> Path | None:
    """Return ``data_dir/web_ui/workers/<job_id>`` when ``job_id`` is a plain safe name."""
    name = str(job_id or "").strip()
    if not name or name != str(job_id) or not re.fullmatch(r"[A-Za-z0-9_-]{1,64}", name):
        return None
    workers_root = (settings.data_dir / "web_ui" / "workers").resolve()
    candidate = (workers_root / name).resolve()
    if candidate.parent != workers_root:
        return None
    return candidate


def _delete_job_worker_dir(settings: Settings, job_id: str) -> None:
    """Delete one job's internal worker scratch directory (never a user output)."""
    worker_dir = _job_worker_dir_path(settings, job_id)
    if worker_dir is None:
        return
    _delete_job_path(settings, worker_dir)


def _delete_job_uploaded_copy(settings: Settings, record: WebJobRecord) -> None:
    """Delete only this job's uploaded-input copy under ``data_dir/web_ui/uploads``.

    The user's original file (outside the app data dir) is never referenced by
    ``record.data_paths`` and is therefore never touched.  Only direct children
    of the uploads directory that this record lists as its own data are removed.
    """
    uploads_root = (settings.data_dir / "web_ui" / "uploads").resolve()
    for text in record.data_paths or []:
        value = _text_or_none(text)
        if not value:
            continue
        try:
            candidate = Path(value).expanduser().resolve()
        except OSError:
            continue
        if candidate.parent != uploads_root or not candidate.is_file():
            continue
        _delete_job_path(settings, candidate)


def _delete_job_internal_copies(settings: Settings, record: WebJobRecord) -> None:
    """Remove internal temporary copies of a deleted job regardless of ``delete_files``.

    * the worker scratch directory ``data/web_ui/workers/<job_id>/``
      (input/events/result/stdout/stderr; result.json is a full result copy), and
    * the uploaded-input copy ``data/web_ui/uploads/<uuid>-<name>``.

    Final outputs (the job workdir with its artifacts) are handled only by
    ``_delete_job_files`` when ``delete_files=true``; with ``delete_files=false``
    they remain on disk.
    """
    _delete_job_worker_dir(settings, record.job_id)
    _delete_job_uploaded_copy(settings, record)


def _record_data_path_candidates(record: WebJobRecord) -> list[Path]:
    paths: list[Path] = []
    for text in record.data_paths or []:
        value = _text_or_none(text)
        if value:
            paths.append(Path(value).expanduser())
    workdir = _extract_workdir(record)
    if workdir:
        paths.append(workdir)
    return paths


def _dedupe_paths(paths: list[Path]) -> list[Path]:
    result: list[Path] = []
    seen: set[str] = set()
    for path in paths:
        try:
            key = str(path.resolve())
        except OSError:
            key = str(path)
        if key in seen:
            continue
        seen.add(key)
        result.append(path)
    return result


def _delete_job_path(settings: Settings, path: Path) -> None:
    try:
        resolved = path.resolve()
    except OSError:
        return
    if not _is_safe_job_delete_path(settings, resolved):
        return
    if resolved.is_dir():
        try:
            shutil.rmtree(resolved, ignore_errors=True)
        except OSError:
            return
    elif resolved.is_file():
        _delete_file_quietly(resolved)


def _is_path_under_or_equal(path: Path, parent: Path) -> bool:
    try:
        resolved = path.resolve()
        parent_resolved = parent.resolve()
    except OSError:
        return False
    if resolved == parent_resolved:
        return True
    try:
        resolved.relative_to(parent_resolved)
    except ValueError:
        return False
    return True


def _is_safe_job_delete_path(settings: Settings, path: Path) -> bool:
    data_root = settings.data_dir.resolve()
    uploads_root = (settings.data_dir / "web_ui" / "uploads").resolve()
    try:
        path.relative_to(data_root)
    except ValueError:
        return False
    if path == data_root or path == settings.data_dir.resolve():
        return False
    if path == uploads_root:
        return False
    return True


def build_jobs_export_archive(settings: Settings, manager: WebJobManager, job_ids: list[str]) -> Path:
    exports_root = (settings.data_dir / "web_ui" / "exports").resolve()
    exports_root.mkdir(parents=True, exist_ok=True)
    archive_path = exports_root / f"vivid-batch-export-{datetime.now().strftime('%Y%m%d-%H%M%S')}-{uuid4().hex[:6]}.zip"

    manifest_jobs: list[dict[str, Any]] = []
    added_files = 0
    unique_job_ids = list(dict.fromkeys(job_ids))
    with ZipFile(archive_path, "w", compression=ZIP_DEFLATED) as bundle:
        for job_id in unique_job_ids:
            job = manager.get_job(job_id)
            if not job:
                continue
            result = job.get("result") or {}
            files = result.get("files") or {}
            artifacts_dir_text = _text_or_none(files.get("artifacts_dir"))
            if not artifacts_dir_text:
                continue
            artifacts_dir = Path(artifacts_dir_text).expanduser().resolve()
            if not artifacts_dir.is_dir() or not _is_under_data_root(settings, artifacts_dir):
                continue
            archive_prefix = _build_job_archive_prefix(job)
            job_files = 0
            for path in artifacts_dir.rglob("*"):
                if not path.is_file():
                    continue
                relative = path.relative_to(artifacts_dir).as_posix()
                bundle.write(path, arcname=f"{archive_prefix}/artifacts/{relative}")
                job_files += 1
                added_files += 1
            if not job_files:
                continue
            manifest_jobs.append(
                {
                    "job_id": job_id,
                    "title": job.get("title") or job.get("project_name"),
                    "status": job.get("status"),
                    "source": job.get("source"),
                    "archive_prefix": archive_prefix,
                    "artifacts_dir": str(artifacts_dir),
                    "file_count": job_files,
                }
            )
        if not added_files:
            raise ValueError("no exportable job artifacts found")
        manifest = {
            "created_at": _now_iso(),
            "job_count": len(manifest_jobs),
            "jobs": manifest_jobs,
        }
        bundle.writestr(
            "manifest.json",
            json.dumps(manifest, ensure_ascii=False, indent=2) + "\n",
        )
    return archive_path


def _extract_workdir(record: WebJobRecord) -> Path | None:
    if not record.result:
        return None
    files = record.result.get("files") or {}
    workdir = _text_or_none(files.get("workdir"))
    if not workdir:
        return None
    return Path(workdir).expanduser().resolve()


async def _collect_export_job_ids(request: Request) -> list[str]:
    content_type = request.headers.get("content-type", "")
    raw_values: list[Any]
    if "application/json" in content_type:
        payload = await request.json()
        raw_values = payload.get("job_ids", []) if isinstance(payload, dict) else []
    else:
        form = await request.form()
        raw_values = list(form.getlist("job_ids"))
    job_ids: list[str] = []
    seen: set[str] = set()
    for raw in raw_values:
        value = _clean_form_value(raw)
        if not value or value in seen:
            continue
        seen.add(value)
        job_ids.append(value)
    return job_ids


def _is_under_data_root(settings: Settings, path: Path) -> bool:
    try:
        path.resolve().relative_to(settings.data_dir.resolve())
    except ValueError:
        return False
    return True


def _looks_like_local_path(value: str) -> bool:
    return "://" not in value and not value.startswith("magnet:")


def _build_job_archive_prefix(job: dict[str, Any]) -> str:
    name = _safe_filename(str(job.get("title") or job.get("project_name") or job.get("job_id") or "job"))
    return f"{name}-{job.get('job_id', 'unknown')}"


def _invoke_run_quickread(
    runner,
    options,
    event_callback,
):
    parameters = inspect.signature(runner).parameters
    if "event_callback" in parameters:
        return runner(options, event_callback=event_callback)
    return runner(options)


_ORIGINAL_INVOKE_RUN_QUICKREAD = _invoke_run_quickread


def _should_run_job_in_worker_process(runner_invoker: Any, runner: Any) -> bool:
    return runner_invoker is _ORIGINAL_INVOKE_RUN_QUICKREAD and runner is _ORIGINAL_RUN_QUICKREAD


def _write_worker_input(input_path: Path, settings: Settings, values: dict[str, Any]) -> None:
    input_path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "settings": _jsonable_worker_value(_worker_settings_payload(settings)),
        "values": _jsonable_worker_value(_worker_values_payload(values)),
    }
    input_path.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def _worker_settings_payload(settings: Settings) -> dict[str, Any]:
    payload = asdict(settings)
    for key in SENSITIVE_SETTINGS_KEYS:
        payload[key] = None
    return payload


def _worker_values_payload(values: dict[str, Any]) -> dict[str, Any]:
    return {key: value for key, value in values.items() if key not in SENSITIVE_JOB_KEYS}


def _build_worker_env(settings: Settings, values: dict[str, Any]) -> dict[str, str]:
    env = dict(os.environ)
    env.update(project_temp_env(repo_root=settings.repo_root))
    for name, value in {
        "VIVID_WORKER_BILI_COOKIE": _text_or_none(values.get("bili_cookie")) or settings.bili_cookie,
        "VIVID_WORKER_SESSDATA": _text_or_none(values.get("sessdata")) or settings.sessdata,
        "VIVID_WORKER_SUMMARY_API_KEY": _worker_summary_api_key(settings, values),
        "VIVID_WORKER_VISION_API_KEY": (
            _text_or_none(values.get("vision_api_key")) or settings.vision_api_key
        ),
        "VIVID_WORKER_DASHSCOPE_API_KEY": settings.dashscope_api_key,
    }.items():
        if value:
            env[name] = value
        else:
            env.pop(name, None)
    return env


def _worker_summary_api_key(settings: Settings, values: dict[str, Any]) -> str | None:
    explicit_key = _text_or_none(values.get("summary_api_key"))
    if explicit_key:
        return explicit_key
    if _text_or_none(values.get("summary_provider_id")):
        provider = _find_summary_provider(settings, _text_or_none(values.get("summary_provider_id")) or "")
        if provider and provider.api_key:
            return provider.api_key
    if _summary_openai_has_any_value(values):
        return None
    return settings.siliconflow_api_key


def _jsonable_worker_value(value: Any) -> Any:
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, dict):
        return {str(key): _jsonable_worker_value(item) for key, item in value.items()}
    if isinstance(value, list):
        return [_jsonable_worker_value(item) for item in value]
    if isinstance(value, tuple):
        return [_jsonable_worker_value(item) for item in value]
    return value


def _start_worker_process(
    settings: Settings,
    *,
    input_path: Path,
    events_path: Path,
    result_path: Path,
    stdout_path: Path,
    stderr_path: Path,
    env: dict[str, str],
) -> subprocess.Popen:
    if getattr(sys, "frozen", False):
        command = [
            sys.executable,
            "--worker",
            str(input_path),
            str(events_path),
            str(result_path),
        ]
    else:
        command = [
            sys.executable,
            "-m",
            "app.web_worker",
            str(input_path),
            str(events_path),
            str(result_path),
        ]
    kwargs: dict[str, Any] = {
        "cwd": str(settings.repo_root),
    }
    if sys.platform == "win32":
        kwargs["creationflags"] = getattr(subprocess, "CREATE_NEW_PROCESS_GROUP", 0)
    else:
        kwargs["start_new_session"] = True
    stdout_path.parent.mkdir(parents=True, exist_ok=True)
    with stdout_path.open("ab") as stdout, stderr_path.open("ab") as stderr:
        return subprocess.Popen(command, stdout=stdout, stderr=stderr, env=env, **kwargs)


def _terminate_process_tree(pid: int, *, process: subprocess.Popen | None = None, timeout_seconds: float = 5.0) -> None:
    if pid <= 0:
        return
    if sys.platform == "win32":
        try:
            subprocess.run(
                ["taskkill", "/PID", str(pid), "/T", "/F"],
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
                check=False,
            )
        except OSError:
            pass
        if process is not None:
            try:
                process.wait(timeout=timeout_seconds)
            except subprocess.TimeoutExpired:
                try:
                    process.kill()
                    process.wait(timeout=timeout_seconds)
                except (OSError, subprocess.TimeoutExpired):
                    return
        return

    try:
        pgid = os.getpgid(pid)
    except ProcessLookupError:
        return
    try:
        os.killpg(pgid, signal.SIGTERM)
    except ProcessLookupError:
        return
    if process is not None:
        try:
            process.wait(timeout=timeout_seconds)
            return
        except subprocess.TimeoutExpired:
            pass
    try:
        os.killpg(pgid, signal.SIGKILL)
    except ProcessLookupError:
        return
    if process is not None:
        try:
            process.wait(timeout=timeout_seconds)
        except subprocess.TimeoutExpired:
            return


def _read_worker_result(result_path: Path) -> dict[str, Any]:
    if not result_path.exists():
        return {"ok": False, "error": "worker exited without writing a result"}
    try:
        payload = json.loads(result_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        return {"ok": False, "error": f"worker result is unreadable: {exc}"}
    return payload if isinstance(payload, dict) else {"ok": False, "error": "worker result is invalid"}


def _worker_error_message(payload: dict[str, Any], stderr_path: Path, returncode: int | None) -> str:
    error = _text_or_none(payload.get("error"))
    if error:
        return error
    stderr_tail = _tail_text(stderr_path)
    if stderr_tail:
        return f"worker exited with code {returncode}: {stderr_tail}"
    return f"worker exited with code {returncode}"


def _tail_text(path: Path, limit: int = 2000) -> str | None:
    try:
        text = path.read_text(encoding="utf-8", errors="replace")
    except OSError:
        return None
    text = text.strip()
    if not text:
        return None
    return text[-limit:]


def _build_event(stage: str, message: str, data: dict[str, Any] | None = None) -> dict[str, Any]:
    return {
        "timestamp": _now_iso(),
        "stage": stage,
        "message": message,
        "data": data or None,
    }


def _progress_for_stage(stage: str, fallback: int) -> int | None:
    progress_map = {
        "queued": 5,
        "prepare": 10,
        "preparing": 15,
        "detect_platform": 20,
        "subtitle": 25,
        "download": 30,
        "source_ready": 30,
        "media_ready": 35,
        "transcription": 45,
        "transcription_completed": 65,
        "ocr": 55,
        "ocr_fallback": 58,
        "ocr_failed": 60,
        "acquire_completed": 70,
        "title": 74,
        "summarize": 78,
        "summary_provider": 80,
        "summary_provider_completed": 82,
        "summarize_completed": 82,
        "calibrate": 84,
        "calibration_cn_provider": 86,
        "calibration_cn_completed": 88,
        "calibration_en_provider": 90,
        "calibration_en_completed": 92,
        "calibration_provider_completed": 93,
        "calibrate_completed": 94,
        "calibration_failed": 94,
        "render": 94,
        "artifacts": 97,
        "completed": 100,
        "failed": 100,
        "cancelled": 0,
    }
    return progress_map.get(stage, fallback)


def web_preferences_path(settings: Settings) -> Path:
    return settings.repo_root / "configs" / "web_ui" / "preferences.json"


def load_web_preferences(settings: Settings) -> dict[str, Any]:
    path = web_preferences_path(settings)
    if not path.exists():
        return {}
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except json.JSONDecodeError:
        return {}
    return payload if isinstance(payload, dict) else {}


def save_web_preferences(settings: Settings, payload: dict[str, Any]) -> None:
    preference_path = web_preferences_path(settings)
    preference_path.parent.mkdir(parents=True, exist_ok=True)
    preference_path.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )


def load_preferred_output_dir(settings: Settings) -> Path | None:
    payload = load_web_preferences(settings)
    text = _text_or_none(payload.get("default_output_dir"))
    if not text:
        return None
    path = Path(text).expanduser()
    if path.is_absolute():
        return path
    return (settings.repo_root / path).resolve()


def save_preferred_output_dir(settings: Settings, path: Path) -> None:
    payload = load_web_preferences(settings)
    payload["default_output_dir"] = _serialize_preference_path(settings, path)
    save_web_preferences(settings, payload)


def load_preferred_vision_openai(settings: Settings) -> dict[str, Any]:
    payload = load_web_preferences(settings)
    vision = payload.get("default_vision_openai")
    return vision if isinstance(vision, dict) else {}


def save_preferred_vision_openai(settings: Settings, vision_payload: dict[str, Any]) -> None:
    payload = load_web_preferences(settings)
    payload["default_vision_openai"] = {
        key: value
        for key, value in vision_payload.items()
        if value not in {None, ""}
    }
    save_web_preferences(settings, payload)


def load_preferred_summary_openai(settings: Settings) -> dict[str, Any]:
    payload = load_web_preferences(settings)
    summary = payload.get("default_summary_openai")
    return summary if isinstance(summary, dict) else {}


def save_preferred_summary_openai(settings: Settings, summary_payload: dict[str, Any]) -> None:
    payload = load_web_preferences(settings)
    payload["default_summary_openai"] = {
        key: value
        for key, value in summary_payload.items()
        if value not in {None, ""}
    }
    provider = ManagedSummaryProvider(
        id=_summary_provider_id(_text_or_none(summary_payload.get("summary_provider_id")) or "manual"),
        name=_text_or_none(summary_payload.get("summary_provider_name")) or "Manual provider",
        base_url=_text_or_none(summary_payload.get("summary_api_base")) or "",
        model=_text_or_none(summary_payload.get("summary_model")) or "",
        api_key=_text_or_none(summary_payload.get("summary_api_key")) or "",
    )
    if provider.base_url and provider.model:
        provider = _merge_existing_summary_provider_secret(payload, provider)
        _set_summary_provider_payload(payload, provider)
        payload["selected_summary_provider_id"] = provider.id
        payload["default_summary_openai"] = _summary_values_from_provider(provider)
    save_web_preferences(settings, payload)


def summary_provider_preferences_payload(settings: Settings) -> dict[str, Any]:
    selected_id = _selected_summary_provider_id(settings)
    providers = [provider.to_payload() for provider in load_managed_summary_providers(settings)]
    return {
        "selected_id": selected_id,
        "items": providers,
    }


def load_managed_summary_providers(settings: Settings) -> list[ManagedSummaryProvider]:
    payload = load_web_preferences(settings)
    providers: list[ManagedSummaryProvider] = []
    seen: set[str] = set()
    for item in _preference_summary_provider_items(payload):
        provider = _managed_summary_provider_from_payload(item, source="preference")
        if provider and provider.id not in seen:
            providers.append(provider)
            seen.add(provider.id)
    store = load_summary_provider_store(settings.summary_providers_path)
    for item in store.providers:
        if item.id in seen:
            continue
        providers.append(
            ManagedSummaryProvider(
                id=item.id,
                name=item.name,
                base_url=item.base_url,
                model=item.model,
                api_key=os.environ.get(item.api_key_env) or "",
                enabled=item.enabled,
                source="config",
            )
        )
        seen.add(item.id)
    legacy_provider = _legacy_summary_provider(settings)
    if legacy_provider and legacy_provider.id not in seen:
        providers.append(legacy_provider)
    return providers


def save_managed_summary_provider(
    settings: Settings,
    provider: ManagedSummaryProvider,
    *,
    select: bool = False,
) -> None:
    payload = load_web_preferences(settings)
    provider = _merge_existing_summary_provider_secret(payload, provider)
    _set_summary_provider_payload(payload, provider)
    if select:
        payload["selected_summary_provider_id"] = provider.id
        payload["default_summary_openai"] = _summary_values_from_provider(provider)
    save_web_preferences(settings, payload)


def select_managed_summary_provider(settings: Settings, provider_id: str) -> ManagedSummaryProvider | None:
    provider = _find_summary_provider(settings, provider_id)
    if not provider:
        return None
    payload = load_web_preferences(settings)
    payload["selected_summary_provider_id"] = provider.id
    payload["default_summary_openai"] = _summary_values_from_provider(provider)
    save_web_preferences(settings, payload)
    return provider


def delete_managed_summary_provider(settings: Settings, provider_id: str) -> bool:
    payload = load_web_preferences(settings)
    items = _preference_summary_provider_items(payload)
    kept = [item for item in items if _text_or_none(item.get("id")) != provider_id]
    if len(kept) == len(items):
        return False
    payload["summary_providers"] = kept
    if _text_or_none(payload.get("selected_summary_provider_id")) == provider_id:
        payload.pop("selected_summary_provider_id", None)
        payload.pop("default_summary_openai", None)
    save_web_preferences(settings, payload)
    return True


def _selected_managed_summary_provider(settings: Settings) -> ManagedSummaryProvider | None:
    selected_id = _selected_summary_provider_id(settings)
    if selected_id:
        provider = _find_summary_provider(settings, selected_id)
        if provider and provider.enabled:
            return provider
    return None


def _find_summary_provider(settings: Settings, provider_id: str) -> ManagedSummaryProvider | None:
    for provider in load_managed_summary_providers(settings):
        if provider.id == provider_id and provider.enabled:
            return provider
    return None


def _selected_summary_provider_id(settings: Settings) -> str | None:
    payload = load_web_preferences(settings)
    selected_id = _text_or_none(payload.get("selected_summary_provider_id"))
    if selected_id:
        return selected_id
    preferred = load_preferred_summary_openai(settings)
    return _text_or_none(preferred.get("summary_provider_id"))


def _preference_summary_provider_items(payload: dict[str, Any]) -> list[dict[str, Any]]:
    items = payload.get("summary_providers")
    return [item for item in items if isinstance(item, dict)] if isinstance(items, list) else []


def _set_summary_provider_payload(payload: dict[str, Any], provider: ManagedSummaryProvider) -> None:
    items = [
        item
        for item in _preference_summary_provider_items(payload)
        if _text_or_none(item.get("id")) != provider.id
    ]
    items.append(provider.to_payload(include_secret=True))
    payload["summary_providers"] = items


def _merge_existing_summary_provider_secret(
    payload: dict[str, Any],
    provider: ManagedSummaryProvider,
) -> ManagedSummaryProvider:
    if provider.api_key:
        return provider
    for item in _preference_summary_provider_items(payload):
        if _text_or_none(item.get("id")) != provider.id:
            continue
        api_key = _text_or_none(item.get("api_key"))
        if api_key:
            return replace(provider, api_key=api_key)
    return provider


def _managed_summary_provider_from_payload(
    payload: dict[str, Any],
    *,
    source: str,
) -> ManagedSummaryProvider | None:
    provider_id = _text_or_none(payload.get("id"))
    name = _text_or_none(payload.get("name")) or provider_id
    base_url = _text_or_none(payload.get("base_url"))
    model = _text_or_none(payload.get("model"))
    if not provider_id or not name or not base_url or not model:
        return None
    return ManagedSummaryProvider(
        id=provider_id,
        name=name,
        base_url=base_url,
        model=model,
        api_key=_text_or_none(payload.get("api_key")) or "",
        enabled=not (payload.get("enabled") is False),
        source=source,
    )


def _legacy_summary_provider(settings: Settings) -> ManagedSummaryProvider | None:
    if not settings.siliconflow_api_key or not settings.siliconflow_model:
        return None
    return ManagedSummaryProvider(
        id="siliconflow-env",
        name="SiliconFlow 环境变量",
        base_url=settings.siliconflow_base_url,
        model=settings.siliconflow_model,
        api_key=settings.siliconflow_api_key,
        source="env",
    )


def _summary_provider_id(value: str) -> str:
    slug = re.sub(r"[^a-zA-Z0-9_-]+", "-", value.strip().lower()).strip("-")
    return slug or uuid4().hex[:8]


def _validate_managed_summary_provider(provider: ManagedSummaryProvider) -> None:
    if not provider.name:
        raise HTTPException(status_code=400, detail="name is required")
    if not provider.base_url:
        raise HTTPException(status_code=400, detail="base_url is required")
    if not provider.model:
        raise HTTPException(status_code=400, detail="model is required")


def _summary_values_from_provider(provider: ManagedSummaryProvider) -> dict[str, str]:
    return {
        "summary_provider_id": provider.id,
        "summary_provider_name": provider.name,
        "summary_api_base": provider.base_url,
        "summary_api_key": provider.api_key,
        "summary_model": provider.model,
    }


def _clean_summary_openai_values(payload: dict[str, Any]) -> dict[str, Any]:
    return {
        "summary_provider_id": _clean_form_value(payload.get("summary_provider_id")),
        "summary_provider_name": _clean_form_value(payload.get("summary_provider_name")),
        "summary_api_base": _clean_form_value(payload.get("summary_api_base")),
        "summary_api_key": _clean_form_value(payload.get("summary_api_key")),
        "summary_model": _clean_form_value(payload.get("summary_model")),
    }


def _serialize_preference_path(settings: Settings, path: Path) -> str:
    resolved = path.expanduser().resolve()
    try:
        relative = resolved.relative_to(settings.repo_root.resolve())
    except ValueError:
        return str(resolved)
    relative_text = relative.as_posix() or "."
    return f"./{relative_text}"


def ensure_output_dir(path: Path) -> Path:
    resolved = path.resolve()
    resolved.mkdir(parents=True, exist_ok=True)
    if not resolved.is_dir():
        raise OSError(f"not a directory: {resolved}")
    return resolved


def build_open_folder_command(folder_path: Path) -> list[str] | None:
    target = str(folder_path)
    if sys.platform.startswith("win"):
        return ["explorer.exe", target]
    if sys.platform == "darwin":
        return ["open", target] if shutil.which("open") else None
    return ["xdg-open", target] if shutil.which("xdg-open") else None


def _format_sse(event: str, payload: dict[str, Any]) -> str:
    return f"event: {event}\ndata: {json.dumps(payload, ensure_ascii=False)}\n\n"


def _job_signature(job: dict[str, Any]) -> tuple[Any, ...]:
    events = job.get("events") or []
    return (
        job.get("status"),
        job.get("stage"),
        job.get("progress"),
        job.get("updated_at"),
        len(events),
        events[-1]["timestamp"] if events else None,
    )


# --------------------------------------------------------------------------- new SPA + legacy UI hosting
@app.get("/legacy", response_class=HTMLResponse)
async def legacy_index() -> str:
    """Previous single-page UI kept as a read/write-compatible fallback."""
    return _render_index()


if has_built_ui() and ui_assets_dir().is_dir():
    app.mount("/assets", StaticFiles(directory=str(ui_assets_dir())), name="web-assets")


@app.get("/{full_path:path}")
async def spa_fallback(full_path: str) -> Any:
    """Serve the built SPA for client routes; keep API/file namespaces 404."""
    if full_path.startswith("api/") or full_path in {"api", "files", "openapi.json", "docs", "redoc"}:
        raise HTTPException(status_code=404, detail="Not Found")
    if full_path.startswith("assets/") and has_built_ui():
        assets_root = ui_assets_dir().resolve()
        candidate = (ui_index_path().parent / full_path).resolve()
        try:
            candidate.relative_to(assets_root)
        except ValueError as exc:
            raise HTTPException(status_code=404, detail="Not Found") from exc
        if candidate.is_file():
            return FileResponse(candidate)
        raise HTTPException(status_code=404, detail="Not Found")
    if has_built_ui():
        return FileResponse(
            ui_index_path(),
            media_type="text/html; charset=utf-8",
            headers={"Cache-Control": "no-cache"},
        )
    raise HTTPException(status_code=404, detail="Not Found")
