from __future__ import annotations

import importlib
import json
import os
import sqlite3
import sys
import threading
import time
import traceback
from pathlib import Path
from typing import Any, Callable, Mapping

from .envelope import jsonable, redact_secrets
from .errors import map_worker_exception
from .progress import progress_for_stage
from .projection import STANDARD_ARTIFACT_RELATIVE, artifact_files, summary_projection
from .store import AgentStore

DEFAULT_RUNNER = "app.pipeline.orchestrator:run_quickread"
DEFAULT_MAX_WORKERS = 1


def resolve_max_workers(explicit: int | None = None) -> int:
    if explicit is not None:
        return max(1, int(explicit))
    raw = os.environ.get("VIVID_AGENT_MAX_WORKERS")
    if raw is None or not str(raw).strip():
        return DEFAULT_MAX_WORKERS
    try:
        return max(1, int(str(raw).strip()))
    except ValueError:
        return DEFAULT_MAX_WORKERS


def resolve_runner(spec: str | Callable[..., Any] | None) -> Callable[..., Any]:
    """Resolve the pipeline runner. Imports the real orchestrator lazily."""
    if callable(spec):
        return spec
    resolved = spec or os.environ.get("VIVID_AGENT_RUNNER") or DEFAULT_RUNNER
    text = str(resolved).strip()
    if ":" not in text:
        raise ValueError(f"invalid runner spec (expected module:callable): {text!r}")
    module_name, attribute = text.split(":", 1)
    module_name = module_name.strip()
    attribute = attribute.strip()
    if not module_name or not attribute:
        raise ValueError(f"invalid runner spec (expected module:callable): {text!r}")
    module = importlib.import_module(module_name)
    function = getattr(module, attribute, None)
    if function is None or not callable(function):
        raise ValueError(f"runner callable not found: {text!r}")
    return function


def serialize_result(
    result: Any, *, data_dir: Path, job_id: str
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Convert a runner result into the persisted result.json payload and metadata."""
    if isinstance(result, Mapping):
        raw = jsonable(dict(result))
    elif hasattr(result, "to_dict"):
        raw = jsonable(result.to_dict())
    else:
        raise TypeError(f"runner returned unsupported result type: {type(result).__name__}")
    if not isinstance(raw, dict):
        raise TypeError("runner result is not an object")
    raw_artifacts = raw.get("artifacts") if isinstance(raw.get("artifacts"), dict) else {}
    artifacts: dict[str, Any] = {}
    for key, value in raw_artifacts.items():
        if value is None:
            artifacts[str(key)] = None
        elif isinstance(value, str):
            artifacts[str(key)] = value
        else:
            artifacts[str(key)] = str(value)
    files: dict[str, str] = {}
    raw_files = raw.get("files") if isinstance(raw.get("files"), dict) else {}
    for key, value in {**artifacts, **raw_files}.items():
        if isinstance(value, str) and value.strip():
            files[str(key)] = value
    workdir = artifacts.get("workdir") or raw.get("workdir")
    artifacts_dir = artifacts.get("artifacts_dir")
    if isinstance(workdir, str) and workdir.strip():
        workdir_path = Path(workdir)
        if not artifacts_dir:
            artifacts_dir = str(workdir_path / "artifacts")
            artifacts["artifacts_dir"] = artifacts_dir
        for name, relative in STANDARD_ARTIFACT_RELATIVE.items():
            if name in raw_artifacts:
                continue  # already declared by the pipeline (possibly explicitly null -> skipped)
            if name not in files:
                files[name] = str(workdir_path / relative)
        files.setdefault("workdir", str(workdir_path))
        if isinstance(artifacts_dir, str):
            files.setdefault("artifacts_dir", artifacts_dir)

    source = raw.get("source") if isinstance(raw.get("source"), dict) else {}
    payload_result: dict[str, Any] = {
        "source": source,
        "transcript": raw.get("transcript") if isinstance(raw.get("transcript"), dict) else {},
        "summary": raw.get("summary") if isinstance(raw.get("summary"), dict) else {},
        "calibration": raw.get("calibration") if isinstance(raw.get("calibration"), dict) else None,
        "artifacts": artifacts,
        "files": files,
        "rendered": raw.get("rendered") if isinstance(raw.get("rendered"), str) else "",
        "diagnostics": raw.get("diagnostics") if isinstance(raw.get("diagnostics"), list) else [],
        "failure_chain": raw.get("failure_chain") if isinstance(raw.get("failure_chain"), list) else [],
        "error_summary": raw.get("error_summary")
        if isinstance(raw.get("error_summary"), dict)
        else {"has_issues": False, "headline": "", "items": []},
    }
    payload = {"schema_version": "1", "ok": True, "result": payload_result}

    summary_projected = summary_projection(payload_result)
    summary = summary_projected["summary"]
    degradation = summary.get("degradation") if isinstance(summary.get("degradation"), dict) else {}
    meta = {
        "title": source.get("title") if isinstance(source.get("title"), str) else None,
        "platform": source.get("platform") if isinstance(source.get("platform"), str) else None,
        "workdir": workdir if isinstance(workdir, str) else None,
        "summary_provider": summary.get("provider") if isinstance(summary.get("provider"), str) else None,
        "degraded": bool(degradation.get("degraded")) if degradation else None,
    }
    return payload, meta


def _resolve_failed_workdir(
    store: AgentStore, job_id: str, data_dir: Path
) -> tuple[str | None, str | None]:
    """Find the workdir that actually holds this job's checkpoint after a failure.

    The real pipeline may move its staging workdir to a titled final directory.
    When the recorded path no longer exists we search top-level data dirs for a
    run_state.json whose `source` matches the job, preferring a saved title.
    """
    job = store.get_job(job_id)
    if job is None:
        return None, None
    recorded = job.workdir
    title = job.title
    if recorded and Path(recorded).is_dir():
        return recorded, title
    skipped = {"agent", "_staging", "models", ".vivid"}
    try:
        children = [child for child in data_dir.iterdir() if child.is_dir()]
    except OSError:
        return recorded, title
    best: tuple[float, str, str | None] | None = None
    for child in children:
        if child.name in skipped:
            continue
        checkpoint = child / "artifacts" / "run_state.json"
        try:
            if not checkpoint.is_file():
                continue
            state = json.loads(checkpoint.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            continue
        if not isinstance(state, dict) or state.get("source") != job.source:
            continue
        state_title = state.get("title") if isinstance(state.get("title"), str) else None
        if title and state_title and state_title != title:
            continue
        try:
            mtime = checkpoint.stat().st_mtime
        except OSError:
            mtime = 0.0
        if best is None or mtime > best[0]:
            best = (mtime, str(child), state_title)
    if best is not None:
        return best[1], best[2] or title
    return recorded, title


def write_result_file(data_dir: Path, job_id: str, payload: dict[str, Any]) -> Path:
    run_dir = Path(data_dir) / "agent" / "jobs" / job_id
    run_dir.mkdir(parents=True, exist_ok=True)
    result_path = run_dir / "result.json"
    temp_path = run_dir / f"result.json.tmp.{os.getpid()}"
    temp_path.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    os.replace(temp_path, result_path)
    return result_path


def run_worker(
    *,
    db_path: Path | str,
    data_dir: Path | str,
    job_id: str,
    runner: str | Callable[..., Any] | None = None,
    max_workers: int | None = None,
) -> int:
    """Execute one queued job. Returns a process exit code (0 for expected exits)."""
    store = AgentStore(Path(db_path))
    store.initialize()
    data_dir_path = Path(data_dir)
    pid = os.getpid()
    job = store.get_job(job_id)
    if job is None:
        print(f"[agent_worker] job not found: {job_id}", file=sys.stderr)
        return 2

    store.register_worker(job_id, pid)
    stop_event = threading.Event()

    def heartbeat_loop() -> None:
        while not stop_event.wait(2.0):
            try:
                if not store.heartbeat(job_id, pid):
                    return
            except sqlite3.Error:
                continue

    heartbeat_thread = threading.Thread(target=heartbeat_loop, name="agent-heartbeat", daemon=True)
    heartbeat_thread.start()

    last_stage = "preparing"
    try:
        workers = resolve_max_workers(max_workers)
        # Wait for a concurrency slot. While queued we keep our pid + heartbeat fresh.
        while True:
            state = store.try_claim(job_id, pid, workers)
            if state == "claimed":
                break
            if state in {"missing", "not_ready"}:
                return 0
            stop_event.wait(0.25)

        job = store.get_job(job_id)
        if job is None:
            return 0
        request = job.request
        last_stage = "preparing"

        def event_callback(stage: str, message: str, data: dict[str, Any] | None = None) -> None:
            nonlocal last_stage
            last_stage = str(stage or last_stage)
            cleaned: dict[str, Any] | None = None
            if data is not None:
                try:
                    cleaned = redact_secrets(jsonable(data), max_string=4000)
                except Exception:  # noqa: BLE001 - event data must never break the pipeline
                    cleaned = {"note": "event data omitted"}
                if not isinstance(cleaned, dict):
                    cleaned = {"data": cleaned}
            try:
                current = store.get_job(job_id)
                current_progress = current.progress if current is not None else 15
                progress = progress_for_stage(last_stage, current_progress)
                workdir_hint: str | None = None
                title_hint: str | None = None
                platform_hint: str | None = None
                if isinstance(cleaned, dict):
                    if isinstance(cleaned.get("workdir"), str) and cleaned["workdir"].strip():
                        workdir_hint = cleaned["workdir"]
                    if last_stage in {"title", "title_from_summary"} and isinstance(cleaned.get("title"), str):
                        title_hint = cleaned["title"] or None
                    if isinstance(cleaned.get("platform"), str) and cleaned["platform"].strip():
                        platform_hint = cleaned["platform"]
                store.record_progress(
                    job_id,
                    pid,
                    stage=last_stage,
                    message=redact_secrets(str(message or ""), max_string=2000),
                    data=cleaned,
                    progress=progress,
                    workdir=workdir_hint,
                    title=title_hint,
                    platform=platform_hint,
                )
            except sqlite3.Error as exc:  # pragma: no cover - transient DB contention
                print(f"[agent_worker] event write failed: {exc}", file=sys.stderr)

        try:
            from ..config import load_settings
            from ..runtime_factory import build_runtime_options

            settings = load_settings()
            settings.data_dir = data_dir_path
            options = build_runtime_options(settings, request)
            runner_fn = resolve_runner(runner)
        except Exception as exc:  # noqa: BLE001
            traceback.print_exc()
            error = map_worker_exception(exc, stage=last_stage)
            store.finish_failed(job_id, pid, error)
            return 1

        try:
            result = runner_fn(options, event_callback=event_callback)
        except Exception as exc:  # noqa: BLE001
            traceback.print_exc()
            error = map_worker_exception(exc, stage=last_stage)
            failed_workdir, failed_title = _resolve_failed_workdir(store, job_id, data_dir_path)
            store.finish_failed(
                job_id,
                pid,
                error,
                workdir=failed_workdir,
                title=failed_title,
            )
            return 1

        try:
            payload, meta = serialize_result(result, data_dir=data_dir_path, job_id=job_id)
            result_path = write_result_file(data_dir_path, job_id, payload)
        except Exception as exc:  # noqa: BLE001
            traceback.print_exc()
            error = map_worker_exception(exc, stage=last_stage)
            store.finish_failed(job_id, pid, error)
            return 1

        store.finish_completed(
            job_id,
            pid,
            result_path=str(result_path),
            title=meta.get("title"),
            platform=meta.get("platform"),
            workdir=meta.get("workdir"),
            summary_provider=meta.get("summary_provider"),
            degraded=meta.get("degraded"),
        )
        return 0
    except Exception:  # noqa: BLE001 - last-resort worker guard
        traceback.print_exc()
        try:
            error = map_worker_exception(RuntimeError("worker crashed"), stage=last_stage)
            store.finish_failed(job_id, pid, error)
        except Exception:  # noqa: BLE001
            pass
        return 1
    finally:
        stop_event.set()
        heartbeat_thread.join(timeout=1.0)
        try:
            store.clear_worker_pid(job_id, pid)
        except sqlite3.Error:
            pass
