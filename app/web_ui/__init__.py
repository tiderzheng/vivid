from __future__ import annotations

"""Small UI-support API layer for the new Vite SPA.

Only job artifact browsing is added here; task CRUD, events, preferences,
Bilibili auth and the model catalog keep using their existing endpoints
(``/api/jobs*``, ``/api/preferences/*``, ``/api/bilibili/*``, ``/api/models/*``).
Artifact names are resolved against the job's own workdir only.
"""

import mimetypes
import os
from pathlib import Path
from typing import Any

from fastapi import APIRouter, Request
from fastapi.responses import FileResponse, JSONResponse

router = APIRouter(prefix="/api/ui", tags=["ui"])

STANDARD_ARTIFACT_RELATIVE: dict[str, str] = {
    "quickread_markdown": "artifacts/quickread.md",
    "transcript_text": "artifacts/transcript.txt",
    "transcript_segments_json": "artifacts/transcript.segments.json",
    "summary_markdown": "artifacts/summary.md",
    "summary_json": "artifacts/summary.json",
    "metadata_json": "artifacts/metadata.json",
    "checkpoint_json": "artifacts/run_state.json",
    "calibrated_cn_markdown": "artifacts/calibrated_cn.md",
    "calibrated_en_markdown": "artifacts/calibrated_en.md",
    "vector_source_dir": "artifacts/vector_source",
    "vector_document_json": "artifacts/vector_source/document.json",
    "vector_chunks_jsonl": "artifacts/vector_source/chunks.jsonl",
    "vector_manifest_json": "artifacts/vector_source/manifest.json",
    "thumbnail_png": "artifacts/thumbnail.png",
}

TEXT_MEDIA_TYPES = frozenset(
    {
        "application/json",
        "application/x-ndjson",
        "application/x-subrip",
        "text/plain",
        "text/markdown",
        "text/csv",
        "text/vtt",
        "text/html",
        "application/xml",
        "text/xml",
    }
)

_EXTRA_MEDIA_TYPES = {
    ".md": "text/markdown",
    ".markdown": "text/markdown",
    ".txt": "text/plain",
    ".json": "application/json",
    ".jsonl": "application/x-ndjson",
    ".ndjson": "application/x-ndjson",
    ".srt": "application/x-subrip",
    ".vtt": "text/vtt",
    ".csv": "text/csv",
    ".png": "image/png",
    ".jpg": "image/jpeg",
    ".jpeg": "image/jpeg",
    ".gif": "image/gif",
    ".webp": "image/webp",
    ".mp4": "video/mp4",
    ".mkv": "video/x-matroska",
    ".webm": "video/webm",
    ".mp3": "audio/mpeg",
    ".m4a": "audio/mp4",
    ".wav": "audio/wav",
}


def _error(status: int, code: str, message: str, details: dict[str, Any] | None = None) -> JSONResponse:
    error: dict[str, Any] = {"code": code, "message": message}
    if details:
        error["details"] = details
    return JSONResponse(status_code=status, content={"ok": False, "error": error})


def _media_type_for(path: Path) -> str:
    suffix = path.suffix.lower()
    if suffix in _EXTRA_MEDIA_TYPES:
        return _EXTRA_MEDIA_TYPES[suffix]
    guessed, _ = mimetypes.guess_type(str(path))
    return guessed or "application/octet-stream"


def _is_text_media(media_type: str) -> bool:
    return media_type in TEXT_MEDIA_TYPES or media_type.startswith("text/")


def _is_within(path: Path, root: Path) -> bool:
    try:
        path.relative_to(root)
        return True
    except ValueError:
        return False


def resolve_job_artifacts(job: dict[str, Any]) -> tuple[Path | None, dict[str, dict[str, Any]]]:
    """Resolve the artifact table for one WebJobRecord dict.

    Returns ``(workdir, artifacts_by_name)``. Only paths inside the job's
    workdir are listed; everything else (including path traversal or
    symlink escapes) is ignored.
    """
    raw_workdir = job.get("workdir")
    result = job.get("result") if isinstance(job.get("result"), dict) else {}
    files = result.get("files") if isinstance(result.get("files"), dict) else {}
    artifacts_meta = result.get("artifacts") if isinstance(result.get("artifacts"), dict) else {}
    if not raw_workdir:
        raw_workdir = files.get("workdir") or artifacts_meta.get("workdir")
    if not raw_workdir:
        return None, {}
    try:
        workdir = Path(str(raw_workdir)).expanduser().resolve()
    except OSError:
        return None, {}
    if not workdir.is_dir():
        return workdir, {}

    raw_candidates: dict[str, str] = {}
    for key, value in (*files.items(), *artifacts_meta.items()):
        if not isinstance(value, str) or not value.strip():
            continue
        raw_candidates.setdefault(str(key), value)
    for name, relative in STANDARD_ARTIFACT_RELATIVE.items():
        if name in raw_candidates:
            continue
        candidate = workdir / relative
        try:
            if candidate.exists():
                raw_candidates[name] = str(candidate)
        except OSError:
            continue
    for name in ("workdir", "artifacts_dir"):
        raw_candidates.setdefault(name, str(workdir if name == "workdir" else workdir / "artifacts"))

    table: dict[str, dict[str, Any]] = {}
    for name, raw in raw_candidates.items():
        try:
            candidate = Path(raw).expanduser()
            if not candidate.is_absolute():
                candidate = workdir / candidate
            resolved = candidate.resolve()
        except OSError:
            continue
        if resolved != workdir and not _is_within(resolved, workdir):
            continue
        try:
            exists = resolved.exists()
            is_dir = resolved.is_dir() if exists else False
            size = resolved.stat().st_size if exists and not is_dir else None
        except OSError:
            exists, is_dir, size = False, False, None
        media_type = None if is_dir else _media_type_for(resolved)
        try:
            relative_path = os.path.relpath(str(resolved), str(workdir))
        except ValueError:
            relative_path = str(resolved)
        table[str(name)] = {
            "name": str(name),
            "kind": "dir" if is_dir else "file",
            "path": str(resolved),
            "relative_path": relative_path.replace("\\", "/"),
            "media_type": media_type,
            "exists": bool(exists),
            "bytes": size,
            "text": bool(_is_text_media(media_type)) if media_type else False,
        }
    return workdir, table


def _job_or_error(job_id: str) -> tuple[dict[str, Any] | None, JSONResponse | None]:
    from ..web import get_job_manager, load_settings

    settings = load_settings()
    manager = get_job_manager(settings)
    job = manager.get_job(job_id)
    if job is None:
        return None, _error(404, "job_not_found", f"Job not found: {job_id}", {"job_id": job_id})
    return job, None


@router.get("/jobs/{job_id}/artifacts")
async def list_job_artifacts(job_id: str) -> Any:
    job, error = _job_or_error(job_id)
    if error is not None:
        return error
    assert job is not None
    workdir, table = resolve_job_artifacts(job)
    items = [table[name] for name in sorted(table)]
    return {
        "ok": True,
        "job_id": job_id,
        "workdir": str(workdir) if workdir is not None else None,
        "artifacts": items,
    }


def _resolve_artifact(job_id: str, name: str) -> tuple[dict[str, Any] | None, Path | None, JSONResponse | None]:
    job, error = _job_or_error(job_id)
    if error is not None:
        return None, None, error
    assert job is not None
    _workdir, table = resolve_job_artifacts(job)
    entry = table.get(name)
    if entry is None:
        return None, None, _error(
            404,
            "artifact_not_found",
            f"Artifact not found: {name}",
            {"name": name, "available": sorted(table)},
        )
    path = Path(entry["path"])
    if not entry["exists"] or (entry["kind"] != "dir" and not path.is_file()):
        return None, None, _error(404, "artifact_not_found", f"Artifact not found: {name}", {"name": name})
    return entry, path, None


def _read_text_bounded(path: Path, max_bytes: int) -> tuple[str, int]:
    """Read at most ``max_bytes`` of UTF-8 text, trimming an incomplete tail."""
    size = path.stat().st_size
    with open(path, "rb") as handle:
        raw = handle.read(max_bytes + 4)
    truncated = size > max_bytes
    chunk = raw[:max_bytes] if truncated else raw
    try:
        content = chunk.decode("utf-8")
    except UnicodeDecodeError as exc:
        if truncated and exc.end >= len(chunk):
            # The cut landed inside a multi-byte character: back off to the
            # last complete character instead of rejecting a valid text file.
            content = chunk[: exc.start].decode("utf-8")
        else:
            raise
    return content, size


@router.get("/jobs/{job_id}/artifacts/{name}/preview")
async def preview_job_artifact(job_id: str, name: str, request: Request) -> Any:
    entry, path, error = _resolve_artifact(job_id, name)
    if error is not None:
        return error
    assert entry is not None and path is not None
    if entry["kind"] == "dir":
        return _error(400, "artifact_not_file", f"Artifact is a directory: {name}", {"name": name})
    if not entry["text"]:
        return _error(415, "artifact_not_text", f"Artifact is not a text artifact: {name}", {"name": name})
    raw_limit = request.query_params.get("max_bytes")
    max_bytes = 200_000
    if raw_limit is not None:
        try:
            max_bytes = int(raw_limit)
        except ValueError:
            return _error(400, "invalid_argument", "max_bytes must be an integer", {"param": "max_bytes"})
        if max_bytes < 1 or max_bytes > 1_048_576:
            return _error(400, "invalid_argument", "max_bytes must be between 1 and 1048576", {"param": "max_bytes"})
    try:
        content, size = _read_text_bounded(path, max_bytes)
    except UnicodeDecodeError:
        return _error(415, "artifact_not_text", f"Artifact is not valid UTF-8 text: {name}", {"name": name})
    except OSError:
        return _error(404, "artifact_not_found", f"Artifact could not be read: {name}", {"name": name})
    return {
        "ok": True,
        "job_id": job_id,
        "name": entry["name"],
        "path": entry["path"],
        "relative_path": entry["relative_path"],
        "media_type": entry["media_type"],
        "bytes": int(size),
        "truncated": len(content.encode("utf-8")) < int(size),
        "content": content,
    }


@router.get("/jobs/{job_id}/artifacts/{name}/download")
async def download_job_artifact(job_id: str, name: str) -> Any:
    entry, path, error = _resolve_artifact(job_id, name)
    if error is not None:
        return error
    assert entry is not None and path is not None
    if entry["kind"] == "dir":
        return _error(400, "artifact_not_file", f"Artifact is a directory: {name}", {"name": name})
    media_type = entry.get("media_type") or "application/octet-stream"
    return FileResponse(path, media_type=media_type, filename=path.name)


@router.get("/models/resolve/{role}")
async def resolve_model_preview(role: str, request: Request) -> Any:
    """Budget/wire preview for one role with optional non-persistent overrides.

    Thin UI adapter over the shared W4 ``models_resolve_payload`` service so the
    settings page can preview ``llm_max_chars`` / ``reasoning`` / ``model``
    changes without saving them to the catalog.  String query values are parsed
    here (HTTP query params are always strings).
    """
    from ..agent.errors import AgentError
    from ..agent.service import models_resolve_payload
    from ..web import load_settings

    raw_chars = request.query_params.get("llm_max_chars")
    llm_max_chars: int | None = None
    if raw_chars is not None and raw_chars.strip() != "":
        try:
            llm_max_chars = int(raw_chars)
        except ValueError:
            return _error(400, "invalid_argument", "llm_max_chars must be an integer >= 0 (0 = auto)", {"param": "llm_max_chars"})
        if llm_max_chars < 0:
            return _error(400, "invalid_argument", "llm_max_chars must be an integer >= 0 (0 = auto)", {"param": "llm_max_chars"})
    reasoning = request.query_params.get("reasoning") or None
    model = request.query_params.get("model") or None
    try:
        payload = models_resolve_payload(load_settings(), role, reasoning=reasoning, llm_max_chars=llm_max_chars, model=model)
    except AgentError as exc:
        status = {3: 404, 4: 409}.get(exc.exit_code, 400)
        return _error(status, exc.code, exc.message, exc.details)
    if not isinstance(payload, dict) or not payload.get("resolved"):
        details = {"role": role}
        if isinstance(payload, dict) and payload.get("selection_errors"):
            details["selection_errors"] = payload["selection_errors"]
        return _error(404, "no_model_selected", f"No usable model is selected for role '{role}'", details)
    return {"ok": True, **payload}
