from __future__ import annotations

import codecs
import json
import mimetypes
import os
from pathlib import Path
from typing import Any

from ..services.run_state import (
    available_resume_stages,
    load_run_state,
    suggested_resume_stage,
)
from .errors import TERMINAL_STATUSES, AgentError

TEXT_MEDIA_TYPES: frozenset[str] = frozenset(
    {
        "text/markdown",
        "text/plain",
        "application/json",
        "application/x-ndjson",
        "application/x-subrip",
        "text/vtt",
        "text/csv",
        "text/html",
        "text/xml",
        "application/xml",
        "text/javascript",
        "application/javascript",
    }
)

_EXTRA_MEDIA_TYPES: dict[str, str] = {
    ".md": "text/markdown",
    ".markdown": "text/markdown",
    ".txt": "text/plain",
    ".json": "application/json",
    ".jsonl": "application/x-ndjson",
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
    ".wav": "audio/wav",
    ".mp3": "audio/mpeg",
    ".m4a": "audio/mp4",
    ".pdf": "application/pdf",
}

# Standard artifact names -> relative path under artifacts/ (or workdir for dirs).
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
}


def default_result_path(data_dir: Path, job_id: str) -> Path:
    return Path(data_dir) / "agent" / "jobs" / job_id / "result.json"


def media_type_for(path: Path) -> str:
    suffix = path.suffix.lower()
    if suffix in _EXTRA_MEDIA_TYPES:
        return _EXTRA_MEDIA_TYPES[suffix]
    guessed, _ = mimetypes.guess_type(str(path))
    return guessed or "application/octet-stream"


def is_text_media(media_type: str) -> bool:
    return media_type in TEXT_MEDIA_TYPES or media_type.startswith("text/")


# --------------------------------------------------------------------------- transcript
def noisy_segment_fallback(index: int, segment: dict[str, Any]) -> dict[str, Any]:
    return {
        "index": int(segment.get("index", index)) if isinstance(segment.get("index"), (int, float)) else index,
        "start_ms": int(segment.get("start_ms") or 0),
        "end_ms": int(segment.get("end_ms") if segment.get("end_ms") is not None else segment.get("start_ms") or 0),
        "text": str(segment.get("text") or ""),
        "source": str(segment.get("source") or "unknown"),
        "chunk_index": segment.get("chunk_index"),
        "confidence": segment.get("confidence"),
    }


def normalize_segment(index: int, segment: Any) -> dict[str, Any]:
    if not isinstance(segment, dict):
        return {
            "index": index,
            "start_ms": 0,
            "end_ms": 0,
            "text": str(segment or ""),
            "source": "unknown",
            "chunk_index": None,
            "confidence": None,
        }
    start = segment.get("start_ms")
    end = segment.get("end_ms")
    start_ms = int(start) if isinstance(start, (int, float)) and not isinstance(start, bool) else 0
    end_ms = int(end) if isinstance(end, (int, float)) and not isinstance(end, bool) else start_ms
    if end_ms < start_ms:
        end_ms = start_ms
    idx = segment.get("index")
    index_value = int(idx) if isinstance(idx, (int, float)) and not isinstance(idx, bool) else index
    return {
        "index": index_value,
        "start_ms": start_ms,
        "end_ms": end_ms,
        "text": str(segment.get("text") or ""),
        "source": str(segment.get("source") or "unknown"),
        "chunk_index": segment.get("chunk_index"),
        "confidence": segment.get("confidence"),
    }


def _covered_ms(segments: list[dict[str, Any]]) -> int | None:
    if not segments:
        return None
    return max(int(seg["end_ms"]) for seg in segments) - min(int(seg["start_ms"]) for seg in segments)


def _load_segments_artifact(workdir: Path | None) -> dict[str, Any] | None:
    if not workdir:
        return None
    path = Path(workdir) / "artifacts" / "transcript.segments.json"
    try:
        if not path.is_file():
            return None
        payload = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    return payload if isinstance(payload, dict) else None


def transcript_projection(result: dict[str, Any], workdir: Path | None) -> dict[str, Any]:
    """Return normalized transcript dict with timeline/segments/legacy applied."""
    raw = result.get("transcript") if isinstance(result.get("transcript"), dict) else {}
    raw_segments = raw.get("segments") if isinstance(raw.get("segments"), list) else []
    segments = [normalize_segment(index, seg) for index, seg in enumerate(raw_segments)]
    timeline = raw.get("timeline") if isinstance(raw.get("timeline"), dict) else None
    projected: dict[str, Any] = dict(raw)
    if timeline is None:
        artifact = _load_segments_artifact(workdir)
        if artifact is not None:
            if isinstance(artifact.get("timeline"), dict):
                timeline = artifact["timeline"]
            if not segments and isinstance(artifact.get("segments"), list):
                segments = [
                    normalize_segment(index, seg) for index, seg in enumerate(artifact["segments"])
                ]
    if timeline is None:
        if segments:
            timeline = {
                "unit": "milliseconds",
                "status": "available",
                "source": segments[0].get("source") or "mixed",
                "segment_count": len(segments),
                "covered_ms": _covered_ms(segments),
                "media_duration_ms": None,
                "reason": None,
                "legacy": True,
            }
        else:
            timeline = {
                "unit": "milliseconds",
                "status": "unavailable",
                "source": "none",
                "segment_count": 0,
                "covered_ms": None,
                "media_duration_ms": None,
                "reason": "legacy_payload",
                "legacy": True,
            }
    else:
        timeline = dict(timeline)
        timeline.setdefault("unit", "milliseconds")
        timeline.setdefault("status", "available" if segments else "unavailable")
        default_source = "none"
        if segments:
            sources = {str(seg.get("source") or "unknown") for seg in segments}
            default_source = segments[0].get("source") or ("mixed" if len(sources) > 1 else "unknown")
        timeline.setdefault("source", default_source)
        timeline.setdefault("segment_count", len(segments))
        timeline.setdefault("covered_ms", _covered_ms(segments))
        timeline.setdefault("media_duration_ms", None)
        timeline.setdefault("reason", None)
        timeline.setdefault("legacy", False)
    projected["timeline"] = timeline
    projected["segments"] = segments
    projected["text"] = str(raw.get("text") or "")
    projected["acquisition_method"] = str(raw.get("acquisition_method") or "")
    return projected


def transcript_view(
    job_id: str,
    transcript: dict[str, Any],
    *,
    include_segments: bool,
    offset: int,
    limit: int,
) -> dict[str, Any]:
    segments: list[dict[str, Any]] = list(transcript.get("segments") or [])
    total = len(segments)
    page: list[dict[str, Any]] = []
    next_offset: int | None = None
    if include_segments:
        page = segments[offset : offset + limit]
        consumed = offset + len(page)
        next_offset = consumed if consumed < total else None
    return {
        "job_id": job_id,
        "status": "completed",
        "text": transcript.get("text") or "",
        "acquisition_method": transcript.get("acquisition_method") or "",
        "timeline": transcript.get("timeline"),
        "segments": page,
        "segments_total": total,
        "next_segment_offset": next_offset,
    }


def segments_view(
    job_id: str,
    transcript: dict[str, Any],
    *,
    offset: int,
    limit: int,
) -> dict[str, Any]:
    segments: list[dict[str, Any]] = list(transcript.get("segments") or [])
    total = len(segments)
    page = segments[offset : offset + limit]
    consumed = offset + len(page)
    next_offset = consumed if consumed < total else None
    return {
        "job_id": job_id,
        "timeline": transcript.get("timeline"),
        "segments": page,
        "total": total,
        "next_offset": next_offset,
    }


# --------------------------------------------------------------------------- summary / degradation
def _synthesized_degradation(provider: str) -> dict[str, Any]:
    fallback = provider == "rule-based fallback"
    return {
        "degraded": fallback,
        "provider_fallback": fallback,
        "strategy": "rule_based_fallback" if fallback else "unknown",
        "truncated": None,
        "coverage": {
            "complete": None,
            "chunks_total": None,
            "chunks_used": None,
            "input_chars": None,
            "covered_chars": None,
        },
        "reasons": [
            {
                "code": "legacy_payload",
                "message": "摘要结果早于 degradation 元数据；截断状态未知",
            }
        ],
        "legacy": True,
    }


def degradation_for(payload: dict[str, Any] | None, *, kind: str = "summary") -> tuple[dict[str, Any], bool]:
    """Return (degradation, synthesized)."""
    if not isinstance(payload, dict):
        return _synthesized_degradation(""), True
    raw = payload.get("degradation")
    if isinstance(raw, dict):
        return raw, False
    return _synthesized_degradation(str(payload.get("provider") or "")), True


def summary_projection(result: dict[str, Any]) -> dict[str, Any]:
    raw_summary = result.get("summary") if isinstance(result.get("summary"), dict) else {}
    summary = dict(raw_summary)
    degradation, summary_legacy = degradation_for(summary, kind="summary")
    summary["degradation"] = degradation

    raw_calibration = result.get("calibration")
    calibration: dict[str, Any] | None = None
    calibration_legacy = False
    if isinstance(raw_calibration, dict):
        calibration = dict(raw_calibration)
        cal_degradation, calibration_legacy = degradation_for(calibration, kind="calibration")
        calibration["degradation"] = cal_degradation
    return {
        "summary": summary,
        "calibration": calibration,
        "legacy": bool(summary_legacy or calibration_legacy),
    }


def summary_view(job_id: str, result: dict[str, Any]) -> dict[str, Any]:
    projected = summary_projection(result)
    return {
        "job_id": job_id,
        "summary": projected["summary"],
        "calibration": projected["calibration"],
    }


# --------------------------------------------------------------------------- artifacts
def result_workdir(result: dict[str, Any], record_workdir: str | None = None) -> Path | None:
    artifacts = result.get("artifacts") if isinstance(result.get("artifacts"), dict) else {}
    raw = artifacts.get("workdir") or record_workdir or (result.get("files") or {}).get("workdir")
    if not raw:
        return None
    try:
        return Path(str(raw)).expanduser().resolve()
    except OSError:
        return Path(str(raw)).expanduser()


def artifact_files(result: dict[str, Any], workdir: Path | None) -> dict[str, str]:
    files: dict[str, str] = {}
    artifacts = result.get("artifacts") if isinstance(result.get("artifacts"), dict) else {}
    raw_files = result.get("files") if isinstance(result.get("files"), dict) else {}
    for name, value in raw_files.items():
        if isinstance(value, str) and value.strip():
            files[str(name)] = value
    for name, value in artifacts.items():
        if name in files:
            continue
        if isinstance(value, str) and value.strip():
            files[str(name)] = value
    if workdir is not None:
        for name, relative in STANDARD_ARTIFACT_RELATIVE.items():
            if name in files:
                continue
            candidate = workdir / relative
            if candidate.exists():
                files[name] = str(candidate)
        for extra_name in ("workdir", "artifacts_dir"):
            if extra_name not in files:
                files[extra_name] = str(workdir if extra_name == "workdir" else workdir / "artifacts")
    return files


def artifacts_view(result: dict[str, Any], job_id: str, record_workdir: str | None = None) -> dict[str, Any]:
    workdir = result_workdir(result, record_workdir)
    files = artifact_files(result, workdir)
    items: list[dict[str, Any]] = []
    for name in sorted(files):
        raw_path = files[name]
        target = Path(raw_path).expanduser()
        if not target.is_absolute() and workdir is not None:
            target = workdir / target
        try:
            exists = target.exists()
        except OSError:
            exists = False
        is_dir = False
        try:
            is_dir = target.is_dir()
        except OSError:
            is_dir = False
        media_type = None if is_dir else media_type_for(target)
        size: int | None = None
        if exists and not is_dir:
            try:
                size = target.stat().st_size
            except OSError:
                size = None
        relative_path: str
        if workdir is not None:
            try:
                relative_path = os.path.relpath(str(target), str(workdir))
            except ValueError:
                relative_path = str(target)
        else:
            relative_path = name
        items.append(
            {
                "name": name,
                "kind": "dir" if is_dir else "file",
                "path": str(target),
                "relative_path": relative_path,
                "media_type": media_type,
                "exists": bool(exists),
                "bytes": size,
                "text": bool(is_text_media(media_type)) if media_type else False,
            }
        )
    return {
        "job_id": job_id,
        "workdir": str(workdir) if workdir is not None else None,
        "artifacts": items,
    }


def _is_within(path: Path, root: Path) -> bool:
    try:
        path.relative_to(root)
        return True
    except ValueError:
        return False


def resolve_artifact(
    result: dict[str, Any],
    *,
    name: str,
    record_workdir: str | None = None,
    for_export: bool = False,
) -> tuple[Path, Path, dict[str, str]]:
    """Resolve and validate an artifact path inside the job workdir."""
    workdir = result_workdir(result, record_workdir)
    files = artifact_files(result, workdir)
    if workdir is None:
        if for_export:
            raise AgentError("artifact_not_found", f"Artifact not found: {name}", details={"name": name, "available": sorted(files)})
        raise AgentError(
            "artifact_not_found",
            f"Artifact not found: {name}",
            details={"name": name, "available": sorted(files)},
        )
    workdir_resolved = workdir.resolve()
    if name not in files:
        # Names that look like paths are boundary violations regardless of membership.
        if "/" in name or "\\" in name or ".." in name:
            raise AgentError(
                "artifact_outside_workdir",
                "Artifact path escapes the job workdir",
                details={"name": name},
            )
        raise AgentError(
            "artifact_not_found",
            f"Artifact not found: {name}",
            details={"name": name, "available": sorted(files)},
        )
    raw_path = files[name]
    candidate = Path(raw_path).expanduser()
    if not candidate.is_absolute():
        candidate = workdir_resolved / candidate
    try:
        resolved = candidate.resolve()
    except OSError as exc:
        raise AgentError(
            "artifact_outside_workdir",
            "Artifact path could not be resolved inside the job workdir",
            details={"name": name},
        ) from exc
    if resolved == workdir_resolved or not _is_within(resolved, workdir_resolved):
        raise AgentError(
            "artifact_outside_workdir",
            "Artifact path escapes the job workdir",
            details={"name": name},
        )
    if not resolved.exists():
        raise AgentError(
            "artifact_not_found",
            f"Artifact not found: {name}",
            details={"name": name, "available": sorted(files)},
        )
    if resolved.is_dir():
        raise AgentError(
            "artifact_not_file",
            f"Artifact is a directory: {name}",
            details={"name": name},
        )
    if not resolved.is_file():
        raise AgentError(
            "artifact_not_found",
            f"Artifact not found: {name}",
            details={"name": name, "available": sorted(files)},
        )
    return resolved, workdir_resolved, files


_TEXT_VALIDATION_CHUNK_BYTES = 65536


def _read_validated_utf8_prefix(path: Path, *, max_bytes: int) -> tuple[int, bytes]:
    """Validate the whole file as strict UTF-8 text; return (size, first max_bytes bytes).

    Reading the complete file in streaming chunks (incremental decoder) means an
    invalid byte sequence or NUL byte anywhere in the artifact still identifies
    it as non-text, even when it lies beyond the returned prefix. A trailing
    multi-byte sequence cut by the byte budget is expected here and is handled
    by ``_trim_incomplete_utf8_tail`` after this function returns.
    """
    validator = codecs.getincrementaldecoder("utf-8")("strict")
    size = 0
    prefix = bytearray()
    with open(path, "rb") as handle:
        while True:
            chunk = handle.read(_TEXT_VALIDATION_CHUNK_BYTES)
            if not chunk:
                break
            nul_index = chunk.find(b"\x00")
            if nul_index != -1:
                raise UnicodeDecodeError(
                    "utf-8", chunk, nul_index, nul_index + 1, "binary NUL byte"
                )
            validator.decode(chunk, final=False)
            size += len(chunk)
            if len(prefix) < max_bytes:
                prefix.extend(chunk[: max_bytes - len(prefix)])
        # Raises "unexpected end of data" when the file itself ends mid-character.
        validator.decode(b"", final=True)
    return size, bytes(prefix)


def _trim_incomplete_utf8_tail(prefix: bytes) -> bytes:
    """Drop an incomplete trailing UTF-8 sequence from a byte-bounded prefix.

    Only a sequence truncated by the byte budget is removed; any other invalid
    sequence is left in place for the strict decoder to reject.
    """
    try:
        prefix.decode("utf-8")
        return prefix
    except UnicodeDecodeError as exc:
        if (
            exc.reason == "unexpected end of data"
            and exc.end == len(prefix)
            and exc.start >= max(0, len(prefix) - 3)
        ):
            trimmed = prefix[: exc.start]
            trimmed.decode("utf-8")  # must now be complete, valid text
            return trimmed
        raise


def read_artifact_view(
    result: dict[str, Any],
    *,
    job_id: str,
    name: str,
    max_bytes: int,
    record_workdir: str | None = None,
) -> dict[str, Any]:
    resolved, _workdir, _files = resolve_artifact(result, name=name, record_workdir=record_workdir)
    media_type = media_type_for(resolved)
    if not is_text_media(media_type):
        raise AgentError(
            "artifact_not_text",
            f"Artifact is not a text artifact: {name}",
            details={"name": name},
        )
    try:
        size, raw_prefix = _read_validated_utf8_prefix(resolved, max_bytes=max_bytes)
    except UnicodeDecodeError as exc:
        raise AgentError(
            "artifact_not_text",
            f"Artifact is not valid UTF-8 text: {name}",
            details={"name": name},
        ) from exc
    except OSError as exc:
        raise AgentError(
            "artifact_not_found",
            f"Artifact could not be read: {name}",
            details={"name": name},
        ) from exc
    try:
        # Cut on a UTF-8 character boundary: if max_bytes lands inside a
        # multi-byte character (or below the first character's width), the
        # incomplete trailing bytes are dropped and the returned content is a
        # valid (possibly empty) UTF-8 prefix of the artifact.
        safe_prefix = _trim_incomplete_utf8_tail(raw_prefix)
        content = safe_prefix.decode("utf-8")
    except UnicodeDecodeError as exc:
        raise AgentError(
            "artifact_not_text",
            f"Artifact is not valid UTF-8 text: {name}",
            details={"name": name},
        ) from exc
    return {
        "job_id": job_id,
        "name": name,
        "path": str(resolved),
        "media_type": media_type,
        "bytes": int(size),
        "encoding": "utf-8",
        "truncated": size > max_bytes,
        "content": content,
    }


# --------------------------------------------------------------------------- result / job views
def build_result_view(
    job_view: dict[str, Any],
    result_payload: dict[str, Any],
    *,
    include_transcript: bool = False,
    include_rendered: bool = False,
) -> dict[str, Any]:
    raw = result_payload.get("result") if isinstance(result_payload.get("result"), dict) else {}
    workdir = result_workdir(raw, job_view.get("workdir"))
    transcript = transcript_projection(raw, workdir)
    summary_projected = summary_projection(raw)
    source = raw.get("source") if isinstance(raw.get("source"), dict) else {}
    out: dict[str, Any] = {
        "source": {
            "raw_source": source.get("raw_source", job_view.get("source")),
            "platform": source.get("platform", job_view.get("platform")),
            "title": source.get("title", job_view.get("title")),
        },
        "summary": summary_projected["summary"],
        "calibration": summary_projected["calibration"],
        "degradation": {
            "legacy": bool(summary_projected["legacy"]),
            "summary": summary_projected["summary"].get("degradation"),
            "calibration": (
                summary_projected["calibration"].get("degradation")
                if summary_projected["calibration"] is not None
                else None
            ),
        },
        "diagnostics": raw.get("diagnostics") if isinstance(raw.get("diagnostics"), list) else [],
        "failure_chain": raw.get("failure_chain") if isinstance(raw.get("failure_chain"), list) else [],
        "error_summary": raw.get("error_summary")
        if isinstance(raw.get("error_summary"), dict)
        else {"has_issues": False, "headline": "", "items": []},
        "artifacts": raw.get("artifacts") if isinstance(raw.get("artifacts"), dict) else {},
    }
    if include_rendered:
        out["rendered"] = raw.get("rendered") if isinstance(raw.get("rendered"), str) else ""
    if include_transcript:
        out["transcript"] = transcript
    return out


def result_degradation_from_payload(result_payload: dict[str, Any]) -> bool | None:
    raw = result_payload.get("result") if isinstance(result_payload.get("result"), dict) else {}
    try:
        summary = raw.get("summary") if isinstance(raw.get("summary"), dict) else {}
        degradation, _ = degradation_for(summary)
        return bool(degradation.get("degraded"))
    except Exception:  # noqa: BLE001
        return None


def build_job_view(record: Any, data_dir: Path) -> dict[str, Any]:
    """Project a JobRecord into the frozen JobView shape."""
    result_path = record.result_path or str(default_result_path(data_dir, record.job_id))
    result_available = bool(record.status == "completed" and Path(result_path).is_file())

    degraded: bool | None = None
    if record.status == "completed":
        # The projection (including legacy synthesis) is authoritative for the
        # boolean; the cached column is only a fallback when the result is gone.
        if result_available:
            try:
                payload = json.loads(Path(result_path).read_text(encoding="utf-8"))
                degraded = result_degradation_from_payload(payload)
            except (OSError, ValueError):
                degraded = None
        if degraded is None and record.degraded is not None:
            degraded = bool(record.degraded)

    resume_info: dict[str, Any] = {"available": False, "stages": [], "suggested_stage": None}
    if record.status in TERMINAL_STATUSES and record.workdir:
        workdir = Path(record.workdir)
        if workdir.is_dir():
            checkpoint = load_run_state(workdir)
            if checkpoint:
                try:
                    stages = available_resume_stages(checkpoint)
                    suggested = suggested_resume_stage(checkpoint, record.stage)
                except Exception:  # noqa: BLE001
                    stages, suggested = [], None
                resume_info = {
                    "available": bool(stages),
                    "stages": stages,
                    "suggested_stage": suggested,
                }

    error = record.error
    if isinstance(error, dict):
        error_view = {
            "code": error.get("code") or "pipeline_failed",
            "message": str(error.get("message") or ""),
            "retryable": bool(error.get("retryable", False)),
            "stage": str(error.get("stage") or record.stage),
            "details": error.get("details") if isinstance(error.get("details"), dict) else {},
        }
    else:
        error_view = None

    return {
        "job_id": record.job_id,
        "status": record.status,
        "stage": record.stage,
        "progress": int(record.progress),
        "message": record.message,
        "source": record.source,
        "title": record.title,
        "platform": record.platform,
        "created_at": record.created_at,
        "updated_at": record.updated_at,
        "started_at": record.started_at,
        "finished_at": record.finished_at,
        "error": error_view,
        "workdir": record.workdir,
        "parent_job_id": record.parent_job_id,
        "relation": record.relation,
        "idempotency_key": record.idempotency_key,
        "cancel_requested": bool(record.cancel_requested),
        "result_available": result_available,
        "degraded": degraded,
        "resume": resume_info,
    }
