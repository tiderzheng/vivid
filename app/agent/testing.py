from __future__ import annotations

import json
import os
import time
import uuid
from datetime import datetime
from pathlib import Path
from typing import TYPE_CHECKING, Any, Callable

from ..exceptions import VividError
from ..services.quickread_lock import QuickreadLockBusyError
from ..services.run_state import load_run_state, save_run_state

if TYPE_CHECKING:  # pragma: no cover - typing only, keeps the runtime import surface minimal
    from ..models.runtime import RuntimeOptions

EventCallback = Callable[[str, str, dict[str, Any] | None], None]

_FAKE_TRANSCRIPT_TEXT = (
    "这是离线测试生成的逐字段落。第一段说明背景。\n"
    "第二段给出结论：时间轴、降级信息与产物都保持可追溯。"
)


class FakeRunResult:
    """Duck-typed OrchestratorResult used by the offline fake runner."""

    def __init__(self, payload: dict[str, Any]) -> None:
        self._payload = payload

    def to_dict(self) -> dict[str, Any]:
        return json.loads(json.dumps(self._payload, ensure_ascii=False))


def _normal_degradation(text_len: int) -> dict[str, Any]:
    return {
        "degraded": False,
        "provider_fallback": False,
        "strategy": "single_pass",
        "truncated": False,
        "coverage": {
            "complete": True,
            "chunks_total": 1,
            "chunks_used": 1,
            "input_chars": int(text_len),
            "covered_chars": int(text_len),
        },
        "reasons": [],
        "legacy": False,
    }


def _fallback_degradation(text_len: int) -> dict[str, Any]:
    return {
        "degraded": True,
        "provider_fallback": True,
        "strategy": "rule_based_fallback",
        "truncated": False,
        "coverage": {
            "complete": True,
            "chunks_total": 1,
            "chunks_used": 1,
            "input_chars": int(text_len),
            "covered_chars": int(text_len),
        },
        "reasons": [{"code": "summary_provider_not_configured", "message": "fake provider unavailable"}],
        "legacy": False,
    }


def _write_text(path: Path, content: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(content, encoding="utf-8")


def fake_run_quickread(
    options: RuntimeOptions,
    event_callback: EventCallback | None = None,
) -> FakeRunResult:
    """Offline runner implementing the `fake://` source protocol.

    Modes: ``ok`` (default), ``fail``, ``slow``, ``lock``, ``degraded``.
    """
    source = str(options.source or "")
    mode = "ok"
    if source.startswith("fake://"):
        remainder = source[len("fake://") :]
        mode = (remainder.split("?", 1)[0].split("/", 1)[0] or "ok").strip().lower() or "ok"

    diagnostics: list[dict[str, Any]] = []

    def emit(stage: str, message: str, data: dict[str, Any] | None = None) -> None:
        diagnostics.append(
            {
                "timestamp": datetime.now().isoformat(timespec="seconds"),
                "stage": stage,
                "message": message,
                "data": data if data else None,
            }
        )
        if event_callback is not None:
            event_callback(stage, message, data if data else None)

    if mode == "lock":
        emit("prepare", "尝试获取全局锁", {"source": source})
        lock_path = Path(options.data_dir) / ".vivid" / "quickread.lock"
        raise QuickreadLockBusyError(
            "Another Vivid quickread task is already running. "
            f"Lock file: {lock_path} PID: {os.getpid()} Source: fake://other",
            lock_path=lock_path,
            holder_pid=os.getpid(),
            holder_source="fake://other",
            holder_started_at=datetime.now().isoformat(),
        )

    resume_mode = options.resume_workdir is not None
    if resume_mode:
        workdir = Path(options.resume_workdir).expanduser().resolve()  # type: ignore[arg-type]
        workdir.mkdir(parents=True, exist_ok=True)
        resume_state = load_run_state(workdir)
        emit("prepare", "加载断点工作目录", {"source": source, "workdir": str(workdir), "resume_stage": options.resume_stage})
    else:
        workdir = Path(options.data_dir) / "fake_runs" / f"fake_{uuid.uuid4().hex[:10]}"
        workdir.mkdir(parents=True, exist_ok=True)
        resume_state = {}
        emit("prepare", "创建工作目录", {"source": source, "workdir": str(workdir), "resume_stage": None})

    artifacts_dir = workdir / "artifacts"
    artifacts_dir.mkdir(parents=True, exist_ok=True)
    media_path = workdir / "media" / "fake.mp4"
    media_path.parent.mkdir(parents=True, exist_ok=True)
    if not media_path.exists():
        media_path.write_bytes(b"fake-media-bytes")

    title = str(
        resume_state.get("title")
        or options.project_name
        or f"Fake Video {workdir.name}"
    )
    platform = "fake"
    text = _FAKE_TRANSCRIPT_TEXT

    if mode == "fail":
        emit("detect_platform", "识别平台完成", {"platform": platform})
        emit("transcription", "fake transcription started", {"model": options.whisper_model})
        emit("acquire_completed", "文本获取完成", {"acquisition_method": "fake"})
        emit("summarize", "开始生成总结", {"provider": "fake-provider"})
        transcript_payload = _transcript_payload(text, media_path)
        save_run_state(
            workdir,
            {
                "source": source,
                "project_name": options.project_name,
                "output_format": options.output_format,
                "workdir": str(workdir),
                "platform": platform,
                "title": title,
                "media_path": str(media_path),
                "transcript": transcript_payload,
                "last_completed_stage": "transcription",
            },
        )
        raise VividError("fake pipeline failure: simulated summarize failure")

    emit("detect_platform", "识别平台完成", {"platform": platform})
    emit("acquire", "开始获取文本内容", {"source": source})
    emit("transcription", "fake transcription started", {"model": options.whisper_model})
    if mode == "slow":
        emit("acquire_completed", "文本获取完成", {"acquisition_method": "fake"})
        for _ in range(600):
            time.sleep(0.1)
        # Should never complete within the test window.
    emit("acquire_completed", "文本获取完成", {"acquisition_method": "fake"})

    transcript_payload = _transcript_payload(text, media_path)
    summary = _summary_payload(title, mode == "degraded", len(text))
    emit("summarize", "开始生成总结", {"provider": summary["provider"]})
    emit("summary_provider", "调用摘要提供方完成", {"provider": summary["provider"]})
    emit("summarize_completed", "总结生成完成", {"provider": summary["provider"], "degraded": summary["degradation"]["degraded"]})
    calibration = _calibration_payload(mode == "degraded", len(text))
    emit("calibrate", "开始生成校准文本", None)
    emit("calibrate_completed", "校准文本生成完成", {"provider": calibration["provider"]})
    rendered = f"# {title}\n\n{text}\n\n{summary['overview']}\n"
    emit("render", "开始渲染输出", {"output_format": options.output_format})

    quickread_md = artifacts_dir / "quickread.md"
    transcript_txt = artifacts_dir / "transcript.txt"
    segments_json = artifacts_dir / "transcript.segments.json"
    summary_md = artifacts_dir / "summary.md"
    summary_json = artifacts_dir / "summary.json"
    metadata_json = artifacts_dir / "metadata.json"
    checkpoint_json = artifacts_dir / "run_state.json"
    calibrated_cn = artifacts_dir / "calibrated_cn.md"
    calibrated_en = artifacts_dir / "calibrated_en.md"
    vector_source_dir = artifacts_dir / "vector_source"
    vector_document = vector_source_dir / "document.json"
    vector_chunks = vector_source_dir / "chunks.jsonl"
    vector_manifest = vector_source_dir / "manifest.json"
    thumbnail_png = artifacts_dir / "thumbnail.png"

    _write_text(quickread_md, rendered.rstrip() + "\n")
    _write_text(transcript_txt, text.rstrip() + "\n")
    _write_text(
        segments_json,
        json.dumps(
            {
                "schema_version": "1",
                "timeline": transcript_payload["timeline"],
                "segments": transcript_payload["segments"],
            },
            ensure_ascii=False,
            indent=2,
        )
        + "\n",
    )
    _write_text(summary_md, f"# Summary\n\n## 标题\n\n{title}\n\n## 内容概览\n\n{summary['overview']}\n")
    _write_text(
        summary_json,
        json.dumps({**summary, "output_format": options.output_format}, ensure_ascii=False, indent=2) + "\n",
    )
    _write_text(calibrated_cn, f"# 校准中文稿\n\n{text}\n")
    _write_text(calibrated_en, "# Calibrated English\n\nOffline fake calibration draft.\n")
    _write_text(
        vector_document,
        json.dumps(
            {
                "schema_version": "1",
                "source": {"raw_source": source, "platform": platform, "title": title},
                "transcript": transcript_payload,
                "summary": summary,
            },
            ensure_ascii=False,
            indent=2,
        )
        + "\n",
    )
    _write_text(
        vector_chunks,
        json.dumps(
            {
                "chunk_id": 0,
                "kind": "transcript",
                "text": text,
                "metadata": {
                    "start_ms": 0,
                    "end_ms": 42000,
                    "segment_indexes": [0, 1],
                },
            },
            ensure_ascii=False,
        )
        + "\n",
    )
    _write_text(
        vector_manifest,
        json.dumps({"schema_version": "1", "documents": 1, "chunks": 1}, ensure_ascii=False, indent=2) + "\n",
    )
    thumbnail_png.write_bytes(b"\x89PNG\r\n\x1a\n" + bytes(range(256)))

    saved_files = {
        "quickread_markdown": str(quickread_md),
        "transcript_text": str(transcript_txt),
        "transcript_segments_json": str(segments_json),
        "summary_markdown": str(summary_md),
        "summary_json": str(summary_json),
        "metadata_json": str(metadata_json),
        "checkpoint_json": str(checkpoint_json),
        "calibrated_cn_markdown": str(calibrated_cn),
        "calibrated_en_markdown": str(calibrated_en),
        "vector_source_dir": str(vector_source_dir),
        "vector_document_json": str(vector_document),
        "vector_chunks_jsonl": str(vector_chunks),
        "vector_manifest_json": str(vector_manifest),
        "thumbnail_png": str(thumbnail_png),
    }
    artifacts = {
        "workdir": str(workdir),
        "artifacts_dir": str(artifacts_dir),
        **saved_files,
    }
    error_summary = {"has_issues": False, "headline": "", "items": []}
    _write_text(
        metadata_json,
        json.dumps(
            {
                "source": source,
                "platform": platform,
                "title": title,
                "acquisition_method": transcript_payload["acquisition_method"],
                "workdir": str(workdir),
                "media_path": str(media_path),
                "audio_path": None,
                "diagnostics": diagnostics,
                "failure_chain": [],
                "error_summary": error_summary,
                "saved_files": saved_files,
            },
            ensure_ascii=False,
            indent=2,
        )
        + "\n",
    )

    emit("artifacts", "开始写入产物", {"workdir": str(workdir)})
    save_run_state(
        workdir,
        {
            "schema_version": 2,
            "source": source,
            "project_name": options.project_name,
            "output_format": options.output_format,
            "workdir": str(workdir),
            "platform": platform,
            "title": title,
            "media_path": str(media_path),
            "transcript": transcript_payload,
            "summary": summary,
            "calibration": calibration,
            "rendered": rendered,
            "last_completed_stage": "artifacts",
            "checkpoint_file": str(checkpoint_json),
        },
    )
    emit("completed", "产物写入完成", {"workdir": str(workdir)})

    payload = {
        "source": {"raw_source": source, "platform": platform, "title": title},
        "transcript": transcript_payload,
        "summary": summary,
        "calibration": calibration,
        "artifacts": artifacts,
        "files": dict(saved_files),
        "rendered": rendered,
        "diagnostics": diagnostics,
        "failure_chain": [],
        "error_summary": error_summary,
    }
    return FakeRunResult(payload)


def _transcript_payload(text: str, media_path: Path) -> dict[str, Any]:
    segments = [
        {
            "index": 0,
            "start_ms": 0,
            "end_ms": 18000,
            "text": "这是离线测试生成的逐字段落。第一段说明背景。",
            "source": "whisper",
            "chunk_index": None,
            "confidence": None,
        },
        {
            "index": 1,
            "start_ms": 18000,
            "end_ms": 42000,
            "text": "第二段给出结论：时间轴、降级信息与产物都保持可追溯。",
            "source": "whisper",
            "chunk_index": None,
            "confidence": None,
        },
    ]
    return {
        "schema_version": 2,
        "text": text,
        "acquisition_method": "fake",
        "media_path": str(media_path),
        "audio_path": None,
        "timeline": {
            "unit": "milliseconds",
            "status": "available",
            "source": "whisper",
            "segment_count": len(segments),
            "covered_ms": 42000,
            "media_duration_ms": 42000,
            "reason": None,
            "legacy": False,
        },
        "segments": segments,
    }


def _summary_payload(title: str, degraded: bool, text_len: int) -> dict[str, Any]:
    provider = "rule-based fallback" if degraded else "fake-provider"
    overview = "离线测试摘要：覆盖背景与结论。"
    core_points = ["背景说明", "结论可追溯"]
    controversies = ["无"]
    action_suggestions = ["继续验证"]
    playful_comment = "fake but faithful."
    detailed = "\n".join(
        [
            "内容概览",
            overview,
            "核心观点",
            *[f"- {item}" for item in core_points],
            "争议点",
            *[f"- {item}" for item in controversies],
            "行动建议",
            *[f"- {item}" for item in action_suggestions],
            "俏皮点评",
            playful_comment,
        ]
    )
    return {
        "title": title,
        "overview": overview,
        "core_points": core_points,
        "controversies": controversies,
        "action_suggestions": action_suggestions,
        "playful_comment": playful_comment,
        "one_line": title,
        "detailed": detailed,
        "key_points": core_points,
        "provider": provider,
        "degradation": _fallback_degradation(text_len) if degraded else _normal_degradation(text_len),
    }


def _calibration_payload(degraded: bool, text_len: int) -> dict[str, Any]:
    provider = "rule-based fallback" if degraded else "fake-provider"
    return {
        "cn_text": "离线测试校准中文稿。",
        "en_text": "Offline fake calibration draft.",
        "provider": provider,
        "degradation": _fallback_degradation(text_len) if degraded else _normal_degradation(text_len),
    }
