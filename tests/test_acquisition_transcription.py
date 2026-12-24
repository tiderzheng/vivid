from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

import pytest

from app.adapters.ears4 import Ears4Response
from app.exceptions import VividError
from app.models.runtime import RuntimeOptions
from app.models.transcript import TranscriptSegment, build_timeline
from app.pipeline.acquisition import acquire_transcript
from app.subsystems.transcription.engine import InternalTranscriptionResult
from app.subsystems.transcription.models import TranscriptionRequestConfig
from app.subsystems.vision import HardSubtitleProbeResult


def _build_options(tmp_path, backend: str = "auto", acquisition_mode: str = "auto") -> RuntimeOptions:
    return RuntimeOptions(
        source=str(tmp_path / "input.mp4"),
        project_name="case",
        data_dir=tmp_path,
        output_format="both",
        whisper_model="base",
        forced_platform="local",
        ffmpeg_bin="ffmpeg",
        whisper_root=None,
        ears4_api="http://127.0.0.1:7860",
        eyes_api="http://127.0.0.1:9531",
        language="zh",
        transcription_preset_id=None,
        acquisition_mode=acquisition_mode,
        transcription_backend=backend,
        transcription_device=None,
        transcription_task=None,
        transcription_extract_audio=None,
        transcription_output_dir=None,
        transcribe_timeout=30,
        ocr_timeout=30,
        llm_max_chars=8000,
        siliconflow_api_key=None,
        dashscope_api_key=None,
        siliconflow_base_url="https://example.com/sf",
        dashscope_base_url="https://example.com/ds",
        siliconflow_model="model-a",
        dashscope_model="model-b",
        bili_script=tmp_path / "bili.py",
        douyin_script=tmp_path / "douyin.js",
        vision_api_config_id=None,
        vision_backend="auto",
        vision_api_base=None,
        vision_api_path=None,
        vision_api_key=None,
        vision_model=None,
        vision_timeout=None,
        vision_prompt_id=None,
        vision_prompt=None,
        vision_system_prompt=None,
        vision_sample_ms=800,
        vision_min_duration_ms=1200,
        vision_api_configs_path=tmp_path / "api_configs.json",
        vision_prompts_path=tmp_path / "prompts.json",
        transcription_presets_path=tmp_path / "presets.json",
        keep_files=True,
    )


def test_acquire_transcript_prefers_internal_engine(tmp_path, monkeypatch):
    media_path = tmp_path / "input.mp4"
    media_path.write_text("x", encoding="utf-8")
    workdir = tmp_path / "work"
    audio_path = workdir / "media" / "audio" / "input.wav"
    audio_path.parent.mkdir(parents=True, exist_ok=True)
    audio_path.write_text("wav", encoding="utf-8")

    monkeypatch.setattr("app.pipeline.acquisition.create_media_path", lambda *_args: media_path)
    monkeypatch.setattr(
        "app.pipeline.acquisition.InternalTranscriptionEngine.transcribe",
        lambda *_args, **_kwargs: InternalTranscriptionResult(
            transcript="内部转录成功",
            audio_path=audio_path,
            runtime_device="cpu",
        ),
    )
    monkeypatch.setattr(
        "app.pipeline.acquisition.Ears4Adapter.transcribe",
        lambda *_args, **_kwargs: (_ for _ in ()).throw(AssertionError("should not call ears4")),
    )

    result = acquire_transcript(_build_options(tmp_path, backend="auto"), "local", workdir)
    assert result.text == "内部转录成功"
    assert result.acquisition_method == "Internal Whisper base"


def test_acquire_transcript_falls_back_to_ears4_in_auto_mode(tmp_path, monkeypatch):
    media_path = tmp_path / "input.mp4"
    media_path.write_text("x", encoding="utf-8")
    workdir = tmp_path / "work"

    monkeypatch.setattr("app.pipeline.acquisition.create_media_path", lambda *_args: media_path)
    monkeypatch.setattr(
        "app.pipeline.acquisition.InternalTranscriptionEngine.transcribe",
        lambda *_args, **_kwargs: (_ for _ in ()).throw(RuntimeError("internal failed")),
    )
    monkeypatch.setattr(
        "app.pipeline.acquisition.Ears4Adapter.transcribe",
        lambda *_args, **_kwargs: Ears4Response(transcript="ears4 ok", audio_path=None),
    )

    result = acquire_transcript(_build_options(tmp_path, backend="auto"), "local", workdir)
    assert result.text == "ears4 ok"
    assert result.acquisition_method == "Ears4 Whisper base"


@pytest.mark.parametrize("filename", ["input.mp4", "input.wav"])
def test_acquire_transcript_uses_explicit_ears4_backend(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, filename: str,
) -> None:
    media_path = tmp_path / filename
    media_path.write_text("x", encoding="utf-8")
    options = _build_options(tmp_path, backend="ears4_api")
    calls = []

    def fake_ears4(
        _adapter: object, source_path: Path, timeout_seconds: int, request_config: TranscriptionRequestConfig,
    ) -> Ears4Response:
        calls.append(source_path)
        assert timeout_seconds == options.transcribe_timeout
        assert request_config.model == "base"
        return Ears4Response(transcript="explicit ears4 ok")

    def fail_other_backend(*_args: object, **_kwargs: object) -> None:
        raise AssertionError("Explicit Ears4 transcription must not use internal transcription or OCR")

    monkeypatch.setattr("app.pipeline.acquisition.create_media_path", lambda *_args: media_path)
    monkeypatch.setattr("app.pipeline.acquisition.Ears4Adapter.transcribe", fake_ears4)
    monkeypatch.setattr("app.pipeline.acquisition.InternalTranscriptionEngine.transcribe", fail_other_backend)
    monkeypatch.setattr("app.pipeline.acquisition._extract_video_text", fail_other_backend)

    result = acquire_transcript(options, "local", tmp_path / "work")

    assert calls == [media_path]
    assert result.text == "explicit ears4 ok"
    assert result.acquisition_method == "Ears4 Whisper base"


@pytest.mark.parametrize("filename", ["input.mp4", "input.wav"])
def test_acquire_transcript_handles_explicit_ears4_failure(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, filename: str,
) -> None:
    media_path = tmp_path / filename
    media_path.write_text("x", encoding="utf-8")
    options = _build_options(tmp_path, backend="ears4_api")
    calls = []

    def fail_ears4(_adapter: object, source_path: Path, *_args: object) -> None:
        calls.append(source_path)
        raise RuntimeError("Ears4 unavailable")

    monkeypatch.setattr("app.pipeline.acquisition.create_media_path", lambda *_args: media_path)
    monkeypatch.setattr("app.pipeline.acquisition.Ears4Adapter.transcribe", fail_ears4)
    monkeypatch.setattr("app.pipeline.acquisition._extract_video_text", lambda *_args: "ocr fallback")

    if filename.endswith(".mp4"):
        result = acquire_transcript(options, "local", tmp_path / "work")
        assert result.text == "ocr fallback"
    else:
        with pytest.raises(VividError, match="OCR fallback is unavailable for non-video media"):
            acquire_transcript(options, "local", tmp_path / "work")

    assert calls == [media_path]


def test_acquire_transcript_uses_internal_ocr_fallback(tmp_path, monkeypatch):
    media_path = tmp_path / "input.mp4"
    media_path.write_text("x", encoding="utf-8")
    workdir = tmp_path / "work"
    options = _build_options(tmp_path, backend="internal")

    monkeypatch.setattr("app.pipeline.acquisition.create_media_path", lambda *_args: media_path)
    monkeypatch.setattr(
        "app.pipeline.acquisition.InternalTranscriptionEngine.transcribe",
        lambda *_args, **_kwargs: (_ for _ in ()).throw(RuntimeError("internal failed")),
    )
    monkeypatch.setattr(
        "app.pipeline.acquisition.InternalVisionEngine.extract_text",
        lambda *_args, **_kwargs: type("Result", (), {"transcript": "ocr ok"})(),
    )
    monkeypatch.setattr(
        "app.pipeline.acquisition.EyesAdapter.extract_text",
        lambda *_args, **_kwargs: (_ for _ in ()).throw(AssertionError("should not call eyes")),
    )

    result = acquire_transcript(options, "local", workdir)
    assert result.text == "ocr ok"
    assert result.acquisition_method == "Internal OCR fallback"
    assert result.segments == []
    assert result.timeline.status == "unavailable"
    assert result.timeline.source == "none"
    assert result.timeline.reason == "no_segments"


def test_acquire_transcript_prefers_ocr_when_requested(tmp_path, monkeypatch):
    media_path = tmp_path / "input.mp4"
    media_path.write_text("x", encoding="utf-8")
    workdir = tmp_path / "work"
    options = _build_options(tmp_path, backend="auto", acquisition_mode="prefer_ocr")

    monkeypatch.setattr("app.pipeline.acquisition.create_media_path", lambda *_args: media_path)
    monkeypatch.setattr(
        "app.pipeline.acquisition.InternalVisionEngine.extract_text",
        lambda *_args, **_kwargs: type("Result", (), {"transcript": "ocr first"})(),
    )
    monkeypatch.setattr(
        "app.pipeline.acquisition.InternalTranscriptionEngine.transcribe",
        lambda *_args, **_kwargs: (_ for _ in ()).throw(AssertionError("should not transcribe first")),
    )

    result = acquire_transcript(options, "local", workdir)
    assert result.text == "ocr first"
    assert result.acquisition_method == "Preferred OCR"


def test_acquire_transcript_forces_ocr(tmp_path, monkeypatch):
    media_path = tmp_path / "input.mp4"
    media_path.write_text("x", encoding="utf-8")
    workdir = tmp_path / "work"
    options = _build_options(tmp_path, backend="auto", acquisition_mode="force_ocr")

    monkeypatch.setattr("app.pipeline.acquisition.create_media_path", lambda *_args: media_path)
    monkeypatch.setattr(
        "app.pipeline.acquisition.InternalVisionEngine.extract_text",
        lambda *_args, **_kwargs: type("Result", (), {"transcript": "ocr only"})(),
    )
    monkeypatch.setattr(
        "app.pipeline.acquisition.InternalTranscriptionEngine.transcribe",
        lambda *_args, **_kwargs: (_ for _ in ()).throw(AssertionError("should not transcribe in force_ocr")),
    )

    result = acquire_transcript(options, "local", workdir)
    assert result.text == "ocr only"
    assert result.acquisition_method == "Forced OCR"


def test_acquire_transcript_force_ocr_rejects_audio(tmp_path, monkeypatch):
    media_path = tmp_path / "input.wav"
    media_path.write_text("x", encoding="utf-8")
    workdir = tmp_path / "work"
    options = _build_options(tmp_path, backend="auto", acquisition_mode="force_ocr")
    options.source = str(media_path)

    monkeypatch.setattr("app.pipeline.acquisition.create_media_path", lambda *_args: media_path)

    try:
        acquire_transcript(options, "local", workdir)
    except Exception as exc:  # noqa: BLE001
        assert "force_ocr mode requires a video input" in str(exc)
    else:
        raise AssertionError("force_ocr should reject non-video input")


def test_acquire_transcript_smart_prefers_ocr_when_hard_subtitles_detected(tmp_path, monkeypatch):
    media_path = tmp_path / "input.mp4"
    media_path.write_text("x", encoding="utf-8")
    workdir = tmp_path / "work"
    options = _build_options(tmp_path, backend="auto", acquisition_mode="smart")

    monkeypatch.setattr("app.pipeline.acquisition.create_media_path", lambda *_args: media_path)
    monkeypatch.setattr(
        "app.pipeline.acquisition.detect_hard_subtitles",
        lambda *_args, **_kwargs: HardSubtitleProbeResult(True, 6, 4, 0.667),
    )
    monkeypatch.setattr(
        "app.pipeline.acquisition.InternalVisionEngine.extract_text",
        lambda *_args, **_kwargs: type("Result", (), {"transcript": "smart ocr"})(),
    )
    monkeypatch.setattr(
        "app.pipeline.acquisition.InternalTranscriptionEngine.transcribe",
        lambda *_args, **_kwargs: (_ for _ in ()).throw(AssertionError("should not transcribe first in smart OCR path")),
    )

    result = acquire_transcript(options, "local", workdir)
    assert result.text == "smart ocr"
    assert result.acquisition_method == "Smart OCR"


def test_acquire_transcript_smart_prefers_transcription_when_no_hard_subtitles(tmp_path, monkeypatch):
    media_path = tmp_path / "input.mp4"
    media_path.write_text("x", encoding="utf-8")
    workdir = tmp_path / "work"
    options = _build_options(tmp_path, backend="auto", acquisition_mode="smart")
    audio_path = workdir / "media" / "audio" / "input.wav"
    audio_path.parent.mkdir(parents=True, exist_ok=True)
    audio_path.write_text("wav", encoding="utf-8")

    monkeypatch.setattr("app.pipeline.acquisition.create_media_path", lambda *_args: media_path)
    monkeypatch.setattr(
        "app.pipeline.acquisition.detect_hard_subtitles",
        lambda *_args, **_kwargs: HardSubtitleProbeResult(False, 6, 1, 0.167),
    )
    monkeypatch.setattr(
        "app.pipeline.acquisition.InternalVisionEngine.extract_text",
        lambda *_args, **_kwargs: (_ for _ in ()).throw(AssertionError("should not OCR first in smart transcription path")),
    )
    monkeypatch.setattr(
        "app.pipeline.acquisition.InternalTranscriptionEngine.transcribe",
        lambda *_args, **_kwargs: InternalTranscriptionResult(
            transcript="smart transcribe",
            audio_path=audio_path,
            runtime_device="cpu",
        ),
    )

    result = acquire_transcript(options, "local", workdir)
    assert result.text == "smart transcribe"
    assert result.acquisition_method == "Internal Whisper base"


def test_acquire_transcript_smart_prefers_bilibili_official_subtitle(tmp_path, monkeypatch):
    workdir = tmp_path / "work"
    options = _build_options(tmp_path, backend="auto", acquisition_mode="smart")
    options.source = "https://www.bilibili.com/video/BV1xx"

    class FakeBilibiliAdapter:
        def __init__(self, *_args, **_kwargs):
            pass

        def export_subtitles(self, *_args, **_kwargs):
            return "官方字幕"

    monkeypatch.setattr("app.pipeline.acquisition.BilibiliAdapter", FakeBilibiliAdapter)
    monkeypatch.setattr(
        "app.pipeline.acquisition.create_media_path",
        lambda *_args, **_kwargs: (_ for _ in ()).throw(AssertionError("should not download media")),
    )

    result = acquire_transcript(options, "bilibili", workdir)

    assert result.text == "官方字幕"
    assert result.acquisition_method == "Bilibili official subtitle"
    assert result.media_path is None


def test_acquire_transcript_smart_downloads_media_when_bilibili_subtitle_is_unavailable(tmp_path, monkeypatch):
    media_path = tmp_path / "input.mp4"
    media_path.write_text("x", encoding="utf-8")
    workdir = tmp_path / "work"
    options = _build_options(tmp_path, backend="auto", acquisition_mode="smart")
    options.source = "https://www.bilibili.com/video/BV1xx"
    audio_path = workdir / "media" / "audio" / "input.wav"
    audio_path.parent.mkdir(parents=True, exist_ok=True)
    audio_path.write_text("wav", encoding="utf-8")

    class FakeBilibiliAdapter:
        def __init__(self, *_args, **_kwargs):
            pass

        def export_subtitles(self, *_args, **_kwargs):
            return None

    monkeypatch.setattr("app.pipeline.acquisition.BilibiliAdapter", FakeBilibiliAdapter)
    monkeypatch.setattr(
        "app.pipeline.acquisition.create_media_path",
        lambda *_args, **_kwargs: media_path,
    )
    monkeypatch.setattr(
        "app.pipeline.acquisition.detect_hard_subtitles",
        lambda *_args, **_kwargs: HardSubtitleProbeResult(False, 6, 1, 0.167),
    )
    monkeypatch.setattr(
        "app.pipeline.acquisition.InternalTranscriptionEngine.transcribe",
        lambda *_args, **_kwargs: InternalTranscriptionResult(
            transcript="smart transcribe",
            audio_path=audio_path,
            runtime_device="cpu",
        ),
    )

    result = acquire_transcript(options, "bilibili", workdir)
    assert result.text == "smart transcribe"
    assert result.acquisition_method == "Internal Whisper base"


def test_acquire_transcript_reports_ocr_failure_reason_before_fallback(tmp_path, monkeypatch):
    media_path = tmp_path / "input.mp4"
    media_path.write_text("x", encoding="utf-8")
    workdir = tmp_path / "work"
    options = _build_options(tmp_path, backend="auto", acquisition_mode="prefer_ocr")
    audio_path = workdir / "media" / "audio" / "input.wav"
    audio_path.parent.mkdir(parents=True, exist_ok=True)
    audio_path.write_text("wav", encoding="utf-8")
    events = []

    monkeypatch.setattr("app.pipeline.acquisition.create_media_path", lambda *_args: media_path)
    monkeypatch.setattr(
        "app.pipeline.acquisition.InternalVisionEngine.extract_text",
        lambda *_args, **_kwargs: (_ for _ in ()).throw(RuntimeError("ocr unavailable")),
    )
    monkeypatch.setattr(
        "app.pipeline.acquisition.InternalTranscriptionEngine.transcribe",
        lambda *_args, **_kwargs: InternalTranscriptionResult(
            transcript="fallback ok",
            audio_path=audio_path,
            runtime_device="cpu",
        ),
    )

    result = acquire_transcript(options, "local", workdir, event_callback=lambda stage, message, data=None: events.append((stage, message, data)))

    assert result.text == "fallback ok"
    ocr_failed = [item for item in events if item[0] == "ocr_failed"]
    assert ocr_failed
    assert ocr_failed[0][2]["error"] == "ocr unavailable"
    assert result.segments == []
    assert result.timeline.status == "unavailable"
    assert result.timeline.reason == "no_segments"


def test_acquire_transcript_propagates_internal_whisper_timeline_to_result_and_checkpoint(tmp_path, monkeypatch):
    media_path = tmp_path / "input.mp4"
    media_path.write_text("x", encoding="utf-8")
    workdir = tmp_path / "work"
    audio_path = workdir / "media" / "audio" / "input.wav"
    audio_path.parent.mkdir(parents=True, exist_ok=True)
    audio_path.write_text("wav", encoding="utf-8")
    segments = [
        TranscriptSegment(index=0, start_ms=0, end_ms=1000, text="第一段", source="whisper"),
        TranscriptSegment(index=1, start_ms=1200, end_ms=2000, text="第二段", source="whisper"),
    ]
    timeline = build_timeline(segments, source="whisper", media_duration_ms=2100)
    checkpoints: list[dict] = []

    monkeypatch.setattr("app.pipeline.acquisition.create_media_path", lambda *_args: media_path)
    monkeypatch.setattr(
        "app.pipeline.acquisition.InternalTranscriptionEngine.transcribe",
        lambda *_args, **_kwargs: InternalTranscriptionResult(
            transcript="第一段第二段",
            audio_path=audio_path,
            runtime_device="cpu",
            segments=list(segments),
            timeline=timeline,
        ),
    )

    result = acquire_transcript(
        _build_options(tmp_path, backend="internal"),
        "local",
        workdir,
        checkpoint_callback=checkpoints.append,
    )

    assert result.text == "第一段第二段"
    assert result.segments == segments
    assert result.timeline == timeline
    saved = checkpoints[-1]["transcript"]
    assert saved["schema_version"] == 2
    assert saved["text"] == "第一段第二段"
    assert saved["segments"] == [segment.to_dict() for segment in segments]
    assert saved["timeline"] == timeline.to_dict()


def test_acquire_transcript_ears4_marks_timeline_unavailable(tmp_path, monkeypatch):
    media_path = tmp_path / "input.wav"
    media_path.write_text("x", encoding="utf-8")
    options = _build_options(tmp_path, backend="ears4_api")
    monkeypatch.setattr("app.pipeline.acquisition.create_media_path", lambda *_args: media_path)
    monkeypatch.setattr(
        "app.pipeline.acquisition.Ears4Adapter.transcribe",
        lambda *_args, **_kwargs: Ears4Response(transcript="ears4 text"),
    )
    monkeypatch.setattr(
        "app.pipeline.acquisition.InternalTranscriptionEngine.transcribe",
        lambda *_args, **_kwargs: (_ for _ in ()).throw(AssertionError("should not call internal")),
    )

    result = acquire_transcript(options, "local", tmp_path / "work")

    assert result.text == "ears4 text"
    assert result.segments == []
    assert result.timeline.status == "unavailable"
    assert result.timeline.source == "none"
    assert result.timeline.reason == "backend_no_timestamps"
    assert result.timeline.segment_count == 0
    assert result.timeline.covered_ms is None


def test_acquire_transcript_bilibili_official_subtitle_marks_timeline_unavailable(tmp_path, monkeypatch):
    workdir = tmp_path / "work"
    options = _build_options(tmp_path, backend="auto", acquisition_mode="smart")
    options.source = "https://www.bilibili.com/video/BV1xx"

    class FakeBilibiliAdapter:
        def __init__(self, *_args, **_kwargs):
            pass

        def export_subtitles(self, *_args, **_kwargs):
            return "官方字幕"

    monkeypatch.setattr("app.pipeline.acquisition.BilibiliAdapter", FakeBilibiliAdapter)
    monkeypatch.setattr(
        "app.pipeline.acquisition.create_media_path",
        lambda *_args, **_kwargs: (_ for _ in ()).throw(AssertionError("should not download media")),
    )

    result = acquire_transcript(options, "bilibili", workdir)

    assert result.text == "官方字幕"
    assert result.segments == []
    assert result.timeline.status == "unavailable"
    assert result.timeline.source == "none"
    assert result.timeline.reason == "backend_no_timestamps"


def test_acquire_transcript_internal_ocr_maps_entries_to_segments(tmp_path, monkeypatch):
    media_path = tmp_path / "input.mp4"
    media_path.write_text("x", encoding="utf-8")
    workdir = tmp_path / "work"
    options = _build_options(tmp_path, backend="auto", acquisition_mode="prefer_ocr")
    entries = [
        SimpleNamespace(start=0, end=1000, text="第一句"),
        SimpleNamespace(start=1000, end=1800, text="第二句"),
    ]
    monkeypatch.setattr("app.pipeline.acquisition.create_media_path", lambda *_args: media_path)
    monkeypatch.setattr(
        "app.pipeline.acquisition.InternalVisionEngine.extract_text",
        lambda *_args, **_kwargs: SimpleNamespace(transcript="第一句\n第二句", entries=entries),
    )

    result = acquire_transcript(options, "local", workdir)

    assert result.text == "第一句\n第二句"
    assert result.acquisition_method == "Preferred OCR"
    assert [
        (segment.index, segment.start_ms, segment.end_ms, segment.text, segment.source)
        for segment in result.segments
    ] == [
        (0, 0, 1000, "第一句", "ocr"),
        (1, 1000, 1800, "第二句", "ocr"),
    ]
    assert result.timeline.status == "available"
    assert result.timeline.source == "ocr"
    assert result.timeline.unit == "milliseconds"
    assert result.timeline.segment_count == 2
    assert result.timeline.covered_ms == 1800


def test_acquire_transcript_internal_ocr_fallback_keeps_entries_timeline(tmp_path, monkeypatch):
    media_path = tmp_path / "input.mp4"
    media_path.write_text("x", encoding="utf-8")
    workdir = tmp_path / "work"
    options = _build_options(tmp_path, backend="internal")
    entries = [SimpleNamespace(start=0, end=900, text="回退字幕")]
    monkeypatch.setattr("app.pipeline.acquisition.create_media_path", lambda *_args: media_path)
    monkeypatch.setattr(
        "app.pipeline.acquisition.InternalTranscriptionEngine.transcribe",
        lambda *_args, **_kwargs: (_ for _ in ()).throw(RuntimeError("internal failed")),
    )
    monkeypatch.setattr(
        "app.pipeline.acquisition.InternalVisionEngine.extract_text",
        lambda *_args, **_kwargs: SimpleNamespace(transcript="回退字幕", entries=entries),
    )

    result = acquire_transcript(options, "local", workdir)

    assert result.text == "回退字幕"
    assert result.acquisition_method == "Internal OCR fallback"
    assert [(segment.start_ms, segment.end_ms, segment.text, segment.source) for segment in result.segments] == [
        (0, 900, "回退字幕", "ocr")
    ]
    assert result.timeline.status == "available"
    assert result.timeline.source == "ocr"


def test_acquire_transcript_eyes_ocr_marks_backend_no_timestamps(tmp_path, monkeypatch):
    media_path = tmp_path / "input.mp4"
    media_path.write_text("x", encoding="utf-8")
    workdir = tmp_path / "work"
    options = _build_options(tmp_path, backend="auto", acquisition_mode="force_ocr")
    options.vision_backend = "eyes_api"
    monkeypatch.setattr("app.pipeline.acquisition.create_media_path", lambda *_args: media_path)
    monkeypatch.setattr(
        "app.pipeline.acquisition.EyesAdapter.extract_text",
        lambda *_args, **_kwargs: "Eyes 字幕",
    )
    monkeypatch.setattr(
        "app.pipeline.acquisition.InternalVisionEngine.extract_text",
        lambda *_args, **_kwargs: (_ for _ in ()).throw(AssertionError("should not call internal OCR")),
    )

    result = acquire_transcript(options, "local", workdir)

    assert result.text == "Eyes 字幕"
    assert result.segments == []
    assert result.timeline.status == "unavailable"
    assert result.timeline.source == "none"
    assert result.timeline.reason == "backend_no_timestamps"


# --------------------------------------------------------------------------- t43: local missing -> FileNotFoundError
def test_create_media_path_missing_local_file_raises_file_not_found_with_actionable_message(tmp_path):
    from app.pipeline.acquisition import create_media_path

    missing = tmp_path / "no_such_dir" / "no_such_media_file.mp4"
    options = _build_options(tmp_path)
    with pytest.raises(FileNotFoundError) as excinfo:
        create_media_path(str(missing), "local", tmp_path / "work", options)
    message = str(excinfo.value)
    assert "Local file does not exist" in message
    assert missing.name in message
    assert "existing local media file" in message
    assert not (tmp_path / "work").exists()


def test_create_media_path_existing_local_file_still_works(tmp_path):
    from app.pipeline.acquisition import create_media_path

    sample = tmp_path / "sample.mp4"
    sample.write_bytes(b"x")
    options = _build_options(tmp_path)
    events: list[tuple[str, str]] = []
    resolved = create_media_path(str(sample), "local", tmp_path / "work", options, lambda stage, message, data=None: events.append((stage, message)))
    assert resolved == sample.resolve()
    assert events and events[0][0] == "source_ready"


def test_acquire_transcript_missing_local_source_raises_file_not_found_without_download(tmp_path, monkeypatch):
    from app.adapters.ytdlp import YtDlpAdapter

    missing = tmp_path / "missing_media_file.mp4"
    options = _build_options(tmp_path)
    options.source = str(missing)
    monkeypatch.setattr(YtDlpAdapter, "download_media", lambda *a, **k: (_ for _ in ()).throw(AssertionError("yt-dlp must not be called for a missing local file")))
    with pytest.raises(FileNotFoundError) as excinfo:
        acquire_transcript(options, "local", tmp_path / "work")
    assert "Local file does not exist" in str(excinfo.value)


def test_acquire_transcript_missing_checkpoint_media_raises_file_not_found(tmp_path):
    missing = tmp_path / "gone-checkpoint-media.mp4"
    options = _build_options(tmp_path)
    with pytest.raises(FileNotFoundError) as excinfo:
        acquire_transcript(options, "local", tmp_path / "work", resume_media_path=missing)
    message = str(excinfo.value)
    assert "Checkpoint media does not exist" in message and "Restore the media file" in message
