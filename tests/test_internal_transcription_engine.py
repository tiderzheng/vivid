from __future__ import annotations

import wave

from app.subsystems.transcription.engine import InternalTranscriptionEngine
from app.subsystems.transcription.models import TranscriptionRequestConfig


def test_internal_engine_routes_paraformer_model(tmp_path, monkeypatch):
    audio_path = tmp_path / "audio.wav"
    audio_path.write_bytes(b"wav")
    calls = []

    engine = InternalTranscriptionEngine()
    monkeypatch.setattr(engine, "_prepare_paraformer_audio_chunks", lambda path, workdir: [path])
    monkeypatch.setattr(
        engine.paraformer,
        "transcribe",
        lambda path, device, language=None, task="transcribe": calls.append((path, device, language, task))
        or {"text": "中文转写", "segments": [], "language": "zh"},
    )
    monkeypatch.setattr(
        engine.whisper,
        "transcribe",
        lambda *_args, **_kwargs: (_ for _ in ()).throw(AssertionError("should not call faster-whisper")),
    )

    result = engine.transcribe(
        audio_path,
        tmp_path / "work",
        30,
        TranscriptionRequestConfig(
            model="paraformer-zh",
            language="zh",
            task="transcribe",
            extract_audio=False,
        ),
    )

    assert result.transcript == "中文转写"
    assert result.audio_path == audio_path
    assert calls == [(audio_path, result.runtime_device, "zh", "transcribe")]


def test_internal_engine_splits_paraformer_audio_before_transcribing(tmp_path, monkeypatch):
    audio_path = tmp_path / "audio.wav"
    audio_path.write_bytes(b"wav")
    chunk_a = tmp_path / "work" / "media" / "audio_chunks" / "audio" / "chunk_00000.wav"
    chunk_b = tmp_path / "work" / "media" / "audio_chunks" / "audio" / "chunk_00001.wav"
    calls = []

    engine = InternalTranscriptionEngine(ffmpeg_bin="ffmpeg-test")
    monkeypatch.setattr(
        "app.subsystems.transcription.engine.ensure_ffmpeg_available",
        lambda ffmpeg_bin: calls.append(("ffmpeg", ffmpeg_bin)),
    )
    monkeypatch.setattr(
        "app.subsystems.transcription.engine.split_audio",
        lambda path, output_dir, ffmpeg_bin, segment_seconds: calls.append(
            ("split", path, output_dir, ffmpeg_bin, segment_seconds)
        )
        or [chunk_a, chunk_b],
    )
    monkeypatch.setattr(
        engine.paraformer,
        "transcribe",
        lambda path, device, language=None, task="transcribe": calls.append(
            ("transcribe", path, device, language, task)
        )
        or {"text": path.stem, "segments": [{"text": path.stem}], "language": "zh"},
    )

    result = engine.transcribe(
        audio_path,
        tmp_path / "work",
        30,
        TranscriptionRequestConfig(
            model="paraformer-zh",
            language="zh",
            task="transcribe",
            extract_audio=False,
        ),
    )

    assert result.transcript == "chunk_00000 chunk_00001"
    assert calls == [
        ("ffmpeg", "ffmpeg-test"),
        ("split", audio_path, chunk_a.parent, "ffmpeg-test", engine.PARA_FORMER_SEGMENT_SECONDS),
        ("transcribe", chunk_a, result.runtime_device, "zh", "transcribe"),
        ("transcribe", chunk_b, result.runtime_device, "zh", "transcribe"),
    ]


def test_internal_engine_sanitizes_windows_unsafe_audio_stem(tmp_path, monkeypatch):
    source_path = tmp_path / "视频标题 .mp4"
    source_path.write_bytes(b"video")
    calls = []

    engine = InternalTranscriptionEngine(ffmpeg_bin="ffmpeg-test")
    monkeypatch.setattr(
        "app.subsystems.transcription.engine.ensure_ffmpeg_available",
        lambda _ffmpeg_bin: None,
    )
    monkeypatch.setattr(
        "app.subsystems.transcription.engine.extract_audio",
        lambda path, output_path, ffmpeg_bin: calls.append(("extract", path, output_path, ffmpeg_bin))
        or output_path,
    )
    monkeypatch.setattr(
        "app.subsystems.transcription.engine.split_audio",
        lambda path, output_dir, ffmpeg_bin, segment_seconds: calls.append(
            ("split", path, output_dir, ffmpeg_bin, segment_seconds)
        )
        or [output_dir / "chunk_00000.wav"],
    )
    monkeypatch.setattr(
        engine.paraformer,
        "transcribe",
        lambda *_args, **_kwargs: {"text": "转录成功", "segments": [], "language": "zh"},
    )

    result = engine.transcribe(
        source_path,
        tmp_path / "work",
        30,
        TranscriptionRequestConfig(
            model="paraformer-zh",
            language="zh",
            task="transcribe",
            extract_audio=True,
        ),
    )

    expected_audio = tmp_path / "work" / "media" / "audio" / "视频标题.wav"
    expected_chunk_dir = tmp_path / "work" / "media" / "audio_chunks" / "视频标题"
    assert result.transcript == "转录成功"
    assert result.audio_path == expected_audio
    assert calls == [
        ("extract", source_path, expected_audio, "ffmpeg-test"),
        ("split", expected_audio, expected_chunk_dir, "ffmpeg-test", engine.PARA_FORMER_SEGMENT_SECONDS),
    ]


def test_internal_engine_uses_torch_device_for_paraformer(tmp_path, monkeypatch):
    audio_path = tmp_path / "audio.wav"
    audio_path.write_bytes(b"wav")

    engine = InternalTranscriptionEngine()
    monkeypatch.setattr(engine, "_prepare_paraformer_audio_chunks", lambda path, workdir: [path])
    monkeypatch.setattr(
        "app.subsystems.transcription.engine.resolve_torch_runtime_device",
        lambda preference: "cuda",
    )
    monkeypatch.setattr(
        "app.subsystems.transcription.engine.resolve_runtime_device",
        lambda preference: (_ for _ in ()).throw(AssertionError("should not use ctranslate2 device resolver")),
    )
    monkeypatch.setattr(
        engine.paraformer,
        "transcribe",
        lambda path, device, language=None, task="transcribe": {"text": device, "segments": [], "language": "zh"},
    )

    result = engine.transcribe(
        audio_path,
        tmp_path / "work",
        30,
        TranscriptionRequestConfig(
            model="paraformer-zh",
            language="zh",
            task="transcribe",
            extract_audio=False,
        ),
    )

    assert result.transcript == "cuda"
    assert result.runtime_device == "cuda"


def test_internal_engine_routes_whisper_model(tmp_path, monkeypatch):
    audio_path = tmp_path / "audio.wav"
    audio_path.write_bytes(b"wav")
    calls = []

    engine = InternalTranscriptionEngine()
    monkeypatch.setattr(
        engine.whisper,
        "transcribe",
        lambda path, model, device, language, task: calls.append((path, model, device, language, task))
        or {"text": "whisper text", "segments": [], "language": "en"},
    )
    monkeypatch.setattr(
        engine.paraformer,
        "transcribe",
        lambda *_args, **_kwargs: (_ for _ in ()).throw(AssertionError("should not call paraformer")),
    )

    result = engine.transcribe(
        audio_path,
        tmp_path / "work",
        30,
        TranscriptionRequestConfig(
            model="large-v3-turbo",
            language="en",
            task="transcribe",
            extract_audio=False,
        ),
    )

    assert result.transcript == "whisper text"
    assert calls == [(audio_path, "large-v3-turbo", result.runtime_device, "en", "transcribe")]


def _write_wav(path, duration_ms: int, rate: int = 1000):
    path.parent.mkdir(parents=True, exist_ok=True)
    frames = int(rate * duration_ms / 1000)
    with wave.open(str(path), "wb") as writer:
        writer.setnchannels(1)
        writer.setsampwidth(2)
        writer.setframerate(rate)
        writer.writeframes(b"\x00\x00" * frames)


def test_internal_engine_maps_whisper_segments_to_millisecond_timeline(tmp_path, monkeypatch):
    audio_path = tmp_path / "audio.wav"
    audio_path.write_bytes(b"wav")
    engine = InternalTranscriptionEngine()
    monkeypatch.setattr(
        engine.whisper,
        "transcribe",
        lambda *_args, **_kwargs: {
            "text": " first second",
            "segments": [
                {"id": 0, "start": 0.0, "end": 1.234, "text": " first"},
                {"id": 1, "start": 1.5, "end": 2.501, "text": " second"},
            ],
            "language": "en",
            "duration": 2.6,
        },
    )

    result = engine.transcribe(
        audio_path,
        tmp_path / "work",
        30,
        TranscriptionRequestConfig(
            model="large-v3-turbo",
            language="en",
            task="transcribe",
            extract_audio=False,
        ),
    )

    assert result.transcript == "first second"
    assert [
        (segment.index, segment.start_ms, segment.end_ms, segment.text, segment.source)
        for segment in result.segments
    ] == [
        (0, 0, 1234, " first", "whisper"),
        (1, 1500, 2501, " second", "whisper"),
    ]
    assert result.timeline.status == "available"
    assert result.timeline.source == "whisper"
    assert result.timeline.unit == "milliseconds"
    assert result.timeline.segment_count == 2
    assert result.timeline.covered_ms == 2501
    assert result.timeline.media_duration_ms == 2600
    assert result.timeline.reason is None
    assert result.timeline.legacy is False
    assert "".join(segment.text for segment in result.segments).split() == result.transcript.split()


def test_internal_engine_skips_empty_whisper_segments_and_keeps_index_continuous(tmp_path, monkeypatch):
    audio_path = tmp_path / "audio.wav"
    audio_path.write_bytes(b"wav")
    engine = InternalTranscriptionEngine()
    monkeypatch.setattr(
        engine.whisper,
        "transcribe",
        lambda *_args, **_kwargs: {
            "text": " 甲    乙",
            "segments": [
                {"id": 0, "start": 0.0, "end": 0.5, "text": " 甲"},
                {"id": 1, "start": 0.5, "end": 0.6, "text": "   "},
                {"id": 2, "start": 0.7, "end": 1.0, "text": " 乙"},
            ],
            "language": "zh",
        },
    )

    result = engine.transcribe(
        audio_path,
        tmp_path / "work",
        30,
        TranscriptionRequestConfig(
            model="large-v3-turbo",
            language="zh",
            task="transcribe",
            extract_audio=False,
        ),
    )

    assert result.transcript == "甲乙"
    assert [segment.index for segment in result.segments] == [0, 1]
    assert [(segment.start_ms, segment.end_ms) for segment in result.segments] == [(0, 500), (700, 1000)]
    assert result.timeline.status == "available"
    assert result.timeline.segment_count == 2


def test_internal_engine_whisper_without_segments_marks_timeline_unavailable(tmp_path, monkeypatch):
    audio_path = tmp_path / "audio.wav"
    audio_path.write_bytes(b"wav")
    engine = InternalTranscriptionEngine()
    monkeypatch.setattr(
        engine.whisper,
        "transcribe",
        lambda *_args, **_kwargs: {"text": "只有文本", "segments": [], "language": "zh"},
    )

    result = engine.transcribe(
        audio_path,
        tmp_path / "work",
        30,
        TranscriptionRequestConfig(
            model="large-v3-turbo",
            language="zh",
            task="transcribe",
            extract_audio=False,
        ),
    )

    assert result.transcript == "只有文本"
    assert result.segments == []
    assert result.timeline.status == "unavailable"
    assert result.timeline.source == "none"
    assert result.timeline.reason == "no_segments"
    assert result.timeline.segment_count == 0
    assert result.timeline.covered_ms is None
    assert result.timeline.media_duration_ms is None


def test_internal_engine_paraformer_chunks_expose_chunk_level_offsets(tmp_path, monkeypatch):
    audio_path = tmp_path / "audio.wav"
    audio_path.write_bytes(b"wav")
    chunk_a = tmp_path / "work" / "media" / "audio_chunks" / "audio" / "chunk_00000.wav"
    chunk_b = tmp_path / "work" / "media" / "audio_chunks" / "audio" / "chunk_00001.wav"
    engine = InternalTranscriptionEngine()
    monkeypatch.setattr(engine, "_prepare_paraformer_audio_chunks", lambda path, workdir: [chunk_a, chunk_b])
    monkeypatch.setattr(
        engine.paraformer,
        "transcribe",
        lambda path, device, language=None, task="transcribe": {
            "text": path.stem,
            "segments": [],
            "language": "zh",
        },
    )

    result = engine.transcribe(
        audio_path,
        tmp_path / "work",
        30,
        TranscriptionRequestConfig(
            model="paraformer-zh",
            language="zh",
            task="transcribe",
            extract_audio=False,
        ),
    )

    assert result.transcript == "chunk_00000 chunk_00001"
    assert [
        (segment.index, segment.start_ms, segment.end_ms, segment.chunk_index, segment.text, segment.source)
        for segment in result.segments
    ] == [
        (0, 0, 120000, 0, "chunk_00000", "paraformer"),
        (1, 120000, 240000, 1, "chunk_00001", "paraformer"),
    ]
    assert result.timeline.status == "available"
    assert result.timeline.source == "paraformer"
    assert result.timeline.segment_count == 2
    assert result.timeline.covered_ms == 240000
    assert result.timeline.media_duration_ms is None


def test_internal_engine_paraformer_uses_measured_chunk_duration_and_token_timestamps(tmp_path, monkeypatch):
    audio_path = tmp_path / "audio.wav"
    audio_path.write_bytes(b"wav")
    chunk_a = tmp_path / "work" / "media" / "audio_chunks" / "audio" / "chunk_00000.wav"
    chunk_b = tmp_path / "work" / "media" / "audio_chunks" / "audio" / "chunk_00001.wav"
    _write_wav(chunk_a, 1000)
    _write_wav(chunk_b, 500)
    engine = InternalTranscriptionEngine()
    monkeypatch.setattr(engine, "_prepare_paraformer_audio_chunks", lambda path, workdir: [chunk_a, chunk_b])

    def fake_transcribe(path, device, language=None, task="transcribe"):
        if path == chunk_a:
            return {"text": "第一块", "segments": [], "language": "zh"}
        return {
            "text": "第二块",
            "segments": [
                {
                    "text": "第二块",
                    "start": 100,
                    "end": 400,
                    "time_unit": "milliseconds",
                }
            ],
            "language": "zh",
        }

    monkeypatch.setattr(engine.paraformer, "transcribe", fake_transcribe)

    result = engine.transcribe(
        audio_path,
        tmp_path / "work",
        30,
        TranscriptionRequestConfig(
            model="paraformer-zh",
            language="zh",
            task="transcribe",
            extract_audio=False,
        ),
    )

    assert result.transcript == "第一块第二块"
    assert [(segment.start_ms, segment.end_ms, segment.chunk_index, segment.text) for segment in result.segments] == [
        (0, 1000, 0, "第一块"),
        (120100, 120400, 1, "第二块"),
    ]
    assert result.timeline.status == "available"
    assert result.timeline.source == "paraformer"
    assert result.timeline.media_duration_ms == 1500
