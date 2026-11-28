from __future__ import annotations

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
