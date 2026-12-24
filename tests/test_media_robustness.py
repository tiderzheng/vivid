from __future__ import annotations

"""Offline regressions for the media/live audit D findings (t39 -> t49).

Every test is local and deterministic: synthetic WAV/PCM data, fake Whisper
models/segment payloads, fake OCR recognizers over synthetic frames and pure
function checks.  No network, no real Whisper weights, no real data/ or configs/
writes (all files live under ``tmp_path``).

Finding map:
* F-D-01  literal empty-quote OCR answers / all-blank OCR transcripts
* F-D-02  digital-silence ASR hallucination and no-speech segments
* F-D-03  Whisper timeline beyond the media duration and trailing CTA loops
* F-D-04  Bilibili URL normalisation, idempotency, fingerprint identity
* F-D-05  acquisition_method must name the OCR backend that actually ran
"""

import math
import struct
import wave
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import cv2
import numpy as np
import pytest

from app.adapters.bilibili import BilibiliAdapter
from app.adapters.douyin import _normalize_source as normalize_douyin_source
from app.agent.service import _fingerprint, validate_request
from app.exceptions import VividError
from app.models.runtime import RuntimeOptions
from app.models.transcript import TranscriptResult
from app.pipeline.acquisition import acquire_transcript
from app.pipeline.detector import detect_platform
from app.pipeline.orchestrator import run_quickread
from app.subsystems.transcription.engine import InternalTranscriptionEngine, InternalTranscriptionResult
from app.subsystems.transcription.models import TranscriptionRequestConfig
from app.subsystems.transcription.whisper_service import WhisperService
from app.subsystems.vision.engine import (
    InternalVisionEngine,
    VisionEntry,
    _filter_subtitle_text,
    is_placeholder_only_text,
)
from app.subsystems.vision.models import VisionRequestConfig
from app.utils.source_policy import normalize_source

BILI_CANON = "https://www.bilibili.com/video/BV1hT1MzzETG"
BILI_TRACKED = "https://www.bilibili.com/video/BV1hT1MzzETG/?spm_id_from=333.999&vd_source=abc123"
DOUYIN_SHARE = "7.65 复制打开抖音，看看【作品】 https://v.douyin.com/PCed4Z1_65A/。 分享文本 "
DOUYIN_URL = "https://v.douyin.com/PCed4Z1_65A/"


# --------------------------------------------------------------------------- shared helpers
def _build_options(
    tmp_path: Path,
    *,
    source: str | None = None,
    backend: str = "auto",
    acquisition_mode: str = "auto",
    vision_backend: str = "auto",
) -> RuntimeOptions:
    return RuntimeOptions(
        source=source or str(tmp_path / "input.mp4"),
        project_name="robustness",
        data_dir=tmp_path,
        output_format="both",
        whisper_model="large-v3-turbo",
        forced_platform=None,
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
        vision_backend=vision_backend,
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


def _write_silent_wav(path: Path, duration_ms: int = 2000, rate: int = 16000) -> Path:
    frames = int(rate * duration_ms / 1000)
    path.parent.mkdir(parents=True, exist_ok=True)
    with wave.open(str(path), "wb") as writer:
        writer.setnchannels(1)
        writer.setsampwidth(2)
        writer.setframerate(rate)
        writer.writeframes(b"\x00\x00" * frames)
    return path


def _write_tone_wav(path: Path, duration_ms: int = 2000, rate: int = 16000, amplitude: int = 1500) -> Path:
    frames = int(rate * duration_ms / 1000)
    samples = [int(amplitude * math.sin(2 * math.pi * 440 * i / rate)) for i in range(frames)]
    path.parent.mkdir(parents=True, exist_ok=True)
    with wave.open(str(path), "wb") as writer:
        writer.setnchannels(1)
        writer.setsampwidth(2)
        writer.setframerate(rate)
        writer.writeframes(struct.pack("<" + "h" * len(samples), *samples))
    return path


def _whisper_config(**overrides: Any) -> TranscriptionRequestConfig:
    values: dict[str, Any] = {
        "model": "large-v3-turbo",
        "language": "zh",
        "task": "transcribe",
        "extract_audio": False,
    }
    values.update(overrides)
    return TranscriptionRequestConfig(**values)


def _ocr_config(**overrides: Any) -> VisionRequestConfig:
    values: dict[str, Any] = {
        "api_base": "http://offline.invalid/v1",
        "model": "fake-vision",
        "timeout": 5,
        "sample_ms": 100,
        "min_duration_ms": 100,
    }
    values.update(overrides)
    return VisionRequestConfig(**values)


class _FakeCapture:
    def __init__(self, frames: list[np.ndarray], fps: float) -> None:
        self.frames = list(frames)
        self.fps = float(fps)
        self.index = 0
        self.released = False

    def isOpened(self) -> bool:
        return True

    def get(self, prop: int) -> float:
        if prop == cv2.CAP_PROP_FPS:
            return self.fps
        if prop == cv2.CAP_PROP_FRAME_COUNT:
            return float(len(self.frames))
        return 0.0

    def read(self) -> tuple[bool, np.ndarray | None]:
        if self.index >= len(self.frames):
            return False, None
        frame = self.frames[self.index]
        self.index += 1
        return True, frame

    def release(self) -> None:
        self.released = True


class _ScriptedRecognizer:
    """Returns the scripted answers in call order (one per sampled frame)."""

    def __init__(self, texts: list[str]) -> None:
        self.texts = list(texts)
        self.calls = 0

    def recognize(self, frame: Any, timeout: float | None = None) -> str:
        text = self.texts[self.calls] if self.calls < len(self.texts) else ""
        self.calls += 1
        return text


def _install_capture(monkeypatch: pytest.MonkeyPatch, frames: list[np.ndarray], fps: float) -> list[_FakeCapture]:
    captures: list[_FakeCapture] = []

    def factory(_path: str) -> _FakeCapture:
        capture = _FakeCapture(frames, fps)
        captures.append(capture)
        return capture

    monkeypatch.setattr(cv2, "VideoCapture", factory)
    return captures


def _blank_frame() -> np.ndarray:
    return np.zeros((180, 320, 3), dtype=np.uint8)


# ===========================================================================
# F-D-01  literal empty quotes / blank-frame OCR / all-empty OCR transcript
# ===========================================================================
@pytest.mark.parametrize(
    "raw",
    ['""', "''", '"" ""', '  ""  ', '" "', "“”", "‘’", "「」", "『』", "``", "‘ ’", "''''", '""\n""', '\\"\\"', '"\\"'],
)
def test_filter_subtitle_text_drops_literal_empty_quote_placeholders(raw: str) -> None:
    assert _filter_subtitle_text(raw) == ""
    assert is_placeholder_only_text(raw) is True


@pytest.mark.parametrize(
    "raw",
    ["VIVID OCR TEST 123", "第一句对白。", 'He said "hello" to everyone', "她说：“今天天气不错”", "OK"],
)
def test_filter_subtitle_text_keeps_real_subtitle_text(raw: str) -> None:
    assert _filter_subtitle_text(raw) == raw.strip()
    assert is_placeholder_only_text(raw) is False


def test_ocr_blank_quote_frames_do_not_create_segments_and_text_frames_keep_their_timing(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # 10 frames @10 fps, sample every 100 ms: frames 0-3 return literal '""', frames 4-7 the
    # real subtitle, frames 8-9 return literal "''" (all blank-frame placeholder shapes).
    frames = [_blank_frame() for _ in range(10)]
    captures = _install_capture(monkeypatch, frames, 10)
    recognizer = _ScriptedRecognizer(['""', '""', "''", "“”", "VIVID OCR TEST 123", "VIVID OCR TEST 123", "VIVID OCR TEST 123", "VIVID OCR TEST 123", "''", '""'])

    result = InternalVisionEngine().extract_text(
        tmp_path / "ocr_blank_then_text.mp4",
        tmp_path / "work",
        30,
        _ocr_config(),
        recognizer=recognizer,
        change_gating=False,
    )

    assert result.transcript == "VIVID OCR TEST 123"
    assert recognizer.calls == 10
    assert result.stats["empty_results"] == 6
    assert result.stats["entries"] == 1
    assert result.entries == [VisionEntry(start=400, end=800, text="VIVID OCR TEST 123")]
    # no placeholder-only segment can ever reach the timeline / SRT
    for entry in result.entries:
        assert entry.text.strip()
        assert is_placeholder_only_text(entry.text) is False
    srt = result.srt_path.read_text(encoding="utf-8")
    assert '""' not in srt and "''" not in srt
    assert srt.count("VIVID OCR TEST 123") == 1
    assert "00:00:00,400 --> 00:00:00,800" in srt
    assert captures[-1].released is True


@pytest.mark.parametrize("blank_answer", ['""', "''", "“”", '  ""  '])
def test_ocr_all_blank_quotes_fails_with_explicit_empty_error_and_no_artifacts(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, blank_answer: str
) -> None:
    frames = [_blank_frame() for _ in range(6)]
    _install_capture(monkeypatch, frames, 10)
    recognizer = _ScriptedRecognizer([blank_answer] * 6)
    workdir = tmp_path / "empty_work"

    with pytest.raises(VividError) as exc_info:
        InternalVisionEngine().extract_text(
            tmp_path / "ocr_all_blank.mp4",
            workdir,
            30,
            _ocr_config(),
            recognizer=recognizer,
            change_gating=False,
        )

    assert str(exc_info.value) == "Internal OCR completed but returned empty text."
    stats = exc_info.value.ocr_stats  # type: ignore[attr-defined]
    assert stats["empty_results"] == 6
    assert stats["entries"] == 0
    assert stats["error_reason"] == "empty"
    assert not (workdir / "artifacts").exists()


def _orchestrator_llm_fakes(monkeypatch: pytest.MonkeyPatch) -> dict[str, int]:
    calls = {"summary": 0, "calibration": 0}

    def fake_summarize(*_args: Any, **_kwargs: Any) -> Any:
        calls["summary"] += 1
        raise AssertionError("summary LLM must not be called for an empty transcript")

    def fake_calibrate(*_args: Any, **_kwargs: Any) -> Any:
        calls["calibration"] += 1
        raise AssertionError("calibration LLM must not be called for an empty transcript")

    monkeypatch.setattr("app.pipeline.orchestrator.summarize_transcript", fake_summarize)
    monkeypatch.setattr("app.pipeline.orchestrator.calibrate_transcript", fake_calibrate)
    return calls


@pytest.mark.parametrize("placeholder_text", ['""', "''", '""\n""', "   \n\t ", ""])
def test_orchestrator_refuses_empty_or_placeholder_transcript_before_any_llm_call(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, placeholder_text: str
) -> None:
    calls = _orchestrator_llm_fakes(monkeypatch)

    def fake_acquire(*_args: Any, **_kwargs: Any) -> TranscriptResult:
        return TranscriptResult(text=placeholder_text, acquisition_method="Internal OCR fallback")

    monkeypatch.setattr("app.pipeline.orchestrator.acquire_transcript", fake_acquire)
    options = _build_options(tmp_path, source="https://example.com/all-blank-video")

    with pytest.raises(VividError, match="Transcript is empty"):
        run_quickread(options)

    assert calls == {"summary": 0, "calibration": 0}


def test_all_blank_ocr_failure_propagates_through_orchestrator_without_llm_calls(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    media = tmp_path / "all_blank.mp4"
    media.write_text("x", encoding="utf-8")
    monkeypatch.setattr("app.pipeline.acquisition.create_media_path", lambda *_a, **_k: media)

    def empty_ocr(*_args: Any, **_kwargs: Any) -> Any:
        raise VividError("Internal OCR completed but returned empty text.")

    monkeypatch.setattr("app.pipeline.acquisition.InternalVisionEngine.extract_text", empty_ocr)
    calls = _orchestrator_llm_fakes(monkeypatch)
    options = _build_options(tmp_path, source=str(media), backend="internal", acquisition_mode="force_ocr", vision_backend="internal")

    with pytest.raises(VividError, match="returned empty text"):
        run_quickread(options)

    assert calls == {"summary": 0, "calibration": 0}


def test_auto_backend_rejects_placeholder_only_ocr_text_before_llm(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    media = tmp_path / "placeholder.mp4"
    media.write_text("x", encoding="utf-8")
    workdir = tmp_path / "work"
    options = _build_options(tmp_path, source=str(media), backend="internal", acquisition_mode="prefer_ocr", vision_backend="internal")
    monkeypatch.setattr("app.pipeline.acquisition.create_media_path", lambda *_a, **_k: media)
    monkeypatch.setattr(
        "app.pipeline.acquisition.InternalVisionEngine.extract_text",
        lambda *_a, **_k: SimpleNamespace(transcript='""', entries=[]),
    )

    with pytest.raises(VividError, match="no readable subtitle text"):
        acquire_transcript(options, "local", workdir)


# ===========================================================================
# F-D-02  silent ASR hallucination
# ===========================================================================
def test_whisper_service_skips_the_model_entirely_for_digital_silence(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    silent = _write_silent_wav(tmp_path / "silent_2s.wav", duration_ms=2000)
    service = WhisperService()

    def never_load(**_kwargs: Any) -> Any:
        raise AssertionError("Whisper model must not be loaded/run for a digitally silent file")

    monkeypatch.setattr(service, "_get_model", never_load)

    result = service.transcribe(silent, "large-v3-turbo", "cpu", "zh", "transcribe")

    assert result["text"] == ""
    assert result["segments"] == []
    assert result["silence_detected"] is True
    assert result["duration"] == 2.0
    assert result["audio_peak"] <= 8


def test_whisper_service_still_transcribes_audible_audio(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    audible = _write_tone_wav(tmp_path / "tone_2s.wav", duration_ms=2000, amplitude=1500)
    service = WhisperService()
    calls: list[tuple[str, dict[str, Any]]] = []

    class _FakeSegment:
        id = 0
        start = 0.0
        end = 1.8
        text = " 有语音的内容"

    class _FakeInfo:
        language = "zh"
        duration = 2.0

    class _FakeModel:
        def transcribe(self, audio: str, **kwargs: Any) -> Any:
            calls.append((audio, kwargs))
            return [_FakeSegment()], _FakeInfo()

    monkeypatch.setattr(service, "_get_model", lambda **_kwargs: _FakeModel())

    result = service.transcribe(audible, "large-v3-turbo", "cpu", "zh", "transcribe")

    assert calls == [(str(audible), {"language": "zh", "task": "transcribe"})]
    assert result["text"] == "有语音的内容"
    assert result["silence_detected"] is False
    assert result["duration"] == 2.0
    assert result["segments"] == [{"id": 0, "start": 0.0, "end": 1.8, "text": " 有语音的内容"}]


def test_whisper_silence_gate_streams_multi_chunk_wav(tmp_path: Path) -> None:
    from app.subsystems.transcription.whisper_service import _analyze_wav

    long_silence = _write_silent_wav(tmp_path / "long_silent.wav", duration_ms=6000)  # 96000 frames > one chunk
    metrics = _analyze_wav(long_silence)
    assert metrics is not None
    assert metrics["silent"] is True and metrics["peak"] == 0 and metrics["duration_ms"] == 6000

    long_tone = _write_tone_wav(tmp_path / "long_tone.wav", duration_ms=6000)
    metrics = _analyze_wav(long_tone)
    assert metrics is not None
    assert metrics["silent"] is False and metrics["peak"] > 8 and metrics["duration_ms"] == 6000


def test_whisper_service_exposes_optional_confidence_fields_only_when_present(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    audible = _write_tone_wav(tmp_path / "tone.wav", duration_ms=500)
    service = WhisperService()

    class _SegmentWithSignals:
        id = 3
        start = 0.0
        end = 0.4
        text = " with signals"
        no_speech_prob = 0.05
        avg_logprob = -0.2
        compression_ratio = 1.1

    class _Info:
        language = "en"
        duration = 0.5

    class _Model:
        def transcribe(self, audio: str, **kwargs: Any) -> Any:
            return [_SegmentWithSignals()], _Info()

    monkeypatch.setattr(service, "_get_model", lambda **_kwargs: _Model())
    result = service.transcribe(audible, "large-v3-turbo", "cpu", "en", "transcribe")
    segment = result["segments"][0]
    assert segment["no_speech_prob"] == pytest.approx(0.05)
    assert segment["avg_logprob"] == pytest.approx(-0.2)
    assert segment["compression_ratio"] == pytest.approx(1.1)


def test_internal_engine_fails_loudly_for_a_digitally_silent_wav_without_running_whisper(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    silent = _write_silent_wav(tmp_path / "silent_2s.wav", duration_ms=2000)
    engine = InternalTranscriptionEngine()

    def never_load(**_kwargs: Any) -> Any:
        raise AssertionError("whisper model must not be loaded for digital silence")

    monkeypatch.setattr(engine.whisper, "_get_model", never_load)

    with pytest.raises(VividError) as exc_info:
        engine.transcribe(silent, tmp_path / "work", 30, _whisper_config())

    message = str(exc_info.value)
    assert "No speech detected" in message and "silent" in message
    assert "empty" in message


def test_internal_engine_drops_whisper_hallucination_stretched_far_beyond_the_media(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """The audited 2 s silent file came back as a 0..29.98 s slogan segment; such output is refused."""
    audio = tmp_path / "silent_2s.wav"
    audio.write_bytes(b"wav")
    engine = InternalTranscriptionEngine()
    monkeypatch.setattr(
        engine.whisper,
        "transcribe",
        lambda *_a, **_k: {
            "text": "优优独播剧场——YoYo Television Series Exclusive",
            "segments": [{"id": 0, "start": 0.0, "end": 29.98, "text": " 优优独播剧场——YoYo Television Series Exclusive"}],
            "language": "zh",
            "duration": 2.0,
        },
    )

    with pytest.raises(VividError) as exc_info:
        engine.transcribe(audio, tmp_path / "work", 30, _whisper_config())

    assert "No speech detected" in str(exc_info.value)


def test_internal_engine_drops_high_no_speech_probability_segments(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    audio = tmp_path / "noise.wav"
    audio.write_bytes(b"wav")
    engine = InternalTranscriptionEngine()
    monkeypatch.setattr(
        engine.whisper,
        "transcribe",
        lambda *_a, **_k: {
            "text": "订阅频道点赞支持栏目",
            "segments": [
                {"id": 0, "start": 0.0, "end": 1.0, "text": " 订阅频道点赞支持栏目", "no_speech_prob": 0.96, "avg_logprob": -1.4}
            ],
            "language": "zh",
            "duration": 12.0,
        },
    )

    with pytest.raises(VividError, match="No speech detected"):
        engine.transcribe(audio, tmp_path / "work", 30, _whisper_config())


def test_internal_engine_keeps_speech_that_has_a_modest_no_speech_probability(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    audio = tmp_path / "speech.wav"
    audio.write_bytes(b"wav")
    engine = InternalTranscriptionEngine()
    monkeypatch.setattr(
        engine.whisper,
        "transcribe",
        lambda *_a, **_k: {
            "text": " 真实说话内容",
            "segments": [
                {"id": 0, "start": 0.0, "end": 1.2, "text": " 真实说话内容", "no_speech_prob": 0.30, "avg_logprob": -0.25}
            ],
            "language": "zh",
            "duration": 5.0,
        },
    )

    result = engine.transcribe(audio, tmp_path / "work", 30, _whisper_config())

    assert result.transcript == "真实说话内容"
    assert [segment.text for segment in result.segments] == [" 真实说话内容"]
    assert result.timeline_adjustments == {}


def test_orchestrator_stops_on_silent_asr_before_summary_or_calibration(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    silent = _write_silent_wav(tmp_path / "silent_2s.wav", duration_ms=2000)
    def never_load(**_kwargs: Any) -> Any:
        raise AssertionError("whisper model must not be loaded for digital silence")

    # The engine instance created inside acquisition is fresh; forbid real model loading for all of them.
    monkeypatch.setattr(WhisperService, "_get_model", never_load)
    calls = _orchestrator_llm_fakes(monkeypatch)
    options = _build_options(tmp_path, source=str(silent), backend="internal", vision_backend="internal")
    options.transcription_extract_audio = False  # use the already-PCM wav as-is (no ffmpeg)

    with pytest.raises(VividError) as exc_info:
        run_quickread(options)

    message = str(exc_info.value)
    assert "No speech detected" in message and "silent" in message
    assert calls == {"summary": 0, "calibration": 0}
    # nothing that looks like a transcript/summary artifact was written for the silent input
    for workdir in tmp_path.rglob("artifacts"):
        assert not (workdir / "summary.json").exists()
        assert not (workdir / "transcript.txt").exists()


# ===========================================================================
# F-D-03  timeline never beyond the media; conservative trailing-loop guard
# ===========================================================================
def test_internal_engine_clamps_whisper_segment_end_to_the_media_duration(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    audio = tmp_path / "audio.wav"
    audio.write_bytes(b"wav")
    engine = InternalTranscriptionEngine()
    monkeypatch.setattr(
        engine.whisper,
        "transcribe",
        lambda *_a, **_k: {
            "text": " first line second line",
            "segments": [
                {"id": 0, "start": 0.0, "end": 4.0, "text": " first line"},
                {"id": 1, "start": 4.0, "end": 12.5, "text": " second line"},
            ],
            "language": "en",
            "duration": 10.0,
        },
    )

    result = engine.transcribe(audio, tmp_path / "work", 30, _whisper_config(language="en"))

    assert [(s.index, s.start_ms, s.end_ms) for s in result.segments] == [(0, 0, 4000), (1, 4000, 10000)]
    assert result.transcript == "first line second line"
    assert result.timeline.status == "available"
    assert result.timeline.source == "whisper"
    assert result.timeline.segment_count == 2
    assert result.timeline.covered_ms == 10000
    assert result.timeline.media_duration_ms == 10000
    assert result.timeline.covered_ms <= result.timeline.media_duration_ms
    assert result.timeline.reason == "clamped_to_media_duration"
    assert result.timeline_adjustments["clamped_segments"] == 1
    assert result.timeline_adjustments["media_duration_ms"] == 10000
    assert result.timeline_adjustments["timeline_clamp_tolerance_ms"] == 0


def test_internal_engine_drops_whisper_segments_that_start_after_the_media_ended(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    audio = tmp_path / "audio.wav"
    audio.write_bytes(b"wav")
    engine = InternalTranscriptionEngine()
    monkeypatch.setattr(
        engine.whisper,
        "transcribe",
        lambda *_a, **_k: {
            "text": " inside outside",
            "segments": [
                {"id": 0, "start": 0.0, "end": 1.0, "text": " inside"},
                {"id": 1, "start": 2.0, "end": 2.5, "text": " outside"},
            ],
            "language": "en",
            "duration": 2.0,
        },
    )

    result = engine.transcribe(audio, tmp_path / "work", 30, _whisper_config(language="en"))

    assert [(s.start_ms, s.end_ms, s.text) for s in result.segments] == [(0, 1000, " inside")]
    assert result.transcript == " inside".strip()
    assert result.timeline.covered_ms == 1000 and result.timeline.media_duration_ms == 2000
    # a segment starting after the media ended is already filtered as out-of-range hallucination
    assert result.timeline_adjustments["hallucination_segments_dropped"] == 1
    assert result.timeline_adjustments["segments_outside_media_dropped"] == 0
    assert result.timeline_adjustments["clamped_segments"] == 0
    assert result.timeline.reason is None  # nothing was clamped; an impossible segment was dropped


def _cta_loop_payload(duration_seconds: float = 60.0) -> dict[str, Any]:
    cta = " 请不吝点赞 订阅 转发 打赏支持明镜与点点栏目"
    cta_variant = " 请不吝点赞 订阅 转发 打赏支持明镜与点栏目"
    segments = [
        {"id": 0, "start": 0.0, "end": 1.0, "text": " 好了"},
        {"id": 1, "start": 1.0, "end": 3.0, "text": " 今天的内容就到这里"},
        {"id": 2, "start": 3.0, "end": 4.3, "text": " 不要忘了一键三连"},
        {"id": 3, "start": 4.3, "end": 6.0, "text": " 咱们下期再见"},
        {"id": 4, "start": 6.0, "end": 9.7, "text": cta},
        {"id": 5, "start": 9.7, "end": 11.7, "text": cta},
        {"id": 6, "start": 11.7, "end": 12.7, "text": cta},
        {"id": 7, "start": 12.7, "end": 13.7, "text": cta_variant},
        {"id": 8, "start": 13.7, "end": 43.68, "text": cta},
    ]
    text = "".join(item["text"] for item in segments).strip()
    return {"text": text, "segments": segments, "language": "zh", "duration": duration_seconds}


def test_internal_engine_collapses_only_the_trailing_repeated_cta_loop(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    audio = tmp_path / "bili_like.wav"
    audio.write_bytes(b"wav")
    engine = InternalTranscriptionEngine()
    monkeypatch.setattr(engine.whisper, "transcribe", lambda *_a, **_k: _cta_loop_payload(duration_seconds=60.0))

    result = engine.transcribe(audio, tmp_path / "work", 30, _whisper_config())

    texts = [segment.text.strip() for segment in result.segments]
    # the four real lines survive untouched; the five near-identical CTA copies collapse to the first one
    assert texts == [
        "好了",
        "今天的内容就到这里",
        "不要忘了一键三连",
        "咱们下期再见",
        "请不吝点赞 订阅 转发 打赏支持明镜与点点栏目",
    ]
    assert [segment.index for segment in result.segments] == [0, 1, 2, 3, 4]
    assert result.transcript == "好了今天的内容就到这里不要忘了一键三连咱们下期再见请不吝点赞订阅转发打赏支持明镜与点点栏目"
    assert "请不吝点赞" in result.transcript and result.transcript.count("请不吝点赞") == 1
    assert "咱们下期再见" in result.transcript and "不要忘了一键三连" in result.transcript
    # the kept CTA occurrence keeps its original short timing (no 30 s stretch)
    cta_segment = result.segments[-1]
    assert (cta_segment.start_ms, cta_segment.end_ms) == (6000, 9700)
    assert result.timeline_adjustments["duplicate_tail_segments_removed"] == 4
    assert result.timeline.segment_count == 5
    assert result.timeline.covered_ms <= result.timeline.media_duration_ms
    assert all(segment.end_ms <= result.timeline.media_duration_ms for segment in result.segments)
    # every segment is inside the rebuilt transcript (text/segment coverage consistent once whitespace is normalised)
    assert "".join("".join(segment.text.split()) for segment in result.segments) == "".join(result.transcript.split())


def test_internal_engine_dedupes_then_clamps_the_bilibili_style_tail(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    audio = tmp_path / "bili_tail.wav"
    audio.write_bytes(b"wav")
    engine = InternalTranscriptionEngine()
    payload = _cta_loop_payload(duration_seconds=42.0)  # last (dropped) CTA copy ends at 43.68 s
    monkeypatch.setattr(engine.whisper, "transcribe", lambda *_a, **_k: payload)

    result = engine.transcribe(audio, tmp_path / "work", 30, _whisper_config())

    assert result.timeline.media_duration_ms == 42000
    assert result.timeline.covered_ms == 9700
    assert result.timeline.segment_count == len(result.segments) == 5
    assert all(0 <= segment.start_ms <= segment.end_ms <= 42000 for segment in result.segments)
    assert any(segment.source == "whisper" for segment in result.segments)
    assert result.transcript.count("请不吝点赞") == 1


def test_internal_engine_keeps_genuine_trailing_repetition_and_mid_transcript_repeats(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    audio = tmp_path / "repeat.wav"
    audio.write_bytes(b"wav")
    engine = InternalTranscriptionEngine()
    real_twice = {
        "text": " 这段很重要 这段很重要",
        "segments": [
            {"id": 0, "start": 0.0, "end": 1.0, "text": " 这段很重要"},
            {"id": 1, "start": 1.0, "end": 2.0, "text": " 这段很重要"},
        ],
        "language": "zh",
        "duration": 2.0,
    }
    monkeypatch.setattr(engine.whisper, "transcribe", lambda *_a, **_k: real_twice)
    twice = engine.transcribe(audio, tmp_path / "work1", 30, _whisper_config())
    assert [s.text for s in twice.segments] == [" 这段很重要", " 这段很重要"]
    assert twice.timeline_adjustments == {}
    assert twice.transcript.count("这段很重要") == 2

    mid_repeats = {
        "text": " 重要的事情说三遍 重要的事情说三遍 重要的事情说三遍 最后还有一句正常的话",
        "segments": [
            {"id": 0, "start": 0.0, "end": 1.0, "text": " 重要的事情说三遍"},
            {"id": 1, "start": 1.0, "end": 2.0, "text": " 重要的事情说三遍"},
            {"id": 2, "start": 2.0, "end": 3.0, "text": " 重要的事情说三遍"},
            {"id": 3, "start": 3.0, "end": 5.0, "text": " 最后还有一句正常的话"},
        ],
        "language": "zh",
        "duration": 5.0,
    }
    monkeypatch.setattr(engine.whisper, "transcribe", lambda *_a, **_k: mid_repeats)
    mid = engine.transcribe(audio, tmp_path / "work2", 30, _whisper_config())
    assert [s.text for s in mid.segments] == [item["text"] for item in mid_repeats["segments"]]
    assert mid.timeline_adjustments == {}
    assert mid.transcript.count("重要的事情说三遍") == 3


def test_acquisition_emits_a_visible_timeline_adjusted_event(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    media = tmp_path / "input.wav"
    media.write_bytes(b"wav")
    options = _build_options(tmp_path, source=str(media), backend="internal")
    from app.models.transcript import TranscriptSegment, build_timeline

    segments = [TranscriptSegment(index=0, start_ms=0, end_ms=1000, text="正常一句", source="whisper")]
    timeline = build_timeline(segments, source="whisper", media_duration_ms=1000)
    adjustments = {"clamped_segments": 1, "media_duration_ms": 1000, "timeline_clamp_tolerance_ms": 0}
    monkeypatch.setattr("app.pipeline.acquisition.create_media_path", lambda *_a, **_k: media)
    monkeypatch.setattr(
        "app.pipeline.acquisition.InternalTranscriptionEngine.transcribe",
        lambda *_a, **_k: InternalTranscriptionResult(
            transcript="正常一句", audio_path=tmp_path / "a.wav", runtime_device="cpu", segments=segments, timeline=timeline, timeline_adjustments=adjustments
        ),
    )
    events: list[tuple[str, dict[str, Any] | None]] = []
    result = acquire_transcript(options, "local", tmp_path / "work", event_callback=lambda stage, message, data=None: events.append((stage, data)))

    assert result.acquisition_method == "Internal Whisper large-v3-turbo"
    stages = [stage for stage, _ in events]
    assert "timeline_adjusted" in stages
    payload = dict(events)["timeline_adjusted"]
    assert payload["clamped_segments"] == 1 and payload["media_duration_ms"] == 1000


# ===========================================================================
# F-D-04  source normalisation (Bilibili tracking/punctuation, idempotent)
# ===========================================================================
@pytest.mark.parametrize(
    "variant",
    [
        BILI_TRACKED,
        "https://www.bilibili.com/video/BV1hT1MzzETG/",
        "https://www.bilibili.com/video/BV1hT1MzzETG",
        "https://www.bilibili.com/video/BV1hT1MzzETG/?spm_id_from=333.999&vd_source=abc123#reply123",
        "https://www.bilibili.com/video/BV1hT1MzzETG/。",
        "https://www.bilibili.com/video/BV1hT1MzzETG/，",
        "https://www.bilibili.com/video/BV1hT1MzzETG/！  ",
        "http://m.bilibili.com/video/BV1hT1MzzETG/?from=search&share_source=copy_web&share_medium=android",
        "https://m.bilibili.com/video/BV1hT1MzzETG?vd_source=abc&spm_id_from=333.788",
        "  https://www.bilibili.com/video/BV1hT1MzzETG/?bbid=1&ts=1700000000&unique_k=abc  ",
        "看这个视频 https://www.bilibili.com/video/BV1hT1MzzETG/?spm_id_from=333.999&vd_source=abc123 很好看",
    ],
)
def test_bilibili_url_variants_normalise_to_one_idempotent_identity(variant: str) -> None:
    normalized = normalize_source(variant)
    assert normalized == BILI_CANON
    assert normalize_source(normalized) == normalized  # idempotent
    assert "BV1hT1MzzETG" in normalized  # video identity preserved with original casing
    assert "spm_id_from" not in normalized and "vd_source" not in normalized


def test_bilibili_normalisation_keeps_meaningful_parameters_and_other_paths() -> None:
    multi_part = normalize_source("https://www.bilibili.com/video/BV1hT1MzzETG/?p=2&t=12&spm_id_from=333.999&vd_source=abc")
    assert multi_part == "https://www.bilibili.com/video/BV1hT1MzzETG?p=2&t=12"
    assert normalize_source(multi_part) == multi_part
    bangumi = normalize_source("https://www.bilibili.com/bangumi/play/ep123?share_source=copy&spm_id_from=1")
    assert bangumi == "https://www.bilibili.com/bangumi/play/ep123"
    short = normalize_source("https://b23.tv/av123?share_source=copy")
    assert short == "https://b23.tv/av123"
    # av ids are identity as well
    assert normalize_source("https://www.bilibili.com/video/av170001/?spm_id_from=1") == "https://www.bilibili.com/video/av170001"


def test_generic_urls_drop_only_tracking_parameters_and_trailing_punctuation() -> None:
    assert (
        normalize_source("https://example.com/watch?v=abc123&utm_source=news&utm_medium=email&fbclid=xyz")
        == "https://example.com/watch?v=abc123"
    )
    assert normalize_source("https://example.com/page/。") == "https://example.com/page/"
    assert normalize_source("https://example.com/page?a=1&gclid=zzz") == "https://example.com/page?a=1"
    # local paths and bare tokens are never URL-normalised
    local = "D:\\videos\\clip.1.mp4"
    assert normalize_source(local) == local
    assert normalize_source("  D:\\videos\\clip 1.mp4  ") == "D:\\videos\\clip 1.mp4"
    assert normalize_source("BV1hT1MzzETG") == "BV1hT1MzzETG"


def test_douyin_share_extraction_does_not_regress() -> None:
    assert normalize_douyin_source(DOUYIN_SHARE) == DOUYIN_URL
    assert normalize_douyin_source("[点击观看](https://v.douyin.com/PCed4Z1_65A/)") == DOUYIN_URL
    assert normalize_douyin_source("https://v.douyin.com/PCed4Z1_65A/。") == DOUYIN_URL
    assert normalize_source(DOUYIN_SHARE) == DOUYIN_URL
    assert normalize_source("https://v.douyin.com/PCed4Z1_65A/。") == DOUYIN_URL
    assert normalize_source("[点击观看](https://v.douyin.com/PCed4Z1_65A/)") == DOUYIN_URL


def test_detector_rules_and_source_normalisation_agree() -> None:
    assert detect_platform(BILI_TRACKED) == "bilibili"
    assert detect_platform("https://www.bilibili.com/video/BV1hT1MzzETG/。") == "bilibili"
    assert detect_platform(DOUYIN_SHARE) == "douyin"
    assert detect_platform("[点击观看](https://v.douyin.com/PCed4Z1_65A/)") == "douyin"
    assert detect_platform("https://b23.tv/av123") == "bilibili"
    assert detect_platform("https://example.com/video/123?utm_source=x") == "generic"
    assert detect_platform("unknown-token") == "generic"
    assert detect_platform("D:\\videos\\missing.mp4") == "local"
    assert detect_platform("local-file.mp4") == "local"
    assert detect_platform(BILI_TRACKED, "generic") == "generic"  # forced platform still wins
    assert detect_platform("https://youtu.be/abc123?si=track&t=15") == "youtube"


def test_validate_request_normalises_source_and_makes_fingerprints_identical() -> None:
    tracked = validate_request({"source": BILI_TRACKED})
    canonical = validate_request({"source": "https://www.bilibili.com/video/BV1hT1MzzETG/"})
    trailing = validate_request({"source": "https://www.bilibili.com/video/BV1hT1MzzETG/。"})
    mobile = validate_request({"source": "http://m.bilibili.com/video/BV1hT1MzzETG/?spm_id_from=333.999&vd_source=abc123"})

    assert tracked["source"] == canonical["source"] == trailing["source"] == mobile["source"] == BILI_CANON
    assert _fingerprint(tracked, None) == _fingerprint(canonical, None) == _fingerprint(trailing, None) == _fingerprint(mobile, None)
    assert "spm_id_from" not in tracked["source"] and "vd_source" not in tracked["source"]

    # Douyin share text becomes its clean URL; local paths and non-URL tokens keep working.
    assert validate_request({"source": DOUYIN_SHARE})["source"] == DOUYIN_URL
    assert validate_request({"source": "  D:\\videos\\clip.mp4  "})["source"] == "D:\\videos\\clip.mp4"
    assert validate_request({"source": "  https://example.com/plain  "})["source"] == "https://example.com/plain"
    # empty sources are still rejected
    from app.agent.errors import AgentError

    with pytest.raises(AgentError):
        validate_request({"source": "   "})
    with pytest.raises(AgentError):
        validate_request({"source": "https://" + "a" * 5000})


def test_bilibili_adapter_hands_the_normalised_url_to_the_helper(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    helper = tmp_path / "bili.py"
    helper.write_text("# helper", encoding="utf-8")
    captured: dict[str, Any] = {}

    def fake_run(command: list[str], cwd: Any = None, retries: int = 1, **kwargs: Any) -> None:
        captured["command"] = command
        outdir = Path(command[command.index("--output") + 1])
        outdir.mkdir(parents=True, exist_ok=True)
        (outdir / "video.mp4").write_bytes(b"\x00\x00\x00\x18ftypmp42")

    monkeypatch.setattr("app.adapters.bilibili.run_command", fake_run)
    monkeypatch.setattr("app.adapters.bilibili.shutil.which", lambda name: "ffmpeg")
    adapter = BilibiliAdapter(helper)
    adapter.download_media(
        "https://www.bilibili.com/video/BV1hT1MzzETG/?spm_id_from=333.999&vd_source=abc123。",
        tmp_path,
        "ffmpeg",
    )
    command = captured["command"]
    assert command[command.index("--url") + 1] == BILI_CANON
    assert "spm_id_from" not in " ".join(command)


def test_orchestrator_uses_the_canonical_source_for_workdir_and_result(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr("app.pipeline.orchestrator.acquire_transcript", lambda *_a, **_k: TranscriptResult(text="正常文本", acquisition_method="fake"))
    from app.models.summary import SummaryResult

    monkeypatch.setattr(
        "app.pipeline.orchestrator.summarize_transcript",
        lambda *_a, **_k: SummaryResult(one_line="一句话", detailed="详细", key_points=["要点"], provider="test"),
    )
    monkeypatch.setattr("app.pipeline.orchestrator.calibrate_transcript", lambda *_a, **_k: None)
    options = _build_options(tmp_path, source=BILI_TRACKED + "。", acquisition_mode="auto")

    original = options
    result = run_quickread(options)

    assert options is original and options.source == BILI_TRACKED + "。"  # caller options are not mutated
    assert result.source.raw_source == BILI_CANON
    assert result.source.platform == "bilibili"
    # the run state records the canonical source, not the tracking URL
    import json

    state = json.loads((result.artifacts.workdir / "artifacts" / "run_state.json").read_text(encoding="utf-8"))
    assert state["source"] == BILI_CANON


# ===========================================================================
# F-D-05  acquisition_method reflects the OCR backend that actually ran
# ===========================================================================
def _auto_backend_fixtures(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, *, vision_backend: str, ocr_result: Any) -> tuple[RuntimeOptions, dict[str, Any]]:
    media = tmp_path / "input.mp4"
    media.write_text("x", encoding="utf-8")
    options = _build_options(tmp_path, source=str(media), backend="auto", vision_backend=vision_backend)
    monkeypatch.setattr("app.pipeline.acquisition.create_media_path", lambda *_a, **_k: media)
    monkeypatch.setattr(
        "app.pipeline.acquisition.InternalTranscriptionEngine.transcribe",
        lambda *_a, **_k: (_ for _ in ()).throw(RuntimeError("no audio track")),
    )
    monkeypatch.setattr(
        "app.pipeline.acquisition.Ears4Adapter.transcribe",
        lambda *_a, **_k: (_ for _ in ()).throw(VividError("Ears4 refused")),
    )
    calls: dict[str, Any] = {"internal": 0, "eyes": 0}

    def fake_internal(*_args: Any, **_kwargs: Any) -> Any:
        calls["internal"] += 1
        if isinstance(ocr_result, BaseException):
            raise ocr_result
        return ocr_result

    monkeypatch.setattr("app.pipeline.acquisition.InternalVisionEngine.extract_text", fake_internal)
    return options, calls


def test_auto_backend_internal_ocr_fallback_is_labelled_internal_not_eyes(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    entries = [SimpleNamespace(start=0, end=900, text="回退字幕")]
    result_obj = SimpleNamespace(transcript="回退字幕", entries=entries)
    options, calls = _auto_backend_fixtures(tmp_path, monkeypatch, vision_backend="internal", ocr_result=result_obj)

    def eyes_must_not_run(*_a: Any, **_k: Any) -> Any:
        raise AssertionError("Eyes OCR must not be called when vision_backend is internal")

    monkeypatch.setattr("app.pipeline.acquisition.EyesAdapter.extract_text", eyes_must_not_run)
    events: list[tuple[str, dict[str, Any] | None]] = []
    result = acquire_transcript(options, "local", tmp_path / "work", event_callback=lambda stage, message, data=None: events.append((stage, data)))

    assert calls["internal"] == 1
    assert result.acquisition_method == "Internal OCR fallback"
    assert "Eyes" not in result.acquisition_method
    assert result.text == "回退字幕"
    assert [(s.start_ms, s.end_ms, s.text, s.source) for s in result.segments] == [(0, 900, "回退字幕", "ocr")]
    assert result.timeline.source == "ocr"
    assert any(stage == "ocr_fallback" for stage, _ in events)


def test_auto_backend_eyes_ocr_fallback_is_still_labelled_eyes(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    # vision_backend=eyes_api: internal OCR is skipped, the real Eyes adapter result is labelled Eyes.
    options, calls = _auto_backend_fixtures(tmp_path, monkeypatch, vision_backend="eyes_api", ocr_result=AssertionError("internal OCR must not run"))
    monkeypatch.setattr("app.pipeline.acquisition.EyesAdapter.extract_text", lambda *_a, **_k: "Eyes 字幕")

    result = acquire_transcript(options, "local", tmp_path / "work")

    assert calls["internal"] == 0
    assert result.acquisition_method == "Eyes OCR fallback"
    assert result.text == "Eyes 字幕"
    assert result.timeline.reason == "backend_no_timestamps"


def test_auto_backend_internal_ocr_failure_with_auto_vision_falls_back_to_eyes_and_says_so(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    options, calls = _auto_backend_fixtures(
        tmp_path, monkeypatch, vision_backend="auto", ocr_result=VividError("Internal OCR completed but returned empty text.")
    )
    monkeypatch.setattr("app.pipeline.acquisition.EyesAdapter.extract_text", lambda *_a, **_k: "Eyes 补救字幕")

    result = acquire_transcript(options, "local", tmp_path / "work")

    assert calls["internal"] == 1
    assert result.acquisition_method == "Eyes OCR fallback"
    assert result.text == "Eyes 补救字幕"


def test_auto_backend_empty_eyes_text_is_rejected_not_treated_as_success(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    options, _calls = _auto_backend_fixtures(tmp_path, monkeypatch, vision_backend="eyes_api", ocr_result=AssertionError("internal OCR must not run"))
    monkeypatch.setattr("app.pipeline.acquisition.EyesAdapter.extract_text", lambda *_a, **_k: '""')

    with pytest.raises(VividError, match="no readable subtitle text"):
        acquire_transcript(options, "local", tmp_path / "work")
