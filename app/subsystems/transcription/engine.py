from __future__ import annotations

import difflib
import re
import wave
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor, TimeoutError
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from ...exceptions import VividError
from ...models.transcript import (
    TranscriptSegment,
    TranscriptTimeline,
    build_timeline,
    segments_from_paraformer,
    segments_from_whisper,
    unavailable_timeline,
)
from ...services.project_naming import sanitize_name
from ...utils.text import clean_transcript
from .device import resolve_runtime_device, resolve_torch_runtime_device
from .ffmpeg_service import ensure_ffmpeg_available, extract_audio, is_audio_file, split_audio
from .models import TranscriptionRequestConfig
from .paraformer_service import ParaformerService
from .whisper_service import WhisperService


@dataclass(slots=True)
class InternalTranscriptionResult:
    transcript: str
    audio_path: Path
    runtime_device: str
    segments: list[TranscriptSegment] = field(default_factory=list)
    timeline: TranscriptTimeline = field(default_factory=TranscriptTimeline)
    # What the Whisper output guards changed (clamped segments, dropped
    # hallucination segments, removed duplicate tail loops, thresholds).
    timeline_adjustments: dict[str, Any] = field(default_factory=dict)


class InternalTranscriptionEngine:
    PARA_FORMER_SEGMENT_SECONDS = 120

    def __init__(self, ffmpeg_bin: str = "ffmpeg", whisper_root: Path | None = None) -> None:
        self.ffmpeg_bin = ffmpeg_bin
        self.whisper = WhisperService(whisper_root=whisper_root)
        self.paraformer = ParaformerService(model_root=whisper_root)

    def transcribe(
        self,
        source_path: Path,
        workdir: Path,
        timeout_seconds: int,
        request_config: TranscriptionRequestConfig,
    ) -> InternalTranscriptionResult:
        audio_path = self._prepare_audio(source_path, workdir, request_config)
        runtime_device = self._resolve_device(request_config)
        transcribe_func, transcribe_args = self._build_transcription_call(
            audio_path,
            workdir,
            runtime_device,
            request_config,
        )
        with ThreadPoolExecutor(max_workers=1) as executor:
            future = executor.submit(
                transcribe_func,
                *transcribe_args,
            )
            try:
                result = future.result(timeout=timeout_seconds)
            except TimeoutError as exc:
                raise VividError(f"Internal transcription timed out after {timeout_seconds}s.") from exc
        if not isinstance(result, dict):
            result = {"text": str(result or ""), "segments": []}
        transcript = clean_transcript(result.get("text") or "")
        if not transcript:
            if result.get("silence_detected"):
                raise VividError("No speech detected in the audio: the track is silent, so the transcript is empty.")
            raise VividError("Internal transcription completed but returned empty transcript.")
        adjustments: dict[str, Any] = {}
        if request_config.model == ParaformerService.MODEL_NAME:
            timing = result.get("timing") if isinstance(result.get("timing"), dict) else {}
            segments, timeline = segments_from_paraformer(
                result.get("segments"),
                segment_seconds=timing.get("segment_seconds") or self.PARA_FORMER_SEGMENT_SECONDS,
                chunk_durations_ms=timing.get("chunk_durations_ms"),
                media_duration_ms=timing.get("media_duration_ms"),
            )
        else:
            segments, timeline, transcript, adjustments = _finalize_whisper_output(result, transcript)
        return InternalTranscriptionResult(
            transcript=transcript,
            audio_path=audio_path,
            runtime_device=runtime_device,
            segments=segments,
            timeline=timeline,
            timeline_adjustments=adjustments,
        )

    def _resolve_device(self, request_config: TranscriptionRequestConfig) -> str:
        if request_config.model == ParaformerService.MODEL_NAME:
            return resolve_torch_runtime_device(request_config.device)
        return resolve_runtime_device(request_config.device)

    def _prepare_audio(
        self,
        source_path: Path,
        workdir: Path,
        request_config: TranscriptionRequestConfig,
    ) -> Path:
        if not source_path.exists():
            raise FileNotFoundError(f"Source path does not exist: {source_path}")
        if is_audio_file(source_path) and not request_config.extract_audio:
            return source_path
        ensure_ffmpeg_available(self.ffmpeg_bin)
        audio_name = sanitize_name(source_path.stem, fallback="audio")
        audio_path = workdir / "media" / "audio" / f"{audio_name}.wav"
        return extract_audio(source_path, audio_path, ffmpeg_bin=self.ffmpeg_bin)

    def _transcribe_paraformer(
        self,
        audio_path: Path,
        runtime_device: str,
        language: str | None,
        task: str,
    ) -> dict[str, Any]:
        return self.paraformer.transcribe(
            audio_path,
            runtime_device,
            language=language,
            task=task,
        )

    def _build_transcription_call(
        self,
        audio_path: Path,
        workdir: Path,
        runtime_device: str,
        request_config: TranscriptionRequestConfig,
    ) -> tuple[Callable[..., dict[str, Any]], tuple[Any, ...]]:
        if request_config.model == ParaformerService.MODEL_NAME:
            return self._transcribe_paraformer_chunks, (
                self._prepare_paraformer_audio_chunks(audio_path, workdir),
                runtime_device,
                request_config.language,
                request_config.task,
            )
        return self.whisper.transcribe, (
            audio_path,
            request_config.model,
            runtime_device,
            request_config.language,
            request_config.task,
        )

    def _prepare_paraformer_audio_chunks(self, audio_path: Path, workdir: Path) -> list[Path]:
        ensure_ffmpeg_available(self.ffmpeg_bin)
        chunk_dir_name = sanitize_name(audio_path.stem, fallback="audio")
        return split_audio(
            audio_path,
            workdir / "media" / "audio_chunks" / chunk_dir_name,
            ffmpeg_bin=self.ffmpeg_bin,
            segment_seconds=self.PARA_FORMER_SEGMENT_SECONDS,
        )

    def _transcribe_paraformer_chunks(
        self,
        audio_chunks: list[Path],
        runtime_device: str,
        language: str | None,
        task: str,
    ) -> dict[str, Any]:
        texts: list[str] = []
        segments: list[dict[str, Any]] = []
        chunk_durations_ms: dict[int, int] = {}
        for chunk_index, chunk_path in enumerate(audio_chunks):
            result = self.paraformer.transcribe(
                chunk_path,
                runtime_device,
                language=language,
                task=task,
            )
            text = str(result.get("text") or "").strip()
            if text:
                texts.append(text)
            chunk_segments: list[dict[str, Any]] = []
            for segment in result.get("segments") or []:
                if isinstance(segment, dict):
                    chunk_segments.append(dict(segment))
                elif str(segment or "").strip():
                    chunk_segments.append({"text": str(segment)})
            if not chunk_segments and text:
                # The backend returned only text for this chunk; represent the
                # whole chunk as the smallest accurate (chunk-level) span.
                chunk_segments.append({"text": text})
            for payload in chunk_segments:
                if not str(payload.get("text") or "").strip():
                    continue
                payload["chunk_index"] = chunk_index
                segments.append(payload)
            duration_ms = _audio_duration_ms(chunk_path)
            if duration_ms is not None:
                chunk_durations_ms[chunk_index] = duration_ms
            if runtime_device == "cuda":
                _empty_torch_cuda_cache()
        media_duration_ms = (
            sum(chunk_durations_ms.values())
            if audio_chunks and len(chunk_durations_ms) == len(audio_chunks)
            else None
        )
        return {
            "text": " ".join(texts).strip(),
            "segments": segments,
            "language": "zh",
            "timing": {
                "segment_seconds": self.PARA_FORMER_SEGMENT_SECONDS,
                "chunk_count": len(audio_chunks),
                "chunk_durations_ms": chunk_durations_ms,
                "media_duration_ms": media_duration_ms,
            },
        }


def _empty_torch_cuda_cache() -> None:
    try:
        import torch  # type: ignore
    except Exception:
        return
    try:
        torch.cuda.empty_cache()
    except Exception:
        return


def _audio_duration_ms(path: Path) -> int | None:
    """Measure a PCM WAV chunk duration; return None when it cannot be read."""

    try:
        with wave.open(str(path), "rb") as reader:
            frame_rate = reader.getframerate()
            frames = reader.getnframes()
    except Exception:
        return None
    if frame_rate <= 0 or frames <= 0:
        return None
    return int(round(frames / frame_rate * 1000))


def _seconds_to_ms(value: Any) -> int | None:
    if isinstance(value, bool) or value is None:
        return None
    try:
        number = float(value)
    except (TypeError, ValueError):
        return None
    if number != number or number in (float("inf"), float("-inf")):
        return None
    return int(round(number * 1000))


# ---------------------------------------------------------------------------
# Whisper output guards (F-D-02 silent hallucination, F-D-03 tail loops and
# timeline overflow).  All thresholds are deliberately conservative: only
# impossible or clearly-looping Whisper output is touched, real speech is kept.
# ---------------------------------------------------------------------------
_WHISPER_NO_SPEECH_PROB_DROP = 0.9
_WHISPER_NO_SPEECH_PROB_THRESHOLD = 0.6
_WHISPER_LOW_LOGPROB_THRESHOLD = -1.0
_WHISPER_HALLUCINATION_MIN_OVERSHOOT_MS = 5000
_WHISPER_HALLUCINATION_OVERSHOOT_FACTOR = 0.5
_WHISPER_TAIL_LOOP_MIN_RUN = 3
_WHISPER_TAIL_LOOP_MIN_CHARS = 6
_WHISPER_TAIL_LOOP_MAX_CHARS = 80
_WHISPER_TAIL_LOOP_SIMILARITY = 0.85
_LOOP_KEY_STRIP = re.compile(r"[\W_]+", re.UNICODE)


def _as_float(value: Any) -> float | None:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return None
    number = float(value)
    if number != number or number in (float("inf"), float("-inf")):
        return None
    return number


def _payload_seconds_to_ms(value: Any) -> int | None:
    number = _as_float(value)
    if number is None:
        return None
    return int(round(number * 1000))


def _filter_whisper_hallucination_payloads(raw_segments: list[Any], media_duration_ms: int | None) -> tuple[list[Any], int]:
    """Drop Whisper segments that are no-speech hallucinations or impossible in time.

    * ``no_speech_prob >= 0.9`` (or the faster-whisper combination of a high
      no-speech probability with a very low average log-probability) is treated
      as no speech.
    * A segment starting after the media ended, or ending more than
      ``max(5 s, 50 % of the media duration)`` past the media duration, cannot
      be real speech (the audit saw a 2 s silent file "transcribed" as a 30 s
      slogan); it is dropped as hallucination.  Smaller overshoots are clamped
      later instead of being dropped.
    """
    kept: list[Any] = []
    dropped = 0
    for item in raw_segments:
        if not isinstance(item, dict):
            kept.append(item)
            continue
        no_speech_prob = _as_float(item.get("no_speech_prob"))
        avg_logprob = _as_float(item.get("avg_logprob"))
        if no_speech_prob is not None and (
            no_speech_prob >= _WHISPER_NO_SPEECH_PROB_DROP
            or (
                no_speech_prob >= _WHISPER_NO_SPEECH_PROB_THRESHOLD
                and avg_logprob is not None
                and avg_logprob <= _WHISPER_LOW_LOGPROB_THRESHOLD
            )
        ):
            dropped += 1
            continue
        start_ms = _payload_seconds_to_ms(item.get("start"))
        end_ms = _payload_seconds_to_ms(item.get("end"))
        if media_duration_ms and media_duration_ms > 0 and start_ms is not None and end_ms is not None:
            tolerated_end = media_duration_ms + max(
                _WHISPER_HALLUCINATION_MIN_OVERSHOOT_MS,
                int(media_duration_ms * _WHISPER_HALLUCINATION_OVERSHOOT_FACTOR),
            )
            if start_ms >= media_duration_ms or end_ms > tolerated_end:
                dropped += 1
                continue
        kept.append(item)
    return kept, dropped


def _loop_key(text: str) -> str:
    return _LOOP_KEY_STRIP.sub("", str(text or "").lower())


def _collapse_trailing_repeated_segments(segments: list[TranscriptSegment]) -> tuple[list[TranscriptSegment], int]:
    """Collapse a repeated phrase loop at the very end of a Whisper transcript.

    Only a *trailing* run of at least three consecutive near-identical short
    segments is treated as a loop (the Bilibili audit saw the same CTA line five
    times at the tail, the last time stretched to 30 s).  The first occurrence is
    kept with its real timing and the duplicates are removed; two consecutive
    equal lines or repeated content anywhere else are left untouched so genuine
    repetition is preserved.
    """
    if len(segments) < _WHISPER_TAIL_LOOP_MIN_RUN:
        return list(segments), 0
    keys = [_loop_key(segment.text) for segment in segments]
    tail_key = keys[-1]
    if not (_WHISPER_TAIL_LOOP_MIN_CHARS <= len(tail_key) <= _WHISPER_TAIL_LOOP_MAX_CHARS):
        return list(segments), 0
    start = len(segments) - 1
    while start - 1 >= 0:
        candidate = keys[start - 1]
        if not (_WHISPER_TAIL_LOOP_MIN_CHARS <= len(candidate) <= _WHISPER_TAIL_LOOP_MAX_CHARS):
            break
        ratio = difflib.SequenceMatcher(None, candidate, tail_key).ratio()
        if ratio < _WHISPER_TAIL_LOOP_SIMILARITY:
            break
        start -= 1
    run_length = len(segments) - start
    if run_length < _WHISPER_TAIL_LOOP_MIN_RUN:
        return list(segments), 0
    kept = list(segments[: start + 1])
    for index, segment in enumerate(kept):
        segment.index = index
    return kept, run_length - 1


def _clamp_whisper_segments_to_media(
    segments: list[TranscriptSegment], media_duration_ms: int | None
) -> tuple[list[TranscriptSegment], int, int]:
    """Keep Whisper timestamps inside the media duration (F-D-03).

    Segments starting at/after the media end are dropped; an ``end_ms`` past the
    media end is clamped to the media duration (tolerance 0 ms).  Returns
    ``(segments, clamped_count, dropped_count)``.
    """
    if not media_duration_ms or media_duration_ms <= 0:
        return list(segments), 0, 0
    kept: list[TranscriptSegment] = []
    clamped = 0
    dropped = 0
    for segment in segments:
        if segment.start_ms >= media_duration_ms:
            dropped += 1
            continue
        if segment.end_ms > media_duration_ms:
            segment.end_ms = max(segment.start_ms, int(media_duration_ms))
            clamped += 1
        kept.append(segment)
    for index, segment in enumerate(kept):
        segment.index = index
    return kept, clamped, dropped


def _rebuild_whisper_timeline(
    segments: list[TranscriptSegment],
    previous: TranscriptTimeline,
    media_duration_ms: int | None,
    *,
    clamped: bool,
) -> TranscriptTimeline:
    if not segments:
        return unavailable_timeline("no_segments", media_duration_ms=media_duration_ms)
    status = previous.status if previous.status in {"available", "partial"} else "available"
    reason = previous.reason
    if clamped and not reason:
        reason = "clamped_to_media_duration"
    return build_timeline(
        segments,
        status=status,
        source="whisper",
        reason=reason,
        media_duration_ms=media_duration_ms,
    )


def _finalize_whisper_output(
    result: dict[str, Any], transcript: str
) -> tuple[list[TranscriptSegment], TranscriptTimeline, str, dict[str, Any]]:
    """Apply the Whisper hallucination/tail-loop/timeline guards to a backend result."""
    duration_seconds = _as_float(result.get("duration"))
    media_duration_ms = int(round(duration_seconds * 1000)) if duration_seconds is not None and duration_seconds > 0 else None
    raw_segments = list(result.get("segments") or [])
    payloads, hallucination_dropped = _filter_whisper_hallucination_payloads(raw_segments, media_duration_ms)
    segments, timeline = segments_from_whisper(payloads, media_duration_ms=media_duration_ms)
    if hallucination_dropped and not segments:
        raise VividError(
            "No speech detected in the audio: Whisper only produced out-of-range or no-speech segments, "
            "so the transcript is empty."
        )
    segments, duplicate_tail_removed = _collapse_trailing_repeated_segments(segments)
    segments, clamped_segments, segments_outside_media = _clamp_whisper_segments_to_media(segments, media_duration_ms)
    if segments_outside_media and not segments:
        raise VividError("Whisper returned no segments inside the media duration: the transcript is empty.")
    text_changed = bool(hallucination_dropped or duplicate_tail_removed or segments_outside_media)
    if text_changed:
        rebuilt = clean_transcript("".join(segment.text for segment in segments))
        if not rebuilt:
            raise VividError("Internal transcription completed but returned empty transcript.")
        transcript = rebuilt
    adjustments: dict[str, Any] = {}
    if text_changed or clamped_segments:
        timeline = _rebuild_whisper_timeline(
            segments,
            timeline,
            media_duration_ms,
            clamped=bool(clamped_segments or segments_outside_media),
        )
        adjustments = {
            "clamped_segments": clamped_segments,
            "duplicate_tail_segments_removed": duplicate_tail_removed,
            "hallucination_segments_dropped": hallucination_dropped,
            "segments_outside_media_dropped": segments_outside_media,
            "media_duration_ms": media_duration_ms,
            "timeline_clamp_tolerance_ms": 0,
            "hallucination_min_overshoot_ms": _WHISPER_HALLUCINATION_MIN_OVERSHOOT_MS,
            "hallucination_overshoot_factor": _WHISPER_HALLUCINATION_OVERSHOOT_FACTOR,
            "tail_loop_min_run": _WHISPER_TAIL_LOOP_MIN_RUN,
            "tail_loop_similarity": _WHISPER_TAIL_LOOP_SIMILARITY,
        }
    return segments, timeline, transcript, adjustments
