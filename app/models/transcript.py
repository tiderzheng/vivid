from __future__ import annotations

from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

TRANSCRIPT_SCHEMA_VERSION = 2
TRANSCRIPT_SEGMENTS_SCHEMA_VERSION = "1"
TIMELINE_UNIT = "milliseconds"

TIMELINE_STATUSES = ("available", "partial", "unavailable")
SEGMENT_SOURCES = ("whisper", "paraformer", "ocr", "subtitle", "unknown")
TIMELINE_SOURCES = ("whisper", "paraformer", "ocr", "subtitle", "mixed", "none")


@dataclass(slots=True)
class TranscriptSegment:
    """A single timed transcript span.

    ``start_ms``/``end_ms`` are absolute offsets from the beginning of the
    media in milliseconds.  Missing timestamps must never be guessed: callers
    skip undated text instead of synthesising numbers.
    """

    index: int
    start_ms: int
    end_ms: int
    text: str
    source: str = "unknown"
    chunk_index: int | None = None
    confidence: float | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "index": self.index,
            "start_ms": self.start_ms,
            "end_ms": self.end_ms,
            "text": self.text,
            "source": self.source,
            "chunk_index": self.chunk_index,
            "confidence": self.confidence,
        }

    @classmethod
    def from_dict(
        cls,
        data: Mapping[str, Any],
        *,
        index: int | None = None,
        default_source: str = "unknown",
    ) -> TranscriptSegment:
        start_ms = _coerce_int(data.get("start_ms"))
        end_ms = _coerce_int(data.get("end_ms"))
        if start_ms is None or end_ms is None:
            raise ValueError("segment is missing numeric start_ms/end_ms")
        start_ms = max(0, start_ms)
        end_ms = max(start_ms, end_ms)
        text = _normalize_segment_text(str(data.get("text") or ""))
        if not text.strip():
            raise ValueError("segment text is empty")
        source = str(data.get("source") or default_source or "unknown")
        if source not in SEGMENT_SOURCES:
            source = default_source if default_source in SEGMENT_SOURCES else "unknown"
        resolved_index = index if index is not None else _coerce_int(data.get("index"))
        return cls(
            index=resolved_index if resolved_index is not None and resolved_index >= 0 else 0,
            start_ms=start_ms,
            end_ms=end_ms,
            text=text,
            source=source,
            chunk_index=_coerce_int(data.get("chunk_index")),
            confidence=_coerce_float(data.get("confidence")),
        )


@dataclass(slots=True)
class TranscriptTimeline:
    unit: str = TIMELINE_UNIT
    status: str = "unavailable"
    source: str = "none"
    segment_count: int = 0
    covered_ms: int | None = None
    media_duration_ms: int | None = None
    reason: str | None = None
    legacy: bool = False

    def to_dict(self) -> dict[str, Any]:
        return {
            "unit": self.unit,
            "status": self.status,
            "source": self.source,
            "segment_count": self.segment_count,
            "covered_ms": self.covered_ms,
            "media_duration_ms": self.media_duration_ms,
            "reason": self.reason,
            "legacy": self.legacy,
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> TranscriptTimeline:
        status = str(data.get("status") or "unavailable")
        if status not in TIMELINE_STATUSES:
            status = "unavailable"
        source = str(data.get("source") or "none")
        if source not in TIMELINE_SOURCES:
            source = "none"
        raw_reason = data.get("reason")
        reason = str(raw_reason).strip() if raw_reason is not None else ""
        return cls(
            unit=str(data.get("unit") or TIMELINE_UNIT),
            status=status,
            source=source,
            segment_count=_coerce_nonneg_int(data.get("segment_count")) or 0,
            covered_ms=_coerce_nonneg_int(data.get("covered_ms")),
            media_duration_ms=_coerce_nonneg_int(data.get("media_duration_ms")),
            reason=reason or None,
            legacy=bool(data.get("legacy", False)),
        )


@dataclass(slots=True)
class TranscriptResult:
    text: str
    acquisition_method: str
    media_path: Path | None = None
    audio_path: Path | None = None
    segments: list[TranscriptSegment] = field(default_factory=list)
    timeline: TranscriptTimeline = field(default_factory=TranscriptTimeline)

    def resolved_timeline(self) -> TranscriptTimeline:
        return reconcile_timeline(self.segments, self.timeline)

    def to_payload(self) -> dict[str, Any]:
        segments = list(self.segments or [])
        timeline = reconcile_timeline(segments, self.timeline)
        return {
            "schema_version": TRANSCRIPT_SCHEMA_VERSION,
            "text": self.text,
            "acquisition_method": self.acquisition_method,
            "media_path": str(self.media_path) if self.media_path else None,
            "audio_path": str(self.audio_path) if self.audio_path else None,
            "timeline": timeline.to_dict(),
            "segments": [segment.to_dict() for segment in segments],
        }

    def to_segments_payload(self) -> dict[str, Any]:
        payload = self.to_payload()
        return {
            "schema_version": TRANSCRIPT_SEGMENTS_SCHEMA_VERSION,
            "job_id": None,
            "timeline": payload["timeline"],
            "segments": payload["segments"],
        }


def unavailable_timeline(
    reason: str | None = None,
    *,
    media_duration_ms: int | None = None,
    legacy: bool = False,
) -> TranscriptTimeline:
    return TranscriptTimeline(
        unit=TIMELINE_UNIT,
        status="unavailable",
        source="none",
        segment_count=0,
        covered_ms=None,
        media_duration_ms=_coerce_nonneg_int(media_duration_ms),
        reason=reason or "no_segments",
        legacy=legacy,
    )


def build_timeline(
    segments: Sequence[TranscriptSegment],
    *,
    status: str | None = None,
    source: str | None = None,
    reason: str | None = None,
    media_duration_ms: int | None = None,
    legacy: bool = False,
) -> TranscriptTimeline:
    items = list(segments or [])
    if not items:
        return TranscriptTimeline(
            unit=TIMELINE_UNIT,
            status="unavailable",
            source="none",
            segment_count=0,
            covered_ms=None,
            media_duration_ms=_coerce_nonneg_int(media_duration_ms),
            reason=reason or "no_segments",
            legacy=legacy,
        )
    resolved_status = status or "available"
    if resolved_status not in {"available", "partial"}:
        resolved_status = "available"
    resolved_source = source if source in TIMELINE_SOURCES and source != "none" else _derive_timeline_source(items)
    resolved_reason = reason
    if resolved_status == "partial" and not resolved_reason:
        resolved_reason = "partial_timeline"
    return TranscriptTimeline(
        unit=TIMELINE_UNIT,
        status=resolved_status,
        source=resolved_source,
        segment_count=len(items),
        covered_ms=max(item.end_ms for item in items) - min(item.start_ms for item in items),
        media_duration_ms=_coerce_nonneg_int(media_duration_ms),
        reason=resolved_reason,
        legacy=legacy,
    )


def reconcile_timeline(
    segments: Sequence[TranscriptSegment] | None,
    timeline: TranscriptTimeline | None = None,
    *,
    unavailable_reason: str = "no_segments",
) -> TranscriptTimeline:
    """Return a timeline that is consistent with ``segments``.

    Existing status/reason/legacy metadata is preserved when it already
    describes the segments; missing or contradictory metadata is rebuilt
    instead of emitting a timeline that disagrees with the stored segments.
    """

    items = list(segments or [])
    if not items:
        media_duration_ms = timeline.media_duration_ms if timeline is not None else None
        legacy = bool(timeline.legacy) if timeline is not None else False
        reason = (timeline.reason if timeline is not None else None) or unavailable_reason
        return TranscriptTimeline(
            unit=TIMELINE_UNIT,
            status="unavailable",
            source="none",
            segment_count=0,
            covered_ms=None,
            media_duration_ms=_coerce_nonneg_int(media_duration_ms),
            reason=reason,
            legacy=legacy,
        )
    if timeline is None or timeline.status not in {"available", "partial"} or timeline.segment_count != len(items):
        return build_timeline(
            items,
            status="available",
            media_duration_ms=timeline.media_duration_ms if timeline is not None else None,
            legacy=bool(timeline.legacy) if timeline is not None else False,
        )
    return build_timeline(
        items,
        status=timeline.status,
        source=timeline.source,
        reason=timeline.reason or ("partial_timeline" if timeline.status == "partial" else None),
        media_duration_ms=timeline.media_duration_ms,
        legacy=timeline.legacy,
    )


def parse_segments(raw: Any, *, default_source: str = "unknown") -> list[TranscriptSegment]:
    """Parse a stored segment list, re-indexing continuously and skipping invalid rows."""

    if not isinstance(raw, (list, tuple)):
        return []
    segments: list[TranscriptSegment] = []
    for item in raw:
        if not isinstance(item, Mapping):
            continue
        try:
            segment = TranscriptSegment.from_dict(item, index=len(segments), default_source=default_source)
        except ValueError:
            continue
        segments.append(segment)
    return segments


def parse_timeline(raw: Any) -> TranscriptTimeline | None:
    if not isinstance(raw, Mapping):
        return None
    return TranscriptTimeline.from_dict(raw)


def segments_from_whisper(
    raw_segments: Iterable[Any] | None,
    *,
    media_duration_ms: int | None = None,
) -> tuple[list[TranscriptSegment], TranscriptTimeline]:
    """Map faster-whisper segments (start/end in seconds) to millisecond segments."""

    segments: list[TranscriptSegment] = []
    skipped = 0
    for item in raw_segments or []:
        if not isinstance(item, Mapping):
            skipped += 1
            continue
        raw_text = item.get("text")
        if not isinstance(raw_text, str) or not raw_text.strip():
            # Empty ASR segments are dropped while indexes stay continuous.
            continue
        start_ms = _seconds_to_ms(item.get("start"))
        end_ms = _seconds_to_ms(item.get("end"))
        if start_ms is None or end_ms is None:
            # Never invent timestamps for a segment that has none.
            skipped += 1
            continue
        start_ms = max(0, start_ms)
        end_ms = max(start_ms, end_ms)
        segments.append(
            TranscriptSegment(
                index=len(segments),
                start_ms=start_ms,
                end_ms=end_ms,
                text=_normalize_segment_text(raw_text),
                source="whisper",
                chunk_index=_coerce_int(item.get("chunk_index")),
                confidence=_coerce_float(item.get("confidence")),
            )
        )
    if not segments:
        return [], unavailable_timeline("no_segments", media_duration_ms=media_duration_ms)
    if skipped:
        timeline = build_timeline(
            segments,
            status="partial",
            source="whisper",
            reason="missing_timestamps",
            media_duration_ms=media_duration_ms,
        )
    else:
        timeline = build_timeline(segments, status="available", source="whisper", media_duration_ms=media_duration_ms)
    return segments, timeline


def segments_from_paraformer(
    raw_segments: Iterable[Any] | None,
    *,
    segment_seconds: int | float = 120,
    chunk_durations_ms: Mapping[int, Any] | None = None,
    media_duration_ms: int | None = None,
) -> tuple[list[TranscriptSegment], TranscriptTimeline]:
    """Map paraformer chunk results to absolute timeline segments.

    FunASR timestamps (milliseconds relative to the chunk, marked with
    ``time_unit == "milliseconds"``) are used when present.  Otherwise each
    chunk becomes one chunk-level segment starting at
    ``chunk_index * segment_seconds * 1000``; the end uses the real chunk
    duration when it can be measured, else the next chunk boundary.
    """

    segment_ms = int(round(float(segment_seconds) * 1000))
    by_chunk: dict[int, list[Mapping[str, Any]]] = {}
    for item in raw_segments or []:
        if not isinstance(item, Mapping):
            continue
        chunk_index = _coerce_int(item.get("chunk_index"))
        if chunk_index is None or chunk_index < 0:
            chunk_index = 0
        by_chunk.setdefault(chunk_index, []).append(item)
    durations = {int(key): _coerce_nonneg_int(value) for key, value in (chunk_durations_ms or {}).items()}
    segments: list[TranscriptSegment] = []
    partial = False
    for chunk_index in sorted(by_chunk):
        offset_ms = chunk_index * segment_ms
        timed: list[TranscriptSegment] = []
        untimed_texts: list[str] = []
        for item in by_chunk[chunk_index]:
            raw_text = item.get("text")
            if not isinstance(raw_text, str) or not raw_text.strip():
                continue
            text = _normalize_segment_text(raw_text).strip()
            rel_start: int | None = None
            rel_end: int | None = None
            if item.get("time_unit") == "milliseconds":
                rel_start = _coerce_int(item.get("start"))
                rel_end = _coerce_int(item.get("end"))
            if rel_start is not None and rel_end is not None:
                rel_start = max(0, rel_start)
                rel_end = max(rel_start, rel_end)
                timed.append(
                    TranscriptSegment(
                        index=0,
                        start_ms=offset_ms + rel_start,
                        end_ms=offset_ms + rel_end,
                        text=text,
                        source="paraformer",
                        chunk_index=chunk_index,
                        confidence=_coerce_float(item.get("confidence")),
                    )
                )
            else:
                untimed_texts.append(text)
        if timed:
            if untimed_texts:
                partial = True
            timed.sort(key=lambda segment: (segment.start_ms, segment.end_ms))
            for segment in timed:
                segment.index = len(segments)
                segments.append(segment)
        elif untimed_texts:
            duration_ms = durations.get(chunk_index)
            if duration_ms is not None and duration_ms > 0:
                end_ms = offset_ms + duration_ms
            else:
                end_ms = (chunk_index + 1) * segment_ms
            segments.append(
                TranscriptSegment(
                    index=len(segments),
                    start_ms=offset_ms,
                    end_ms=max(offset_ms, end_ms),
                    text=" ".join(untimed_texts),
                    source="paraformer",
                    chunk_index=chunk_index,
                )
            )
    if not segments:
        return [], unavailable_timeline("backend_no_timestamps", media_duration_ms=media_duration_ms)
    if partial:
        timeline = build_timeline(
            segments,
            status="partial",
            source="paraformer",
            reason="missing_timestamps",
            media_duration_ms=media_duration_ms,
        )
    else:
        timeline = build_timeline(segments, status="available", source="paraformer", media_duration_ms=media_duration_ms)
    return segments, timeline


def segments_from_ocr_entries(entries: Iterable[Any] | None) -> tuple[list[TranscriptSegment], TranscriptTimeline]:
    """Map OCR entries (``start``/``end`` already in milliseconds) to segments."""

    segments: list[TranscriptSegment] = []
    previous_start = 0
    skipped = 0
    for entry in entries or []:
        if isinstance(entry, Mapping):
            raw_text = entry.get("text")
            raw_start = entry.get("start")
            raw_end = entry.get("end")
        else:
            raw_text = getattr(entry, "text", None)
            raw_start = getattr(entry, "start", None)
            raw_end = getattr(entry, "end", None)
        if not isinstance(raw_text, str) or not raw_text.strip():
            continue
        start_ms = _coerce_int(raw_start)
        end_ms = _coerce_int(raw_end)
        if start_ms is None or end_ms is None:
            skipped += 1
            continue
        start_ms = max(0, start_ms)
        if start_ms < previous_start:
            start_ms = previous_start
        end_ms = max(start_ms, end_ms)
        previous_start = start_ms
        segments.append(
            TranscriptSegment(
                index=len(segments),
                start_ms=start_ms,
                end_ms=end_ms,
                text=_normalize_segment_text(raw_text).strip(),
                source="ocr",
            )
        )
    if not segments:
        return [], unavailable_timeline("no_segments")
    if skipped:
        timeline = build_timeline(segments, status="partial", source="ocr", reason="missing_entry_timestamps")
    else:
        timeline = build_timeline(segments, status="available", source="ocr")
    return segments, timeline


def _derive_timeline_source(segments: Sequence[TranscriptSegment]) -> str:
    sources = {
        segment.source
        for segment in segments
        if segment.source in SEGMENT_SOURCES and segment.source != "unknown"
    }
    if not sources:
        return "none"
    if len(sources) > 1:
        return "mixed"
    return next(iter(sources))


def _normalize_segment_text(text: str) -> str:
    return str(text).replace("\r\n", "\n").replace("\r", "\n")


def _seconds_to_ms(value: Any) -> int | None:
    number = _coerce_float(value)
    if number is None:
        return None
    return int(round(number * 1000))


def _coerce_int(value: Any) -> int | None:
    if isinstance(value, bool) or value is None:
        return None
    if isinstance(value, int):
        return value
    if isinstance(value, float):
        if value != value or value in (float("inf"), float("-inf")):
            return None
        return int(round(value))
    if isinstance(value, str):
        stripped = value.strip()
        if not stripped:
            return None
        try:
            return int(round(float(stripped)))
        except ValueError:
            return None
    return None


def _coerce_nonneg_int(value: Any) -> int | None:
    result = _coerce_int(value)
    if result is None or result < 0:
        return None
    return result


def _coerce_float(value: Any) -> float | None:
    if isinstance(value, bool) or value is None:
        return None
    try:
        number = float(value)
    except (TypeError, ValueError):
        return None
    if number != number or number in (float("inf"), float("-inf")):
        return None
    return number
