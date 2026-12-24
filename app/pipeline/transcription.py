from __future__ import annotations

from ..models.transcript import TranscriptResult, reconcile_timeline


def normalize_transcript(result: TranscriptResult) -> TranscriptResult:
    cleaned = result.text.strip()
    segments = list(result.segments or [])
    timeline = reconcile_timeline(segments, result.timeline)
    return TranscriptResult(
        text=cleaned,
        acquisition_method=result.acquisition_method,
        media_path=result.media_path,
        audio_path=result.audio_path,
        segments=segments,
        timeline=timeline,
    )
