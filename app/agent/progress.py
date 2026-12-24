from __future__ import annotations

# Hint-only progress table (0-100). Stage/message remain authoritative.
STAGE_PROGRESS: dict[str, int] = {
    "queued": 5,
    "preparing": 15,
    "prepare": 15,
    "detect_platform": 18,
    "title_fetch": 20,
    "title_fetch_fallback": 20,
    "title": 22,
    "acquire": 25,
    "acquire_completed": 45,
    "download": 28,
    "subtitle": 30,
    "subtitle_failed": 30,
    "transcription": 40,
    "transcription_fallback": 40,
    "transcription_failed": 40,
    "ocr": 40,
    "ocr_fallback": 40,
    "ocr_failed": 40,
    "title_from_summary": 48,
    "summarize": 55,
    "summary_provider": 55,
    "summary_provider_failed": 55,
    "summary_provider_completed": 60,
    "summarize_completed": 65,
    "calibrate": 70,
    "calibration_provider": 70,
    "calibration_provider_failed": 70,
    "calibration_provider_completed": 73,
    "calibrate_completed": 78,
    "calibration_failed": 78,
    "render": 85,
    "artifacts": 92,
    "completed": 100,
    "failed": 100,
    "cancelled": 0,
}


def progress_for_stage(stage: str, current: int) -> int:
    """Return a monotonic (never decreasing) progress hint for a stage."""
    base = int(current or 0)
    mapped = STAGE_PROGRESS.get(str(stage or ""))
    if mapped is None:
        return max(0, min(100, base))
    if str(stage) == "cancelled":
        return max(0, min(100, base))
    return max(0, min(100, max(base, mapped)))
