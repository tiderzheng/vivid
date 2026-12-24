from __future__ import annotations

import json
from pathlib import Path

from app.models.source import SourceInfo
from app.models.summary import SummaryResult
from app.models.transcript import (
    TRANSCRIPT_SCHEMA_VERSION,
    TranscriptResult,
    TranscriptSegment,
    TranscriptTimeline,
    build_timeline,
    parse_segments,
    reconcile_timeline,
    segments_from_ocr_entries,
    segments_from_paraformer,
    segments_from_whisper,
    unavailable_timeline,
)
from app.services.run_state import transcript_from_payload, transcript_to_payload
from app.services.vector_source_writer import write_vector_source_bundle


def test_whisper_segments_convert_seconds_to_milliseconds_and_skip_empty_text():
    segments, timeline = segments_from_whisper(
        [
            {"start": 0.0, "end": 1.234, "text": " 第一段"},
            {"start": 1.3, "end": 1.4, "text": "   "},
            {"start": 1.5, "end": 2.5, "text": " 第二段"},
        ],
        media_duration_ms=2600,
    )

    assert [segment.index for segment in segments] == [0, 1]
    assert [(segment.start_ms, segment.end_ms) for segment in segments] == [(0, 1234), (1500, 2500)]
    assert all(segment.source == "whisper" for segment in segments)
    assert timeline.unit == "milliseconds"
    assert timeline.status == "available"
    assert timeline.source == "whisper"
    assert timeline.segment_count == 2
    assert timeline.covered_ms == 2500
    assert timeline.media_duration_ms == 2600
    assert timeline.reason is None
    assert timeline.legacy is False
    # Order-preserving concatenation carries the same information as the text.
    assert "".join(segment.text for segment in segments).replace(" ", "") == "第一段第二段"


def test_whisper_segments_without_timestamps_are_unavailable_not_fabricated():
    segments, timeline = segments_from_whisper(
        [
            {"start": None, "end": None, "text": "没有时间"},
            {"start": 1.0, "end": None, "text": "缺结束时间"},
        ]
    )

    assert segments == []
    assert timeline.status == "unavailable"
    assert timeline.source == "none"
    assert timeline.reason == "no_segments"
    assert timeline.segment_count == 0
    assert timeline.covered_ms is None


def test_whisper_partial_timestamps_keep_only_valid_segments_and_explain_reason():
    segments, timeline = segments_from_whisper(
        [
            {"start": 0.0, "end": 1.0, "text": "有时间"},
            {"start": None, "end": 2.0, "text": "缺开始"},
        ],
        media_duration_ms=2000,
    )

    assert len(segments) == 1
    assert segments[0].start_ms == 0 and segments[0].end_ms == 1000
    assert timeline.status == "partial"
    assert timeline.source == "whisper"
    assert timeline.reason == "missing_timestamps"
    assert timeline.segment_count == 1
    assert timeline.covered_ms == 1000
    assert timeline.media_duration_ms == 2000


def test_paraformer_chunks_get_chunk_level_offsets_without_inventing_token_times():
    segments, timeline = segments_from_paraformer(
        [
            {"chunk_index": 0, "text": "第一块"},
            {"chunk_index": 1, "text": "第二块"},
        ],
        segment_seconds=120,
    )

    assert [(segment.start_ms, segment.end_ms, segment.chunk_index) for segment in segments] == [
        (0, 120000, 0),
        (120000, 240000, 1),
    ]
    assert all(segment.source == "paraformer" for segment in segments)
    assert timeline.status == "available"
    assert timeline.source == "paraformer"
    assert timeline.segment_count == 2
    assert timeline.covered_ms == 240000


def test_paraformer_uses_funasr_timestamps_and_measured_chunk_durations_when_present():
    segments, timeline = segments_from_paraformer(
        [
            {
                "chunk_index": 0,
                "text": "甲",
                "start": 500,
                "end": 1500,
                "time_unit": "milliseconds",
            },
            {"chunk_index": 1, "text": "乙"},
        ],
        segment_seconds=120,
        chunk_durations_ms={1: 3000},
        media_duration_ms=123000,
    )

    assert (segments[0].start_ms, segments[0].end_ms, segments[0].chunk_index) == (500, 1500, 0)
    assert (segments[1].start_ms, segments[1].end_ms, segments[1].chunk_index) == (120000, 123000, 1)
    assert segments[0].source == "paraformer"
    assert timeline.status == "available"
    assert timeline.media_duration_ms == 123000


def test_paraformer_without_any_chunk_timing_is_marked_unavailable():
    segments, timeline = segments_from_paraformer([], segment_seconds=120)

    assert segments == []
    assert timeline.status == "unavailable"
    assert timeline.source == "none"
    assert timeline.reason == "backend_no_timestamps"
    assert timeline.segment_count == 0
    assert timeline.covered_ms is None


def test_paraformer_with_mixed_timed_and_untimed_segments_marks_partial():
    segments, timeline = segments_from_paraformer(
        [
            {"chunk_index": 0, "text": "带时间", "start": 0, "end": 400, "time_unit": "milliseconds"},
            {"chunk_index": 0, "text": "无时间"},
        ],
        segment_seconds=120,
    )

    assert len(segments) == 1
    assert timeline.status == "partial"
    assert timeline.reason == "missing_timestamps"


def test_ocr_entries_are_milliseconds_non_negative_and_non_decreasing():
    class Entry:
        def __init__(self, start, end, text):
            self.start = start
            self.end = end
            self.text = text

    segments, timeline = segments_from_ocr_entries(
        [
            Entry(100, 900, "第一句"),
            Entry(800, 700, "回退结束时间"),
            Entry(50, 300, "乱序开始时间"),
            Entry(1200, 1500, "   "),
        ]
    )

    assert len(segments) == 3
    assert all(segment.source == "ocr" for segment in segments)
    assert all(0 <= segment.start_ms <= segment.end_ms for segment in segments)
    assert [segment.start_ms for segment in segments] == sorted(segment.start_ms for segment in segments)
    assert [(segment.start_ms, segment.end_ms) for segment in segments] == [(100, 900), (800, 800), (800, 800)]
    assert timeline.status == "available"
    assert timeline.source == "ocr"
    assert timeline.segment_count == 3
    assert timeline.covered_ms == 800


def test_ocr_entries_without_timestamps_are_skipped_and_marked_partial():
    segments, timeline = segments_from_ocr_entries(
        [
            {"start": 0, "end": 500, "text": "有时间"},
            {"start": None, "end": 800, "text": "没有开始时间"},
        ]
    )

    assert len(segments) == 1
    assert timeline.status == "partial"
    assert timeline.reason == "missing_entry_timestamps"


def test_ocr_missing_entries_is_unavailable_with_reason():
    segments, timeline = segments_from_ocr_entries(None)

    assert segments == []
    assert timeline.status == "unavailable"
    assert timeline.source == "none"
    assert timeline.reason == "no_segments"
    assert timeline.segment_count == 0


def test_transcript_payload_schema_version_and_roundtrip():
    segments = [
        TranscriptSegment(index=0, start_ms=0, end_ms=1200, text="第一段", source="whisper"),
        TranscriptSegment(index=1, start_ms=1200, end_ms=2500, text="第二段", source="whisper"),
    ]
    timeline = build_timeline(segments, source="whisper", media_duration_ms=2600)
    transcript = TranscriptResult(
        text="第一段第二段",
        acquisition_method="Internal Whisper base",
        media_path=Path("D:/media/demo.mp4"),
        audio_path=None,
        segments=segments,
        timeline=timeline,
    )

    expected_media = str(Path("D:/media/demo.mp4"))
    payload = transcript.to_payload()

    assert payload["schema_version"] == TRANSCRIPT_SCHEMA_VERSION == 2
    assert list(payload) == [
        "schema_version",
        "text",
        "acquisition_method",
        "media_path",
        "audio_path",
        "timeline",
        "segments",
    ]
    assert payload["media_path"] == expected_media
    assert payload["timeline"] == {
        "unit": "milliseconds",
        "status": "available",
        "source": "whisper",
        "segment_count": 2,
        "covered_ms": 2500,
        "media_duration_ms": 2600,
        "reason": None,
        "legacy": False,
    }
    assert payload["segments"][0] == {
        "index": 0,
        "start_ms": 0,
        "end_ms": 1200,
        "text": "第一段",
        "source": "whisper",
        "chunk_index": None,
        "confidence": None,
    }
    assert transcript_to_payload(transcript) == payload

    restored = transcript_from_payload(json.loads(json.dumps(payload)))

    assert restored.text == transcript.text
    assert restored.acquisition_method == "Internal Whisper base"
    assert restored.media_path == Path("D:/media/demo.mp4")
    assert restored.segments == segments
    assert restored.timeline == timeline

    segments_payload = transcript.to_segments_payload()
    assert segments_payload == {
        "schema_version": "1",
        "job_id": None,
        "timeline": payload["timeline"],
        "segments": payload["segments"],
    }


def test_legacy_checkpoint_payload_loads_as_unavailable_legacy_without_segments():
    legacy_payload = {
        "text": "旧检查点文本",
        "acquisition_method": "fake",
        "media_path": None,
        "audio_path": None,
    }

    transcript = transcript_from_payload(legacy_payload)

    assert transcript.text == "旧检查点文本"
    assert transcript.segments == []
    assert transcript.timeline.unit == "milliseconds"
    assert transcript.timeline.status == "unavailable"
    assert transcript.timeline.source == "none"
    assert transcript.timeline.segment_count == 0
    assert transcript.timeline.covered_ms is None
    assert transcript.timeline.media_duration_ms is None
    assert transcript.timeline.reason == "legacy_checkpoint"
    assert transcript.timeline.legacy is True

    resaved = transcript_to_payload(transcript)
    assert resaved["schema_version"] == 2
    assert resaved["text"] == "旧检查点文本"
    assert resaved["segments"] == []
    assert resaved["timeline"]["legacy"] is True
    assert resaved["timeline"]["reason"] == "legacy_checkpoint"

    reloaded = transcript_from_payload(resaved)
    assert reloaded.timeline.legacy is True
    assert reloaded.timeline.reason == "legacy_checkpoint"
    assert reloaded.segments == []


def test_transcript_result_defaults_remain_backwards_compatible():
    positional = TranscriptResult("正文", "fake method")

    assert positional.media_path is None
    assert positional.audio_path is None
    assert positional.segments == []
    assert positional.timeline == TranscriptTimeline()
    payload = positional.to_payload()
    assert payload["schema_version"] == 2
    assert payload["timeline"]["status"] == "unavailable"
    assert payload["timeline"]["reason"] == "no_segments"


def test_reconcile_timeline_derives_available_timeline_from_segments():
    segments = [
        TranscriptSegment(index=0, start_ms=100, end_ms=400, text="a", source="ocr"),
        TranscriptSegment(index=1, start_ms=500, end_ms=900, text="b", source="ocr"),
    ]
    transcript = TranscriptResult(text="a b", acquisition_method="OCR", segments=segments)

    payload = transcript.to_payload()

    assert payload["timeline"]["status"] == "available"
    assert payload["timeline"]["source"] == "ocr"
    assert payload["timeline"]["segment_count"] == 2
    assert payload["timeline"]["covered_ms"] == 800
    assert payload["timeline"]["reason"] is None
    assert transcript.resolved_timeline().status == "available"


def test_reconcile_timeline_keeps_unavailable_reason_and_legacy_flag():
    timeline = unavailable_timeline("backend_no_timestamps", legacy=True)

    resolved = reconcile_timeline([], timeline)

    assert resolved.status == "unavailable"
    assert resolved.reason == "backend_no_timestamps"
    assert resolved.legacy is True


def test_parse_segments_reindexes_continuously_and_skips_invalid_rows():
    parsed = parse_segments(
        [
            {"index": 5, "start_ms": 0, "end_ms": 100, "text": "有效一", "source": "whisper"},
            {"index": 6, "start_ms": 100, "text": "缺结束时间"},
            {"index": 7, "start_ms": 100, "end_ms": 200, "text": "   "},
            "not-a-dict",
            {"index": 9, "start_ms": 200, "end_ms": 300, "text": "有效二"},
        ]
    )

    assert [segment.index for segment in parsed] == [0, 1]
    assert [segment.text for segment in parsed] == ["有效一", "有效二"]
    assert parsed[1].source == "unknown"


def _write_demo_vector_source(tmp_path: Path, transcript: TranscriptResult) -> tuple[dict, list[dict]]:
    source = SourceInfo(raw_source="https://example.com/video", platform="generic", title="演示")
    summary = SummaryResult(
        title="演示标题",
        overview="演示概览",
        core_points=["要点"],
        controversies=[],
        action_suggestions=[],
        playful_comment="点评",
        provider="test",
    )
    artifacts_dir = tmp_path / "artifacts"
    write_vector_source_bundle(tmp_path, source, transcript, summary, artifacts_dir)
    document = json.loads((tmp_path / "vector_source" / "document.json").read_text(encoding="utf-8"))
    chunks = [
        json.loads(line)
        for line in (tmp_path / "vector_source" / "chunks.jsonl").read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    return document, chunks


def test_vector_source_document_and_chunks_carry_timeline_metadata(tmp_path):
    segments = [
        TranscriptSegment(index=0, start_ms=0, end_ms=1000, text="第一段。", source="whisper"),
        TranscriptSegment(index=1, start_ms=1000, end_ms=1500, text="第二", source="whisper"),
        TranscriptSegment(index=2, start_ms=1500, end_ms=2200, text="段。", source="whisper"),
    ]
    timeline = build_timeline(segments, source="whisper", media_duration_ms=2500)
    transcript = TranscriptResult(
        text="第一段。\n\n第二段。",
        acquisition_method="Internal Whisper base",
        segments=segments,
        timeline=timeline,
    )

    document, chunks = _write_demo_vector_source(tmp_path, transcript)

    payload = transcript.to_payload()
    assert document["transcript"]["text"] == "第一段。\n\n第二段。"
    assert document["transcript"]["timeline"] == payload["timeline"]
    assert document["transcript"]["segments"] == payload["segments"]

    transcript_chunks = [chunk for chunk in chunks if chunk["source_type"] == "transcript"]
    assert [chunk["metadata"]["part_index"] for chunk in transcript_chunks] == [1, 2]
    assert transcript_chunks[0]["metadata"]["start_ms"] == 0
    assert transcript_chunks[0]["metadata"]["end_ms"] == 1000
    assert transcript_chunks[0]["metadata"]["segment_indexes"] == [0]
    assert transcript_chunks[1]["metadata"]["start_ms"] == 1000
    assert transcript_chunks[1]["metadata"]["end_ms"] == 2200
    assert transcript_chunks[1]["metadata"]["segment_indexes"] == [1, 2]

    for chunk in chunks:
        if chunk["source_type"] in {"summary", "calibration"}:
            assert chunk["metadata"]["start_ms"] is None
            assert chunk["metadata"]["end_ms"] is None
            assert chunk["metadata"]["segment_indexes"] is None


def test_vector_source_chunks_without_segments_keep_null_timeline_metadata(tmp_path):
    transcript = TranscriptResult(
        text="没有时间的旧文本。",
        acquisition_method="Ears4 Whisper base",
        timeline=unavailable_timeline("backend_no_timestamps"),
    )

    document, chunks = _write_demo_vector_source(tmp_path, transcript)

    assert document["transcript"]["timeline"]["status"] == "unavailable"
    assert document["transcript"]["segments"] == []
    transcript_chunks = [chunk for chunk in chunks if chunk["source_type"] == "transcript"]
    assert len(transcript_chunks) == 1
    assert transcript_chunks[0]["metadata"]["start_ms"] is None
    assert transcript_chunks[0]["metadata"]["end_ms"] is None
    assert transcript_chunks[0]["metadata"]["segment_indexes"] == []


def test_vector_source_chunk_mapping_tolerates_whitespace_normalisation(tmp_path):
    segments = [
        TranscriptSegment(index=0, start_ms=0, end_ms=800, text=" 你 好 世 界 ", source="whisper"),
        TranscriptSegment(index=1, start_ms=800, end_ms=1600, text=" 第 二 段 ", source="whisper"),
    ]
    transcript = TranscriptResult(
        text="你好世界\n\n第二段",
        acquisition_method="Internal Whisper base",
        segments=segments,
        timeline=build_timeline(segments, source="whisper"),
    )

    _, chunks = _write_demo_vector_source(tmp_path, transcript)

    transcript_chunks = [chunk for chunk in chunks if chunk["source_type"] == "transcript"]
    assert [(chunk["metadata"]["start_ms"], chunk["metadata"]["end_ms"]) for chunk in transcript_chunks] == [
        (0, 800),
        (800, 1600),
    ]
    assert [chunk["metadata"]["segment_indexes"] for chunk in transcript_chunks] == [[0], [1]]


def test_clean_transcript_preserves_paragraph_boundaries_for_segments():
    from app.utils.text import clean_transcript

    raw = "第一段第一句。\r\n\r\n\r\n第一段第二句。\r\n\r\n第二段。"
    cleaned = clean_transcript(raw)

    assert "\n\n" in cleaned
    assert cleaned.count("\n\n") >= 1
    segments = [
        TranscriptSegment(index=0, start_ms=0, end_ms=1000, text="第一段第一句。", source="whisper"),
        TranscriptSegment(index=1, start_ms=1000, end_ms=2000, text="第二段。", source="whisper"),
    ]
    assert [segment.text for segment in segments] == ["第一段第一句。", "第二段。"]
    assert clean_transcript(segments[0].text) == "第一段第一句。"
