from __future__ import annotations

import json

from app.models.calibration import CalibrationResult
from app.models.source import SourceInfo
from app.models.summary import SummaryResult
from app.models.transcript import TranscriptResult, TranscriptSegment, build_timeline
from app.services.artifact_writer import save_artifacts
from app.services.run_state import transcript_from_payload


def test_save_artifacts_formats_calibrated_article_markdown(tmp_path, monkeypatch):
    monkeypatch.setattr(
        "app.services.artifact_writer.write_vector_source_bundle",
        lambda *args, **kwargs: {
            "vector_source_dir": None,
            "vector_document_json": None,
            "vector_chunks_jsonl": None,
            "vector_manifest_json": None,
        },
    )
    long_cn = (
        "这是第一句，用来说明背景。"
        "这是第二句，用来展开事实。"
        "这是第三句，用来补充上下文。"
        "这是第四句，用来说明关键判断。"
        "这是第五句，用来承接后续分析。"
        "这是第六句，用来补充更多信息。"
        "这是第七句，用来解释风险。"
        "这是第八句，用来收束观点。"
        "这是第九句，用来提醒读者核查。"
        "这是第十句，用来结束文章。"
    )

    bundle = save_artifacts(
        tmp_path / "work",
        SourceInfo(raw_source="https://example.com/video", platform="generic", title="demo"),
        TranscriptResult(text="逐字稿", acquisition_method="test"),
        SummaryResult(
            title="标题",
            overview="概览",
            core_points=["观点"],
            controversies=["争议"],
            action_suggestions=["建议"],
            playful_comment="点评",
            provider="test",
        ),
        rendered="rendered",
        calibration=CalibrationResult(cn_text=long_cn, en_text="English calibrated text.", provider="test"),
    )

    cn_text = bundle.calibrated_cn_markdown.read_text(encoding="utf-8")

    assert "\n\n" in cn_text
    assert cn_text.endswith("\n")


def _demo_summary() -> SummaryResult:
    return SummaryResult(
        title="标题",
        overview="概览",
        core_points=["观点"],
        controversies=[],
        action_suggestions=[],
        playful_comment="点评",
        provider="test",
    )


def test_save_artifacts_writes_transcript_segments_json_and_references_it(tmp_path):
    segments = [
        TranscriptSegment(index=0, start_ms=0, end_ms=1200, text="第一段。", source="whisper"),
        TranscriptSegment(index=1, start_ms=1200, end_ms=2500, text="第二段。", source="whisper"),
    ]
    timeline = build_timeline(segments, source="whisper", media_duration_ms=2600)
    transcript = TranscriptResult(
        text="第一段。\n\n第二段。",
        acquisition_method="Internal Whisper base",
        segments=segments,
        timeline=timeline,
    )
    workdir = tmp_path / "work"

    bundle = save_artifacts(
        workdir,
        SourceInfo(raw_source="https://example.com/video", platform="generic", title="demo"),
        transcript,
        _demo_summary(),
        rendered="rendered quickread body",
    )

    expected_path = workdir / "artifacts" / "transcript.segments.json"
    assert bundle.transcript_segments_json == expected_path
    assert expected_path.exists()
    segments_payload = json.loads(expected_path.read_text(encoding="utf-8"))
    expected_transcript_payload = transcript.to_payload()
    assert segments_payload == {
        "schema_version": "1",
        "job_id": None,
        "timeline": expected_transcript_payload["timeline"],
        "segments": expected_transcript_payload["segments"],
    }
    assert segments_payload["timeline"]["status"] == "available"
    assert segments_payload["timeline"]["source"] == "whisper"
    assert len(segments_payload["segments"]) == 2

    metadata = json.loads(bundle.metadata_json.read_text(encoding="utf-8"))
    assert metadata["saved_files"]["transcript_segments_json"] == str(expected_path)
    assert metadata["saved_files"]["transcript_text"] == str(bundle.transcript_text)
    assert metadata["saved_files"]["metadata_json"] == str(bundle.metadata_json)
    assert metadata["saved_files"]["checkpoint_json"] == str(workdir / "artifacts" / "run_state.json")

    assert bundle.transcript_text.read_text(encoding="utf-8") == "第一段。\n\n第二段。\n"
    assert bundle.quickread_markdown.read_text(encoding="utf-8") == "rendered quickread body\n"
    assert bundle.summary_json.exists()
    summary_payload = json.loads(bundle.summary_json.read_text(encoding="utf-8"))
    assert summary_payload["title"] == "标题"

    vector_document = json.loads(bundle.vector_document_json.read_text(encoding="utf-8"))
    assert vector_document["transcript"]["timeline"] == expected_transcript_payload["timeline"]
    assert vector_document["transcript"]["segments"] == expected_transcript_payload["segments"]


def test_save_artifacts_legacy_transcript_keeps_unavailable_timeline_in_segments_file(tmp_path):
    legacy_transcript = transcript_from_payload({"text": "旧文本", "acquisition_method": "fake"})
    workdir = tmp_path / "work"

    bundle = save_artifacts(
        workdir,
        SourceInfo(raw_source="https://example.com/video", platform="generic", title="legacy"),
        legacy_transcript,
        _demo_summary(),
        rendered="rendered",
    )

    payload = json.loads(bundle.transcript_segments_json.read_text(encoding="utf-8"))
    assert payload["schema_version"] == "1"
    assert payload["segments"] == []
    assert payload["timeline"] == {
        "unit": "milliseconds",
        "status": "unavailable",
        "source": "none",
        "segment_count": 0,
        "covered_ms": None,
        "media_duration_ms": None,
        "reason": "legacy_checkpoint",
        "legacy": True,
    }
    metadata = json.loads(bundle.metadata_json.read_text(encoding="utf-8"))
    assert metadata["saved_files"]["transcript_segments_json"] == str(bundle.transcript_segments_json)
    assert bundle.transcript_text.read_text(encoding="utf-8") == "旧文本\n"
