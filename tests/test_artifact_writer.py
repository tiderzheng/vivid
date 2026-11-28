from __future__ import annotations

from app.models.calibration import CalibrationResult
from app.models.source import SourceInfo
from app.models.summary import SummaryResult
from app.models.transcript import TranscriptResult
from app.services.artifact_writer import save_artifacts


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
