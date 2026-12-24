import json
from dataclasses import replace
from pathlib import Path

from app.models.runtime import RuntimeOptions
from app.models.summary import SummaryResult
from app.models.calibration import CalibrationResult
from app.models.transcript import TranscriptResult, TranscriptSegment, build_timeline
from app.pipeline.orchestrator import _maybe_promote_douyin_summary_title, run_quickread
from app.services.run_state import load_run_state, transcript_from_payload, transcript_to_payload
from app.services.run_state import save_run_state


def test_orchestrator_smoke(tmp_path, monkeypatch):
    def fake_acquire(_options, _platform, workdir):
        media_path = workdir / "media" / "demo.mp4"
        media_path.parent.mkdir(parents=True, exist_ok=True)
        media_path.write_text("x", encoding="utf-8")
        return TranscriptResult(
            text="这是测试转录。",
            acquisition_method="fake",
            media_path=media_path,
        )

    def fake_summarize(_options, _transcript):
        return SummaryResult(
            one_line="一句话",
            detailed="详细摘要",
            key_points=["要点1", "要点2"],
            provider="test",
        )

    monkeypatch.setattr("app.pipeline.orchestrator.acquire_transcript", fake_acquire)
    monkeypatch.setattr("app.pipeline.orchestrator.summarize_transcript", fake_summarize)

    result = run_quickread(
        RuntimeOptions(
            source="https://example.com/video",
            project_name="smoke",
            data_dir=tmp_path,
            output_format="both",
            whisper_model="base",
            forced_platform=None,
            ffmpeg_bin="ffmpeg",
            whisper_root=None,
            ears4_api="http://127.0.0.1:7860",
            eyes_api="http://127.0.0.1:9531",
            language="zh",
            transcription_preset_id=None,
            acquisition_mode="auto",
            transcription_backend="auto",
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
            bili_script=Path("D:/fake/bili.py"),
            douyin_script=Path("D:/fake/douyin.js"),
            vision_api_config_id=None,
            vision_backend="auto",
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
    )
    assert result.artifacts.quickread_markdown.exists()


def test_orchestrator_writes_vector_source_bundle(tmp_path, monkeypatch):
    def fake_acquire(_options, _platform, workdir):
        media_path = workdir / "media" / "demo.mp4"
        media_path.parent.mkdir(parents=True, exist_ok=True)
        media_path.write_text("x", encoding="utf-8")
        return TranscriptResult(
            text="这是第一段。\n\n这是第二段。",
            acquisition_method="fake",
            media_path=media_path,
        )

    def fake_summarize(_options, _transcript):
        return SummaryResult(
            title="测试标题",
            overview="这是概览。",
            core_points=["观点1", "观点2"],
            controversies=["争议1"],
            action_suggestions=["读书1", "验证1", "学习1"],
            playful_comment="俏皮点评",
            provider="test",
        )

    monkeypatch.setattr("app.pipeline.orchestrator.acquire_transcript", fake_acquire)
    monkeypatch.setattr("app.pipeline.orchestrator.summarize_transcript", fake_summarize)

    result = run_quickread(
        RuntimeOptions(
            source="https://example.com/video",
            project_name="vector-smoke",
            data_dir=tmp_path,
            output_format="both",
            whisper_model="base",
            forced_platform=None,
            ffmpeg_bin="ffmpeg",
            whisper_root=None,
            ears4_api="http://127.0.0.1:7860",
            eyes_api="http://127.0.0.1:9531",
            language="zh",
            transcription_preset_id=None,
            acquisition_mode="auto",
            transcription_backend="auto",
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
            bili_script=Path("D:/fake/bili.py"),
            douyin_script=Path("D:/fake/douyin.js"),
            vision_api_config_id=None,
            vision_backend="auto",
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
    )

    assert result.artifacts.vector_source_dir.exists()
    document = json.loads(result.artifacts.vector_document_json.read_text(encoding="utf-8"))
    assert document["summary"]["title"] == "测试标题"
    assert document["transcript"]["text"] == "这是第一段。\n\n这是第二段。"

    chunk_lines = [
        json.loads(line)
        for line in result.artifacts.vector_chunks_jsonl.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    assert any(item["source_type"] == "summary" and item["section"] == "overview" for item in chunk_lines)
    assert any(item["source_type"] == "transcript" for item in chunk_lines)


def test_orchestrator_can_resume_from_summarize_checkpoint(tmp_path, monkeypatch):
    counters = {"acquire": 0, "summarize": 0}

    def fake_acquire(_options, _platform, workdir, **_kwargs):
        counters["acquire"] += 1
        media_path = workdir / "media" / "demo.mp4"
        media_path.parent.mkdir(parents=True, exist_ok=True)
        media_path.write_text("x", encoding="utf-8")
        return TranscriptResult(
            text="这是测试转录。",
            acquisition_method="fake",
            media_path=media_path,
        )

    def fake_summarize(options, _transcript, **_kwargs):
        counters["summarize"] += 1
        if not options.resume_stage:
            raise RuntimeError("summary failed")
        return SummaryResult(
            one_line="一句话",
            detailed="详细摘要",
            key_points=["要点1"],
            provider="test",
        )

    monkeypatch.setattr("app.pipeline.orchestrator.acquire_transcript", fake_acquire)
    monkeypatch.setattr("app.pipeline.orchestrator.summarize_transcript", fake_summarize)

    base_options = RuntimeOptions(
        source="https://example.com/video",
        project_name="resume-smoke",
        data_dir=tmp_path,
        output_format="both",
        whisper_model="base",
        forced_platform=None,
        ffmpeg_bin="ffmpeg",
        whisper_root=None,
        ears4_api="http://127.0.0.1:7860",
        eyes_api="http://127.0.0.1:9531",
        language="zh",
        transcription_preset_id=None,
        acquisition_mode="auto",
        transcription_backend="auto",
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
        bili_script=Path("D:/fake/bili.py"),
        douyin_script=Path("D:/fake/douyin.js"),
        vision_api_config_id=None,
        vision_backend="auto",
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

    try:
        run_quickread(base_options)
    except RuntimeError as exc:
        assert str(exc) == "summary failed"
    else:
        raise AssertionError("expected summary failure")

    workdir = tmp_path / "resume-smoke"
    checkpoint = load_run_state(workdir)
    assert checkpoint["transcript"]["text"] == "这是测试转录。"
    assert checkpoint["last_completed_stage"] == "title"

    resumed = run_quickread(
        replace(
            base_options,
            resume_workdir=workdir,
            resume_stage="summarize",
        )
    )

    assert resumed.summary.provider == "test"
    assert counters["acquire"] == 1
    assert counters["summarize"] == 2
    assert resumed.artifacts.checkpoint_json and resumed.artifacts.checkpoint_json.exists()


def test_orchestrator_metadata_includes_diagnostics_and_failure_chain(tmp_path, monkeypatch):
    def fake_acquire(_options, _platform, workdir, event_callback=None, **_kwargs):
        if event_callback:
            event_callback("subtitle_failed", "字幕提取失败", {"error": "subtitle broken"})
            event_callback("transcription_fallback", "转入转录")
        media_path = workdir / "media" / "demo.mp4"
        media_path.parent.mkdir(parents=True, exist_ok=True)
        media_path.write_text("x", encoding="utf-8")
        return TranscriptResult(
            text="这是测试转录。",
            acquisition_method="fake",
            media_path=media_path,
        )

    def fake_summarize(_options, _transcript, **_kwargs):
        return SummaryResult(
            one_line="一句话",
            detailed="详细摘要",
            key_points=["要点1"],
            provider="test",
        )

    monkeypatch.setattr("app.pipeline.orchestrator.acquire_transcript", fake_acquire)
    monkeypatch.setattr("app.pipeline.orchestrator.summarize_transcript", fake_summarize)

    result = run_quickread(
        RuntimeOptions(
            source="https://example.com/video",
            project_name="diag-smoke",
            data_dir=tmp_path,
            output_format="both",
            whisper_model="base",
            forced_platform=None,
            ffmpeg_bin="ffmpeg",
            whisper_root=None,
            ears4_api="http://127.0.0.1:7860",
            eyes_api="http://127.0.0.1:9531",
            language="zh",
            transcription_preset_id=None,
            acquisition_mode="auto",
            transcription_backend="auto",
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
            bili_script=Path("D:/fake/bili.py"),
            douyin_script=Path("D:/fake/douyin.js"),
            vision_api_config_id=None,
            vision_backend="auto",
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
    )

    metadata = json.loads(result.artifacts.metadata_json.read_text(encoding="utf-8"))
    assert metadata["diagnostics"]
    assert metadata["failure_chain"]
    assert metadata["failure_chain"][0]["stage"] == "subtitle_failed"
    assert metadata["error_summary"]["has_issues"] is True
    assert metadata["error_summary"]["items"]


def test_orchestrator_records_title_fetch_fallback(tmp_path, monkeypatch):
    def fake_acquire(_options, _platform, workdir, **_kwargs):
        media_path = workdir / "media" / "demo.mp4"
        media_path.parent.mkdir(parents=True, exist_ok=True)
        media_path.write_text("x", encoding="utf-8")
        return TranscriptResult(
            text="这是测试转录。",
            acquisition_method="fake",
            media_path=media_path,
        )

    def fake_summarize(_options, _transcript, **_kwargs):
        return SummaryResult(
            one_line="一句话",
            detailed="详细摘要",
            key_points=["要点1"],
            provider="test",
        )

    monkeypatch.setattr("app.pipeline.orchestrator.acquire_transcript", fake_acquire)
    monkeypatch.setattr("app.pipeline.orchestrator.summarize_transcript", fake_summarize)
    monkeypatch.setattr(
        "app.adapters.douyin.DouyinAdapter.get_video_title",
        lambda self, source: (_ for _ in ()).throw(RuntimeError("node helper boom")),
    )

    result = run_quickread(
        RuntimeOptions(
            source="https://v.douyin.com/demo/",
            project_name=None,
            data_dir=tmp_path,
            output_format="both",
            whisper_model="base",
            forced_platform="douyin",
            ffmpeg_bin="ffmpeg",
            whisper_root=None,
            ears4_api="http://127.0.0.1:7860",
            eyes_api="http://127.0.0.1:9531",
            language="zh",
            transcription_preset_id=None,
            acquisition_mode="auto",
            transcription_backend="auto",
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
            bili_script=Path("D:/fake/bili.py"),
            douyin_script=Path("D:/fake/douyin.js"),
            vision_api_config_id=None,
            vision_backend="auto",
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
    )

    stages = [item["stage"] for item in result.diagnostics]
    assert "title_fetch_fallback" in stages
    assert any(item["stage"] == "title_fetch_fallback" and "node helper boom" in str(item.get("data", {}).get("error", "")) for item in result.diagnostics)


def test_orchestrator_resume_uses_checkpoint_title_without_remote_probe(tmp_path, monkeypatch):
    workdir = tmp_path / "resume-title"
    workdir.mkdir(parents=True, exist_ok=True)
    media_path = workdir / "media" / "demo.mp4"
    media_path.parent.mkdir(parents=True, exist_ok=True)
    media_path.write_text("x", encoding="utf-8")
    save_run_state(
        workdir,
        {
            "source": "https://www.bilibili.com/video/BV1x",
            "platform": "bilibili",
            "title": "checkpoint-title",
            "workdir": str(workdir),
            "media_path": str(media_path),
            "transcript": {
                "text": "已有逐字稿",
                "acquisition_method": "fake",
                "media_path": str(media_path),
                "audio_path": None,
            },
            "last_completed_stage": "title",
        },
    )

    def fail_title_probe(*_args, **_kwargs):
        raise AssertionError("resume mode should not probe remote title when checkpoint title exists")

    def fake_summarize(_options, _transcript, **_kwargs):
        return SummaryResult(
            one_line="一句话",
            detailed="详细摘要",
            key_points=["要点1"],
            provider="test",
        )

    monkeypatch.setattr("app.adapters.bilibili.BilibiliAdapter.get_video_title", fail_title_probe)
    monkeypatch.setattr("app.pipeline.orchestrator.summarize_transcript", fake_summarize)

    result = run_quickread(
        RuntimeOptions(
            source="https://www.bilibili.com/video/BV1x",
            project_name=None,
            data_dir=tmp_path,
            output_format="both",
            whisper_model="base",
            forced_platform=None,
            ffmpeg_bin="ffmpeg",
            whisper_root=None,
            ears4_api="http://127.0.0.1:7860",
            eyes_api="http://127.0.0.1:9531",
            language="zh",
            transcription_preset_id=None,
            acquisition_mode="auto",
            transcription_backend="auto",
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
            bili_script=Path("D:/fake/bili.py"),
            douyin_script=Path("D:/fake/douyin.js"),
            vision_api_config_id=None,
            vision_backend="auto",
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
            resume_workdir=workdir,
            resume_stage="summarize",
        )
    )

    assert result.source.title == "checkpoint-title"


def test_orchestrator_uses_summary_title_for_douyin_fallback(tmp_path, monkeypatch):
    def fake_acquire(_options, _platform, workdir, **_kwargs):
        media_path = workdir / "media" / "7597329042169220398.mp4"
        media_path.parent.mkdir(parents=True, exist_ok=True)
        media_path.write_text("x", encoding="utf-8")
        return TranscriptResult(
            text="这是测试转录。",
            acquisition_method="fake",
            media_path=media_path,
        )

    def fake_summarize(_options, _transcript, **_kwargs):
        return SummaryResult(
            one_line="AI 总结标题",
            detailed="详细摘要",
            key_points=["要点1"],
            provider="test",
        )

    monkeypatch.setattr("app.pipeline.orchestrator.acquire_transcript", fake_acquire)
    monkeypatch.setattr("app.pipeline.orchestrator.summarize_transcript", fake_summarize)
    monkeypatch.setattr("app.adapters.douyin.DouyinAdapter.get_video_title", lambda self, source: None)

    result = run_quickread(
        RuntimeOptions(
            source="https://v.douyin.com/demo/",
            project_name=None,
            data_dir=tmp_path,
            output_format="both",
            whisper_model="base",
            forced_platform="douyin",
            ffmpeg_bin="ffmpeg",
            whisper_root=None,
            ears4_api="http://127.0.0.1:7860",
            eyes_api="http://127.0.0.1:9531",
            language="zh",
            transcription_preset_id=None,
            acquisition_mode="auto",
            transcription_backend="auto",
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
            bili_script=Path("D:/fake/bili.py"),
            douyin_script=Path("D:/fake/douyin.js"),
            vision_api_config_id=None,
            vision_backend="auto",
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
    )

    checkpoint = load_run_state(result.artifacts.workdir)
    assert result.source.title == "AI 总结标题"
    assert result.artifacts.workdir.name == "AI 总结标题"
    assert checkpoint["title"] == "AI 总结标题"
    assert checkpoint["workdir"] == str(result.artifacts.workdir)


def test_orchestrator_keeps_media_title_for_rule_based_douyin_summary(tmp_path):
    workdir = tmp_path / "你需要黄毛思维"
    media_path = workdir / "media" / "douyin" / "你需要黄毛思维 .mp4"
    media_path.parent.mkdir(parents=True)
    media_path.write_bytes(b"video")
    transcript = TranscriptResult(
        text="没有标点的转录" * 100,
        acquisition_method="Internal Whisper paraformer-zh",
        media_path=media_path,
    )

    resolved_workdir, resolved_title = _maybe_promote_douyin_summary_title(
        workdir=workdir,
        data_dir=tmp_path,
        title="你需要黄毛思维",
        platform="douyin",
        using_douyin_fallback_title=True,
        summary=SummaryResult(
            title="没有标点的转录" * 20,
            overview="fallback",
            core_points=["fallback"],
            provider="rule-based fallback",
        ),
        transcript=transcript,
        source_value="https://v.douyin.com/demo/",
        callback=None,
    )

    assert resolved_workdir == workdir
    assert resolved_title == "你需要黄毛思维"


def _timeline_options(tmp_path, project_name="timeline-demo"):
    return RuntimeOptions(
        source="https://example.com/video",
        project_name=project_name,
        data_dir=tmp_path,
        output_format="both",
        whisper_model="base",
        forced_platform=None,
        ffmpeg_bin="ffmpeg",
        whisper_root=None,
        ears4_api="http://127.0.0.1:7860",
        eyes_api="http://127.0.0.1:9531",
        language="zh",
        transcription_preset_id=None,
        acquisition_mode="auto",
        transcription_backend="auto",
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
        bili_script=Path("D:/fake/bili.py"),
        douyin_script=Path("D:/fake/douyin.js"),
        vision_api_config_id=None,
        vision_backend="auto",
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


def test_orchestrator_persists_transcript_timeline_roundtrip(tmp_path, monkeypatch):
    timeline_segments = [
        TranscriptSegment(index=0, start_ms=0, end_ms=1234, text="第一段。", source="whisper"),
        TranscriptSegment(index=1, start_ms=1500, end_ms=2501, text="第二段。", source="whisper"),
    ]
    timeline = build_timeline(timeline_segments, source="whisper", media_duration_ms=2600)
    counters = {"acquire": 0, "summarize": 0}

    def fake_acquire(_options, _platform, workdir, **_kwargs):
        counters["acquire"] += 1
        media_path = workdir / "media" / "demo.mp4"
        media_path.parent.mkdir(parents=True, exist_ok=True)
        media_path.write_text("x", encoding="utf-8")
        return TranscriptResult(
            text="第一段。\n\n第二段。",
            acquisition_method="Internal Whisper base",
            media_path=media_path,
            segments=list(timeline_segments),
            timeline=timeline,
        )

    def fake_summarize(_options, _transcript, **_kwargs):
        counters["summarize"] += 1
        return SummaryResult(
            title="时间轴测试",
            overview="概览",
            core_points=["要点"],
            provider="test",
        )

    monkeypatch.setattr("app.pipeline.orchestrator.acquire_transcript", fake_acquire)
    monkeypatch.setattr("app.pipeline.orchestrator.summarize_transcript", fake_summarize)
    options = _timeline_options(tmp_path)

    result = run_quickread(options)

    expected_payload = transcript_to_payload(result.transcript)
    assert expected_payload["schema_version"] == 2
    assert [segment.start_ms for segment in result.transcript.segments] == [0, 1500]
    assert result.transcript.timeline.status == "available"
    assert result.transcript.timeline.reason is None

    result_dict = result.to_dict()
    assert result_dict["transcript"] == expected_payload
    assert result_dict["artifacts"]["transcript_segments_json"] == str(result.artifacts.transcript_segments_json)

    segments_path = result.artifacts.transcript_segments_json
    assert segments_path == result.artifacts.artifacts_dir / "transcript.segments.json"
    segments_payload = json.loads(segments_path.read_text(encoding="utf-8"))
    assert segments_payload["schema_version"] == "1"
    assert segments_payload["timeline"] == expected_payload["timeline"]
    assert segments_payload["segments"] == expected_payload["segments"]

    metadata = json.loads(result.artifacts.metadata_json.read_text(encoding="utf-8"))
    assert metadata["saved_files"]["transcript_segments_json"] == str(segments_path)

    checkpoint = load_run_state(result.artifacts.workdir)
    assert checkpoint["transcript"] == expected_payload
    assert checkpoint["transcript_segments_json"] == str(segments_path)
    assert checkpoint["last_completed_stage"] == "artifacts"

    reloaded = transcript_from_payload(checkpoint["transcript"])
    assert reloaded.segments == timeline_segments
    assert reloaded.timeline == timeline
    assert reloaded.timeline.legacy is False

    vector_document = json.loads(result.artifacts.vector_document_json.read_text(encoding="utf-8"))
    assert vector_document["transcript"]["timeline"] == expected_payload["timeline"]
    assert vector_document["transcript"]["segments"] == expected_payload["segments"]
    chunks = [
        json.loads(line)
        for line in result.artifacts.vector_chunks_jsonl.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    transcript_chunks = [chunk for chunk in chunks if chunk["source_type"] == "transcript"]
    assert [(chunk["metadata"]["start_ms"], chunk["metadata"]["end_ms"]) for chunk in transcript_chunks] == [
        (0, 1234),
        (1500, 2501),
    ]
    assert [chunk["metadata"]["segment_indexes"] for chunk in transcript_chunks] == [[0], [1]]

    workdir = result.artifacts.workdir
    resumed = run_quickread(replace(options, resume_workdir=workdir, resume_stage="summarize"))

    assert counters["acquire"] == 1
    assert resumed.transcript.segments == timeline_segments
    assert resumed.transcript.timeline == timeline
    assert resumed.to_dict()["transcript"] == expected_payload
    assert json.loads(segments_path.read_text(encoding="utf-8")) == segments_payload
    resumed_checkpoint = load_run_state(workdir)
    assert resumed_checkpoint["transcript"] == expected_payload
    resumed_document = json.loads(resumed.artifacts.vector_document_json.read_text(encoding="utf-8"))
    assert resumed_document["transcript"]["timeline"] == expected_payload["timeline"]
    assert resumed_document["transcript"]["segments"] == expected_payload["segments"]
    resumed_chunks = [
        json.loads(line)
        for line in resumed.artifacts.vector_chunks_jsonl.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    resumed_transcript_chunks = [chunk for chunk in resumed_chunks if chunk["source_type"] == "transcript"]
    assert [
        (chunk["metadata"]["start_ms"], chunk["metadata"]["end_ms"], chunk["metadata"]["segment_indexes"])
        for chunk in resumed_transcript_chunks
    ] == [(0, 1234, [0]), (1500, 2501, [1])]


def test_orchestrator_loads_legacy_checkpoint_without_segments_and_resumes(tmp_path, monkeypatch):
    workdir = tmp_path / "legacy-timeline"
    media_path = workdir / "media" / "demo.mp4"
    media_path.parent.mkdir(parents=True, exist_ok=True)
    media_path.write_text("x", encoding="utf-8")
    legacy_transcript = {
        "text": "旧检查点逐字稿。",
        "acquisition_method": "fake legacy",
        "media_path": str(media_path),
        "audio_path": None,
    }
    save_run_state(
        workdir,
        {
            "source": "https://example.com/video",
            "platform": "generic",
            "title": "legacy-timeline",
            "workdir": str(workdir),
            "media_path": str(media_path),
            "transcript": legacy_transcript,
            "last_completed_stage": "title",
        },
    )
    counters = {"acquire": 0, "summarize": 0}

    def fail_acquire(*_args, **_kwargs):
        counters["acquire"] += 1
        raise AssertionError("resume must not re-acquire the transcript")

    def fake_summarize(_options, transcript_text, **_kwargs):
        counters["summarize"] += 1
        assert transcript_text == "旧检查点逐字稿。"
        return SummaryResult(title="旧稿", overview="概览", core_points=["要点"], provider="test")

    monkeypatch.setattr("app.pipeline.orchestrator.acquire_transcript", fail_acquire)
    monkeypatch.setattr("app.pipeline.orchestrator.summarize_transcript", fake_summarize)
    options = replace(
        _timeline_options(tmp_path, project_name=None),
        source="https://example.com/video",
        forced_platform="generic",
        resume_workdir=workdir,
        resume_stage="summarize",
    )

    result = run_quickread(options)

    assert counters == {"acquire": 0, "summarize": 1}
    assert result.transcript.text == "旧检查点逐字稿。"
    assert result.transcript.acquisition_method == "fake legacy"
    assert result.transcript.segments == []
    assert result.transcript.timeline.status == "unavailable"
    assert result.transcript.timeline.source == "none"
    assert result.transcript.timeline.segment_count == 0
    assert result.transcript.timeline.covered_ms is None
    assert result.transcript.timeline.reason == "legacy_checkpoint"
    assert result.transcript.timeline.legacy is True

    checkpoint = load_run_state(workdir)
    assert checkpoint["transcript"]["schema_version"] == 2
    assert checkpoint["transcript"]["text"] == "旧检查点逐字稿。"
    assert checkpoint["transcript"]["segments"] == []
    assert checkpoint["transcript"]["timeline"]["legacy"] is True
    assert checkpoint["transcript"]["timeline"]["reason"] == "legacy_checkpoint"
    assert checkpoint["last_completed_stage"] == "artifacts"
    assert checkpoint["transcript_segments_json"] == str(workdir / "artifacts" / "transcript.segments.json")

    segments_payload = json.loads((workdir / "artifacts" / "transcript.segments.json").read_text(encoding="utf-8"))
    assert segments_payload["timeline"]["legacy"] is True
    assert segments_payload["segments"] == []
    metadata = json.loads((workdir / "artifacts" / "metadata.json").read_text(encoding="utf-8"))
    assert metadata["saved_files"]["transcript_segments_json"] == str(workdir / "artifacts" / "transcript.segments.json")
    assert (workdir / "artifacts" / "transcript.txt").read_text(encoding="utf-8") == "旧检查点逐字稿。\n"
    assert (workdir / "artifacts" / "quickread.md").read_text(encoding="utf-8").strip()
    vector_document = json.loads((workdir / "vector_source" / "document.json").read_text(encoding="utf-8"))
    assert vector_document["transcript"]["timeline"]["legacy"] is True
    assert vector_document["transcript"]["segments"] == []


def test_orchestrator_resume_artifacts_restores_timeline_and_segments(tmp_path, monkeypatch):
    workdir = tmp_path / "restore-artifacts"
    workdir.mkdir(parents=True, exist_ok=True)
    segments = [
        TranscriptSegment(index=0, start_ms=100, end_ms=900, text="一段。", source="ocr"),
        TranscriptSegment(index=1, start_ms=1200, end_ms=2000, text="二段。", source="ocr"),
    ]
    timeline = build_timeline(segments, source="ocr", media_duration_ms=2100)
    transcript = TranscriptResult(
        text="一段。\n\n二段。",
        acquisition_method="Forced OCR",
        segments=segments,
        timeline=timeline,
    )
    summary = SummaryResult(title="已渲染标题", overview="概览", core_points=["要点"], provider="test")
    save_run_state(
        workdir,
        {
            "source": "https://example.com/video",
            "platform": "generic",
            "title": "restore-artifacts",
            "workdir": str(workdir),
            "transcript": transcript_to_payload(transcript),
            "summary": summary.to_payload(),
            "calibration": CalibrationResult(
                cn_text="校准中文",
                en_text="Calibration EN",
                provider="test",
            ).to_payload(),
            "rendered": "已渲染的 quickread 正文",
            "last_completed_stage": "render",
        },
    )

    def fail_work(*_args, **_kwargs):
        raise AssertionError("artifacts resume must reuse checkpoint outputs")

    monkeypatch.setattr("app.pipeline.orchestrator.acquire_transcript", fail_work)
    monkeypatch.setattr("app.pipeline.orchestrator.summarize_transcript", fail_work)
    monkeypatch.setattr("app.pipeline.orchestrator.calibrate_transcript", fail_work)
    options = replace(
        _timeline_options(tmp_path, project_name=None),
        source="https://example.com/video",
        forced_platform="generic",
        resume_workdir=workdir,
        resume_stage="artifacts",
    )

    result = run_quickread(options)

    assert result.transcript.segments == segments
    assert result.transcript.timeline == timeline
    assert result.transcript.timeline.legacy is False
    assert result.to_dict()["transcript"] == transcript_to_payload(transcript)
    assert result.artifacts.quickread_markdown.read_text(encoding="utf-8").strip() == "已渲染的 quickread 正文"
    segments_payload = json.loads(result.artifacts.transcript_segments_json.read_text(encoding="utf-8"))
    assert segments_payload["segments"] == [segment.to_dict() for segment in segments]
    assert segments_payload["timeline"] == timeline.to_dict()
    checkpoint = load_run_state(workdir)
    assert checkpoint["transcript"]["segments"] == [segment.to_dict() for segment in segments]
    assert checkpoint["transcript"]["timeline"] == timeline.to_dict()
