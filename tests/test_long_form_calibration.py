from __future__ import annotations

import json

import pytest
import requests

from app.adapters.llm import LlmAdapter, fallback_calibration
from app.exceptions import VividError
from app.models.calibration import CalibrationResult
from app.models.runtime import RuntimeOptions
from app.pipeline.calibration import calibrate_transcript
from app.utils.text import split_text_for_llm

CN_PREFIX = "CN:\n"
EN_PREFIX = "EN:\n"


class FakeResponse:
    def __init__(self, content: str) -> None:
        self.status_code = 200
        self.text = content
        self._content = content
        self.closed = False

    def raise_for_status(self) -> None:
        return None

    def json(self) -> dict:
        return {"choices": [{"message": {"content": self._content}}]}

    def close(self) -> None:
        self.closed = True


class NonJsonResponse:
    def __init__(self) -> None:
        self.status_code = 200
        self.text = "<html>not the chat API</html>"

    def raise_for_status(self) -> None:
        return None

    def json(self) -> dict:
        raise ValueError("not json")

    def close(self) -> None:
        return None


class FakeCalibrationLLM:
    """Scripted calibration provider: responses identify language and call ordinal."""

    def __init__(
        self,
        *,
        fail_positions: tuple[tuple[str, int], ...] = (),
        fail_languages: tuple[str, ...] = (),
        non_json: bool = False,
        error_message: str | None = None,
    ) -> None:
        self.fail_positions = set(fail_positions)
        self.fail_languages = set(fail_languages)
        self.non_json = non_json
        self.error_message = error_message
        self.calls: list[dict] = []
        self.counters = {"zh": 0, "en": 0}

    def post(self, url, **kwargs):
        payload = kwargs["json"]
        system = payload["messages"][0]["content"]
        user = payload["messages"][1]["content"]
        if user.startswith(CN_PREFIX):
            language, prefix = "zh", CN_PREFIX
        elif user.startswith(EN_PREFIX):
            language, prefix = "en", EN_PREFIX
        else:
            raise AssertionError(f"unexpected calibration prompt: {user[:60]}")
        body = user[len(prefix):]
        self.counters[language] += 1
        position = self.counters[language]
        call = {
            "lang": language,
            "pos": position,
            "body": body,
            "system": system,
            "auth": kwargs.get("headers", {}).get("Authorization", ""),
            "model": payload["model"],
            "stream": kwargs.get("stream"),
        }
        self.calls.append(call)
        if language in self.fail_languages or (language, position) in self.fail_positions:
            if self.non_json:
                return NonJsonResponse()
            raise requests.ConnectionError(
                self.error_message
                or f"calibration provider failed for {language} using {call['auth']} at https://user:pass@example.com/v1/chat/completions?api_key=sk-query-secret"
            )
        return FakeResponse(f"<{language.upper()}{position}>")


def make_transcript(paragraphs: int = 12, body_chars: int = 130) -> str:
    parts = []
    for index in range(paragraphs):
        marker = f"MARK{index + 1:02d}"
        body = f"第{index + 1:02d}段标记{marker}。" + ("这是一段用于验证长文校准全文覆盖的连续内容。" * 12)[:body_chars]
        parts.append(body)
    return "\n\n".join(parts)


def write_prompts(tmp_path):
    path = tmp_path / "calibration-prompts.json"
    path.write_text(
        json.dumps(
            {
                "items": [
                    {"id": "cn", "name": "cn", "system_prompt": "cn-system", "user_prompt_template": "CN:\n{transcript}"},
                    {"id": "en", "name": "en", "system_prompt": "en-system", "user_prompt_template": "EN:\n{transcript}"},
                ]
            },
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )
    return path


def collect(events):
    def callback(stage, message, data=None):
        events.append({"stage": stage, "message": message, "data": data})

    return callback


def test_short_calibration_single_pass_stays_compatible_and_reports_complete(monkeypatch, tmp_path):
    fake = FakeCalibrationLLM()
    monkeypatch.setattr(requests, "post", fake.post)
    events: list[dict] = []
    checkpoints: list[dict] = []
    options = _make_options(tmp_path, calibration_prompts_path=write_prompts(tmp_path))

    result = calibrate_transcript(
        options,
        "原始逐字稿内容",
        event_callback=collect(events),
        checkpoint_callback=checkpoints.append,
    )

    assert [call["lang"] for call in fake.calls] == ["zh", "en"]
    assert [call["body"] for call in fake.calls] == ["原始逐字稿内容", "原始逐字稿内容"]
    assert result.cn_text == "<ZH1>"
    assert result.en_text == "<EN1>"
    assert result.provider == "SiliconFlow"
    degradation = result.degradation
    assert degradation.strategy == "single_pass"
    assert degradation.degraded is False
    assert degradation.provider_fallback is False
    assert degradation.truncated is False
    assert degradation.coverage.complete is True
    assert degradation.coverage.chunks_total == 2
    assert degradation.coverage.chunks_used == 2
    assert degradation.coverage.input_chars == len("原始逐字稿内容")
    assert degradation.coverage.covered_chars == len("原始逐字稿内容")
    assert degradation.reasons == []
    payload = result.to_payload()
    assert payload["degradation"] == degradation.to_dict()
    assert checkpoints == [{"calibration_cn_text": "<ZH1>"}]
    stages = [event["stage"] for event in events]
    assert "calibration_failed" not in stages
    assert "calibration_degraded" not in stages
    assert "calibration_fallback_used" not in stages


def test_long_calibration_covers_full_transcript_in_bounded_chunks_without_prefix_truncation(monkeypatch, tmp_path):
    transcript = make_transcript()
    max_chars = 300
    chunks = split_text_for_llm(transcript, max_chars)
    assert len(chunks) >= 4
    fake = FakeCalibrationLLM()
    monkeypatch.setattr(requests, "post", fake.post)
    events: list[dict] = []
    options = _make_options(tmp_path, llm_max_chars=max_chars, calibration_prompts_path=write_prompts(tmp_path))

    result = calibrate_transcript(options, transcript, event_callback=collect(events))

    cn_calls = [call for call in fake.calls if call["lang"] == "zh"]
    en_calls = [call for call in fake.calls if call["lang"] == "en"]
    assert [call["body"] for call in cn_calls] == [chunk.text for chunk in chunks]
    assert [call["body"] for call in en_calls] == [chunk.text for chunk in chunks]
    assert all(len(call["body"]) <= max_chars for call in fake.calls)
    assert sum(len(chunk.text) for chunk in chunks) == len(transcript), "no duplicated characters across chunks"
    assert chunks[0].start == 0 and chunks[-1].end == len(transcript)
    for previous, current in zip(chunks, chunks[1:]):
        # CONTRACT.md §5.2 #1: non-overlapping, gap-free chunks.
        assert current.start == previous.end
    assert "".join(chunk.text for chunk in chunks) == transcript

    expected_cn = "\n\n".join(f"<ZH{index}>" for index in range(1, len(chunks) + 1))
    expected_en = "\n\n".join(f"<EN{index}>" for index in range(1, len(chunks) + 1))
    assert result.cn_text == expected_cn
    assert result.en_text == expected_en
    assert result.provider == "SiliconFlow"

    degradation = result.degradation
    assert degradation.strategy == "hierarchical"
    assert degradation.degraded is False
    assert degradation.provider_fallback is False
    assert degradation.truncated is False
    assert degradation.coverage.complete is True
    assert degradation.coverage.chunks_total == 2 * len(chunks)
    assert degradation.coverage.chunks_used == 2 * len(chunks)
    assert degradation.coverage.input_chars == len(transcript)
    assert degradation.coverage.covered_chars == len(transcript)
    assert [reason.code for reason in degradation.reasons] == ["input_exceeds_single_pass_budget"]
    assert degradation.reasons[0].informational is True

    stages = [event["stage"] for event in events]
    assert "calibration_hierarchical_started" in stages
    assert stages.count("calibration_chunk_completed") == 2 * len(chunks)
    assert "calibration_degraded" not in stages
    assert "calibration_truncated" not in stages
    assert "calibration_fallback_used" not in stages


def test_partial_chunk_failure_marks_calibration_truncated_and_incomplete(monkeypatch, tmp_path):
    transcript = make_transcript()
    max_chars = 300
    chunks = split_text_for_llm(transcript, max_chars)
    fake = FakeCalibrationLLM(fail_positions=(("zh", 2),))
    monkeypatch.setattr(requests, "post", fake.post)
    events: list[dict] = []
    checkpoints: list[dict] = []
    options = _make_options(tmp_path, llm_max_chars=max_chars, calibration_prompts_path=write_prompts(tmp_path))

    result = calibrate_transcript(
        options,
        transcript,
        event_callback=collect(events),
        checkpoint_callback=checkpoints.append,
    )

    expected_cn = [f"<ZH{index}>" for index in range(1, len(chunks) + 1) if index != 2]
    assert result.cn_text == "\n\n".join(expected_cn)
    assert result.en_text == "\n\n".join(f"<EN{index}>" for index in range(1, len(chunks) + 1))
    assert result.provider == "SiliconFlow"
    assert checkpoints == [], "partial Chinese calibration must not be checkpointed as complete"

    degradation = result.degradation
    assert degradation.degraded is True
    assert degradation.provider_fallback is False
    assert degradation.strategy == "hierarchical"
    assert degradation.truncated is True
    assert degradation.coverage.complete is False
    assert degradation.coverage.chunks_total == 2 * len(chunks)
    assert degradation.coverage.chunks_used == 2 * len(chunks) - 1
    assert degradation.coverage.input_chars == len(transcript)
    assert 0 < degradation.coverage.covered_chars < len(transcript)
    partial_reasons = [reason for reason in degradation.reasons if reason.code == "calibration_partial"]
    assert partial_reasons and '"zh"' in partial_reasons[0].message

    failed_events = [event for event in events if event["stage"] == "llm_request_text_failed"]
    assert failed_events
    assert failed_events[-1]["data"]["language"] == "zh"
    assert failed_events[-1]["data"]["chunk_index"] == 1
    assert failed_events[-1]["data"]["error_type"] == "connection_error"
    serialized = json.dumps(failed_events[-1]["data"], ensure_ascii=False)
    assert "sk-query-secret" not in serialized and "user:pass" not in serialized
    partial_events = [event for event in events if event["stage"] == "calibration_partial"]
    assert partial_events[0]["data"]["language"] == "zh"
    assert partial_events[0]["data"]["chunks_used"] == len(chunks) - 1
    assert any(event["stage"] == "calibration_truncated" for event in events)
    assert any(event["stage"] == "calibration_degraded" for event in events)
    assert not any(event["stage"] == "calibration_fallback_used" for event in events)


def test_english_failure_keeps_chinese_and_marks_calibration_partial(monkeypatch, tmp_path):
    transcript = make_transcript()
    max_chars = 300
    chunks = split_text_for_llm(transcript, max_chars)
    fake = FakeCalibrationLLM(fail_languages=("en",))
    monkeypatch.setattr(requests, "post", fake.post)
    events: list[dict] = []
    options = _make_options(tmp_path, llm_max_chars=max_chars, calibration_prompts_path=write_prompts(tmp_path))

    result = calibrate_transcript(options, transcript, event_callback=collect(events))

    assert result.cn_text == "\n\n".join(f"<ZH{index}>" for index in range(1, len(chunks) + 1))
    assert result.en_text == ""
    assert result.provider == "SiliconFlow"
    degradation = result.degradation
    assert degradation.degraded is True
    assert degradation.provider_fallback is False
    assert degradation.strategy == "hierarchical"
    assert degradation.truncated is False
    assert degradation.coverage.complete is False
    assert degradation.coverage.covered_chars == 0
    assert degradation.coverage.chunks_total == 2 * len(chunks)
    assert degradation.coverage.chunks_used == len(chunks)
    partial = [reason for reason in degradation.reasons if reason.code == "calibration_partial"]
    assert partial and '"en"' in partial[0].message
    failed_events = [event for event in events if event["stage"] == "calibration_failed"]
    assert failed_events and failed_events[-1]["data"]["language"] == "en"
    assert failed_events[-1]["data"]["error_type"] == "VividError"
    assert failed_events[-1]["data"]["provider_attempts"]
    assert any(event["stage"] == "calibration_degraded" for event in events)
    assert not any(event["stage"] == "calibration_truncated" for event in events)
    assert not any(event["stage"] == "calibration_fallback_used" for event in events)


def test_short_english_failure_reports_calibration_partial_without_provider_fallback(monkeypatch, tmp_path):
    transcript = "短逐字稿内容。"
    fake = FakeCalibrationLLM(fail_languages=("en",))
    monkeypatch.setattr(requests, "post", fake.post)
    events: list[dict] = []
    options = _make_options(tmp_path, calibration_prompts_path=write_prompts(tmp_path))

    result = calibrate_transcript(options, transcript, event_callback=collect(events))

    assert result.cn_text == "<ZH1>"
    assert result.en_text == ""
    assert result.provider == "SiliconFlow"
    degradation = result.degradation
    assert degradation.degraded is True
    assert degradation.provider_fallback is False
    assert degradation.strategy == "single_pass"
    assert degradation.truncated is False
    assert degradation.coverage.complete is False
    assert degradation.coverage.chunks_total == 2
    assert degradation.coverage.chunks_used == 1
    assert [reason.code for reason in degradation.reasons] == ["calibration_partial"]
    assert '"en"' in degradation.reasons[0].message


def test_chinese_total_failure_uses_rule_based_calibration_fallback_with_events(monkeypatch, tmp_path):
    transcript = make_transcript()
    max_chars = 300
    chunks = split_text_for_llm(transcript, max_chars)
    fake = FakeCalibrationLLM(fail_languages=("zh",))
    monkeypatch.setattr(requests, "post", fake.post)
    events: list[dict] = []
    options = _make_options(tmp_path, llm_max_chars=max_chars, calibration_prompts_path=write_prompts(tmp_path))

    result = calibrate_transcript(options, transcript, event_callback=collect(events))

    assert result.provider == "rule-based fallback"
    assert result.cn_text == transcript.strip()
    assert "Calibration unavailable" in result.en_text
    assert transcript.strip() in result.en_text
    degradation = result.degradation
    assert degradation.provider_fallback is True
    assert degradation.degraded is True
    assert degradation.strategy == "rule_based_fallback"
    assert degradation.truncated is False
    assert degradation.coverage.complete is True
    assert degradation.coverage.chunks_total == 1
    assert degradation.coverage.chunks_used == 1
    assert degradation.coverage.input_chars == len(transcript)
    assert degradation.coverage.covered_chars == len(transcript)
    assert [reason.code for reason in degradation.reasons] == ["calibration_provider_failed"]
    assert result.to_payload()["degradation"]["provider_fallback"] is True
    assert not [call for call in fake.calls if call["lang"] == "en"]
    assert len([call for call in fake.calls if call["lang"] == "zh"]) == len(chunks)

    failed = [event for event in events if event["stage"] == "calibration_failed"]
    assert failed and failed[0]["data"]["error_type"] == "VividError"
    assert "connection" in failed[0]["data"]["error"].lower() or "failed" in failed[0]["data"]["error"].lower()
    fallback = [event for event in events if event["stage"] == "calibration_fallback_used"]
    assert len(fallback) == 1
    data = fallback[0]["data"]
    assert data["fallback"] == "rule_based"
    assert data["provider"] == "rule-based fallback"
    assert data["language"] == "zh"
    assert data["provider_attempts"]
    assert data["error_categories"] == ["connection_error"]
    serialized = json.dumps(data, ensure_ascii=False)
    assert "sk-query-secret" not in serialized and "user:pass" not in serialized and "sk-secret" not in serialized
    degraded = [event for event in events if event["stage"] == "calibration_degraded"]
    assert degraded[-1]["data"]["degradation"]["provider_fallback"] is True


def test_calibration_without_configured_provider_marks_not_configured(monkeypatch, tmp_path):
    monkeypatch.setattr(requests, "post", lambda *args, **kwargs: (_ for _ in ()).throw(AssertionError("no network expected")))
    events: list[dict] = []
    options = _make_options(
        tmp_path,
        siliconflow_api_key=None,
        siliconflow_model=None,
        calibration_prompts_path=write_prompts(tmp_path),
    )

    result = calibrate_transcript(options, "原始逐字稿内容", event_callback=collect(events))

    assert result.provider == "rule-based fallback"
    assert result.degradation.provider_fallback is True
    assert [reason.code for reason in result.degradation.reasons] == ["calibration_provider_not_configured"]
    assert result.degradation.coverage.complete is True
    fallback = [event for event in events if event["stage"] == "calibration_fallback_used"][0]["data"]
    assert fallback["provider_attempts"] == []
    assert fallback["failure_count"] == 0


def test_long_calibration_resume_cn_skips_chinese_and_keeps_full_coverage(monkeypatch, tmp_path):
    transcript = make_transcript()
    max_chars = 300
    chunks = split_text_for_llm(transcript, max_chars)
    fake = FakeCalibrationLLM()
    monkeypatch.setattr(requests, "post", fake.post)
    events: list[dict] = []
    options = _make_options(tmp_path, llm_max_chars=max_chars, calibration_prompts_path=write_prompts(tmp_path))

    result = calibrate_transcript(options, transcript, event_callback=collect(events), resume_cn_text="已恢复的中文校准")

    assert [call["lang"] for call in fake.calls] == ["en"] * len(chunks)
    assert result.cn_text == "已恢复的中文校准"
    assert result.en_text == "\n\n".join(f"<EN{index}>" for index in range(1, len(chunks) + 1))
    degradation = result.degradation
    assert degradation.degraded is False
    assert degradation.strategy == "hierarchical"
    assert degradation.coverage.complete is True
    assert degradation.coverage.chunks_total == 2 * len(chunks)
    assert degradation.coverage.chunks_used == 2 * len(chunks)
    assert degradation.coverage.input_chars == len(transcript)
    assert degradation.coverage.covered_chars == len(transcript)
    assert "calibration_cn_provider" not in [event["stage"] for event in events]


def test_malformed_provider_response_is_recorded_and_falls_back(monkeypatch, tmp_path):
    fake = FakeCalibrationLLM(fail_languages=("zh",), non_json=True)
    monkeypatch.setattr(requests, "post", fake.post)
    events: list[dict] = []
    options = _make_options(tmp_path, calibration_prompts_path=write_prompts(tmp_path))

    result = calibrate_transcript(options, "原始逐字稿内容", event_callback=collect(events))

    assert result.provider == "rule-based fallback"
    failed = [event for event in events if event["stage"] == "calibration_failed"][0]["data"]
    assert failed["error_type"] == "VividError"
    assert "non-JSON response" in failed["error"]
    assert failed["provider_attempts"][0]["error_type"] == "non_json_response"
    assert result.degradation.provider_fallback is True


def test_request_text_never_silently_truncates_or_returns_partial(monkeypatch):
    transcript = make_transcript()
    max_chars = 300
    chunks = split_text_for_llm(transcript, max_chars)

    fake = FakeCalibrationLLM()
    monkeypatch.setattr(requests, "post", fake.post)
    adapter = LlmAdapter(
        providers=[_provider()],
        llm_max_chars=max_chars,
        summary_system_prompt="",
        summary_user_prompt="",
    )
    content = adapter.request_text(system_prompt="cn-system", user_prompt_template="CN:\n{transcript}", transcript=transcript)

    assert [call["body"] for call in fake.calls] == [chunk.text for chunk in chunks]
    assert content == "\n\n".join(f"<ZH{index}>" for index in range(1, len(chunks) + 1))
    assert all(len(call["body"]) <= max_chars for call in fake.calls)

    fake = FakeCalibrationLLM(fail_positions=(("zh", 2),))
    monkeypatch.setattr(requests, "post", fake.post)
    with pytest.raises(VividError) as excinfo:
        adapter.request_text(system_prompt="cn-system", user_prompt_template="CN:\n{transcript}", transcript=transcript)
    assert "could not cover the full transcript" in str(excinfo.value)


def test_calibration_result_and_fallback_degradation_defaults():
    plain = CalibrationResult(cn_text="中文", en_text="English", provider="test")
    assert plain.provider == "test"
    assert plain.degradation.strategy == "single_pass"
    assert plain.degradation.degraded is False
    assert plain.degradation.provider_fallback is False
    assert plain.degradation.truncated is False
    assert plain.degradation.coverage.complete is True
    payload = plain.to_payload()
    assert payload["cn_text"] == "中文" and payload["en_text"] == "English"
    assert payload["degradation"]["strategy"] == "single_pass"

    default_provider = CalibrationResult(cn_text="a", en_text="b")
    assert default_provider.provider == "scaffold"
    assert default_provider.degradation.degraded is False

    fallback_default = CalibrationResult(cn_text="a", en_text="b", provider="rule-based fallback")
    assert fallback_default.degradation.strategy == "rule_based_fallback"
    assert fallback_default.degradation.degraded is True
    assert fallback_default.degradation.provider_fallback is True
    assert fallback_default.degradation.truncated is False
    assert fallback_default.degradation.coverage.complete is True
    assert fallback_default.degradation.reasons[0].code == "calibration_provider_failed"
    assert fallback_default.to_payload()["degradation"]["degraded"] is True

    explicit = CalibrationResult(
        cn_text="a",
        en_text="b",
        provider="ai",
        degradation={"degraded": False, "strategy": "hierarchical", "truncated": True, "coverage": {"complete": False}},
    )
    assert explicit.degradation.degraded is True
    assert explicit.degradation.truncated is True
    assert explicit.degradation.coverage.complete is False

    fb = fallback_calibration("test transcript content")
    assert fb.provider == "rule-based fallback"
    assert fb.degradation.provider_fallback is True
    assert fb.degradation.degraded is True
    assert fb.degradation.truncated is False
    assert fb.degradation.coverage.complete is True
    assert fb.to_payload()["degradation"]["strategy"] == "rule_based_fallback"


def _provider():
    from app.subsystems.summary.models import SummaryProviderConfig

    return SummaryProviderConfig(
        provider_id="provider-a",
        provider_name="Provider A",
        base_url="https://example.com/a",
        model="model-a",
        api_key="sk-secret-a",
    )


def _make_options(tmp_path, **overrides) -> RuntimeOptions:
    defaults = dict(
        source="test",
        project_name=None,
        data_dir=tmp_path,
        output_format="both",
        whisper_model="base",
        forced_platform=None,
        ffmpeg_bin="ffmpeg",
        whisper_root=None,
        ears4_api="http://localhost",
        eyes_api="http://localhost",
        language="zh",
        transcription_preset_id=None,
        acquisition_mode="auto",
        transcription_backend="auto",
        transcription_device=None,
        transcription_task=None,
        transcription_extract_audio=None,
        transcription_output_dir=None,
        transcribe_timeout=1800,
        ocr_timeout=1800,
        llm_max_chars=8000,
        siliconflow_api_key="test-key",
        dashscope_api_key=None,
        siliconflow_base_url="https://api.example.com",
        dashscope_base_url="https://api.example.com",
        siliconflow_model="test-model",
        dashscope_model="test-model",
        bili_script=None,
        douyin_script=None,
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
        vision_api_configs_path=tmp_path / "vision_configs.json",
        vision_prompts_path=tmp_path / "vision_prompts.json",
        transcription_presets_path=tmp_path / "transcription.json",
        keep_files=True,
    )
    defaults.update(overrides)
    return RuntimeOptions(**defaults)
