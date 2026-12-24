from __future__ import annotations

import json
import re

import pytest
import requests

from app.adapters.llm import (
    MAP_SYSTEM_PROMPT,
    MERGE_SYSTEM_PROMPT,
    MERGE_USER_TEMPLATE,
    LlmAdapter,
)
from app.exceptions import VividError
from app.models.runtime import RuntimeOptions
from app.models.summary import DegradationInfo, SummaryResult
from app.pipeline.summarization import summarize_transcript
from app.services.diagnostics import build_diagnostic_event, build_error_summary, extract_failure_chain
from app.subsystems.summary.models import SummaryProviderConfig
from app.utils.text import split_text_for_llm

SUMMARY_PAYLOAD = {
    "title": "最终标题",
    "overview": "基于全部成功分块的完整概览",
    "core_points": ["观点1", "观点2", "观点3"],
    "controversies": ["争议1"],
    "action_suggestions": ["建议1", "建议2", "建议3"],
    "playful_comment": "俏皮点评",
}

FINAL_SYSTEM = "custom-summary-system"
FINAL_USER = "请总结以下逐字稿：\n{transcript}"
FINAL_PREFIX = "请总结以下逐字稿：\n"


class FakeResponse:
    def __init__(self, content: str = "") -> None:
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


class FakeLLM:
    """Offline scripted chat-completions fake for map / merge / final-reduce calls."""

    def __init__(
        self,
        *,
        final_payload: dict | None = None,
        fail_map_indexes: tuple[int, ...] = (),
        fail_map_for_pairs: tuple[tuple[str, int], ...] = (),
        fail_all: bool = False,
        fail_all_for: tuple[str, ...] = (),
        fail_reduce: bool = False,
        fail_merge: bool = False,
        invalid_json: bool = False,
        missing_fields: bool = False,
        error_message: str | None = None,
        verbose_map_chars: int = 0,
        verbose_merge_chars: int = 0,
    ) -> None:
        self.final_payload = final_payload or SUMMARY_PAYLOAD
        self.fail_map_indexes = set(fail_map_indexes)
        self.fail_map_for_pairs = set(fail_map_for_pairs)
        self.fail_all = fail_all
        self.fail_all_for = set(fail_all_for)
        self.fail_reduce = fail_reduce
        self.fail_merge = fail_merge
        self.invalid_json = invalid_json
        self.missing_fields = missing_fields
        self.error_message = error_message
        self.verbose_map_chars = verbose_map_chars
        self.verbose_merge_chars = verbose_merge_chars
        self.calls: list[dict] = []

    def post(self, url, **kwargs):
        payload = kwargs["json"]
        system = payload["messages"][0]["content"]
        user = payload["messages"][1]["content"]
        auth = kwargs.get("headers", {}).get("Authorization", "")
        call = {
            "url": url,
            "system": system,
            "user": user,
            "auth": auth,
            "model": payload["model"],
            "stream": kwargs.get("stream"),
        }
        self.calls.append(call)
        if self.fail_all or auth in self.fail_all_for:
            raise requests.ConnectionError(
                self.error_message
                or f"connection refused for {auth} at https://user:pass@example.com/v1/chat/completions?api_key=sk-query-secret"
            )
        if system == MAP_SYSTEM_PROMPT:
            index = int(re.search(r"第 (\d+)/", user).group(1))
            if index in self.fail_map_indexes or (auth, index) in self.fail_map_for_pairs:
                raise requests.RequestException(f"map request failed for chunk {index}")
            content = f"N{index}:分块要点笔记" + ("详" * self.verbose_map_chars)
        elif system == MERGE_SYSTEM_PROMPT:
            if self.fail_merge:
                raise requests.RequestException("merge request failed")
            tokens: list[str] = []
            for token in re.findall(r"N\d+", user):
                if token not in tokens:
                    tokens.append(token)
            content = "M[" + "+".join(tokens) + "]" + ("详" * self.verbose_merge_chars)
        else:
            if self.fail_reduce:
                raise requests.RequestException("final reduce request failed")
            if self.invalid_json:
                content = "{bad json"
            elif self.missing_fields:
                content = json.dumps({"title": "只有标题"}, ensure_ascii=False)
            else:
                content = json.dumps(self.final_payload, ensure_ascii=False)
        return FakeResponse(content)


def make_provider(provider_id="provider-a", name="Provider A", model="model-a", base_url="https://example.com/a", api_key="sk-secret-a"):
    return SummaryProviderConfig(
        provider_id=provider_id,
        provider_name=name,
        base_url=base_url,
        model=model,
        api_key=api_key,
    )


def make_adapter(providers=None, *, max_chars=400, events=None):
    callback = None
    if events is not None:
        def callback(stage, message, data=None):
            events.append({"stage": stage, "message": message, "data": data})
    return LlmAdapter(
        providers=providers if providers is not None else [make_provider()],
        llm_max_chars=max_chars,
        summary_system_prompt=FINAL_SYSTEM,
        summary_user_prompt=FINAL_USER,
        event_callback=callback,
    )


def make_transcript(paragraphs: int = 12, body_chars: int = 130) -> str:
    parts = []
    for index in range(paragraphs):
        marker = f"MARK{index + 1:02d}"
        body = f"第{index + 1:02d}段标记{marker}。" + ("这是一段用于验证长文分块摘要覆盖的连续内容。" * 12)[:body_chars]
        parts.append(body)
    return "\n\n".join(parts)


def map_calls(calls):
    return [call for call in calls if call["system"] == MAP_SYSTEM_PROMPT]


def reduce_calls(calls):
    return [call for call in calls if call["system"] in (FINAL_SYSTEM, MERGE_SYSTEM_PROMPT)]


def chunk_ranges(calls, transcript):
    ranges = []
    for call in map_calls(calls):
        match = re.search(r"对应原文字符区间 \[(\d+), (\d+)\)", call["user"])
        assert match, call["user"][:200]
        start, end = int(match.group(1)), int(match.group(2))
        body = call["user"].split("<<<CHUNK\n", 1)[1].rsplit("\nCHUNK>>>", 1)[0]
        assert body == transcript[start:end]
        assert len(body) <= max(1, end - start)
        ranges.append((start, end))
    return ranges


def assert_full_coverage(ranges, total):
    """CONTRACT.md §5.2 #1: chunks are bounded, non-overlapping and gap-free over the full input."""
    assert ranges, "no map calls recorded"
    ordered = sorted(ranges)
    assert ordered[0][0] == 0
    assert ordered[-1][1] == total
    for (start_a, end_a), (start_b, end_b) in zip(ordered, ordered[1:]):
        assert start_b == end_a, "adjacent chunks must be contiguous: no gap, no overlap"
        assert end_b > start_b
    assert sum(end - start for start, end in ordered) == total, "every input character belongs to exactly one chunk"
    overlap_total = sum(max(0, end_a - start_b) for (_, end_a), (start_b, _) in zip(ordered, ordered[1:]))
    assert overlap_total == 0


def merged_inputs(calls):
    inputs = []
    for call in calls:
        if call["system"] == FINAL_SYSTEM:
            assert call["user"].startswith(FINAL_PREFIX)
            inputs.append(call["user"][len(FINAL_PREFIX):])
        elif call["system"] == MERGE_SYSTEM_PROMPT:
            prefix = MERGE_USER_TEMPLATE.split("{transcript}")[0]
            assert call["user"].startswith(prefix)
            inputs.append(call["user"][len(prefix):])
    return inputs


def test_long_transcript_chunks_are_bounded_non_overlapping_and_fully_cover_input(monkeypatch):
    transcript = make_transcript()
    max_chars = 400
    assert len(transcript) > max_chars * 4
    fake = FakeLLM()
    monkeypatch.setattr(requests, "post", fake.post)
    events: list[dict] = []

    result = make_adapter(max_chars=max_chars, events=events).summarize(transcript)

    assert result.provider == "Provider A model-a"
    for field in ("title", "overview", "core_points", "controversies", "action_suggestions", "playful_comment"):
        assert getattr(result, field), f"missing {field}"
    assert len(result.core_points) <= 5 and len(result.controversies) <= 3 and len(result.action_suggestions) <= 5

    ranges = chunk_ranges(fake.calls, transcript)
    assert len(ranges) >= 4
    assert_full_coverage(ranges, len(transcript))
    assert all(end - start <= max_chars for start, end in ranges)
    assert_full_coverage(ranges, len(transcript))
    assert sum(end - start for start, end in ranges) == len(transcript), "no duplicated characters across chunks"
    started = [event for event in events if event["stage"] == "summary_hierarchical_started"]
    assert started and started[0]["data"]["overlap_chars"] == 0
    assert started[0]["data"]["chunks_total"] == len(ranges)

    # Every paragraph marker reaches at least one map call (the tail is not dropped as prefix-only).
    joined_map_inputs = "\n".join(call["user"] for call in map_calls(fake.calls))
    for index in range(1, 13):
        assert f"MARK{index:02d}" in joined_map_inputs

    degradation = result.degradation.to_dict()
    assert degradation["degraded"] is False
    assert degradation["provider_fallback"] is False
    assert degradation["strategy"] == "hierarchical"
    assert degradation["truncated"] is False
    assert degradation["coverage"] == {
        "complete": True,
        "chunks_total": len(ranges),
        "chunks_used": len(ranges),
        "input_chars": len(transcript),
        "covered_chars": len(transcript),
    }
    info_codes = [reason["code"] for reason in degradation["reasons"]]
    assert info_codes == ["input_exceeds_single_pass_budget"]
    assert degradation["reasons"][0].get("informational") is True

    # Reduce input stays within the single-request budget and is fed the map notes.
    final_inputs = [call["user"][len(FINAL_PREFIX):] for call in fake.calls if call["system"] == FINAL_SYSTEM]
    assert len(final_inputs) == 1
    assert len(final_inputs[0]) <= max_chars
    assert "N1:" in final_inputs[0]
    assert f"N{len(ranges)}:" in final_inputs[0]
    for value in merged_inputs(fake.calls):
        assert len(value) <= max_chars
    assert all(call["stream"] is True for call in fake.calls)

    stages = [event["stage"] for event in events]
    assert "summary_hierarchical_started" in stages
    assert "summary_chunk_completed" in stages
    assert "summary_hierarchical_completed" in stages
    assert "summary_degraded" not in stages
    completed = [event for event in events if event["stage"] == "summary_hierarchical_completed"][-1]
    assert completed["data"]["coverage_complete"] is True
    assert completed["data"]["chunks_used"] == len(ranges)


def test_many_chunks_merge_short_notes_and_stay_within_budget_without_false_degradation(monkeypatch):
    transcript = make_transcript(paragraphs=40, body_chars=300)
    max_chars = 400
    fake = FakeLLM()
    monkeypatch.setattr(requests, "post", fake.post)
    events: list[dict] = []

    result = make_adapter(max_chars=max_chars, events=events).summarize(transcript)

    ranges = chunk_ranges(fake.calls, transcript)
    assert len(ranges) >= 30
    assert_full_coverage(ranges, len(transcript))
    assert all(end - start <= max_chars for start, end in ranges)

    merge_calls = [call for call in fake.calls if call["system"] == MERGE_SYSTEM_PROMPT]
    final_calls = [call for call in fake.calls if call["system"] == FINAL_SYSTEM]
    assert merge_calls, "expected intermediate hierarchical merge calls"
    assert len(final_calls) == 1
    for value in merged_inputs(fake.calls):
        assert len(value) <= max_chars

    # Short provider notes are never truncated: all chunk tokens survive into the final reduce input.
    final_input = final_calls[0]["user"][len(FINAL_PREFIX):]
    for token in ("N1", f"N{len(ranges)}"):
        assert token in final_input
    assert result.provider == "Provider A model-a"
    assert result.degradation.strategy == "hierarchical"
    assert result.degradation.degraded is False
    assert result.degradation.truncated is False
    assert result.degradation.coverage.complete is True
    assert result.degradation.coverage.chunks_total == len(ranges)
    assert result.degradation.coverage.chunks_used == len(ranges)
    assert result.degradation.coverage.covered_chars == len(transcript)
    assert [reason.code for reason in result.degradation.reasons] == ["input_exceeds_single_pass_budget"]
    stages = [event["stage"] for event in events]
    assert "summary_notes_compacted" not in stages
    assert "summary_input_truncated" not in stages
    assert "summary_degraded" not in stages
    assert len([event for event in events if event["stage"] == "summary_reduce_merged"]) >= 1


def test_deep_multilevel_reduce_stays_bounded_and_flags_truncated_intermediate_merge_note(monkeypatch):
    """A multi-level merge whose intermediate note exceeds the note cap must be flagged as degraded."""
    transcript = make_transcript(paragraphs=30, body_chars=90)
    max_chars = 120
    fake = FakeLLM()
    monkeypatch.setattr(requests, "post", fake.post)
    events: list[dict] = []

    result = make_adapter(max_chars=max_chars, events=events).summarize(transcript)

    ranges = chunk_ranges(fake.calls, transcript)
    assert len(ranges) >= 20
    assert_full_coverage(ranges, len(transcript))
    merge_events = [event for event in events if event["stage"] == "summary_reduce_merged"]
    assert len(merge_events) >= 2, "expected multiple hierarchical merge levels"
    for value in merged_inputs(fake.calls):
        assert len(value) <= max_chars
    final_input = [call["user"][len(FINAL_PREFIX):] for call in fake.calls if call["system"] == FINAL_SYSTEM][0]
    assert len(final_input) <= max_chars
    assert "M[" in final_input

    compact_events = [event for event in events if event["stage"] == "summary_notes_compacted"]
    assert compact_events
    assert all(event["data"]["phase"] == "reduce_merge" for event in compact_events)
    assert any(int(event["data"]["level"]) >= 2 for event in compact_events)
    dropped = sum(int(event["data"]["dropped_chars"]) for event in compact_events)
    assert dropped > 0

    degradation = result.degradation
    assert result.provider == "Provider A model-a"
    assert degradation.strategy == "hierarchical"
    assert degradation.degraded is True
    assert degradation.provider_fallback is False
    assert degradation.truncated is True
    assert degradation.coverage.complete is False
    assert degradation.coverage.chunks_total == len(ranges)
    assert degradation.coverage.chunks_used == len(ranges)
    assert degradation.coverage.input_chars == len(transcript)
    assert 0 <= degradation.coverage.covered_chars < len(transcript)
    codes = [reason.code for reason in degradation.reasons]
    assert "legacy_truncation" in codes and "partial_input_coverage" in codes

    diagnostics = [build_diagnostic_event(e["stage"], e["message"], e["data"]) for e in events]
    chain_stages = [item["stage"] for item in extract_failure_chain(diagnostics)]
    assert "summary_notes_compacted" in chain_stages
    error_summary = build_error_summary(diagnostics)
    assert error_summary["has_issues"] is True


def test_short_transcript_single_pass_behaviour_and_prompt_are_unchanged(monkeypatch):
    transcript = "这里是逐字稿。"
    fake = FakeLLM()
    monkeypatch.setattr(requests, "post", fake.post)
    events: list[dict] = []

    result = make_adapter(max_chars=2000, events=events).summarize(transcript)

    assert len(fake.calls) == 1
    call = fake.calls[0]
    assert call["system"] == FINAL_SYSTEM
    assert call["user"] == "请总结以下逐字稿：\n这里是逐字稿。"
    assert result.provider == "Provider A model-a"
    assert result.title == "最终标题"
    degradation = result.degradation
    assert degradation.strategy == "single_pass"
    assert degradation.degraded is False
    assert degradation.provider_fallback is False
    assert degradation.truncated is False
    assert degradation.coverage.complete is True
    assert degradation.coverage.chunks_total == 1
    assert degradation.coverage.chunks_used == 1
    assert degradation.coverage.input_chars == len(transcript)
    assert degradation.coverage.covered_chars == len(transcript)
    assert degradation.reasons == []
    assert not [event for event in events if event["stage"] == "summary_hierarchical_started"]


def test_partial_map_failure_is_explicit_and_not_marked_complete(monkeypatch):
    transcript = make_transcript()
    max_chars = 400
    fake = FakeLLM(fail_map_indexes=(2,))
    monkeypatch.setattr(requests, "post", fake.post)
    events: list[dict] = []

    result = make_adapter(max_chars=max_chars, events=events).summarize(transcript)

    ranges = chunk_ranges(fake.calls, transcript)
    total_chunks = len(ranges)
    assert total_chunks >= 4
    assert result.provider == "Provider A model-a"
    assert result.title and result.overview and result.playful_comment
    degradation = result.degradation
    assert degradation.degraded is True
    assert degradation.provider_fallback is False
    assert degradation.strategy == "hierarchical"
    assert degradation.truncated is True
    assert degradation.coverage.complete is False
    assert degradation.coverage.chunks_total == total_chunks
    assert degradation.coverage.chunks_used == total_chunks - 1
    assert degradation.coverage.input_chars == len(transcript)
    assert 0 < degradation.coverage.covered_chars < len(transcript)
    codes = [reason.code for reason in degradation.reasons]
    assert "summary_provider_partial" in codes
    assert "partial_input_coverage" in codes

    failed_events = [event for event in events if event["stage"] == "summary_provider_failed"]
    assert failed_events
    assert failed_events[-1]["data"]["phase"] == "map"
    assert failed_events[-1]["data"]["chunk_index"] == 1
    assert failed_events[-1]["data"]["error_type"] == "request_error"
    chunk_failed = [event for event in events if event["stage"] == "summary_chunk_failed"]
    assert [event["data"]["chunk_index"] for event in chunk_failed] == [1]
    assert any(event["stage"] == "summary_input_truncated" for event in events)
    assert any(event["stage"] == "summary_degraded" for event in events)

    final_input = [call["user"][len(FINAL_PREFIX):] for call in fake.calls if call["system"] == FINAL_SYSTEM][0]
    assert "N2:" not in final_input
    assert "N1:" in final_input


def test_all_map_chunks_failing_uses_rule_based_fallback_with_structured_event(monkeypatch):
    transcript = make_transcript()
    fake = FakeLLM(fail_map_indexes=tuple(range(1, 100)))
    monkeypatch.setattr(requests, "post", fake.post)
    events: list[dict] = []

    result = make_adapter(max_chars=400, events=events).summarize(transcript)

    assert result.provider == "rule-based fallback"
    assert result.degradation.degraded is True
    assert result.degradation.provider_fallback is True
    assert result.degradation.strategy == "rule_based_fallback"
    assert result.degradation.truncated is False
    assert result.degradation.coverage.complete is True
    assert result.degradation.coverage.input_chars == len(transcript)
    assert result.degradation.coverage.covered_chars == len(transcript)
    assert [reason.code for reason in result.degradation.reasons] == ["summary_provider_failed"]
    assert not [call for call in fake.calls if call["system"] == FINAL_SYSTEM]

    fallback_events = [event for event in events if event["stage"] == "summary_fallback_used"]
    assert len(fallback_events) == 1
    data = fallback_events[0]["data"]
    assert data["fallback"] == "rule_based"
    assert data["provider"] == "rule-based fallback"
    assert data["phase"] == "map"
    assert data["provider_attempts"]
    attempt = data["provider_attempts"][0]
    assert attempt["provider_id"] == "provider-a"
    assert attempt["model"] == "model-a"
    assert attempt["error_type"] == "request_error"
    assert attempt["message"]
    assert "sk-secret-a" not in json.dumps(data, ensure_ascii=False)
    assert "sk-query-secret" not in json.dumps(data, ensure_ascii=False)
    assert "user:pass" not in json.dumps(data, ensure_ascii=False)
    assert data["error_categories"] == ["request_error"]
    assert data["degradation"]["provider_fallback"] is True
    degraded_events = [event for event in events if event["stage"] == "summary_degraded"]
    assert degraded_events[-1]["data"]["provider"] == "rule-based fallback"
    assert degraded_events[-1]["data"]["degradation"]["provider_fallback"] is True


def test_reduce_failure_falls_back_to_rule_based_with_explicit_phase(monkeypatch):
    transcript = make_transcript()
    fake = FakeLLM(fail_reduce=True)
    monkeypatch.setattr(requests, "post", fake.post)
    events: list[dict] = []

    result = make_adapter(max_chars=400, events=events).summarize(transcript)

    ranges = chunk_ranges(fake.calls, transcript)
    assert len(ranges) >= 4
    assert result.provider == "rule-based fallback"
    assert result.degradation.provider_fallback is True
    assert result.degradation.degraded is True
    assert result.degradation.strategy == "rule_based_fallback"
    assert result.degradation.truncated is False
    assert result.degradation.coverage.complete is True
    assert [reason.code for reason in result.degradation.reasons] == ["summary_provider_failed"]
    fallback = [event for event in events if event["stage"] == "summary_fallback_used"][-1]["data"]
    assert fallback["phase"] == "reduce"
    assert fallback["provider_attempts"][-1]["phase"] == "reduce"
    assert fallback["provider_attempts"][-1]["step"] == "final"


def test_intermediate_merge_failure_falls_back_with_recorded_failure(monkeypatch):
    transcript = make_transcript(paragraphs=24, body_chars=90)
    fake = FakeLLM(fail_merge=True)
    monkeypatch.setattr(requests, "post", fake.post)
    events: list[dict] = []

    result = make_adapter(max_chars=180, events=events).summarize(transcript)

    assert result.provider == "rule-based fallback"
    assert result.degradation.provider_fallback is True
    fallback = [event for event in events if event["stage"] == "summary_fallback_used"][-1]["data"]
    assert fallback["phase"] == "reduce"
    merge_attempts = [item for item in fallback["provider_attempts"] if item.get("step") == "merge"]
    assert merge_attempts
    assert merge_attempts[0]["error_type"] == "request_error"


def test_single_pass_all_providers_fail_emits_sanitized_fallback_event(monkeypatch):
    transcript = "短逐字稿。只有一句话。"
    fake = FakeLLM(fail_all=True)
    monkeypatch.setattr(requests, "post", fake.post)
    events: list[dict] = []

    result = make_adapter(
        [make_provider(), make_provider("provider-b", "Provider B", "model-b", "https://example.com/b", "sk-secret-b")],
        max_chars=2000,
        events=events,
    ).summarize(transcript)

    assert result.provider == "rule-based fallback"
    assert result.degradation.degraded is True
    assert result.degradation.provider_fallback is True
    assert result.degradation.strategy == "rule_based_fallback"
    assert result.degradation.truncated is False
    assert result.degradation.coverage.complete is True
    assert result.degradation.coverage.chunks_total == 1
    assert result.degradation.coverage.chunks_used == 1
    assert [reason.code for reason in result.degradation.reasons] == ["summary_provider_failed"]
    assert len(fake.calls) == 2

    fallback = [event for event in events if event["stage"] == "summary_fallback_used"]
    assert len(fallback) == 1
    data = fallback[0]["data"]
    assert data["phase"] == "single_pass"
    assert data["failure_count"] == 2
    assert {item["provider_id"] for item in data["provider_attempts"]} == {"provider-a", "provider-b"}
    assert all(item["error_type"] == "connection_error" for item in data["provider_attempts"])
    serialized = json.dumps(data, ensure_ascii=False)
    for secret in ("sk-secret-a", "sk-secret-b", "sk-query-secret", "user:pass"):
        assert secret not in serialized
    assert "***" in serialized
    assert data["error_categories"] == ["connection_error"]
    failed_events = [event for event in events if event["stage"] == "summary_provider_failed"]
    assert len(failed_events) == 2
    assert all(event["data"]["error"] for event in failed_events)


def test_no_configured_provider_is_explicit_not_configured_fallback(monkeypatch):
    calls = []
    monkeypatch.setattr(requests, "post", lambda *args, **kwargs: calls.append((args, kwargs)))
    events: list[dict] = []

    result = make_adapter([], max_chars=2000, events=events).summarize("短逐字稿。")

    assert calls == []
    assert result.provider == "rule-based fallback"
    assert result.degradation.provider_fallback is True
    assert result.degradation.degraded is True
    assert [reason.code for reason in result.degradation.reasons] == ["summary_provider_not_configured"]
    fallback = [event for event in events if event["stage"] == "summary_fallback_used"]
    assert fallback[0]["data"]["provider_attempts"] == []
    assert fallback[0]["data"]["failure_count"] == 0


def test_long_transcript_without_providers_uses_rule_based_fulltext_fallback(monkeypatch):
    transcript = make_transcript()
    events: list[dict] = []
    result = make_adapter([], max_chars=400, events=events).summarize(transcript)

    assert result.provider == "rule-based fallback"
    assert result.degradation.provider_fallback is True
    assert result.degradation.coverage.complete is True
    assert result.degradation.coverage.input_chars == len(transcript)
    assert result.degradation.coverage.covered_chars == len(transcript)
    assert [reason.code for reason in result.degradation.reasons] == ["summary_provider_not_configured"]
    assert any(event["stage"] == "summary_hierarchical_started" for event in events)


def test_malformed_json_and_missing_fields_are_deterministic_fallbacks(monkeypatch):
    events: list[dict] = []
    fake = FakeLLM(invalid_json=True)
    monkeypatch.setattr(requests, "post", fake.post)
    result = make_adapter(max_chars=2000, events=events).summarize("短逐字稿。")

    assert result.provider == "rule-based fallback"
    assert result.degradation.provider_fallback is True
    attempts = [event for event in events if event["stage"] == "summary_fallback_used"][0]["data"]["provider_attempts"]
    assert attempts[0]["error_type"] == "invalid_json"

    events.clear()
    fake = FakeLLM(missing_fields=True)
    monkeypatch.setattr(requests, "post", fake.post)
    result = make_adapter(max_chars=2000, events=events).summarize("短逐字稿。")

    assert result.provider == "rule-based fallback"
    assert result.playful_comment and result.action_suggestions and result.controversies
    attempts = [event for event in events if event["stage"] == "summary_fallback_used"][0]["data"]["provider_attempts"]
    assert attempts[0]["error_type"] == "missing_fields"


def test_wrongly_typed_json_fields_are_coerced_or_rejected_without_crashing(monkeypatch):
    payload = dict(SUMMARY_PAYLOAD)
    payload["core_points"] = "单条字符串观点"
    payload["controversies"] = {"not": "a list"}
    payload["action_suggestions"] = [None, "建议1"]
    fake = FakeLLM(final_payload=payload)
    monkeypatch.setattr(requests, "post", fake.post)

    result = make_adapter(max_chars=2000).summarize("短逐字稿。")

    # Missing controversies (dict is not a list) is a deterministic field failure -> rule fallback.
    assert result.provider == "rule-based fallback"
    assert result.degradation.provider_fallback is True

    payload = dict(SUMMARY_PAYLOAD)
    payload["core_points"] = "单条字符串观点"
    payload["action_suggestions"] = [None, "建议1"]
    fake = FakeLLM(final_payload=payload)
    monkeypatch.setattr(requests, "post", fake.post)
    result = make_adapter(max_chars=2000).summarize("短逐字稿。")

    assert result.provider == "Provider A model-a"
    assert result.core_points == ["单条字符串观点"]
    assert result.action_suggestions == ["建议1"]


def test_provider_failover_on_single_chunk_failure_keeps_full_coverage_and_records_failure(monkeypatch):
    transcript = make_transcript()
    providers = [
        make_provider(),
        make_provider("provider-b", "Provider B", "model-b", "https://example.com/b", "sk-secret-b"),
    ]
    fake = FakeLLM(fail_map_for_pairs=(("Bearer sk-secret-a", 2),))
    monkeypatch.setattr(requests, "post", fake.post)
    events: list[dict] = []

    result = make_adapter(providers, max_chars=400, events=events).summarize(transcript)

    ranges = chunk_ranges(fake.calls, transcript)
    assert len(ranges) >= 4
    # The final reduce was produced by the primary provider; chunk 2 failed over to Provider B.
    assert result.provider == "Provider A model-a"
    chunk_2_map_calls = [call for call in map_calls(fake.calls) if "第 2/" in call["user"]]
    assert [call["auth"] for call in chunk_2_map_calls] == ["Bearer sk-secret-a", "Bearer sk-secret-b"]
    assert result.degradation.degraded is False
    assert result.degradation.truncated is False
    assert result.degradation.coverage.complete is True
    total_chunks = len(set(ranges))
    assert total_chunks >= 4
    assert result.degradation.coverage.chunks_total == total_chunks
    assert result.degradation.coverage.chunks_used == total_chunks
    assert result.degradation.coverage.input_chars == len(transcript)
    assert result.degradation.coverage.covered_chars == len(transcript)
    failed = [event for event in events if event["stage"] == "summary_provider_failed"]
    assert failed
    assert failed[0]["data"]["provider_id"] == "provider-a"
    assert failed[0]["data"]["phase"] == "map"
    assert failed[0]["data"]["chunk_index"] == 1
    final_input = [call["user"][len(FINAL_PREFIX):] for call in fake.calls if call["system"] == FINAL_SYSTEM][0]
    assert "N2:" in final_input


def test_degradation_is_visible_in_diagnostics_failure_chain_and_error_summary(monkeypatch, tmp_path):
    transcript = make_transcript()
    fake = FakeLLM(fail_all=True)
    monkeypatch.setattr(requests, "post", fake.post)
    options = _make_options(tmp_path, llm_max_chars=400)
    diagnostics: list[dict] = []

    result = summarize_transcript(
        options,
        transcript,
        event_callback=lambda stage, message, data=None: diagnostics.append(build_diagnostic_event(stage, message, data)),
    )

    assert result.provider == "rule-based fallback"
    assert result.to_payload()["degradation"]["provider_fallback"] is True
    stages = [event["stage"] for event in diagnostics]
    assert "summary_provider_failed" in stages
    assert "summary_fallback_used" in stages
    assert "summary_degraded" in stages
    assert "summary_provider_completed" in stages
    chain_stages = [item["stage"] for item in extract_failure_chain(diagnostics)]
    assert "summary_fallback_used" in chain_stages
    assert "summary_degraded" in chain_stages
    error_summary = build_error_summary(diagnostics)
    assert error_summary["has_issues"] is True
    assert error_summary["items"]
    completed = [event for event in diagnostics if event["stage"] == "summary_provider_completed"][-1]
    assert completed["data"]["provider"] == "rule-based fallback"
    assert completed["data"]["degradation"]["degraded"] is True


def test_split_text_for_llm_handles_unpunctuated_text_and_validates_budget():
    text = "甲" * 1000
    chunks = split_text_for_llm(text, 120)
    assert all(len(chunk.text) <= 120 for chunk in chunks)
    assert chunks[0].start == 0 and chunks[-1].end == 1000
    for previous, current in zip(chunks, chunks[1:]):
        # CONTRACT.md §5.2 #1: adjacent chunks are strictly non-overlapping and gap-free.
        assert current.start == previous.end
        assert current.end > current.start
    assert sum(len(chunk.text) for chunk in chunks) == 1000
    for chunk in chunks:
        assert chunk.text == text[chunk.start:chunk.end]
    with pytest.raises(ValueError):
        split_text_for_llm(text, 0)
    assert split_text_for_llm("", 10) == []


def test_split_text_for_llm_splits_at_paragraph_boundaries_without_overlap():
    paragraphs = [f"【段{i:02d}】" + ("内容" * 40) + "。" for i in range(1, 7)]
    text = "\n\n".join(paragraphs)
    chunks = split_text_for_llm(text, 200)
    assert len(chunks) > 1
    assert chunks[0].start == 0 and chunks[-1].end == len(text)
    for previous, current in zip(chunks, chunks[1:]):
        assert current.start == previous.end
        assert current.text == text[current.start:current.end]
    for chunk in chunks:
        assert len(chunk.text) <= 200
    # Boundary-aware cutting: every cut lands at a paragraph boundary, so concatenated
    # chunk texts equal the original transcript exactly (no duplicated or missing characters).
    assert "".join(chunk.text for chunk in chunks) == text
    for index in range(1, 6):
        assert f"【段{index:02d}】" in "".join(chunk.text for chunk in chunks)


# --------------------------------------------------------------------------
# F1 repair regressions: verbose (but well-formed) map/merge notes hitting the hard note cap
# must surface in final degradation + failure chain/error_summary (never silently "complete").
# --------------------------------------------------------------------------

def test_verbose_map_notes_hard_truncation_is_visible_in_degradation_and_diagnostics(monkeypatch):
    transcript = make_transcript()
    max_chars = 400
    fake = FakeLLM(verbose_map_chars=500)
    monkeypatch.setattr(requests, "post", fake.post)
    events: list[dict] = []

    result = make_adapter(max_chars=max_chars, events=events).summarize(transcript)

    ranges = chunk_ranges(fake.calls, transcript)
    total_chunks = len(ranges)
    assert total_chunks >= 4
    assert_full_coverage(ranges, len(transcript))

    # Final fields are still the complete six-field SummaryResult produced by the model.
    assert result.provider == "Provider A model-a"
    for field in ("title", "overview", "core_points", "controversies", "action_suggestions", "playful_comment"):
        assert getattr(result, field), field

    compact_events = [event for event in events if event["stage"] == "summary_notes_compacted"]
    map_events = [event for event in compact_events if event["data"]["phase"] == "map"]
    assert {event["data"]["chunk_index"] for event in map_events} == set(range(total_chunks))
    for event in map_events:
        data = event["data"]
        assert data["truncated"] is True
        assert data["original_chars"] > data["compacted_chars"] > 0
        assert data["dropped_chars"] == data["original_chars"] - data["compacted_chars"]
        assert data["chunk_indexes"] == [data["chunk_index"]]
        assert data["error"]

    degradation = result.degradation
    assert degradation.degraded is True
    assert degradation.provider_fallback is False
    assert degradation.strategy == "hierarchical"
    assert degradation.truncated is True
    assert degradation.coverage.complete is False
    assert degradation.coverage.chunks_total == total_chunks
    assert degradation.coverage.chunks_used == total_chunks
    assert degradation.coverage.input_chars == len(transcript)
    assert degradation.coverage.covered_chars == 0
    assert degradation.coverage.covered_chars < degradation.coverage.input_chars
    codes = [reason.code for reason in degradation.reasons]
    assert "legacy_truncation" in codes
    assert "partial_input_coverage" in codes
    assert codes[0] == "input_exceeds_single_pass_budget"
    assert degradation.reasons[0].informational is True
    trunc_reason = [reason for reason in degradation.reasons if reason.code == "legacy_truncation"][0]
    assert "硬截断" in trunc_reason.message

    completed = [event for event in events if event["stage"] == "summary_hierarchical_completed"][-1]["data"]
    assert completed["coverage_complete"] is False
    assert completed["degraded"] is True
    assert completed["note_truncations"] == len(map_events)
    assert completed["covered_chars"] == 0
    truncated_event = [event for event in events if event["stage"] == "summary_input_truncated"][-1]["data"]
    assert truncated_event["note_truncations"] == len(map_events)
    assert truncated_event["degradation"]["truncated"] is True
    assert any(event["stage"] == "summary_degraded" for event in events)

    final_input = [call["user"][len(FINAL_PREFIX):] for call in fake.calls if call["system"] == FINAL_SYSTEM][0]
    assert len(final_input) <= max_chars
    assert "详" * 50 not in final_input, "truncated note tails do not reach reduce (hence the explicit degradation)"

    diagnostics = [build_diagnostic_event(e["stage"], e["message"], e["data"]) for e in events]
    chain = extract_failure_chain(diagnostics)
    chain_stages = [item["stage"] for item in chain]
    assert "summary_notes_compacted" in chain_stages
    assert "summary_input_truncated" in chain_stages
    assert "summary_degraded" in chain_stages
    compact_chain = [item for item in chain if item["stage"] == "summary_notes_compacted"]
    assert all(item["error"] for item in compact_chain)
    error_summary = build_error_summary(diagnostics)
    assert error_summary["has_issues"] is True
    assert any("中间要点笔记" in item for item in error_summary["items"])


def test_verbose_merge_notes_hard_truncation_is_visible_in_degradation_and_diagnostics(monkeypatch):
    """Map notes are short, but the merge provider returns verbose notes — the merge-stage cap must flag."""
    transcript = make_transcript(paragraphs=30, body_chars=130)
    max_chars = 200
    fake = FakeLLM(verbose_merge_chars=300)
    monkeypatch.setattr(requests, "post", fake.post)
    events: list[dict] = []

    result = make_adapter(max_chars=max_chars, events=events).summarize(transcript)

    ranges = chunk_ranges(fake.calls, transcript)
    total_chunks = len(ranges)
    assert total_chunks >= 20
    assert [call for call in fake.calls if call["system"] == MERGE_SYSTEM_PROMPT], "expected merge calls"

    compact_events = [event for event in events if event["stage"] == "summary_notes_compacted"]
    assert compact_events
    assert all(
        event["data"]["phase"] in {"reduce_merge", "reduce_merge_input"} for event in compact_events
    ), "no map-stage truncation expected"
    assert any(event["data"]["phase"] == "reduce_merge" for event in compact_events)
    for event in compact_events:
        data = event["data"]
        assert data["truncated"] is True
        assert data["original_chars"] > data["compacted_chars"] > 0
        assert data["dropped_chars"] == data["original_chars"] - data["compacted_chars"]
        assert data["level"] >= 1
        assert data["chunk_indexes"], "merge truncation must identify the contributing chunks"
        assert data["error"]
    covered_indexes = sorted({index for event in compact_events for index in event["data"]["chunk_indexes"]})
    assert covered_indexes == list(range(total_chunks))

    degradation = result.degradation
    assert result.provider == "Provider A model-a"
    assert degradation.strategy == "hierarchical"
    assert degradation.degraded is True
    assert degradation.provider_fallback is False
    assert degradation.truncated is True
    assert degradation.coverage.complete is False
    assert degradation.coverage.chunks_total == total_chunks
    assert degradation.coverage.chunks_used == total_chunks
    assert degradation.coverage.input_chars == len(transcript)
    assert degradation.coverage.covered_chars == 0
    codes = [reason.code for reason in degradation.reasons]
    assert "legacy_truncation" in codes
    assert "partial_input_coverage" in codes

    final_inputs = [call["user"][len(FINAL_PREFIX):] for call in fake.calls if call["system"] == FINAL_SYSTEM]
    assert len(final_inputs) == 1
    assert len(final_inputs[0]) <= max_chars
    # Only the explicitly-flagged truncated remainder can reach reduce; the full verbose merge note cannot.
    assert "详" * 300 not in final_inputs[0]
    assert sum(int(event["data"]["dropped_chars"]) for event in compact_events) > 0
    for value in merged_inputs(fake.calls):
        assert len(value) <= max_chars

    diagnostics = [build_diagnostic_event(e["stage"], e["message"], e["data"]) for e in events]
    chain_stages = [item["stage"] for item in extract_failure_chain(diagnostics)]
    assert "summary_notes_compacted" in chain_stages
    error_summary = build_error_summary(diagnostics)
    assert error_summary["has_issues"] is True
    assert any("中间要点笔记" in item for item in error_summary["items"])


def test_partial_map_failure_with_verbose_notes_reports_both_causes(monkeypatch):
    transcript = make_transcript()
    max_chars = 400
    fake = FakeLLM(fail_map_indexes=(2,), verbose_map_chars=500)
    monkeypatch.setattr(requests, "post", fake.post)
    events: list[dict] = []

    result = make_adapter(max_chars=max_chars, events=events).summarize(transcript)

    ranges = chunk_ranges(fake.calls, transcript)
    total_chunks = len(ranges)
    degradation = result.degradation
    assert degradation.degraded is True
    assert degradation.truncated is True
    assert degradation.coverage.complete is False
    assert degradation.coverage.chunks_total == total_chunks
    assert degradation.coverage.chunks_used == total_chunks - 1
    codes = [reason.code for reason in degradation.reasons]
    assert "summary_provider_partial" in codes
    assert "legacy_truncation" in codes
    assert codes.count("partial_input_coverage") == 1
    assert not any(reason.informational for reason in degradation.reasons if reason.code == "partial_input_coverage")
    completed = [event for event in events if event["stage"] == "summary_hierarchical_completed"][-1]["data"]
    assert completed["coverage_complete"] is False
    assert completed["note_truncations"] >= 1


def test_reused_adapter_resets_truncation_state_between_summaries(monkeypatch):
    adapter_max = 400
    transcript = make_transcript()
    fake = FakeLLM(verbose_map_chars=500)
    monkeypatch.setattr(requests, "post", fake.post)
    events: list[dict] = []
    adapter = make_adapter(max_chars=adapter_max, events=events)
    first = adapter.summarize(transcript)
    assert first.degradation.degraded is True

    short_ok = FakeLLM()
    monkeypatch.setattr(requests, "post", short_ok.post)
    events.clear()
    second = adapter.summarize("短逐字稿。")
    assert second.degradation.strategy == "single_pass"
    assert second.degradation.degraded is False
    assert second.degradation.truncated is False
    assert second.degradation.reasons == []

    monkeypatch.setattr(requests, "post", fake.post)
    events.clear()
    third = adapter.summarize(transcript)
    assert len([event for event in events if event["stage"] == "summary_notes_compacted"]) == first.degradation.coverage.chunks_total
    assert third.degradation.degraded is True


def test_summary_result_constructor_derives_degradation_from_provider():
    plain = SummaryResult(title="t", overview="o", core_points=["a"], controversies=["b"], action_suggestions=["c"], playful_comment="d", provider="ai-model")
    assert plain.degradation.strategy == "single_pass"
    assert plain.degradation.degraded is False
    assert plain.degradation.coverage.complete is True
    assert plain.to_payload()["degradation"]["provider_fallback"] is False

    fallback = SummaryResult(title="t", overview="o", core_points=["a"], controversies=["b"], action_suggestions=["c"], playful_comment="d", provider="rule-based fallback")
    assert fallback.degradation.strategy == "rule_based_fallback"
    assert fallback.degradation.degraded is True
    assert fallback.degradation.provider_fallback is True
    assert fallback.degradation.coverage.complete is True
    assert fallback.degradation.truncated is False

    explicit = SummaryResult(
        title="t",
        overview="o",
        core_points=["a"],
        controversies=["b"],
        action_suggestions=["c"],
        playful_comment="d",
        provider="ai-model",
        degradation={"degraded": False, "provider_fallback": False, "strategy": "hierarchical", "truncated": True, "coverage": {"complete": False}, "reasons": [{"code": "partial_input_coverage"}]},
    )
    assert isinstance(explicit.degradation, DegradationInfo)
    assert explicit.degradation.degraded is True  # invariant enforced: truncated implies degraded
    assert explicit.to_payload()["degradation"]["truncated"] is True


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
