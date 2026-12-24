from __future__ import annotations

import json
from dataclasses import replace
from pathlib import Path
from typing import Any, Callable

import pytest
import requests

from app.adapters.gateway import ChatGateway
from app.adapters.llm import (
    MAP_SYSTEM_PROMPT,
    MERGE_SYSTEM_PROMPT,
    LlmAdapter,
)
from app.model_config.budget import prompt_overhead_tokens
from app.model_config.resolve import ResolvedCandidate
from app.models.runtime import RuntimeOptions
from app.pipeline.calibration import calibrate_transcript
from app.pipeline.summarization import summarize_transcript
from app.subsystems.summary.models import (
    DEFAULT_SUMMARY_SYSTEM_PROMPT,
    DEFAULT_SUMMARY_USER_PROMPT,
    SummaryModelResolutionError,
    SummaryProviderConfig,
)
from app.subsystems.summary.resolver import (
    build_calibration_prompt_configs,
    build_summary_prompt_config,
    build_summary_provider_configs,
    resolve_summary_models,
)
from app.utils.text import split_text_for_llm


# --------------------------------------------------------------------------- catalog fixtures

OPENAI_BASE = "https://openai.example.test/v1"
ANTHROPIC_BASE = "https://anthropic.example.test/api/claude"


def _providers() -> list[dict[str, Any]]:
    return [
        {
            "id": "acme-openai",
            "name": "Acme OpenAI",
            "api": "openai_chat",
            "base_url": OPENAI_BASE,
            "api_key_env": "ACME_OPENAI_KEY",
            "compat": {
                "max_tokens_field": "max_tokens",
                "supports_reasoning_effort": True,
                "stream": True,
            },
            "models": [
                {
                    "id": "openai-small",
                    "name": "OpenAI Small",
                    "context_window": 8192,
                    "max_output_tokens": 2048,
                    "input_modalities": ["text"],
                    "reasoning": {
                        "default": "off",
                        "levels": {
                            "low": {"wire": {"reasoning_effort": "low"}},
                            "high": {"wire": {"reasoning_effort": "high"}},
                        },
                    },
                },
                {
                    "id": "openai-big",
                    "name": "OpenAI Big",
                    "context_window": 200000,
                    "max_output_tokens": 4096,
                    "input_modalities": ["text"],
                    "timeouts": {"request_seconds": 45},
                    "reasoning": {
                        "default": "off",
                        "levels": {"high": {"wire": {"reasoning_effort": "high"}}},
                    },
                },
                {
                    "id": "openai-completion-field",
                    "name": "OpenAI Completion Field",
                    "context_window": 65536,
                    "max_output_tokens": 3000,
                    "input_modalities": ["text"],
                    "compat": {"max_tokens_field": "max_completion_tokens"},
                },
                {
                    "id": "openai-image-only",
                    "name": "OpenAI Image Only",
                    "context_window": 8192,
                    "max_output_tokens": 1024,
                    "input_modalities": ["image"],
                },
                {
                    "id": "openai-tiny",
                    "name": "OpenAI Tiny",
                    "context_window": 512,
                    "max_output_tokens": 100,
                    "input_modalities": ["text"],
                },
            ],
        },
        {
            "id": "acme-anthropic",
            "name": "Acme Anthropic",
            "api": "anthropic_messages",
            "base_url": ANTHROPIC_BASE,
            "api_key_env": "ACME_ANTHROPIC_KEY",
            "compat": {"anthropic_version": "2023-06-01", "stream": True},
            "models": [
                {
                    "id": "claude",
                    "name": "Claude Text",
                    "context_window": 100000,
                    "max_output_tokens": 8192,
                    "input_modalities": ["text"],
                    "reasoning": {
                        "default": "off",
                        "levels": {
                            "off": {"wire": {"thinking": {"type": "disabled"}}},
                            "high": {
                                "wire": {"thinking": {"type": "enabled", "budget_tokens": 16384}},
                                "budget_tokens": 16384,
                            },
                            "max": {
                                "wire": {"thinking": {"type": "enabled", "budget_tokens": 16384}},
                                "budget_tokens": 16384,
                            },
                        },
                    },
                    "compat": {"anthropic_version": "2023-06-01", "stream": True},
                },
                {
                    "id": "claude-small",
                    "name": "Claude Small",
                    "context_window": 8192,
                    "max_output_tokens": 1024,
                    "input_modalities": ["text"],
                    "timeouts": {"request_seconds": 90},
                },
            ],
        },
        {
            "id": "acme-unprofiled",
            "name": "Acme Unprofiled",
            "api": "openai_chat",
            "base_url": "https://unprofiled.example.test/v1",
            "api_key_env": "ACME_LEGACY_KEY",
            "models": [{"id": "legacy-model", "name": "Legacy Model"}],
        },
    ]


def _write_catalog(tmp_path: Path, *, summary: dict | None = None, calibration: dict | None = None) -> Path:
    path = tmp_path / "catalog.json"
    doc = {
        "schema": "vivid-model-config/2",
        "revision": 1,
        "defaults": {},
        "selected": {"summary": summary, "calibration": calibration, "vision": None},
        "providers": _providers(),
    }
    path.write_text(json.dumps(doc, ensure_ascii=False), encoding="utf-8")
    return path


def _options(tmp_path: Path, **overrides: Any) -> RuntimeOptions:
    defaults: dict[str, Any] = dict(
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
        siliconflow_api_key=None,
        dashscope_api_key=None,
        siliconflow_base_url="http://localhost",
        dashscope_base_url="http://localhost",
        siliconflow_model=None,
        dashscope_model=None,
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
        vision_api_configs_path=tmp_path / "missing-api-configs.json",
        vision_prompts_path=tmp_path / "missing-vision-prompts.json",
        transcription_presets_path=tmp_path / "presets.json",
        summary_providers_path=tmp_path / "missing-summary-providers.json",
        summary_prompts_path=tmp_path / "missing-summary-prompts.json",
        keep_files=True,
    )
    defaults.update(overrides)
    return RuntimeOptions(**defaults)


@pytest.fixture(autouse=True)
def _isolate_env(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    for name in (
        "ACME_OPENAI_KEY",
        "ACME_ANTHROPIC_KEY",
        "ACME_LEGACY_KEY",
        "CNKI_API_KEY",
        "SILICONFLOW_API_KEY",
        "DASHSCOPE_API_KEY",
        "DSH_HOME",
    ):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setenv("ACME_OPENAI_KEY", "sk-openai-test-secret")
    monkeypatch.setenv("ACME_ANTHROPIC_KEY", "sk-anthropic-test-secret")
    monkeypatch.setenv("ACME_LEGACY_KEY", "sk-legacy-catalog-secret")
    monkeypatch.setenv("DSH_HOME", str(tmp_path / "dsh-home"))
    yield


# --------------------------------------------------------------------------- gateway/session fakes

SUMMARY_PAYLOAD = {
    "title": "标题",
    "overview": "概览",
    "core_points": ["观点1", "观点2", "观点3"],
    "controversies": ["争议1"],
    "action_suggestions": ["建议1", "建议2", "建议3"],
    "playful_comment": "俏皮点评",
}


def _summary_json(tag: str) -> str:
    payload = dict(SUMMARY_PAYLOAD)
    payload["title"] = f"标题-{tag}"
    payload["overview"] = f"概览-{tag}"
    return json.dumps(payload, ensure_ascii=False)


def _openai_sse(text: str) -> list[str]:
    lines: list[str] = []
    if text:
        lines.append("data: " + json.dumps({"choices": [{"delta": {"content": text}}]}, ensure_ascii=False))
    lines.append("data: [DONE]")
    return lines


def _anthropic_sse(text: str) -> list[str]:
    def frame(event: str, payload: dict) -> list[str]:
        return [f"event: {event}", "data: " + json.dumps(payload, ensure_ascii=False), ""]

    lines: list[str] = []

    def add(event: str, payload: dict) -> None:
        lines.extend(frame(event, payload))

    add("message_start", {"type": "message_start", "message": {"id": "msg_1", "content": [], "usage": {"input_tokens": 7}}})
    add("content_block_start", {"type": "content_block_start", "index": 0, "content_block": {"type": "text", "text": ""}})
    if text:
        add("content_block_delta", {"type": "content_block_delta", "index": 0, "delta": {"type": "text_delta", "text": text}})
    add("content_block_stop", {"type": "content_block_stop", "index": 0})
    add("message_delta", {"type": "message_delta", "delta": {"stop_reason": "end_turn"}, "usage": {"output_tokens": 5}})
    add("message_stop", {"type": "message_stop"})
    return lines


class FakeResponse:
    def __init__(
        self,
        *,
        lines: list[str] | None = None,
        payload: dict | None = None,
        status_code: int = 200,
    ) -> None:
        self.lines = list(lines or [])
        self.payload = payload
        self.status_code = status_code
        self.text = json.dumps(payload, ensure_ascii=False) if payload is not None else ""
        self.closed = False

    def iter_lines(self, decode_unicode: bool = False):
        del decode_unicode
        yield from self.lines

    def json(self) -> dict:
        return self.payload if self.payload is not None else {}

    def close(self) -> None:
        self.closed = True


class FakeSession:
    def __init__(
        self,
        responses: list[FakeResponse] | None = None,
        *,
        responder: Callable[[dict], FakeResponse] | None = None,
    ) -> None:
        self.responses = list(responses or [])
        self.responder = responder
        self.calls: list[dict] = []
        self.closed = False

    def post(self, url, **kwargs):
        call = {"url": url, **kwargs}
        self.calls.append(call)
        if self.responder is not None:
            return self.responder(call)
        if len(self.responses) > 1:
            return self.responses.pop(0)
        return self.responses[0]

    def close(self) -> None:
        self.closed = True


def _adapter_for(
    options: RuntimeOptions,
    *,
    role: str = "summary",
    session: FakeSession,
    system_prompt: str | None = None,
    user_prompt: str | None = None,
    events: list[dict] | None = None,
) -> LlmAdapter:
    prompt = build_summary_prompt_config(options)
    sys_prompt = prompt.system_prompt if system_prompt is None else system_prompt
    usr_prompt = prompt.user_prompt_template if user_prompt is None else user_prompt
    providers = build_summary_provider_configs(
        options, role=role, system_prompt=sys_prompt, prompt_template=usr_prompt
    )
    budgets = {p.provider_id: p.budget for p in providers if p.budget is not None}
    callback = None
    if events is not None:
        def callback(stage, message, data=None):
            events.append({"stage": stage, "message": message, "data": data})
    return LlmAdapter(
        providers=providers,
        llm_max_chars=options.llm_max_chars,
        summary_system_prompt=sys_prompt,
        summary_user_prompt=usr_prompt,
        event_callback=callback,
        budgets=budgets,
        chat_gateway=ChatGateway(session_factory=lambda: session),
    )


def _transcript(paragraphs: int = 12, body_chars: int = 130) -> str:
    parts = []
    for index in range(paragraphs):
        parts.append(f"第{index + 1:02d}段内容。" + ("这是一段用于验证长文预算与分块的连续内容。" * 12)[:body_chars])
    return "\n\n".join(parts)


def _default_overhead() -> int:
    return prompt_overhead_tokens(DEFAULT_SUMMARY_SYSTEM_PROMPT, DEFAULT_SUMMARY_USER_PROMPT)


# --------------------------------------------------------------------------- resolution / priority

def test_catalog_selection_resolves_candidates_and_plan_with_min_k_eff(tmp_path: Path):
    catalog = _write_catalog(
        tmp_path,
        summary={
            "model": "acme-openai/openai-small",
            "reasoning": "off",
            "fallbacks": [{"model": "acme-anthropic/claude", "reasoning": "high"}],
        },
    )
    options = _options(tmp_path, models_config_path=catalog, llm_max_chars=8000)

    candidates = resolve_summary_models(options)

    assert [c.model_ref for c in candidates] == ["acme-openai/openai-small", "acme-anthropic/claude"]
    assert all(isinstance(c, ResolvedCandidate) for c in candidates)
    main, fallback = candidates
    overhead = _default_overhead()

    # OpenAI declared off: R = O = 2048, I = C - R - S - P, timeout base 60.
    assert main.declared is True
    assert main.budget is not None and main.budget.mode == "declared"
    assert main.budget.role == "summary"
    assert main.budget.protocol == "openai_chat"
    assert main.budget.context_window == 8192
    assert main.budget.visible_output_tokens == 2048
    assert main.budget.thinking_budget_tokens == 0
    assert main.budget.request_max_tokens == 2048
    assert main.budget.safety_margin_tokens == 256
    assert main.budget.prompt_overhead_tokens == overhead
    expected_main_k = 8192 - 2048 - 256 - overhead
    assert main.budget.input_token_budget == expected_main_k
    assert main.budget.effective_char_budget == min(expected_main_k, 8000)
    assert main.budget.request_timeout_seconds == 60
    assert main.reasoning_level == "off"

    # Anthropic high: R = O + B = 8192 + 16384; non-off reasoning floor 600.
    assert fallback.budget is not None and fallback.budget.mode == "declared"
    assert fallback.budget.protocol == "anthropic_messages"
    assert fallback.budget.reasoning_level == "high"
    assert fallback.budget.visible_output_tokens == 8192
    assert fallback.budget.thinking_budget_tokens == 16384
    assert fallback.budget.request_max_tokens == 8192 + 16384
    assert fallback.budget.effective_char_budget == 8000
    assert fallback.budget.request_timeout_seconds == 600

    configs = build_summary_provider_configs(options)
    assert len(configs) == 2
    first, second = configs
    assert first.declared is True and first.resolved is not None and first.budget is first.resolved.budget
    assert first.resolved.model_ref == main.model_ref
    assert first.budget.to_dict() == main.budget.to_dict()
    assert first.provider_id == "acme-openai"
    assert first.provider_name == "Acme OpenAI"
    assert first.model == "openai-small"
    assert first.model_ref == "acme-openai/openai-small"
    assert first.protocol == "openai_chat"
    assert first.reasoning == "off"
    assert first.api_key == "sk-openai-test-secret"
    assert first.api_key_env == "ACME_OPENAI_KEY"
    assert second.declared is True and second.resolved is not None and second.budget is second.resolved.budget
    assert second.resolved.model_ref == fallback.model_ref
    assert second.budget.to_dict() == fallback.budget.to_dict()
    assert second.protocol == "anthropic_messages"
    assert second.reasoning == "high"
    assert second.api_key == "sk-anthropic-test-secret"

    # Calibration inherits the summary selection but computes its own role budget/timeout.
    calibration = resolve_summary_models(options, role="calibration")
    assert [c.model_ref for c in calibration] == [c.model_ref for c in candidates]
    assert all(c.budget.role == "calibration" for c in calibration)
    # reasoning override (summary_reasoning) applies to summary and to inherited calibration.
    with_high = replace(options, summary_reasoning="high")
    summary_high = resolve_summary_models(with_high)
    assert summary_high[0].reasoning_level == "high"
    assert summary_high[0].budget.request_max_tokens == 2048  # OpenAI ignores thinking budget
    assert summary_high[0].budget.request_timeout_seconds == 600
    assert summary_high[1].reasoning_level == "high"
    calibration_high = resolve_summary_models(with_high, role="calibration")
    assert calibration_high[0].reasoning_level == "high"


def test_runtime_model_ref_wins_over_catalog_selection_and_fails_explicitly(tmp_path: Path):
    catalog = _write_catalog(tmp_path, summary={"model": "acme-openai/openai-small", "reasoning": "off"})
    options = _options(
        tmp_path,
        models_config_path=catalog,
        summary_model_ref="acme-anthropic/claude",
        summary_reasoning="off",
        summary_provider_override=True,
        siliconflow_base_url="https://legacy.example.test/v1",
        siliconflow_model="legacy-model",
        siliconflow_api_key="sk-explicit-ref-key",
        llm_max_chars=0,
    )

    candidates = resolve_summary_models(options)

    assert [c.model_ref for c in candidates] == ["acme-anthropic/claude"]
    candidate = candidates[0]
    assert candidate.reasoning_level == "off"
    assert candidate.credential.value == "sk-explicit-ref-key"
    # llm_max_chars=0 means auto: the declared token budget alone decides K_eff (> 8000 here).
    assert candidate.budget.effective_char_budget == candidate.budget.input_token_budget
    assert candidate.budget.effective_char_budget > 8000
    assert candidate.budget.role == "summary"

    # Explicit calibration ref is independent from summary ref; calibration reasoning is separate.
    cal_options = replace(
        options,
        calibration_model_ref="acme-openai/openai-small",
        calibration_reasoning="off",
    )
    calibration = resolve_summary_models(cal_options, role="calibration")
    assert [c.model_ref for c in calibration] == ["acme-openai/openai-small"]
    assert calibration[0].budget.role == "calibration"

    # Invalid explicit ref is an explicit error, never a silent legacy fallback.
    with pytest.raises(SummaryModelResolutionError) as exc_info:
        resolve_summary_models(replace(options, summary_model_ref="acme-openai/does-not-exist"))
    assert exc_info.value.code == "unknown_model"
    assert "acme-openai/does-not-exist" in str(exc_info.value)

    with pytest.raises(SummaryModelResolutionError) as exc_info:
        resolve_summary_models(_options(tmp_path, summary_model_ref="acme-anthropic/claude"))
    assert exc_info.value.code == "model_config_not_configured"


def test_catalog_selection_beats_legacy_override_and_explicit_key_is_memory_only(tmp_path: Path):
    catalog = _write_catalog(tmp_path, summary={"model": "acme-openai/openai-small", "reasoning": "off"})
    options = _options(
        tmp_path,
        models_config_path=catalog,
        summary_provider_override=True,
        siliconflow_base_url="https://legacy.example.test/v1",
        siliconflow_model="legacy-model",
        siliconflow_api_key="sk-explicit-wrap",
    )

    candidates = resolve_summary_models(options)

    assert [c.model_ref for c in candidates] == ["acme-openai/openai-small"]
    assert candidates[0].warnings == ["legacy_override_ignored_catalog_selected"]
    assert candidates[0].credential.value == "sk-explicit-wrap"
    configs = build_summary_provider_configs(options)
    assert configs[0].base_url == OPENAI_BASE
    assert configs[0].model == "openai-small"
    assert configs[0].api_key == "sk-explicit-wrap"
    assert configs[0].resolved is not None
    assert configs[0].resolved.model_ref == "acme-openai/openai-small"
    assert configs[0].resolved.credential.value == "sk-explicit-wrap"


def test_legacy_override_matches_declared_catalog_model_for_strict_plan(tmp_path: Path):
    catalog = _write_catalog(tmp_path, summary=None, calibration=None)
    options = _options(
        tmp_path,
        models_config_path=catalog,
        summary_provider_override=True,
        siliconflow_base_url=ANTHROPIC_BASE + "/",  # trailing slash still matches
        siliconflow_model="claude",
        summary_provider_id="acme-anthropic",
        siliconflow_api_key="sk-legacy-override",
        summary_reasoning="high",
        llm_max_chars=8000,
    )

    candidates = resolve_summary_models(options)

    assert len(candidates) == 1
    candidate = candidates[0]
    assert candidate.model_ref == "acme-anthropic/claude"
    assert candidate.declared is True
    assert candidate.budget.mode == "declared"
    assert candidate.budget.role == "summary"
    assert candidate.reasoning_level == "high"
    assert candidate.budget.request_max_tokens == 8192 + 16384
    assert candidate.budget.request_timeout_seconds == 600
    assert candidate.credential.value == "sk-legacy-override"
    config = build_summary_provider_configs(options)[0]
    assert config.protocol == "anthropic_messages"
    assert config.declared is True and config.resolved is not None and config.budget is config.resolved.budget
    assert config.resolved.model_ref == "acme-anthropic/claude"
    assert config.budget.to_dict() == candidate.budget.to_dict()

    # Matched declared model + undeclared reasoning level -> explicit error (strict validation).
    with pytest.raises(SummaryModelResolutionError) as exc_info:
        resolve_summary_models(replace(options, summary_reasoning="medium"))
    assert exc_info.value.code == "reasoning_level_unsupported"

    # Legacy override not matching any declared catalog model stays unprofiled legacy.
    unmatched = replace(
        options,
        siliconflow_base_url="https://unknown.example.test/v1",
        siliconflow_model="other-model",
        siliconflow_api_key="sk-legacy-key",
        summary_reasoning=None,
    )
    assert resolve_summary_models(unmatched) == []
    legacy_config = build_summary_provider_configs(unmatched)[0]
    assert legacy_config.provider_id == "acme-anthropic"
    assert legacy_config.base_url == "https://unknown.example.test/v1"
    assert legacy_config.model == "other-model"
    assert legacy_config.api_key == "sk-legacy-key"
    assert legacy_config.resolved is None
    assert legacy_config.budget is None
    assert legacy_config.declared is False


def test_no_catalog_or_no_selection_keeps_legacy_provider_configs(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    options = _options(
        tmp_path,
        llm_max_chars=8000,
        siliconflow_api_key="sk-legacy-sf",
        siliconflow_base_url="https://legacy.example.test/v1",
        siliconflow_model="legacy-model",
        summary_provider_override=False,
    )
    no_catalog = build_summary_provider_configs(options)
    assert len(no_catalog) == 1
    legacy = no_catalog[0]
    assert legacy.provider_id == "siliconflow"
    assert legacy.model == "legacy-model"
    assert legacy.protocol == "openai_chat"
    assert legacy.api_key == "sk-legacy-sf"
    assert legacy.resolved is None and legacy.budget is None and legacy.declared is False

    # Catalog exists but no role selection -> identical legacy resolution.
    catalog = _write_catalog(tmp_path, summary=None, calibration=None)
    with_catalog = build_summary_provider_configs(replace(options, models_config_path=catalog))
    assert [(c.provider_id, c.model, c.api_key, c.resolved, c.budget, c.declared) for c in with_catalog] == [
        (c.provider_id, c.model, c.api_key, c.resolved, c.budget, c.declared) for c in no_catalog
    ]
    # Missing catalog file behaves like no catalog (legacy).
    missing = build_summary_provider_configs(replace(options, models_config_path=tmp_path / "missing-catalog.json"))
    assert [(c.provider_id, c.model, c.resolved) for c in missing] == [("siliconflow", "legacy-model", None)]

    # Legacy OpenAI request shape/fields are byte-identical to the baseline.
    captured: dict[str, Any] = {}

    class LegacyResponse:
        status_code = 200

        def raise_for_status(self):
            return None

        def json(self):
            return {"choices": [{"message": {"content": _summary_json("legacy")}}]}

        def close(self):
            return None

    def fake_post(url, **kwargs):
        captured["url"] = url
        captured["kwargs"] = kwargs
        return LegacyResponse()

    monkeypatch.setattr(requests, "post", fake_post)
    prompt = build_summary_prompt_config(options)
    adapter = LlmAdapter(
        providers=no_catalog,
        llm_max_chars=options.llm_max_chars,
        summary_system_prompt=prompt.system_prompt,
        summary_user_prompt=prompt.user_prompt_template,
    )
    assert adapter.max_chars == 8000
    result = adapter.summarize("短逐字稿。")
    assert result.title == "标题-legacy"
    assert result.provider == "SiliconFlow legacy-model"
    assert captured["url"] == "https://legacy.example.test/v1/chat/completions"
    assert set(captured["kwargs"]["json"]) == {"model", "messages", "temperature", "stream"}
    assert captured["kwargs"]["json"]["temperature"] == 0.2
    assert captured["kwargs"]["json"]["stream"] is True
    assert captured["kwargs"]["timeout"] == 60
    assert captured["kwargs"]["stream"] is True


def test_catalog_errors_and_missing_capability_level_context_are_explicit(tmp_path: Path):
    bad_json = tmp_path / "bad-catalog.json"
    bad_json.write_text("{not valid json", encoding="utf-8")
    with pytest.raises(SummaryModelResolutionError) as exc_info:
        resolve_summary_models(_options(tmp_path, models_config_path=bad_json))
    assert exc_info.value.code == "model_config_parse_error"
    assert "Models catalog could not be loaded" in str(exc_info.value)

    wrong_schema = tmp_path / "wrong-schema.json"
    wrong_schema.write_text(json.dumps({"schema": "other/9"}), encoding="utf-8")
    with pytest.raises(SummaryModelResolutionError) as exc_info:
        resolve_summary_models(_options(tmp_path, models_config_path=wrong_schema))
    assert exc_info.value.code == "model_config_unsupported_schema"

    unknown = _write_catalog(tmp_path, summary={"model": "acme-openai/ghost", "reasoning": "off"})
    with pytest.raises(SummaryModelResolutionError) as exc_info:
        resolve_summary_models(_options(tmp_path, models_config_path=unknown))
    assert exc_info.value.code == "unknown_model"
    assert exc_info.value.details["role"] == "summary"

    image_only = _write_catalog(tmp_path, summary={"model": "acme-openai/openai-image-only", "reasoning": "off"})
    with pytest.raises(SummaryModelResolutionError) as exc_info:
        resolve_summary_models(_options(tmp_path, models_config_path=image_only))
    assert exc_info.value.code == "capability_unsupported"
    assert "text" in str(exc_info.value)

    level = _write_catalog(tmp_path, summary={"model": "acme-openai/openai-small", "reasoning": "high"})
    with pytest.raises(SummaryModelResolutionError) as exc_info:
        resolve_summary_models(_options(tmp_path, models_config_path=level, summary_reasoning="medium"))
    assert exc_info.value.code == "reasoning_level_unsupported"
    assert any("available_levels" in item for item in exc_info.value.details.get("errors", []))

    tiny = _write_catalog(tmp_path, summary={"model": "acme-openai/openai-tiny", "reasoning": "off"})
    with pytest.raises(SummaryModelResolutionError) as exc_info:
        resolve_summary_models(_options(tmp_path, models_config_path=tiny))
    assert exc_info.value.code == "context_budget_exhausted"
    errors = exc_info.value.details["errors"]
    assert errors and errors[0]["details"]["context_window"] == 512
    assert errors[0]["details"]["input_token_budget"] < errors[0]["details"]["min_input_tokens"]


# --------------------------------------------------------------------------- declared request shapes

def test_declared_openai_summary_uses_gateway_plan_temperature_and_wire(tmp_path: Path):
    catalog = _write_catalog(tmp_path, summary={"model": "acme-openai/openai-small", "reasoning": "high"})
    options = _options(tmp_path, models_config_path=catalog, llm_max_chars=8000)
    prompt = build_summary_prompt_config(options)
    overhead = prompt_overhead_tokens(prompt.system_prompt, prompt.user_prompt_template)
    expected_k = min(8192 - 2048 - 256 - overhead, 8000)

    session = FakeSession([FakeResponse(lines=_openai_sse(_summary_json("openai-high")))])
    events: list[dict] = []
    adapter = _adapter_for(options, session=session, events=events)
    assert adapter.max_chars == expected_k
    assert adapter._map_note_cap_limit() == min(4096, (expected_k - 2) // 2 - 10)

    transcript = "短逐字稿。只有一句话。"
    result = adapter.summarize(transcript)

    assert result.provider == "Acme OpenAI openai-small"
    assert result.title == "标题-openai-high"
    assert result.overview == "概览-openai-high"
    assert result.degradation.strategy == "single_pass"
    assert result.degradation.degraded is False
    assert result.degradation.coverage.input_chars == len(transcript)
    assert len(session.calls) == 1
    call = session.calls[0]
    assert call["url"] == OPENAI_BASE + "/chat/completions"
    payload = call["json"]
    assert payload["model"] == "openai-small"
    assert payload["messages"][0] == {"role": "system", "content": prompt.system_prompt}
    assert payload["messages"][1] == {
        "role": "user",
        "content": prompt.user_prompt_template.replace("{transcript}", transcript),
    }
    assert payload["temperature"] == 0.2
    assert payload["stream"] is True
    assert payload["max_tokens"] == 2048
    assert payload["reasoning_effort"] == "high"
    assert "thinking" not in payload
    assert call["headers"]["Authorization"] == "Bearer sk-openai-test-secret"
    assert call["timeout"] == 600
    assert call["stream"] is True
    assert session.closed is True
    assert events == []
    assert not any(event["stage"] == "summary_provider_failed" for event in events)

    # compat.max_tokens_field is honoured for declared OpenAI models; off sends no wire fields.
    completion_catalog = _write_catalog(
        tmp_path, summary={"model": "acme-openai/openai-completion-field", "reasoning": "off"}
    )
    completion_options = _options(tmp_path, models_config_path=completion_catalog, llm_max_chars=8000)
    completion_session = FakeSession([FakeResponse(lines=_openai_sse(_summary_json("completion")))])
    completion_adapter = _adapter_for(completion_options, session=completion_session)
    completion_result = completion_adapter.summarize("短逐字稿。")
    assert completion_result.title == "标题-completion"
    payload = completion_session.calls[0]["json"]
    assert payload["max_completion_tokens"] == 3000
    assert "max_tokens" not in payload
    assert "reasoning_effort" not in payload
    assert completion_session.calls[0]["timeout"] == 60
    assert payload["temperature"] == 0.2


def test_declared_anthropic_summary_high_and_off_reasoning_via_gateway(tmp_path: Path):
    catalog = _write_catalog(tmp_path, summary={"model": "acme-anthropic/claude", "reasoning": "high"})
    options = _options(tmp_path, models_config_path=catalog, llm_max_chars=8000)
    prompt = build_summary_prompt_config(options)

    session = FakeSession([FakeResponse(lines=_anthropic_sse(_summary_json("anthropic-high")))])
    adapter = _adapter_for(options, session=session)
    assert adapter.max_chars == 8000

    transcript = "短逐字稿。"
    result = adapter.summarize(transcript)

    assert result.provider == "Acme Anthropic claude"
    assert result.title == "标题-anthropic-high"
    assert result.degradation.degraded is False
    assert len(session.calls) == 1
    call = session.calls[0]
    assert call["url"] == ANTHROPIC_BASE + "/v1/messages"
    headers = call["headers"]
    assert headers["x-api-key"] == "sk-anthropic-test-secret"
    assert headers["anthropic-version"] == "2023-06-01"
    assert headers["Content-Type"] == "application/json"
    assert "Authorization" not in headers
    payload = call["json"]
    assert payload["model"] == "claude"
    assert payload["max_tokens"] == 8192 + 16384
    assert payload["thinking"] == {"type": "enabled", "budget_tokens": 16384}
    assert payload["stream"] is True
    assert payload["system"] == prompt.system_prompt
    assert payload["messages"] == [
        {"role": "user", "content": [{"type": "text", "text": prompt.user_prompt_template.replace("{transcript}", transcript)}]}
    ]
    assert "temperature" not in payload  # extended thinking only accepts the default temperature
    assert call["timeout"] == 600
    assert call["stream"] is True

    # off: temperature is sent, thinking disabled, baseline timeout, R = O only.
    off_options = replace(options, summary_reasoning="off")
    off_session = FakeSession([FakeResponse(lines=_anthropic_sse(_summary_json("anthropic-off")))])
    off_adapter = _adapter_for(off_options, session=off_session)
    off_result = off_adapter.summarize(transcript)
    assert off_result.title == "标题-anthropic-off"
    off_call = off_session.calls[0]
    off_payload = off_call["json"]
    assert off_payload["max_tokens"] == 8192
    assert off_payload["thinking"] == {"type": "disabled"}
    assert off_payload["temperature"] == 0.2
    assert off_call["timeout"] == 60


# --------------------------------------------------------------------------- long-form budgets / failover

def test_declared_long_summary_uses_min_k_eff_and_each_attempt_own_plan(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    catalog = _write_catalog(
        tmp_path,
        summary={
            "model": "acme-openai/openai-big",
            "reasoning": "off",
            "fallbacks": [{"model": "acme-anthropic/claude-small", "reasoning": "off"}],
        },
    )
    options = _options(tmp_path, models_config_path=catalog, llm_max_chars=8000)
    candidates = resolve_summary_models(options, role="summary")
    big_plan = candidates[0].budget
    small_plan = candidates[1].budget
    overhead = _default_overhead()
    assert big_plan.effective_char_budget == 8000
    assert big_plan.request_max_tokens == 4096
    assert big_plan.request_timeout_seconds == 45
    assert small_plan.effective_char_budget == 8192 - 1024 - 256 - overhead
    assert small_plan.request_max_tokens == 1024
    assert small_plan.request_timeout_seconds == 90
    expected_k_eff = min(big_plan.effective_char_budget, small_plan.effective_char_budget)
    assert expected_k_eff == small_plan.effective_char_budget

    transcript = _transcript(paragraphs=40, body_chars=250)
    assert len(transcript) > expected_k_eff * 1.5

    def responder(call: dict) -> FakeResponse:
        if "openai.example.test" in call["url"]:
            return FakeResponse(status_code=500, payload={"error": {"message": "primary outage"}})
        system = call["json"].get("system") or ""
        if system == MAP_SYSTEM_PROMPT:
            return FakeResponse(lines=_anthropic_sse("claude map note"))
        if system == MERGE_SYSTEM_PROMPT:
            return FakeResponse(lines=_anthropic_sse("claude merged note"))
        return FakeResponse(lines=_anthropic_sse(_summary_json("failover")))

    session = FakeSession(responder=responder)
    monkeypatch.setattr("app.adapters.llm.ChatGateway", lambda: ChatGateway(session_factory=lambda: session))
    events: list[dict] = []
    result = summarize_transcript(
        options,
        transcript,
        event_callback=lambda stage, message, data=None: events.append({"stage": stage, "message": message, "data": data}),
    )

    started = [event for event in events if event["stage"] == "summary_hierarchical_started"]
    assert started and started[0]["data"]["llm_max_chars"] == expected_k_eff
    assert started[0]["data"]["chunks_total"] == len(split_text_for_llm(transcript, expected_k_eff))
    assert result.provider == "Acme Anthropic claude-small"
    assert result.title == "标题-failover"
    degradation = result.degradation
    assert degradation.strategy == "hierarchical"
    assert degradation.degraded is False
    assert degradation.truncated is False
    assert degradation.coverage.complete is True
    assert degradation.coverage.chunks_total == len(split_text_for_llm(transcript, expected_k_eff))
    assert degradation.coverage.chunks_used == degradation.coverage.chunks_total
    assert degradation.coverage.covered_chars == len(transcript)

    primary_calls = [c for c in session.calls if "openai.example.test" in c["url"]]
    fallback_calls = [c for c in session.calls if "anthropic.example.test" in c["url"]]
    assert primary_calls and fallback_calls
    # Each attempt uses its own plan's max_tokens and timeout (not the other candidate's).
    assert all(c["json"]["max_tokens"] == 4096 for c in primary_calls)
    assert all(c["timeout"] == 45 for c in primary_calls)
    assert all("reasoning_effort" not in c["json"] for c in primary_calls)
    assert all(c["json"]["max_tokens"] == 1024 for c in fallback_calls)
    assert all(c["timeout"] == 90 for c in fallback_calls)
    assert all(c["json"]["thinking"] == {"type": "disabled"} for c in fallback_calls)
    assert all(c["json"]["temperature"] == 0.2 for c in primary_calls)
    assert all(c["json"]["temperature"] == 0.2 for c in fallback_calls)

    # Chunk inputs respect the smallest declared K_eff and the fallback receives the full text.
    map_fallback_calls = [
        c for c in fallback_calls if (c["json"].get("system") or "") == MAP_SYSTEM_PROMPT
    ]
    assert len(map_fallback_calls) == degradation.coverage.chunks_total
    spans = []
    for call in map_fallback_calls:
        import re

        match = re.search(r"对应原文字符区间 \[(\d+), (\d+)\)", call["json"]["messages"][0]["content"][0]["text"])
        assert match
        start, end = int(match.group(1)), int(match.group(2))
        spans.append((start, end))
        assert end - start <= expected_k_eff
    spans.sort()
    assert spans[0][0] == 0 and spans[-1][1] == len(transcript)
    for (_, end_a), (start_b, _) in zip(spans, spans[1:]):
        assert start_b == end_a

    # Primary failures are explicit failover records with unified error vocabulary/metadata.
    failed = [event for event in events if event["stage"] == "summary_provider_failed"]
    assert failed
    data = failed[0]["data"]
    assert data["provider_id"] == "acme-openai"
    assert data["error_type"] == "http_error"
    assert data["http_status"] == 500
    assert data["retryable"] is True
    assert data["protocol"] == "openai_chat"
    assert data["model_ref"] == "acme-openai/openai-big"
    assert "sk-openai-test-secret" not in json.dumps(events, ensure_ascii=False)


def test_declared_note_cap_uses_planner_rule_not_legacy_800(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    catalog = _write_catalog(tmp_path, summary={"model": "acme-openai/openai-big", "reasoning": "off"})
    options = _options(tmp_path, models_config_path=catalog, llm_max_chars=8000)
    transcript = _transcript(paragraphs=40, body_chars=250)
    expected_k = 8000
    assert len(transcript) > expected_k
    verbose_note = "NOTE-" + ("详" * 3000)

    def responder(call: dict) -> FakeResponse:
        payload = call["json"]
        system = payload["messages"][0]["content"]
        if system == MAP_SYSTEM_PROMPT:
            return FakeResponse(lines=_openai_sse(verbose_note))
        if system == MERGE_SYSTEM_PROMPT:
            return FakeResponse(lines=_openai_sse("MERGED"))
        return FakeResponse(lines=_openai_sse(_summary_json("declared-notes")))

    session = FakeSession(responder=responder)
    events: list[dict] = []
    adapter = _adapter_for(options, session=session, events=events)
    assert adapter.max_chars == expected_k
    # Declared rule: max(1, min(4096, (K_eff - 2)//2 - 10)) > legacy 800 cap.
    assert adapter._map_note_cap_limit() == min(4096, (expected_k - 2) // 2 - 10)
    assert adapter._map_note_cap_limit() > 800

    result = adapter.summarize(transcript)

    assert result.provider == "Acme OpenAI openai-big"
    assert result.title == "标题-declared-notes"
    assert result.degradation.degraded is False
    assert result.degradation.truncated is False
    assert result.degradation.coverage.complete is True
    final_calls = [c for c in session.calls if c["json"]["messages"][0]["content"] not in (MAP_SYSTEM_PROMPT, MERGE_SYSTEM_PROMPT)]
    assert len(final_calls) == 1
    final_prompt = final_calls[0]["json"]["messages"][1]["content"]
    assert len(final_prompt) <= expected_k
    assert verbose_note in final_prompt  # 3007-char note preserved intact under declared cap 3989
    assert not any(event["stage"] == "summary_notes_compacted" for event in events)
    assert not any(event["stage"] == "summary_degraded" for event in events)


def test_declared_llm_max_chars_zero_auto_for_summary_and_calibration(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    catalog = _write_catalog(tmp_path, summary={"model": "acme-anthropic/claude", "reasoning": "off"})
    base_options = _options(tmp_path, models_config_path=catalog, llm_max_chars=0)
    candidates = resolve_summary_models(base_options, role="summary")
    plan = candidates[0].budget
    overhead = _default_overhead()
    assert plan.effective_char_budget == 100000 - 8192 - 256 - overhead
    assert plan.effective_char_budget > 8000

    transcript = _transcript(paragraphs=60, body_chars=250)
    assert 8000 < len(transcript) < plan.effective_char_budget

    # Summary auto: short relative to K_eff -> a single declared gateway call (no chunking).
    auto_session = FakeSession([FakeResponse(lines=_anthropic_sse(_summary_json("auto")))])
    auto_adapter = _adapter_for(base_options, session=auto_session)
    assert auto_adapter.max_chars == plan.effective_char_budget
    auto_result = auto_adapter.summarize(transcript)
    assert auto_result.title == "标题-auto"
    assert auto_result.degradation.strategy == "single_pass"
    assert auto_result.degradation.coverage.complete is True
    assert len(auto_session.calls) == 1
    assert auto_session.calls[0]["json"]["max_tokens"] == 8192
    assert auto_session.calls[0]["timeout"] == 60

    # With llm_max_chars=8000 the same transcript must be chunked at 8000.
    fixed_options = replace(base_options, llm_max_chars=8000)

    def fixed_responder(call: dict) -> FakeResponse:
        system = call["json"].get("system") or ""
        if system == MAP_SYSTEM_PROMPT:
            return FakeResponse(lines=_anthropic_sse("短要点"))
        if system == MERGE_SYSTEM_PROMPT:
            return FakeResponse(lines=_anthropic_sse("合并要点"))
        return FakeResponse(lines=_anthropic_sse(_summary_json("fixed")))

    fixed_session = FakeSession(responder=fixed_responder)
    fixed_adapter = _adapter_for(fixed_options, session=fixed_session)
    assert fixed_adapter.max_chars == 8000
    fixed_result = fixed_adapter.summarize(transcript)
    assert fixed_result.degradation.strategy == "hierarchical"
    assert fixed_result.degradation.degraded is False
    assert fixed_result.degradation.coverage.chunks_total == len(split_text_for_llm(transcript, 8000))


def _calibration_session(openai: bool, *, fail_first: bool = False) -> FakeSession:
    counters = {"zh": 0, "en": 0}

    def responder(call: dict) -> FakeResponse:
        payload = call["json"]
        if openai:
            system = payload["messages"][0]["content"]
        else:
            system = payload.get("system") or ""
        # Prompts are distinguishable by their language markers in the fixtures below.
        language = "en" if "English" in system else "zh"
        counters[language] += 1
        text = f"<{language.upper()}{counters[language]}>"
        if openai:
            return FakeResponse(lines=_openai_sse(text))
        return FakeResponse(lines=_anthropic_sse(text))

    return FakeSession(responder=responder)


def test_declared_calibration_chunked_both_protocols_uses_plan_and_shared_max_chars(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    transcript = _transcript(paragraphs=20, body_chars=180)
    max_chars = 1200
    expected_chunks = split_text_for_llm(transcript, max_chars)
    assert len(expected_chunks) >= 4

    cases = [
        ("acme-openai/openai-small", "off", 2048, 360, True),
        ("acme-anthropic/claude", "high", 8192 + 16384, 600, False),
    ]
    for ref, reasoning, expected_max_tokens, expected_timeout, expect_temperature in cases:
        catalog = _write_catalog(tmp_path, summary={"model": ref, "reasoning": reasoning})
        options = _options(tmp_path, models_config_path=catalog, llm_max_chars=max_chars)
        is_openai = ref.startswith("acme-openai/")
        session = _calibration_session(is_openai)
        monkeypatch.setattr("app.adapters.llm.ChatGateway", lambda: ChatGateway(session_factory=lambda: session))
        events: list[dict] = []
        result = calibrate_transcript(
            options,
            transcript,
            event_callback=lambda stage, message, data=None: events.append({"stage": stage, "message": message, "data": data}),
        )

        started = [event for event in events if event["stage"] == "calibration_hierarchical_started"]
        assert started and started[0]["data"]["llm_max_chars"] == max_chars
        assert started[0]["data"]["chunks_total"] == len(expected_chunks)
        assert len(session.calls) == 2 * len(expected_chunks)
        assert result.provider == ("Acme OpenAI" if is_openai else "Acme Anthropic")
        expected_cn = "\n\n".join(f"<ZH{index}>" for index in range(1, len(expected_chunks) + 1))
        expected_en = "\n\n".join(f"<EN{index}>" for index in range(1, len(expected_chunks) + 1))
        assert result.cn_text == expected_cn
        assert result.en_text == expected_en
        degradation = result.degradation
        assert degradation.strategy == "hierarchical"
        assert degradation.degraded is False
        assert degradation.truncated is False
        assert degradation.coverage.complete is True
        assert degradation.coverage.chunks_total == 2 * len(expected_chunks)
        assert degradation.coverage.chunks_used == 2 * len(expected_chunks)
        assert degradation.coverage.input_chars == len(transcript)
        assert degradation.coverage.covered_chars == len(transcript)
        assert not any(event["stage"] in {"calibration_failed", "calibration_fallback_used"} for event in events)

        for call in session.calls:
            payload = call["json"]
            assert payload["max_tokens"] == expected_max_tokens
            assert call["timeout"] == expected_timeout
            assert call["stream"] is True
            if is_openai:
                assert payload["temperature"] == 0.4
                assert payload["stream"] is True
                user_text = payload["messages"][1]["content"]
            else:
                assert payload["thinking"] == {"type": "enabled", "budget_tokens": 16384}
                assert "temperature" not in payload
                user_text = payload["messages"][0]["content"][0]["text"]
            # Each chunk body is bounded by the shared declared K_eff (llm_max_chars=1200 here).
            assert len(user_text) <= max_chars + 400  # includes prompt instructions, transcript part checked below
        if is_openai:
            cn_prompt, en_prompt = build_calibration_prompt_configs(options)
            for call in session.calls:
                payload = call["json"]
                user_text = payload["messages"][1]["content"]
                system = payload["messages"][0]["content"]
                template = en_prompt.user_prompt_template if system == en_prompt.system_prompt else cn_prompt.user_prompt_template
                prefix = template.split("{transcript}")[0]
                suffix = template.split("{transcript}")[1]
                body = user_text[len(prefix): len(user_text) - len(suffix) if suffix else None]
                assert len(body) <= max_chars
                assert any(body == chunk.text for chunk in expected_chunks)

    # Auto (llm_max_chars=0): large declared context makes a >8000-char transcript single-pass.
    big_transcript = _transcript(paragraphs=60, body_chars=250)
    assert len(big_transcript) > 8000
    catalog = _write_catalog(tmp_path, summary={"model": "acme-anthropic/claude", "reasoning": "off"})
    auto_options = _options(tmp_path, models_config_path=catalog, llm_max_chars=0)
    auto_session = _calibration_session(openai=False)
    monkeypatch.setattr("app.adapters.llm.ChatGateway", lambda: ChatGateway(session_factory=lambda: auto_session))
    auto_events: list[dict] = []
    auto_result = calibrate_transcript(
        auto_options,
        big_transcript,
        event_callback=lambda stage, message, data=None: auto_events.append({"stage": stage, "message": message, "data": data}),
    )
    assert len(auto_session.calls) == 2
    assert auto_result.degradation.strategy == "single_pass"
    assert auto_result.degradation.coverage.complete is True
    assert not any(event["stage"] == "calibration_hierarchical_started" for event in auto_events)
    for call in auto_session.calls:
        assert call["json"]["max_tokens"] == 8192
        assert call["timeout"] == 360


# --------------------------------------------------------------------------- gateway failures / fallback

def test_declared_gateway_failures_are_classified_sanitized_and_fallback(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    catalog = _write_catalog(tmp_path, summary={"model": "acme-openai/openai-small", "reasoning": "off"})
    options = _options(tmp_path, models_config_path=catalog, llm_max_chars=8000)

    # 1) Missing credential: resolution succeeds with a warning, no network call, config error recorded.
    monkeypatch.delenv("ACME_OPENAI_KEY", raising=False)
    no_key_candidates = resolve_summary_models(options)
    assert no_key_candidates and "credential_missing" in no_key_candidates[0].warnings
    session = FakeSession([])
    events: list[dict] = []
    adapter = _adapter_for(options, session=session, events=events)
    result = adapter.summarize("短逐字稿。")
    assert session.calls == []
    assert result.provider == "rule-based fallback"
    assert result.degradation.provider_fallback is True
    fallback = [event for event in events if event["stage"] == "summary_fallback_used"][0]["data"]
    attempt = fallback["provider_attempts"][0]
    assert attempt["error_type"] == "configuration_error"
    assert attempt["retryable"] is False
    assert attempt["protocol"] == "openai_chat"
    assert attempt["model_ref"] == "acme-openai/openai-small"
    assert "ACME_OPENAI_KEY" in attempt["message"]

    # 2) HTTP 429 with the secret echoed in the error body: mapped + redacted + fallback.
    monkeypatch.setenv("ACME_OPENAI_KEY", "sk-openai-test-secret")
    fail_session = FakeSession(
        [FakeResponse(status_code=429, payload={"error": {"message": "rate limited for sk-openai-test-secret"}})]
    )
    fail_events: list[dict] = []
    fail_adapter = _adapter_for(options, session=fail_session, events=fail_events)
    failed_result = fail_adapter.summarize("短逐字稿。")
    assert failed_result.provider == "rule-based fallback"
    assert failed_result.degradation.provider_fallback is True
    failed_payload = [event for event in fail_events if event["stage"] == "summary_fallback_used"][0]["data"]
    failed_attempt = failed_payload["provider_attempts"][0]
    assert failed_attempt["error_type"] == "http_error"
    assert failed_attempt["http_status"] == 429
    assert failed_attempt["retryable"] is True
    assert failed_attempt["subtype"] == "rate_limited"
    assert "sk-openai-test-secret" not in json.dumps(fail_events, ensure_ascii=False)
    assert "***" in failed_attempt["message"]
    assert failed_attempt["protocol"] == "openai_chat"

    # 3) Empty gateway response: unified empty_response code -> provider fallback with visible event.
    empty_session = FakeSession([FakeResponse(lines=_openai_sse(""))])
    empty_events: list[dict] = []
    empty_adapter = _adapter_for(options, session=empty_session, events=empty_events)
    empty_result = empty_adapter.summarize("短逐字稿。")
    assert empty_result.provider == "rule-based fallback"
    empty_payload = [event for event in empty_events if event["stage"] == "summary_fallback_used"][0]["data"]
    assert empty_payload["provider_attempts"][0]["error_type"] == "empty_response"
    assert empty_payload["provider_attempts"][0]["retryable"] is True
    assert [reason.code for reason in empty_result.degradation.reasons] == ["summary_provider_failed"]


def test_calibration_explicit_selection_does_not_inherit_summary_reasoning(tmp_path: Path):
    catalog = _write_catalog(
        tmp_path,
        summary={"model": "acme-openai/openai-small", "reasoning": "off"},
        calibration={"model": "acme-anthropic/claude", "reasoning": "off"},
    )
    options = _options(tmp_path, models_config_path=catalog, summary_reasoning="high")
    summary = resolve_summary_models(options, role="summary")
    calibration = resolve_summary_models(options, role="calibration")
    assert summary[0].reasoning_level == "high"
    assert [c.model_ref for c in calibration] == ["acme-anthropic/claude"]
    assert calibration[0].reasoning_level == "off"
    assert calibration[0].budget.request_max_tokens == 8192
    assert calibration[0].budget.request_timeout_seconds == 360
    # Explicit calibration_reasoning override still applies to the explicit selection.
    overridden = resolve_summary_models(replace(options, calibration_reasoning="high"), role="calibration")
    assert overridden[0].reasoning_level == "high"
    assert overridden[0].budget.request_max_tokens == 8192 + 16384
    assert overridden[0].budget.request_timeout_seconds == 600


def test_catalog_unprofiled_selection_keeps_legacy_request_path(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    catalog = _write_catalog(tmp_path, summary={"model": "acme-unprofiled/legacy-model"})
    options = _options(tmp_path, models_config_path=catalog, llm_max_chars=8000)
    candidates = resolve_summary_models(options)
    assert len(candidates) == 1
    assert candidates[0].declared is False
    assert candidates[0].budget.mode == "legacy"
    assert candidates[0].budget.effective_char_budget == 8000

    captured: dict[str, Any] = {}

    class LegacyResponse:
        status_code = 200

        def raise_for_status(self):
            return None

        def json(self):
            return {"choices": [{"message": {"content": _summary_json("unprofiled")}}]}

        def close(self):
            return None

    def fake_post(url, **kwargs):
        captured["url"] = url
        captured["kwargs"] = kwargs
        return LegacyResponse()

    monkeypatch.setattr(requests, "post", fake_post)
    prompt = build_summary_prompt_config(options)
    providers = build_summary_provider_configs(options)
    assert len(providers) == 1
    assert providers[0].resolved is candidates[0] or providers[0].resolved.model_ref == "acme-unprofiled/legacy-model"
    assert providers[0].declared is False
    assert providers[0].budget.mode == "legacy"
    adapter = LlmAdapter(
        providers=providers,
        llm_max_chars=options.llm_max_chars,
        summary_system_prompt=prompt.system_prompt,
        summary_user_prompt=prompt.user_prompt_template,
        budgets={providers[0].provider_id: providers[0].budget},
    )
    assert adapter.max_chars == 8000
    result = adapter.summarize("短逐字稿。")
    assert result.provider == "Acme Unprofiled legacy-model"
    assert result.title == "标题-unprofiled"
    assert captured["url"] == "https://unprofiled.example.test/v1/chat/completions"
    # Unprofiled catalog models keep the exact legacy request shape (no max_tokens/wire fields).
    assert set(captured["kwargs"]["json"]) == {"model", "messages", "temperature", "stream"}
    assert captured["kwargs"]["json"]["temperature"] == 0.2
    assert captured["kwargs"]["timeout"] == 60


def test_adapter_budgets_mapping_alone_routes_through_gateway_with_per_provider_plan(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    catalog = _write_catalog(
        tmp_path,
        summary={
            "model": "acme-openai/openai-small",
            "reasoning": "off",
            "fallbacks": [{"model": "acme-anthropic/claude-small", "reasoning": "off"}],
        },
    )
    options = _options(tmp_path, models_config_path=catalog, llm_max_chars=8000)
    candidates = resolve_summary_models(options)
    plan_a = candidates[0].budget
    plan_b = candidates[1].budget
    providers = [
        SummaryProviderConfig(
            provider_id="legacy-a",
            provider_name="Legacy A",
            base_url="https://a.example.test/v1",
            model="model-a",
            api_key="sk-a-secret",
            protocol="openai_chat",
        ),
        SummaryProviderConfig(
            provider_id="legacy-b",
            provider_name="Legacy B",
            base_url="https://b.example.test/api/claude",
            model="model-b",
            api_key="sk-b-secret",
            protocol="anthropic_messages",
            reasoning="off",
        ),
    ]

    def responder(call: dict) -> FakeResponse:
        if "a.example.test" in call["url"]:
            return FakeResponse(status_code=503, payload={"error": {"message": "a unavailable"}})
        return FakeResponse(lines=_anthropic_sse(_summary_json("budgets-only")))

    session = FakeSession(responder=responder)
    events: list[dict] = []
    adapter = LlmAdapter(
        providers=providers,
        llm_max_chars=0,  # declared plans present -> K_eff comes from the plans, not llm_max_chars
        summary_system_prompt="sys",
        summary_user_prompt="总结：\n{transcript}",
        event_callback=lambda stage, message, data=None: events.append({"stage": stage, "message": message, "data": data}),
        budgets={"legacy-a": plan_a, "legacy-b": plan_b},
        chat_gateway=ChatGateway(session_factory=lambda: session),
    )

    assert adapter.max_chars == min(plan_a.effective_char_budget, plan_b.effective_char_budget)
    result = adapter.summarize("短逐字稿。")

    assert result.provider == "Legacy B model-b"
    assert result.title == "标题-budgets-only"
    assert len(session.calls) == 2
    first, second = session.calls
    assert first["url"] == "https://a.example.test/v1/chat/completions"
    assert first["json"]["max_tokens"] == 2048
    assert first["timeout"] == 60
    assert first["json"]["temperature"] == 0.2
    assert second["url"] == "https://b.example.test/api/claude/v1/messages"
    assert second["json"]["max_tokens"] == 1024
    assert second["timeout"] == 90
    assert second["json"]["thinking"] == {"type": "disabled"}
    assert second["json"]["temperature"] == 0.2
    failed = [event for event in events if event["stage"] == "summary_provider_failed"]
    assert failed and failed[0]["data"]["error_type"] == "http_error"
    assert failed[0]["data"]["http_status"] == 503
    assert failed[0]["data"]["protocol"] == "openai_chat"
    assert failed[0]["data"]["model_ref"] == "legacy-a/model-a"


def test_declared_calibration_gateway_failure_is_sanitized_and_uses_rule_fallback(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    catalog = _write_catalog(tmp_path, summary={"model": "acme-openai/openai-small", "reasoning": "off"})
    options = _options(tmp_path, models_config_path=catalog, llm_max_chars=8000)
    session = FakeSession(
        [FakeResponse(status_code=500, payload={"error": {"message": "calibration boom sk-openai-test-secret"}})]
    )
    monkeypatch.setattr("app.adapters.llm.ChatGateway", lambda: ChatGateway(session_factory=lambda: session))
    events: list[dict] = []
    result = calibrate_transcript(
        options,
        "短逐字稿。",
        event_callback=lambda stage, message, data=None: events.append({"stage": stage, "message": message, "data": data}),
    )
    assert result.provider == "rule-based fallback"
    assert result.cn_text == "短逐字稿。"
    assert result.degradation.provider_fallback is True
    assert result.degradation.degraded is True
    assert [reason.code for reason in result.degradation.reasons] == ["calibration_provider_failed"]
    fallback = [event for event in events if event["stage"] == "calibration_fallback_used"]
    assert len(fallback) == 1
    attempts = fallback[0]["data"]["provider_attempts"]
    assert attempts[0]["error_type"] == "http_error"
    assert attempts[0]["http_status"] == 500
    assert attempts[0]["protocol"] == "openai_chat"
    assert attempts[0]["model_ref"] == "acme-openai/openai-small"
    assert "sk-openai-test-secret" not in json.dumps(events, ensure_ascii=False)
    assert "***" in attempts[0]["message"]


def test_declared_budget_overhead_uses_actual_runtime_prompt(tmp_path: Path):
    catalog = _write_catalog(tmp_path, summary={"model": "acme-openai/openai-small", "reasoning": "off"})
    options = _options(tmp_path, models_config_path=catalog, llm_max_chars=8000)
    default_config = build_summary_provider_configs(options)[0]
    default_overhead = _default_overhead()
    assert default_config.budget.prompt_overhead_tokens == default_overhead

    custom_system = "自定义摘要系统提示。" * 200
    custom_user = "自定义用户模板：\n{transcript}"
    custom_options = replace(
        options,
        summary_system_prompt=custom_system,
        summary_user_prompt=custom_user,
    )
    custom_config = build_summary_provider_configs(custom_options)[0]
    expected_custom_overhead = prompt_overhead_tokens(custom_system, custom_user)
    assert custom_config.budget.prompt_overhead_tokens == expected_custom_overhead
    assert custom_config.budget.prompt_overhead_tokens > default_overhead
    assert custom_config.budget.input_token_budget == 8192 - 2048 - 256 - expected_custom_overhead
    assert custom_config.budget.effective_char_budget == min(
        custom_config.budget.input_token_budget, 8000
    )
    assert custom_config.budget.effective_char_budget < default_config.budget.effective_char_budget


# =========================================================================== F-A-19R2: migrated unprofiled catalog == legacy wire
class _WireLoopback:
    """Real loopback HTTP server capturing full request wire for summary/OCR calls.

    Replies with Anthropic or OpenAI SSE (chosen by URL path) using the next scripted
    text. Everything is local; no real provider is contacted.
    """

    def __init__(self) -> None:
        import http.server
        import threading

        self.calls: list[dict[str, Any]] = []
        self.texts: list[str] = []
        outer = self

        class Handler(http.server.BaseHTTPRequestHandler):
            protocol_version = "HTTP/1.1"

            def log_message(self, *args: Any) -> None:
                return

            def do_POST(self) -> None:  # noqa: N802 - http.server naming
                length = int(self.headers.get("Content-Length") or 0)
                raw = self.rfile.read(length) if length else b""
                try:
                    body = json.loads(raw.decode("utf-8"))
                except ValueError:
                    body = None
                outer.calls.append(
                    {
                        "path": self.path,
                        "headers": {key.lower(): value for key, value in self.headers.items()},
                        "body": body,
                        "raw": raw,
                    }
                )
                text = outer.texts.pop(0) if outer.texts else ""
                if self.path.endswith("/messages"):
                    lines = _anthropic_sse(text)
                else:
                    lines = _openai_sse(text)
                data = ("\n".join(lines) + "\n").encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Type", "text/event-stream; charset=utf-8")
                self.send_header("Content-Length", str(len(data)))
                self.send_header("Connection", "close")
                self.end_headers()
                try:
                    self.wfile.write(data)
                    self.wfile.flush()
                except (BrokenPipeError, ConnectionResetError):
                    pass

        self._server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        self.port = self._server.server_address[1]
        self._thread = threading.Thread(target=self._server.serve_forever, daemon=True)

    @property
    def base_url(self) -> str:
        return f"http://127.0.0.1:{self.port}"

    def url(self, path: str) -> str:
        return self.base_url + path

    def start(self) -> "_WireLoopback":
        self._thread.start()
        return self

    def stop(self) -> None:
        self._server.shutdown()
        self._server.server_close()
        self._thread.join(timeout=5)


def _assert_protocol_wire_equal(migrated: dict[str, Any], legacy: dict[str, Any]) -> None:
    """Field-by-field wire equality (path, JSON body, protocol-relevant headers)."""
    assert migrated["path"] == legacy["path"]
    body_m, body_l = migrated["body"], legacy["body"]
    assert isinstance(body_m, dict) and isinstance(body_l, dict)
    assert set(body_m) == set(body_l)
    for key in body_m:
        assert body_m[key] == body_l[key], f"wire field {key!r} differs: {body_m[key]!r} != {body_l[key]!r}"
    for header in ("content-type", "x-api-key", "anthropic-version", "authorization"):
        assert migrated["headers"].get(header) == legacy["headers"].get(header), f"header {header!r} differs"


def _legacy_anthropic_files(tmp_path: Path, base: str) -> tuple[Path, Path, Path]:
    """Legacy CNKI-style configs (Anthropic summary high + OCR off) pointing at loopback."""
    summary_store = tmp_path / "configs" / "summary" / "providers.json"
    summary_store.parent.mkdir(parents=True, exist_ok=True)
    summary_store.write_text(
        json.dumps(
            {
                "selected_id": "cnki",
                "items": [
                    {
                        "id": "cnki",
                        "name": "CNKI",
                        "base_url": base,
                        "model": "deepseek",
                        "api_key_env": "CNKI_API_KEY",
                        "protocol": "anthropic_messages",
                        "reasoning": "high",
                        "enabled": True,
                    }
                ],
            },
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )
    vision_api = tmp_path / "configs" / "vision" / "api_configs.json"
    vision_api.parent.mkdir(parents=True, exist_ok=True)
    vision_api.write_text(
        json.dumps(
            {
                "selected_id": "cnki-deepseek",
                "items": [
                    {
                        "id": "cnki-deepseek",
                        "name": "CNKI",
                        "api_base": base,
                        "api_path": "/v1/messages",
                        "model": "deepseek",
                        "api_key_env": "CNKI_API_KEY",
                        "protocol": "anthropic_messages",
                        "reasoning": "off",
                        "timeout": 90,
                        "prompt": "只返回字幕",
                        "system_prompt": "ocr-system",
                    }
                ],
            },
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )
    prompts = tmp_path / "configs" / "vision" / "prompts.json"
    prompts.write_text(json.dumps([], ensure_ascii=False), encoding="utf-8")
    return summary_store, vision_api, prompts


def _legacy_openai_files(tmp_path: Path, base_v1: str) -> tuple[Path, Path, Path]:
    """Legacy OpenAI-compatible configs (SiliconFlow-style summary + OpenAI OCR)."""
    summary_store = tmp_path / "configs" / "summary" / "providers.json"
    summary_store.parent.mkdir(parents=True, exist_ok=True)
    summary_store.write_text(
        json.dumps(
            {
                "selected_id": "openai-legacy",
                "items": [
                    {
                        "id": "openai-legacy",
                        "name": "Legacy OpenAI",
                        "base_url": base_v1,
                        "model": "legacy-openai-model",
                        "api_key_env": "SILICONFLOW_API_KEY",
                        "enabled": True,
                    }
                ],
            },
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )
    vision_api = tmp_path / "configs" / "vision" / "api_configs.json"
    vision_api.parent.mkdir(parents=True, exist_ok=True)
    vision_api.write_text(
        json.dumps(
            {
                "selected_id": "legacy-openai-ocr",
                "items": [
                    {
                        "id": "legacy-openai-ocr",
                        "name": "Legacy OpenAI OCR",
                        "api_base": base_v1,
                        "api_path": "/chat/completions",
                        "model": "legacy-openai-vl",
                        "api_key_env": "SILICONFLOW_API_KEY",
                        "protocol": "openai_chat",
                        "reasoning": "off",
                        "timeout": 30,
                        "prompt": "只返回字幕",
                        "system_prompt": "ocr-system",
                    }
                ],
            },
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )
    prompts = tmp_path / "configs" / "vision" / "prompts.json"
    prompts.write_text(json.dumps([], ensure_ascii=False), encoding="utf-8")
    return summary_store, vision_api, prompts


def _ocr_test_image():
    import cv2
    import numpy as np

    image = np.full((48, 160, 3), 255, dtype=np.uint8)
    cv2.putText(image, "OCR", (8, 32), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 0), 2)
    return image


def _record_session_timeouts(monkeypatch: pytest.MonkeyPatch, prefix: str) -> list[Any]:
    """Record actual HTTP timeout values for calls to the loopback prefix (Session.request covers
    requests.post and ChatGateway's session.post)."""
    recorded: list[Any] = []
    original = requests.Session.request

    def recording(self, method, url, *args, **kwargs):  # type: ignore[no-untyped-def]
        if isinstance(url, str) and url.startswith(prefix):
            recorded.append(kwargs.get("timeout"))
        return original(self, method, url, *args, **kwargs)

    monkeypatch.setattr(requests.Session, "request", recording)
    return recorded


def test_migrated_unprofiled_catalog_matches_legacy_anthropic_summary_calibration_ocr_wire(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from app.model_config.budget import legacy_budget
    from app.model_config.migrate import migrate_legacy
    from app.subsystems.vision.engine import AnthropicOCREngine, GatewayOCREngine
    from app.subsystems.vision.resolver import build_vision_request_config

    monkeypatch.setenv("CNKI_API_KEY", "sk-cnki-loopback-secret")
    server = _WireLoopback().start()
    try:
        base = server.url("/KCoder-Claude")
        summary_store, vision_api, prompts = _legacy_anthropic_files(tmp_path, base)
        # ---- default migration: unprofiled models, legacy reasoning carried in selections
        result = migrate_legacy(tmp_path, apply=True)
        assert result.written is True and result.validation_ok is True, result.validation_errors
        catalog_path = tmp_path / "configs" / "models" / "catalog.json"
        doc = json.loads(catalog_path.read_text(encoding="utf-8"))
        for provider_doc in doc["providers"]:
            for model_doc in provider_doc["models"]:
                assert set(model_doc) <= {"id", "name"}, (provider_doc["id"], model_doc)
        assert doc["selected"]["summary"] == {"model": "cnki/deepseek", "reasoning": "high"}
        assert doc["selected"]["vision"] == {"model": "cnki/deepseek", "reasoning": "off"}

        common = dict(
            llm_max_chars=8000,
            summary_providers_path=summary_store,
            vision_api_configs_path=vision_api,
            vision_prompts_path=prompts,
        )
        opts_mig = _options(tmp_path, models_config_path=catalog_path, **common)
        opts_legacy = _options(tmp_path, models_config_path=None, **common)
        timeouts = _record_session_timeouts(monkeypatch, server.base_url)

        # ================= summary: migrated unprofiled vs legacy (no catalog)
        providers_m = build_summary_provider_configs(opts_mig, role="summary")
        providers_l = build_summary_provider_configs(opts_legacy, role="summary")
        assert len(providers_m) == 1 and len(providers_l) == 1
        pm, pl = providers_m[0], providers_l[0]
        assert pm.provider_id == pl.provider_id == "cnki"
        assert pm.model == pl.model == "deepseek" and pm.protocol == pl.protocol == "anthropic_messages"
        assert pm.reasoning == pl.reasoning == "high"
        assert pm.declared is False and getattr(pm, "model_ref", None) == "cnki/deepseek"
        assert pm.budget is not None and pm.budget.mode == "legacy"
        # budget fields equal the legacy constants (model_ref is the only catalog-specific field)
        migrated_plan = pm.budget.to_dict()
        legacy_plan = legacy_budget("summary", "anthropic_messages", "high", 8000).to_dict()
        assert {k: v for k, v in migrated_plan.items() if k != "model_ref"} == {k: v for k, v in legacy_plan.items() if k != "model_ref"}
        assert (migrated_plan["mode"], migrated_plan["reasoning_level"], migrated_plan["thinking_budget_tokens"], migrated_plan["request_max_tokens"], migrated_plan["request_timeout_seconds"]) == ("legacy", "high", 16384, 24576, 600)
        candidate = pm.resolved
        assert candidate.reasoning_level == "high"
        assert candidate.reasoning_wire == {"thinking": {"type": "enabled", "budget_tokens": 16384}}
        assert candidate.thinking_budget_tokens == 16384 and candidate.declared is False

        server.texts[:] = [_summary_json("migrated")]
        timeouts.clear()
        summary_m = summarize_transcript(opts_mig, "短逐字稿。")
        summary_call_m = server.calls[-1]
        summary_timeouts_m = list(timeouts)
        assert summary_m.title == "标题-migrated", summary_m.degradation
        assert summary_timeouts_m == [600]

        server.texts[:] = [_summary_json("legacy")]
        timeouts.clear()
        summary_l = summarize_transcript(opts_legacy, "短逐字稿。")
        summary_call_l = server.calls[-1]
        summary_timeouts_l = list(timeouts)
        assert summary_l.title == "标题-legacy", summary_l.degradation
        assert summary_timeouts_l == [600]

        _assert_protocol_wire_equal(summary_call_m, summary_call_l)
        assert summary_call_m["path"] == "/KCoder-Claude/v1/messages"
        assert summary_call_m["body"]["thinking"] == {"type": "enabled", "budget_tokens": 16384}
        assert summary_call_m["body"]["max_tokens"] == 24576
        assert "temperature" not in summary_call_m["body"]
        assert summary_call_m["headers"]["x-api-key"] == "sk-cnki-loopback-secret"
        assert summary_call_m["headers"]["anthropic-version"] == "2023-06-01"

        # ================= calibration (inherits summary selection high) vs legacy
        calibration_providers_m = build_summary_provider_configs(opts_mig, role="calibration")
        calibration_providers_l = build_summary_provider_configs(opts_legacy, role="calibration")
        cm, cl = calibration_providers_m[0], calibration_providers_l[0]
        assert cm.reasoning == cl.reasoning == "high" and cm.declared is False
        assert cm.budget is not None and cm.budget.mode == "legacy"
        assert cm.budget.request_max_tokens == 24576 and cm.budget.request_timeout_seconds == 600

        server.texts[:] = ["中文校准-migrated", "EN calibration migrated"]
        timeouts.clear()
        calibration_m = calibrate_transcript(opts_mig, "短逐字稿。")
        calibration_calls_m = server.calls[-2:]
        calibration_timeouts_m = list(timeouts)
        assert "中文校准-migrated" in calibration_m.cn_text
        assert "EN calibration migrated" in calibration_m.en_text
        assert calibration_timeouts_m == [600, 600]

        server.texts[:] = ["中文校准-legacy", "EN calibration legacy"]
        timeouts.clear()
        calibration_l = calibrate_transcript(opts_legacy, "短逐字稿。")
        calibration_calls_l = server.calls[-2:]
        calibration_timeouts_l = list(timeouts)
        assert "中文校准-legacy" in calibration_l.cn_text
        assert calibration_timeouts_l == [600, 600]

        assert len(calibration_calls_m) == len(calibration_calls_l) == 2
        for call_m, call_l in zip(calibration_calls_m, calibration_calls_l):
            _assert_protocol_wire_equal(call_m, call_l)
            assert call_m["body"]["thinking"] == {"type": "enabled", "budget_tokens": 16384}
            assert call_m["body"]["max_tokens"] == 24576
            assert "temperature" not in call_m["body"]

        # ================= OCR: migrated unprofiled gateway vs legacy Anthropic OCR engine
        vc_m = build_vision_request_config(opts_mig)
        vc_l = build_vision_request_config(opts_legacy)
        assert vc_m.use_gateway is True and vc_m.gateway_enabled is True
        assert vc_m.resolved_model.declared is False
        assert vc_m.protocol == vc_l.protocol == "anthropic_messages"
        assert vc_m.reasoning == vc_l.reasoning == "off"
        assert vc_m.budget_plan.mode == "legacy"
        assert vc_m.budget_plan.reasoning_level == "off"
        assert vc_m.budget_plan.thinking_budget_tokens == 0
        assert vc_m.budget_plan.request_max_tokens == 2048  # legacy OCR constant (not the summary 8192)
        assert vc_m.budget_plan.request_timeout_seconds == vc_l.timeout == 90
        assert vc_m.max_tokens == 2048
        assert vc_m.resolved_model.reasoning_wire == {"thinking": {"type": "disabled"}}
        assert vc_l.use_gateway is False and vc_l.timeout == 90

        image = _ocr_test_image()
        engine_m = GatewayOCREngine(request_config=vc_m, resolved_model=vc_m.resolved_model, budget_plan=vc_m.budget_plan)
        assert engine_m.timeout == 90.0, engine_m.timeout
        server.texts[:] = ["OCR-TEXT-MIGRATED"]
        timeouts.clear()
        ocr_m = engine_m.recognize(image)
        ocr_call_m = server.calls[-1]
        ocr_timeouts_m = list(timeouts)
        assert ocr_m == "OCR-TEXT-MIGRATED"
        assert ocr_timeouts_m == [90]

        engine_l = AnthropicOCREngine(
            endpoint=vc_l.api_base,
            api_key=vc_l.api_key,
            model=vc_l.model,
            prompt=vc_l.prompt or "只返回字幕",
            system_prompt=vc_l.system_prompt,
            api_path=vc_l.api_path or "/v1/messages",
            timeout=vc_l.timeout or 90,
            reasoning=vc_l.reasoning,
            api_key_env=vc_l.api_key_env,
        )
        server.texts[:] = ["OCR-TEXT-LEGACY"]
        timeouts.clear()
        ocr_l = engine_l.recognize(image)
        ocr_call_l = server.calls[-1]
        ocr_timeouts_l = list(timeouts)
        assert ocr_l == "OCR-TEXT-LEGACY"
        assert ocr_timeouts_l == [90]

        _assert_protocol_wire_equal(ocr_call_m, ocr_call_l)
        assert ocr_call_m["path"] == "/KCoder-Claude/v1/messages"
        assert ocr_call_m["body"]["thinking"] == {"type": "disabled"}
        assert ocr_call_m["body"]["max_tokens"] == 2048
        assert ocr_call_m["body"]["temperature"] == 0
        assert ocr_call_m["body"]["stream"] is True
        assert "secret" not in json.dumps(ocr_call_m["body"], ensure_ascii=False).lower()
    finally:
        server.stop()


def test_migrated_unprofiled_catalog_matches_legacy_openai_summary_calibration_ocr_wire(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from app.model_config.migrate import migrate_legacy
    from app.subsystems.vision.engine import GatewayOCREngine, OpenAIOCREngine
    from app.subsystems.vision.resolver import build_vision_request_config

    monkeypatch.setenv("SILICONFLOW_API_KEY", "sk-siliconflow-loopback-secret")
    server = _WireLoopback().start()
    try:
        base_v1 = server.url("/v1")
        summary_store, vision_api, prompts = _legacy_openai_files(tmp_path, base_v1)
        result = migrate_legacy(tmp_path, apply=True)
        assert result.written is True and result.validation_ok is True, result.validation_errors
        catalog_path = tmp_path / "configs" / "models" / "catalog.json"
        doc = json.loads(catalog_path.read_text(encoding="utf-8"))
        for provider_doc in doc["providers"]:
            for model_doc in provider_doc["models"]:
                assert set(model_doc) <= {"id", "name"}, (provider_doc["id"], model_doc)
        assert doc["selected"]["summary"] == {"model": "openai-legacy/legacy-openai-model"}
        assert doc["selected"]["vision"]["reasoning"] == "off"

        common = dict(
            llm_max_chars=8000,
            summary_providers_path=summary_store,
            vision_api_configs_path=vision_api,
            vision_prompts_path=prompts,
        )
        opts_mig = _options(tmp_path, models_config_path=catalog_path, **common)
        opts_legacy = _options(tmp_path, models_config_path=None, **common)
        timeouts = _record_session_timeouts(monkeypatch, server.base_url)

        # ================= summary (legacy OpenAI shape: no max_tokens/reasoning wire)
        pm = build_summary_provider_configs(opts_mig, role="summary")[0]
        pl = build_summary_provider_configs(opts_legacy, role="summary")[0]
        assert pm.provider_id == pl.provider_id == "openai-legacy"
        assert pm.model == pl.model == "legacy-openai-model"
        assert pm.protocol == pl.protocol == "openai_chat"
        assert pm.declared is False and pl.declared is False
        assert pm.budget is not None and pm.budget.mode == "legacy"
        assert pm.budget.reasoning_level == "off" and pm.resolved.reasoning_level == "off"
        assert pm.budget.request_max_tokens is None and pm.budget.effective_char_budget == 8000

        server.texts[:] = [_summary_json("migrated-openai")]
        timeouts.clear()
        summary_m = summarize_transcript(opts_mig, "短逐字稿。")
        summary_call_m = server.calls[-1]
        summary_timeouts_m = list(timeouts)
        assert summary_m.title == "标题-migrated-openai", summary_m.degradation
        assert summary_timeouts_m == [60]

        server.texts[:] = [_summary_json("legacy-openai")]
        timeouts.clear()
        summary_l = summarize_transcript(opts_legacy, "短逐字稿。")
        summary_call_l = server.calls[-1]
        summary_timeouts_l = list(timeouts)
        assert summary_l.title == "标题-legacy-openai", summary_l.degradation
        assert summary_timeouts_l == [60]

        _assert_protocol_wire_equal(summary_call_m, summary_call_l)
        assert summary_call_m["path"] == "/v1/chat/completions"
        assert set(summary_call_m["body"]) == {"model", "messages", "temperature", "stream"}
        assert summary_call_m["body"]["temperature"] == 0.2
        assert summary_call_m["headers"]["authorization"] == "Bearer sk-siliconflow-loopback-secret"

        # ================= calibration (legacy OpenAI shape, timeout 360)
        cm = build_summary_provider_configs(opts_mig, role="calibration")[0]
        cl = build_summary_provider_configs(opts_legacy, role="calibration")[0]
        assert cm.declared is False and cm.budget is not None and cm.budget.mode == "legacy"
        assert cm.budget.request_max_tokens is None and cm.budget.request_timeout_seconds == 360
        server.texts[:] = ["中文校准-migrated", "EN calibration migrated"]
        timeouts.clear()
        calibration_m = calibrate_transcript(opts_mig, "短逐字稿。")
        calibration_calls_m = server.calls[-2:]
        calibration_timeouts_m = list(timeouts)
        assert "中文校准-migrated" in calibration_m.cn_text and calibration_timeouts_m == [360, 360]
        server.texts[:] = ["中文校准-legacy", "EN calibration legacy"]
        timeouts.clear()
        calibration_l = calibrate_transcript(opts_legacy, "短逐字稿。")
        calibration_calls_l = server.calls[-2:]
        calibration_timeouts_l = list(timeouts)
        assert "中文校准-legacy" in calibration_l.cn_text and calibration_timeouts_l == [360, 360]
        for call_m, call_l in zip(calibration_calls_m, calibration_calls_l):
            _assert_protocol_wire_equal(call_m, call_l)
            assert set(call_m["body"]) == {"model", "messages", "temperature", "stream"}
            assert call_m["body"]["temperature"] == 0.4

        # ================= OCR: migrated gateway (legacy framing) vs legacy OpenAI OCR engine
        vc_m = build_vision_request_config(opts_mig)
        vc_l = build_vision_request_config(opts_legacy)
        assert vc_m.use_gateway is True and vc_m.resolved_model.declared is False
        assert vc_m.protocol == vc_l.protocol == "openai_chat"
        assert vc_m.reasoning == "off"
        assert vc_m.budget_plan.mode == "legacy"
        assert vc_m.budget_plan.request_max_tokens is None
        assert vc_m.budget_plan.request_timeout_seconds == vc_l.timeout == 30
        assert vc_l.use_gateway is False

        image = _ocr_test_image()
        engine_m = GatewayOCREngine(request_config=vc_m, resolved_model=vc_m.resolved_model, budget_plan=vc_m.budget_plan)
        assert engine_m.timeout == 30.0 and engine_m.max_tokens is None
        server.texts[:] = ["OCR-TEXT-MIGRATED"]
        timeouts.clear()
        ocr_m = engine_m.recognize(image)
        ocr_call_m = server.calls[-1]
        ocr_timeouts_m = list(timeouts)
        assert ocr_m == "OCR-TEXT-MIGRATED" and ocr_timeouts_m == [30]

        engine_l = OpenAIOCREngine(
            endpoint=vc_l.api_base,
            api_key=vc_l.api_key,
            model=vc_l.model,
            prompt=vc_l.prompt or "只返回字幕",
            system_prompt=vc_l.system_prompt,
            api_path=vc_l.api_path or "/v1/chat/completions",
            timeout=vc_l.timeout or 30,
        )
        server.texts[:] = ["OCR-TEXT-LEGACY"]
        timeouts.clear()
        ocr_l = engine_l.recognize(image)
        ocr_call_l = server.calls[-1]
        ocr_timeouts_l = list(timeouts)
        assert ocr_l == "OCR-TEXT-LEGACY" and ocr_timeouts_l == [30]

        _assert_protocol_wire_equal(ocr_call_m, ocr_call_l)
        assert ocr_call_m["path"] == "/v1/chat/completions"
        # legacy OpenAI OCR never sent max_tokens or reasoning fields
        assert set(ocr_call_m["body"]) == {"model", "messages", "temperature", "stream"}
        assert ocr_call_m["body"]["temperature"] == 0 and ocr_call_m["body"]["stream"] is True
        assert ocr_call_m["body"]["messages"][0] == {"role": "system", "content": "ocr-system"}
        user_content = ocr_call_m["body"]["messages"][1]["content"]
        assert user_content[0] == {"type": "text", "text": "只返回字幕"}
        assert user_content[1]["type"] == "image_url" and user_content[1]["image_url"]["url"].startswith("data:image/png;base64,")
    finally:
        server.stop()


def test_explicit_profiles_migration_enters_declared_behavior_while_default_stays_legacy(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from app.model_config.migrate import migrate_legacy
    from app.subsystems.vision.engine import GatewayOCREngine
    from app.subsystems.vision.resolver import build_vision_request_config

    monkeypatch.setenv("CNKI_API_KEY", "sk-cnki-loopback-secret")
    server = _WireLoopback().start()
    try:
        base = server.url("/KCoder-Claude")
        summary_store, vision_api, prompts = _legacy_anthropic_files(tmp_path, base)
        common = dict(
            llm_max_chars=8000,
            summary_providers_path=summary_store,
            vision_api_configs_path=vision_api,
            vision_prompts_path=prompts,
        )
        default_result = migrate_legacy(tmp_path, apply=True)
        assert default_result.written is True and default_result.validation_ok is True
        default_catalog = tmp_path / "configs" / "models" / "catalog.json"
        default_summary = resolve_summary_models(_options(tmp_path, models_config_path=default_catalog, **common), role="summary")[0]
        assert default_summary.declared is False and default_summary.budget.mode == "legacy"
        default_vision_config = build_vision_request_config(_options(tmp_path, models_config_path=default_catalog, **common))
        assert default_vision_config.resolved_model.declared is False and default_vision_config.budget_plan.mode == "legacy"

        profiles = {
            "cnki/deepseek": {
                "context_window": 64000,
                "max_output_tokens": 4096,
                "input_modalities": ["text", "image"],
                "reasoning": {
                    "default": "off",
                    "levels": {
                        "off": {"wire": {"thinking": {"type": "disabled"}}},
                        "high": {
                            "wire": {"thinking": {"type": "enabled", "budget_tokens": 16384}},
                            "budget_tokens": 16384,
                        },
                    },
                },
                "compat": {"anthropic_version": "2023-06-01", "stream": True},
            }
        }
        declared_result = migrate_legacy(tmp_path, profiles=profiles, apply=True, overwrite=True)
        assert declared_result.written is True and declared_result.validation_ok is True, declared_result.validation_errors
        declared_catalog = tmp_path / "configs" / "models" / "catalog.json"
        doc = json.loads(declared_catalog.read_text(encoding="utf-8"))
        cnki_model = next(m for p in doc["providers"] if p["id"] == "cnki" for m in p["models"])
        assert cnki_model["context_window"] == 64000 and cnki_model["max_output_tokens"] == 4096
        assert doc["selected"]["summary"]["reasoning"] == "high"
        assert doc["selected"]["vision"]["reasoning"] == "off"

        opts_declared = _options(tmp_path, models_config_path=declared_catalog, **common)
        declared_summary = resolve_summary_models(opts_declared, role="summary")[0]
        assert declared_summary.declared is True
        assert declared_summary.budget.mode == "declared"
        assert declared_summary.budget.context_window == 64000
        # declared formula: summary visible output 4096 + thinking 16384 (declared) and floor 600
        assert declared_summary.budget.visible_output_tokens == 4096
        assert declared_summary.budget.thinking_budget_tokens == 16384
        assert declared_summary.budget.request_max_tokens == 4096 + 16384
        assert declared_summary.budget.request_timeout_seconds == 600
        assert declared_summary.reasoning_level == "high"

        declared_vision = build_vision_request_config(opts_declared)
        assert declared_vision.resolved_model.declared is True
        assert declared_vision.budget_plan.mode == "declared"
        assert declared_vision.budget_plan.visible_output_tokens == 2048  # min(4096, vision cap 2048)
        assert declared_vision.budget_plan.request_max_tokens == 2048
        assert declared_vision.max_tokens == 2048

        # real declared summary wire: gateway formats max_tokens from the declared plan (20480),
        # unlike the legacy high wire (24576) of the default unprofiled migration.
        timeouts = _record_session_timeouts(monkeypatch, server.base_url)
        server.texts[:] = [_summary_json("declared")]
        timeouts.clear()
        result = summarize_transcript(opts_declared, "短逐字稿。")
        assert result.title == "标题-declared", result.degradation
        call = server.calls[-1]
        assert call["body"]["thinking"] == {"type": "enabled", "budget_tokens": 16384}
        assert call["body"]["max_tokens"] == 20480
        assert "temperature" not in call["body"]
        assert timeouts == [600]

        # declared OCR still sends 2048 (role cap) with legacy reasoning disabled
        image = _ocr_test_image()
        engine = GatewayOCREngine(
            request_config=declared_vision,
            resolved_model=declared_vision.resolved_model,
            budget_plan=declared_vision.budget_plan,
        )
        server.texts[:] = ["OCR-DECLARED"]
        timeouts.clear()
        assert engine.recognize(image) == "OCR-DECLARED"
        ocr_call = server.calls[-1]
        assert ocr_call["body"]["max_tokens"] == 2048
        assert ocr_call["body"]["thinking"] == {"type": "disabled"}
        assert timeouts == [90]
    finally:
        server.stop()


# =========================================================================== F-A-19R2: unprofiled reasoning semantics
def test_unprofiled_models_resolve_legacy_reasoning_levels_and_constants(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    from app.subsystems.vision.resolver import build_vision_request_config

    monkeypatch.setenv("LEGACY_ANTHROPIC_KEY", "sk-legacy-anthropic-secret")
    catalog = tmp_path / "unprofiled-reasoning.json"
    doc = {
        "schema": "vivid-model-config/2",
        "revision": 1,
        "defaults": {},
        "selected": {
            "summary": {"model": "legacy-anthropic/legacy-claude", "reasoning": "high"},
            "calibration": None,
            "vision": {"model": "legacy-anthropic/legacy-claude", "reasoning": "off"},
        },
        "providers": [
            {
                "id": "legacy-anthropic",
                "name": "Legacy Anthropic",
                "api": "anthropic_messages",
                "base_url": "https://legacy-anthropic.example.test/base",
                "api_key_env": "LEGACY_ANTHROPIC_KEY",
                "models": [{"id": "legacy-claude"}],  # unprofiled: id only, no declared capabilities
            },
            {
                "id": "legacy-openai",
                "name": "Legacy OpenAI",
                "api": "openai_chat",
                "base_url": "https://legacy-openai.example.test/v1",
                "api_key_env": "LEGACY_ANTHROPIC_KEY",
                "models": [{"id": "legacy-vl"}],
            },
        ],
    }
    catalog.write_text(json.dumps(doc, ensure_ascii=False), encoding="utf-8")
    options = _options(tmp_path, models_config_path=catalog)

    # summary: unprofiled + selection reasoning high -> legacy constants (thinking 16384 / max_tokens 24576 / timeout 600)
    summary = resolve_summary_models(options, role="summary")[0]
    assert summary.declared is False and summary.budget.mode == "legacy"
    assert summary.reasoning_level == "high"
    assert summary.reasoning_wire == {"thinking": {"type": "enabled", "budget_tokens": 16384}}
    assert summary.thinking_budget_tokens == 16384
    assert summary.reasoning_levels == ["off", "high"] and summary.reasoning_default == "off"
    assert summary.budget.reasoning_level == "high"
    assert summary.budget.thinking_budget_tokens == 16384
    assert summary.budget.request_max_tokens == 8192 + 16384
    assert summary.budget.request_timeout_seconds == 600
    assert summary.budget.effective_char_budget == 8000 and summary.budget.context_window is None

    # calibration inherits summary reasoning high but uses the calibration timeout floor (600 high / 360 off)
    calibration = resolve_summary_models(options, role="calibration")[0]
    assert calibration.declared is False and calibration.reasoning_level == "high"
    assert calibration.budget.request_max_tokens == 24576 and calibration.budget.request_timeout_seconds == 600
    calibration_off = resolve_summary_models(replace(options, calibration_reasoning="off"), role="calibration")[0]
    assert calibration_off.reasoning_level == "off"
    assert calibration_off.reasoning_wire == {"thinking": {"type": "disabled"}}
    assert calibration_off.budget.request_max_tokens == 8192 and calibration_off.budget.request_timeout_seconds == 360

    # legacy normalization: max clamps to high; off/absent -> disabled + 8192 / 60
    maxed = resolve_summary_models(replace(options, summary_reasoning="max"), role="summary")[0]
    assert maxed.reasoning_level == "high"
    assert maxed.reasoning_wire == {"thinking": {"type": "enabled", "budget_tokens": 16384}}
    assert maxed.budget.request_max_tokens == 24576 and maxed.budget.request_timeout_seconds == 600
    summary_off = resolve_summary_models(replace(options, summary_reasoning="off"), role="summary")[0]
    assert summary_off.reasoning_level == "off"
    assert summary_off.reasoning_wire == {"thinking": {"type": "disabled"}}
    assert summary_off.budget.thinking_budget_tokens == 0 and summary_off.budget.request_max_tokens == 8192
    assert summary_off.budget.request_timeout_seconds == 60

    # declared-only levels (low/medium) are rejected by the legacy path with a clear available list
    with pytest.raises(SummaryModelResolutionError) as exc_info:
        resolve_summary_models(replace(options, summary_reasoning="low"), role="summary")
    assert exc_info.value.code == "reasoning_level_unsupported"
    errors = exc_info.value.details.get("errors", [])
    assert errors and errors[0]["code"] == "reasoning_level_unsupported"
    assert errors[0]["available_levels"] == ["off", "high"]

    # unprofiled OpenAI: legacy never sent a reasoning wire; budget stays legacy without max_tokens
    openai_catalog = json.loads(catalog.read_text(encoding="utf-8"))
    openai_catalog["selected"]["summary"] = {"model": "legacy-openai/legacy-vl", "reasoning": "high"}
    openai_path = tmp_path / "unprofiled-openai-reasoning.json"
    openai_path.write_text(json.dumps(openai_catalog, ensure_ascii=False), encoding="utf-8")
    openai_options = _options(tmp_path, models_config_path=openai_path)
    openai_high = resolve_summary_models(openai_options, role="summary")[0]
    assert openai_high.declared is False and openai_high.budget.mode == "legacy"
    assert openai_high.reasoning_level == "high"
    assert openai_high.reasoning_wire == {} and openai_high.thinking_budget_tokens == 0
    assert openai_high.budget.thinking_budget_tokens == 0 and openai_high.budget.request_max_tokens is None
    # legacy_budget applies the non-off reasoning floor to the plan (legacy OpenAI requests themselves
    # stay on the legacy adapter path with the baseline 60s timeout and no wire fields).
    assert openai_high.budget.request_timeout_seconds == 600
    openai_off = resolve_summary_models(replace(openai_options, summary_reasoning="off"), role="summary")[0]
    assert openai_off.reasoning_level == "off" and openai_off.reasoning_wire == {}
    assert openai_off.budget.request_max_tokens is None and openai_off.budget.request_timeout_seconds == 60

    # vision/OCR: unprofiled Anthropic keeps the legacy OCR constant 2048 (not summary 8192)
    vision = build_vision_request_config(options)
    assert vision.use_gateway is True and vision.resolved_model.declared is False
    assert vision.budget_plan.mode == "legacy" and vision.budget_plan.role == "vision_ocr"
    assert vision.reasoning == "off" and vision.budget_plan.reasoning_level == "off"
    assert vision.resolved_model.reasoning_wire == {"thinking": {"type": "disabled"}}
    assert vision.budget_plan.request_max_tokens == 2048
    assert vision.max_tokens == 2048
    assert vision.budget_plan.request_timeout_seconds == 90 and vision.frame_timeout_seconds == 90

    vision_high = build_vision_request_config(replace(options, vision_reasoning="high"))
    assert vision_high.reasoning == "high" and vision_high.resolved_model.declared is False
    assert vision_high.resolved_model.reasoning_wire == {"thinking": {"type": "enabled", "budget_tokens": 16384}}
    assert vision_high.budget_plan.mode == "legacy" and vision_high.budget_plan.thinking_budget_tokens == 16384
    assert vision_high.budget_plan.request_max_tokens == 2048 + 16384
    assert vision_high.max_tokens == 2048 + 16384
    assert vision_high.budget_plan.request_timeout_seconds == 600

    vision_max = build_vision_request_config(replace(options, vision_reasoning="max"))
    assert vision_max.reasoning == "high" and vision_max.resolved_model.reasoning_wire["thinking"]["budget_tokens"] == 16384
