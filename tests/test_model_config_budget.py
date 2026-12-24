from __future__ import annotations

import math
import pytest

from app.model_config.budget import (
    DECLARED_MAP_NOTE_CAP_MAX,
    BudgetPlan,
    ContextBudgetExhaustedError,
    ModelProfile,
    ReasoningLevelUnsupportedError,
    combined_char_budget,
    estimate_tokens,
    legacy_budget,
    normalize_role,
    prompt_overhead_tokens,
    resolve_budget,
    template_without_placeholder,
)
from app.model_config.resolve import resolve_role
from app.model_config.schema import (
    ANTHROPIC_MESSAGES,
    OPENAI_CHAT,
    Compat,
    Defaults,
    LevelSpec,
    Model,
    Provider,
    Timeouts,
    canonical_protocol,
)
from app.model_config.store import load_catalog

REPO_ROOT = __import__("pathlib").Path(__file__).resolve().parents[1]


# --------------------------------------------------------------------------- estimate_tokens
@pytest.mark.parametrize(
    "text,expected",
    [
        ("", 0),
        (None, 0),
        ("中文", 2),
        ("你好世界", 4),
        ("a", 1),
        ("ab", 1),
        ("abc", 1),
        ("abcd", 2),
        ("hello world", 4),
        ("中文ab", 3),
        ("中文abcd", 4),
        ("こんにちは", 5),
        ("カタカナ", 4),
        ("\u3400", 1),  # CJK ext A boundary
        ("\u9fff", 1),  # CJK unified boundary
        ("\uf900", 1),  # compatibility ideograph boundary
        ("，。！？", 2),  # full-width punctuation counts as "other"
        ("12345", 2),
        ("😀", 1),  # 2 UTF-16 units * 0.3 = 0.6 -> 1
        ("😀😀", 2),  # 4 UTF-16 units * 0.3 = 1.2 -> 2
        ("中😀", 2),  # 1 + ceil(0.6) = 2
    ],
)
def test_estimate_tokens_formula(text, expected: int) -> None:
    assert estimate_tokens(text) == expected
    if text:
        cjk = sum(1 for ch in text if 0x3400 <= ord(ch) <= 0x9FFF or 0xF900 <= ord(ch) <= 0xFAFF or 0x3040 <= ord(ch) <= 0x30FF)
        units = len(text.encode("utf-16-le")) // 2
        assert expected == math.ceil(cjk * 1.0 + (units - cjk) * 0.3)


def test_prompt_overhead_excludes_transcript_placeholder_body() -> None:
    assert template_without_placeholder("总结：{transcript}") == "总结："
    assert template_without_placeholder("no placeholder") == "no placeholder"
    assert template_without_placeholder(None) == ""
    overhead = prompt_overhead_tokens("系统", "总结：{transcript}")
    assert overhead == estimate_tokens("系统") + estimate_tokens("总结：") == 2 + 3
    # the actual transcript must not influence the overhead estimate
    assert prompt_overhead_tokens("系统", "总结：{transcript}") == prompt_overhead_tokens("系统", "总结：{transcript}" + "x" * 5000) - estimate_tokens("x" * 5000)
    assert prompt_overhead_tokens("", "") == 0


def test_normalize_role_aliases() -> None:
    assert normalize_role("summary") == "summary"
    assert normalize_role("calibration") == "calibration"
    assert normalize_role("vision") == "vision_ocr"
    assert normalize_role("vision_ocr") == "vision_ocr"
    assert normalize_role("ocr") == "vision_ocr"
    assert normalize_role(" VISION ") == "vision_ocr"
    with pytest.raises(ValueError):
        normalize_role("translation")


# --------------------------------------------------------------------------- profiles
def _provider_and_model(api: str, *, context=32000, max_output=4096, modalities=("text", "image"), levels=None, compat=None, timeouts=None) -> tuple[Provider, Model]:
    reasoning = None
    if levels is not None:
        reasoning_kwargs = levels
    else:
        reasoning_kwargs = None
    model = Model(
        id="m1",
        context_window=context,
        max_output_tokens=max_output,
        input_modalities=list(modalities),
        timeouts=timeouts or Timeouts(),
        compat=compat or {},
    )
    if reasoning_kwargs:
        from app.model_config.schema import LevelSpec, ReasoningConfig

        model.reasoning = ReasoningConfig(default=reasoning_kwargs.get("default", "off"), levels=reasoning_kwargs["levels"])
    provider = Provider(id="p1", api=api, base_url="https://example.test", models=[model])
    return provider, model


ANTHROPIC_LEVELS = {
    "default": "off",
    "levels": {
        "off": LevelSpec(wire={"thinking": {"type": "disabled"}}),
        "high": LevelSpec(wire={"thinking": {"type": "enabled", "budget_tokens": 16384}}, budget_tokens=16384),
        "max": LevelSpec(wire={"thinking": {"type": "enabled", "budget_tokens": 16384}}, budget_tokens=16384),
    },
}
OPENAI_LEVELS = {
    "default": "off",
    "levels": {
        "low": LevelSpec(wire={"reasoning_effort": "low"}),
        "high": LevelSpec(wire={"reasoning_effort": "high"}),
    },
}


def _profile(api: str, **kwargs) -> ModelProfile:
    provider, model = _provider_and_model(api, **kwargs)
    return ModelProfile.from_model(provider, model, Defaults(), model_ref=f"{provider.id}/{model.id}")


def _exact_profile(api: str, *, context=800000, max_output=8192, budget=16384, levels="anthropic", **kwargs) -> ModelProfile:
    return _profile(
        api,
        context=context,
        max_output=max_output,
        levels=(levels if isinstance(levels, dict) else (ANTHROPIC_LEVELS if levels == "anthropic" else OPENAI_LEVELS)),
        **kwargs,
    )


SYSTEM = "系统"
TEMPLATE = "总结：{transcript}"
OVERHEAD = 5  # estimate_tokens("系统")=2 + estimate_tokens("总结：")=3
OCR_PROMPT = "只返回可见文字。"
OCR_OVERHEAD = estimate_tokens(OCR_PROMPT)  # 8


# --------------------------------------------------------------------------- declared formula
def test_estimate_tokens_constants_used_in_budget_tests_are_stable() -> None:
    assert prompt_overhead_tokens(SYSTEM, TEMPLATE) == OVERHEAD
    assert estimate_tokens(OCR_PROMPT) == OCR_OVERHEAD


def test_declared_anthropic_summary_high_formula() -> None:
    profile = _exact_profile(ANTHROPIC_MESSAGES)
    plan = resolve_budget(profile, "summary", "high", Defaults(), 8000, system_prompt=SYSTEM, prompt_template=TEMPLATE)
    assert plan.mode == "declared" and plan.role == "summary" and plan.protocol == ANTHROPIC_MESSAGES
    assert plan.model_ref == "p1/m1" and plan.reasoning_level == "high"
    C, O, B, S, P = 800000, 8192, 16384, 256, OVERHEAD
    R = O + B
    I = C - R - S - P
    assert plan.context_window == C
    assert plan.visible_output_tokens == O
    assert plan.thinking_budget_tokens == B
    assert plan.request_max_tokens == R == 24576
    assert plan.safety_margin_tokens == S
    assert plan.prompt_overhead_tokens == P
    assert plan.image_tokens == 0
    assert plan.input_token_budget == I == 775163
    assert plan.llm_max_chars_setting == 8000
    assert plan.effective_char_budget == min(I, 8000) == 8000
    assert plan.map_note_cap_chars == max(1, min(4096, (8000 - 2) // 2 - 10)) == 3989
    assert plan.request_timeout_seconds == 600

    payload = plan.to_dict()
    assert set(payload) == {
        "mode", "role", "model_ref", "protocol", "reasoning_level", "context_window", "visible_output_tokens",
        "thinking_budget_tokens", "request_max_tokens", "safety_margin_tokens", "prompt_overhead_tokens", "image_tokens",
        "input_token_budget", "llm_max_chars_setting", "effective_char_budget", "map_note_cap_chars", "request_timeout_seconds",
    }
    assert payload["request_max_tokens"] == 24576 and payload["input_token_budget"] == I
    import json

    assert json.loads(json.dumps(payload)) == payload


def test_declared_anthropic_summary_off_formula() -> None:
    profile = _exact_profile(ANTHROPIC_MESSAGES)
    plan = resolve_budget(profile, "summary", "off", Defaults(), 8000, system_prompt=SYSTEM, prompt_template=TEMPLATE)
    C, O, B, S, P = 800000, 8192, 0, 256, OVERHEAD
    assert plan.reasoning_level == "off" and plan.thinking_budget_tokens == B
    assert plan.request_max_tokens == O + B == 8192
    assert plan.input_token_budget == C - O - B - S - P == 791547
    assert plan.effective_char_budget == 8000
    assert plan.request_timeout_seconds == 60


def test_declared_default_level_used_when_reasoning_level_is_none() -> None:
    profile = _exact_profile(ANTHROPIC_MESSAGES, levels={"default": "high", "levels": ANTHROPIC_LEVELS["levels"]})
    plan = resolve_budget(profile, "summary", None, Defaults(), 8000, system_prompt=SYSTEM, prompt_template=TEMPLATE)
    assert plan.reasoning_level == "high" and plan.thinking_budget_tokens == 16384 and plan.request_max_tokens == 24576


def test_declared_openai_summary_high_and_off_formula() -> None:
    profile = _exact_profile(OPENAI_CHAT, context=131072, max_output=8192, levels="openai", compat={"supports_reasoning_effort": True})
    C, O, S, P = 131072, 8192, 256, OVERHEAD
    high = resolve_budget(profile, "summary", "high", Defaults(), 8000, system_prompt=SYSTEM, prompt_template=TEMPLATE)
    assert high.protocol == OPENAI_CHAT and high.reasoning_level == "high"
    assert high.thinking_budget_tokens == 0
    assert high.visible_output_tokens == O
    assert high.request_max_tokens == O  # OpenAI never adds a thinking budget
    assert high.input_token_budget == C - O - S - P == 122619
    assert high.effective_char_budget == 8000
    assert high.request_timeout_seconds == 600  # level != off -> max(60, floor 600)
    off = resolve_budget(profile, "summary", "off", Defaults(), 8000, system_prompt=SYSTEM, prompt_template=TEMPLATE)
    assert off.reasoning_level == "off" and off.thinking_budget_tokens == 0 and off.request_max_tokens == O
    assert off.input_token_budget == C - O - S - P == 122619
    assert off.request_timeout_seconds == 60


def test_declared_anthropic_calibration_base_timeout_and_same_formula() -> None:
    profile = _exact_profile(ANTHROPIC_MESSAGES)
    off = resolve_budget(profile, "calibration", "off", Defaults(), 8000, system_prompt=SYSTEM, prompt_template=TEMPLATE)
    assert off.role == "calibration"
    assert off.request_timeout_seconds == 360
    assert off.input_token_budget == 800000 - 8192 - 256 - OVERHEAD
    high = resolve_budget(profile, "calibration", "high", Defaults(), 8000, system_prompt=SYSTEM, prompt_template=TEMPLATE)
    assert high.request_timeout_seconds == 600
    assert high.request_max_tokens == 24576 and high.input_token_budget == 775163


def test_declared_vision_anthropic_off_formula_includes_image_tokens_and_role_cap() -> None:
    profile = _exact_profile(ANTHROPIC_MESSAGES, max_output=8192, context=800000)
    plan = resolve_budget(profile, "vision", "off", Defaults(), 8000, system_prompt="", prompt_template=OCR_PROMPT)
    C, S, O = 800000, 256, min(8192, 2048)
    P = OCR_OVERHEAD + 2048
    assert plan.role == "vision_ocr"
    assert plan.visible_output_tokens == O == 2048
    assert plan.thinking_budget_tokens == 0 and plan.request_max_tokens == 2048
    assert plan.image_tokens == 2048
    assert plan.prompt_overhead_tokens == P == 2056
    assert plan.input_token_budget == C - O - S - P == 795640
    assert plan.effective_char_budget == 8000
    assert plan.request_timeout_seconds == 90
    assert plan.map_note_cap_chars == 3989


def test_declared_vision_openai_off_formula_and_default_timeout() -> None:
    profile = _exact_profile(OPENAI_CHAT, context=131072, max_output=8192, levels="openai", modalities=("text", "image"))
    plan = resolve_budget(profile, "vision_ocr", "off", Defaults(), 8000, system_prompt="", prompt_template=OCR_PROMPT)
    C, S, O = 131072, 256, 2048
    P = OCR_OVERHEAD + 2048
    assert plan.protocol == OPENAI_CHAT and plan.role == "vision_ocr"
    assert plan.visible_output_tokens == O and plan.request_max_tokens == O and plan.thinking_budget_tokens == 0
    assert plan.image_tokens == 2048
    assert plan.input_token_budget == C - O - S - P == 126712
    assert plan.request_timeout_seconds == 30


def test_declared_vision_reduces_visible_output_to_vision_cap() -> None:
    defaults = Defaults(vision_max_output_tokens=1024, image_tokens=500, safety_margin_tokens=100, min_input_tokens=64)
    profile = _exact_profile(ANTHROPIC_MESSAGES, context=800000, max_output=8192)
    plan = resolve_budget(profile, "vision", "off", defaults, 0, system_prompt="", prompt_template=OCR_PROMPT)
    O = 1024
    assert plan.visible_output_tokens == O and plan.request_max_tokens == O
    assert plan.image_tokens == 500 and plan.safety_margin_tokens == 100
    assert plan.input_token_budget == 800000 - O - 100 - (OCR_OVERHEAD + 500)
    assert plan.llm_max_chars_setting == 0 and plan.effective_char_budget == plan.input_token_budget
    assert plan.map_note_cap_chars == 4096


def test_small_context_tightens_char_budget_below_legacy_default() -> None:
    profile = _profile(
        OPENAI_CHAT,
        context=8192,
        max_output=2048,
        levels=OPENAI_LEVELS,
    )
    plan = resolve_budget(profile, "summary", "off", Defaults(), 8000, system_prompt="s", prompt_template="{transcript}")
    P = estimate_tokens("s")
    assert P == 1
    I = 8192 - 2048 - 256 - P
    assert plan.mode == "declared"
    assert plan.input_token_budget == I == 5887
    assert plan.effective_char_budget == min(I, 8000) == I < 8000
    assert plan.map_note_cap_chars == max(1, min(4096, (I - 2) // 2 - 10)) == 2932
    assert plan.request_timeout_seconds == 60


def test_llm_max_chars_zero_means_auto_and_caps_note_cap_at_4096() -> None:
    profile = _exact_profile(ANTHROPIC_MESSAGES)
    auto = resolve_budget(profile, "summary", "high", Defaults(), 0, system_prompt=SYSTEM, prompt_template=TEMPLATE)
    I = 800000 - 24576 - 256 - OVERHEAD
    assert auto.llm_max_chars_setting == 0
    assert auto.effective_char_budget == I == 775163
    assert auto.map_note_cap_chars == DECLARED_MAP_NOTE_CAP_MAX == 4096
    # a positive value is a hard user cap, even below the token budget
    capped = resolve_budget(profile, "summary", "high", Defaults(), 1000, system_prompt=SYSTEM, prompt_template=TEMPLATE)
    assert capped.llm_max_chars_setting == 1000 and capped.effective_char_budget == 1000
    assert capped.map_note_cap_chars == max(1, min(4096, (1000 - 2) // 2 - 10)) == 489
    # a cap above the token budget never increases the budget beyond tokens
    generous = resolve_budget(profile, "summary", "high", Defaults(), 10_000_000, system_prompt=SYSTEM, prompt_template=TEMPLATE)
    assert generous.effective_char_budget == I
    assert generous.map_note_cap_chars == 4096


def test_declared_note_cap_keeps_two_notes_within_effective_budget() -> None:
    profile = _exact_profile(ANTHROPIC_MESSAGES)
    for setting in (1, 2, 20, 50, 1000, 8000, 100000, 0):
        plan = resolve_budget(profile, "summary", "off", Defaults(), setting, system_prompt=SYSTEM, prompt_template=TEMPLATE)
        cap = plan.map_note_cap_chars
        assert 1 <= cap <= 4096
        if plan.effective_char_budget >= 2:
            assert cap * 2 <= plan.effective_char_budget or cap == 1


@pytest.mark.parametrize("bad_value", [-1, -100, "8000", None, True, 1.5])
def test_llm_max_chars_validation_rejects_invalid_values(bad_value) -> None:
    profile = _exact_profile(ANTHROPIC_MESSAGES)
    with pytest.raises(ValueError):
        resolve_budget(profile, "summary", "off", Defaults(), bad_value, system_prompt=SYSTEM, prompt_template=TEMPLATE)
    with pytest.raises(ValueError):
        legacy_budget("summary", ANTHROPIC_MESSAGES, "off", bad_value)


def test_context_budget_exhausted_for_small_context_with_reasoning() -> None:
    level_specs = {
        "default": "high",
        "levels": {
            "off": ANTHROPIC_LEVELS["levels"]["off"],
            "high": LevelSpec(wire={"thinking": {"type": "enabled", "budget_tokens": 4096}}, budget_tokens=4096),
        },
    }
    # C=8192: R=2048+4096=6144, S=256, P=5 -> I=1787 which is still >= 128; allowed
    fits = _profile(ANTHROPIC_MESSAGES, context=8192, max_output=2048, levels=level_specs)
    plan = resolve_budget(fits, "summary", "high", Defaults(), 8000, system_prompt=SYSTEM, prompt_template=TEMPLATE)
    assert plan.input_token_budget == 8192 - 6144 - 256 - OVERHEAD == 1787
    assert plan.effective_char_budget == 1787 and plan.map_note_cap_chars == (1787 - 2) // 2 - 10 == 882
    # lowering the window below min_input_tokens exhausts the budget
    profile2 = _profile(ANTHROPIC_MESSAGES, context=6400, max_output=2048, levels=level_specs)
    with pytest.raises(ContextBudgetExhaustedError) as exc2:
        resolve_budget(profile2, "summary", "high", Defaults(), 8000, system_prompt=SYSTEM, prompt_template=TEMPLATE)
    details = exc2.value.details
    assert details["context_window"] == 6400
    assert details["visible_output_tokens"] == 2048
    assert details["thinking_budget_tokens"] == 4096
    assert details["request_max_tokens"] == 2048 + 4096 == 6144
    assert details["safety_margin_tokens"] == 256
    assert details["min_input_tokens"] == 128
    assert details["input_token_budget"] == 6400 - 6144 - 256 - 5 == -5 < 128
    payload = exc2.value.to_dict()
    assert payload["code"] == "context_budget_exhausted" and payload["retryable"] is False and payload["details"]["model_ref"] == "p1/m1"
    assert "Context budget exhausted" in str(exc2.value)


def test_context_budget_boundary_exactly_min_input_tokens_is_allowed() -> None:
    defaults = Defaults(min_input_tokens=128)
    profile = _exact_profile(OPENAI_CHAT, context=8192, max_output=2048, levels="openai")
    # C - O - S - P = 8192 - 2048 - 256 - 1 = 5887 != 128; pick a context that lands exactly on 128
    context = 128 + 2048 + 256 + 1
    exact = _profile(OPENAI_CHAT, context=context, max_output=2048, levels=OPENAI_LEVELS)
    plan = resolve_budget(exact, "summary", "off", defaults, 8000, system_prompt="s", prompt_template="{transcript}")
    assert plan.input_token_budget == 128 and plan.effective_char_budget == 128
    too_small = _profile(OPENAI_CHAT, context=context - 1, max_output=2048, levels=OPENAI_LEVELS)
    with pytest.raises(ContextBudgetExhaustedError):
        resolve_budget(too_small, "summary", "off", defaults, 8000, system_prompt="s", prompt_template="{transcript}")
    with pytest.raises(ContextBudgetExhaustedError):
        resolve_budget(profile, "summary", "off", Defaults(min_input_tokens=99999), 8000, system_prompt=SYSTEM, prompt_template=TEMPLATE)


def test_reasoning_level_unsupported_on_declared_profile() -> None:
    profile = _exact_profile(ANTHROPIC_MESSAGES)
    with pytest.raises(ReasoningLevelUnsupportedError) as exc_info:
        resolve_budget(profile, "summary", "low", Defaults(), 8000, system_prompt=SYSTEM, prompt_template=TEMPLATE)
    error = exc_info.value
    assert error.code == "reasoning_level_unsupported"
    assert error.details["available_levels"] == ["off", "high", "max"]
    assert error.details["requested"] == "low"
    with pytest.raises(ReasoningLevelUnsupportedError):
        resolve_budget(profile, "summary", "turbo", Defaults(), 8000, system_prompt=SYSTEM, prompt_template=TEMPLATE)
    # legacy path keeps its historical clamp (max -> high) instead of catalog strictness
    legacy = legacy_budget("summary", ANTHROPIC_MESSAGES, "max", 8000)
    assert legacy.reasoning_level == "high"


def test_openai_off_wire_is_empty_and_anthropic_off_is_implicitly_disabled() -> None:
    openai = _exact_profile(OPENAI_CHAT, context=131072, levels="openai")
    from app.model_config.schema import ReasoningSpec

    spec = ReasoningSpec(default=openai.reasoning_default, levels=openai.reasoning_levels, available_levels=openai.reasoning_available)
    off_openai = spec.resolve("off", OPENAI_CHAT)
    assert off_openai.budget_tokens == 0 and off_openai.wire == {}
    high_openai = spec.resolve("high", OPENAI_CHAT)
    assert high_openai.wire == {"reasoning_effort": "high"} and high_openai.budget_tokens == 0
    anthropic = _exact_profile(ANTHROPIC_MESSAGES)
    spec2 = ReasoningSpec(default=anthropic.reasoning_default, levels=anthropic.reasoning_levels, available_levels=anthropic.reasoning_available)
    off = spec2.resolve("off", ANTHROPIC_MESSAGES)
    assert off.budget_tokens == 0 and off.wire == {"thinking": {"type": "disabled"}}
    high = spec2.resolve("high", ANTHROPIC_MESSAGES)
    assert high.budget_tokens == 16384 and high.wire == {"thinking": {"type": "enabled", "budget_tokens": 16384}}
    assert spec2.available_levels == ["off", "high", "max"]
    assert spec.available_levels == ["off", "low", "high"]


def test_reasoning_spec_without_declared_wire_uses_implicit_behavior() -> None:
    profile = _profile(ANTHROPIC_MESSAGES, context=32000, max_output=2048, levels=None)
    plan = resolve_budget(profile, "summary", "off", Defaults(), 8000, system_prompt=SYSTEM, prompt_template=TEMPLATE)
    assert plan.reasoning_level == "off" and plan.thinking_budget_tokens == 0 and plan.request_max_tokens == 2048
    with pytest.raises(ReasoningLevelUnsupportedError):
        resolve_budget(profile, "summary", "high", Defaults(), 8000, system_prompt=SYSTEM, prompt_template=TEMPLATE)


def test_declared_timeouts_overrides_and_floor() -> None:
    profile = _profile(
        ANTHROPIC_MESSAGES,
        context=80000,
        max_output=4096,
        levels=ANTHROPIC_LEVELS,
        timeouts=Timeouts(request_seconds=42, reasoning_floor_seconds=300, ocr_frame_seconds=15),
    )
    summary_off = resolve_budget(profile, "summary", "off", Defaults(), 8000, system_prompt=SYSTEM, prompt_template=TEMPLATE)
    assert summary_off.request_timeout_seconds == 42  # model.request_seconds overrides role base
    summary_high = resolve_budget(profile, "summary", "high", Defaults(), 8000, system_prompt=SYSTEM, prompt_template=TEMPLATE)
    assert summary_high.request_timeout_seconds == 300  # max(42, model.reasoning_floor_seconds)
    calibration_off = resolve_budget(profile, "calibration", "off", Defaults(), 8000, system_prompt=SYSTEM, prompt_template=TEMPLATE)
    assert calibration_off.request_timeout_seconds == 42
    calibration_high = resolve_budget(profile, "calibration", "high", Defaults(), 8000, system_prompt=SYSTEM, prompt_template=TEMPLATE)
    assert calibration_high.request_timeout_seconds == 300
    # vision: explicit per-request timeout > model.request_seconds > ocr_frame_seconds > protocol default
    assert resolve_budget(profile, "vision", "off", Defaults(), 8000, system_prompt="", prompt_template=OCR_PROMPT, vision_timeout=7.5).request_timeout_seconds == 7.5
    assert resolve_budget(profile, "vision", "off", Defaults(), 8000, system_prompt="", prompt_template=OCR_PROMPT).request_timeout_seconds == 42
    assert resolve_budget(profile, "vision", "high", Defaults(), 8000, system_prompt="", prompt_template=OCR_PROMPT).request_timeout_seconds == 300
    only_frame = _profile(ANTHROPIC_MESSAGES, context=80000, max_output=4096, levels=ANTHROPIC_LEVELS, timeouts=Timeouts(ocr_frame_seconds=15))
    assert resolve_budget(only_frame, "vision", "off", Defaults(), 8000, system_prompt="", prompt_template=OCR_PROMPT).request_timeout_seconds == 15
    only_frame_openai = _profile(OPENAI_CHAT, context=80000, max_output=4096, levels=OPENAI_LEVELS, timeouts=Timeouts(ocr_frame_seconds=15))
    assert resolve_budget(only_frame_openai, "vision", "off", Defaults(), 8000, system_prompt="", prompt_template=OCR_PROMPT).request_timeout_seconds == 15
    # declared floor comes from defaults when the model doesn't override it
    default_floor = _profile(OPENAI_CHAT, context=80000, max_output=4096, levels=OPENAI_LEVELS)
    assert resolve_budget(default_floor, "summary", "high", Defaults(reasoning_floor_seconds=480), 8000, system_prompt=SYSTEM, prompt_template=TEMPLATE).request_timeout_seconds == 480
    assert resolve_budget(default_floor, "summary", "off", Defaults(reasoning_floor_seconds=480), 8000, system_prompt=SYSTEM, prompt_template=TEMPLATE).request_timeout_seconds == 60


def test_declared_model_without_explicit_output_defaults_from_context_window() -> None:
    provider, model = _provider_and_model(ANTHROPIC_MESSAGES, context=16000, max_output=None, levels=ANTHROPIC_LEVELS)
    assert model.max_output_tokens is None and model.defaulted_fields(Defaults()) == ["max_output_tokens"]
    profile = ModelProfile.from_model(provider, model, Defaults(), model_ref="p1/m1")
    assert profile.max_output_tokens == 4000 == min(8192, max(256, 16000 // 4))
    plan = resolve_budget(profile, "summary", "off", Defaults(), 8000, system_prompt=SYSTEM, prompt_template=TEMPLATE)
    assert plan.visible_output_tokens == 4000 and plan.request_max_tokens == 4000
    assert plan.input_token_budget == 16000 - 4000 - 256 - OVERHEAD
    huge = _profile(ANTHROPIC_MESSAGES, context=100000, max_output=None, levels=ANTHROPIC_LEVELS)
    assert huge.max_output_tokens == 8192
    tiny = _profile(ANTHROPIC_MESSAGES, context=300, max_output=None, levels=ANTHROPIC_LEVELS)
    assert tiny.max_output_tokens == 256  # max(256, 300 // 4) floor


def test_default_prompts_are_used_when_overhead_texts_are_omitted() -> None:
    profile = _exact_profile(ANTHROPIC_MESSAGES)
    implicit = resolve_budget(profile, "summary", "off", Defaults(), 8000)
    explicit = resolve_budget(profile, "summary", "off", Defaults(), 8000, system_prompt="", prompt_template="")
    assert implicit.prompt_overhead_tokens > explicit.prompt_overhead_tokens
    assert explicit.prompt_overhead_tokens == 0
    assert implicit.input_token_budget < explicit.input_token_budget
    vision = resolve_budget(profile, "vision", "off", Defaults(), 8000)
    assert vision.image_tokens == 2048
    from app.model_config.budget import DEFAULT_OCR_PROMPT

    assert vision.prompt_overhead_tokens == estimate_tokens(DEFAULT_OCR_PROMPT) + 2048


def test_custom_defaults_flow_into_budget() -> None:
    defaults = Defaults(max_output_tokens=4096, safety_margin_tokens=512, min_input_tokens=200, image_tokens=1024, vision_max_output_tokens=1500, reasoning_floor_seconds=700)
    # profile defaults (max_output_tokens default) must be derived from the same Defaults instance
    provider, model = _provider_and_model(ANTHROPIC_MESSAGES, context=40000, max_output=None, levels=ANTHROPIC_LEVELS)
    profile = ModelProfile.from_model(provider, model, defaults, model_ref="p1/m1")
    plan = resolve_budget(profile, "summary", "high", defaults, 8000, system_prompt=SYSTEM, prompt_template=TEMPLATE)
    assert plan.visible_output_tokens == 4096  # defaults.max_output_tokens
    assert plan.safety_margin_tokens == 512
    assert plan.input_token_budget == 40000 - (4096 + 16384) - 512 - OVERHEAD
    assert plan.request_timeout_seconds == 700
    vision = resolve_budget(profile, "vision", "off", defaults, 8000, system_prompt="", prompt_template=OCR_PROMPT)
    assert vision.visible_output_tokens == 1500 and vision.image_tokens == 1024


# --------------------------------------------------------------------------- legacy mode
def test_legacy_anthropic_budget_constants_are_preserved() -> None:
    off = legacy_budget("summary", ANTHROPIC_MESSAGES, "off", 8000)
    assert off.mode == "legacy" and off.context_window is None and off.visible_output_tokens is None
    assert off.thinking_budget_tokens == 0 and off.request_max_tokens == 8192
    assert off.input_token_budget is None and off.safety_margin_tokens is None and off.prompt_overhead_tokens is None
    assert off.image_tokens == 0
    assert off.effective_char_budget == 8000 and off.map_note_cap_chars == 800  # legacy _fit_note_cap caps at 800
    assert off.request_timeout_seconds == 60
    high = legacy_budget("summary", ANTHROPIC_MESSAGES, "high", 8000)
    assert high.thinking_budget_tokens == 16384 and high.request_max_tokens == 8192 + 16384 == 24576
    assert high.request_timeout_seconds == 600
    maxi = legacy_budget("summary", ANTHROPIC_MESSAGES, "max", 8000)
    assert maxi.reasoning_level == "high" and maxi.thinking_budget_tokens == 16384 and maxi.request_max_tokens == 24576
    calibration = legacy_budget("calibration", ANTHROPIC_MESSAGES, "off", 8000)
    assert calibration.request_timeout_seconds == 360 and calibration.request_max_tokens == 8192
    assert legacy_budget("calibration", ANTHROPIC_MESSAGES, "high", 8000).request_timeout_seconds == 600


def test_legacy_openai_budget_never_sends_max_tokens_or_budget() -> None:
    off = legacy_budget("summary", OPENAI_CHAT, "off", 8000)
    assert off.mode == "legacy" and off.thinking_budget_tokens == 0 and off.request_max_tokens is None
    assert off.visible_output_tokens is None and off.input_token_budget is None
    assert off.request_timeout_seconds == 60
    high = legacy_budget("summary", OPENAI_CHAT, "high", 8000)
    assert high.reasoning_level == "high" and high.thinking_budget_tokens == 0 and high.request_max_tokens is None
    assert high.request_timeout_seconds == 600
    calibration = legacy_budget("calibration", OPENAI_CHAT, "off", 8000)
    assert calibration.request_timeout_seconds == 360
    assert legacy_budget("calibration", OPENAI_CHAT, "high", 8000).request_timeout_seconds == 600
    # unknown legacy level raises exactly like the baseline normalizer
    with pytest.raises(ValueError):
        legacy_budget("summary", OPENAI_CHAT, "low", 8000)


def test_legacy_fit_note_cap_formula_and_auto_setting() -> None:
    for setting in (1, 2, 20, 50, 800, 1000, 1500, 1610, 1800, 8000, 20000, 0):
        plan = legacy_budget("summary", OPENAI_CHAT, "off", setting)
        effective = max(1, setting)
        assert plan.effective_char_budget == effective
        expected = max(1, min(800, max(1, (effective - 2) // 2) - 10))
        assert plan.map_note_cap_chars == expected
    assert legacy_budget("summary", OPENAI_CHAT, "off", 0).effective_char_budget == 1  # contract: max(1, llm_max_chars)
    assert legacy_budget("summary", OPENAI_CHAT, "off", 8000).map_note_cap_chars == 800  # legacy cap stays 800
    assert legacy_budget("summary", OPENAI_CHAT, "off", 1500).map_note_cap_chars == 739 == min(800, 749 - 10)
    assert legacy_budget("summary", OPENAI_CHAT, "off", 2000).map_note_cap_chars == 800
    assert legacy_budget("summary", OPENAI_CHAT, "off", 20).map_note_cap_chars == 1


def test_legacy_vision_timeouts_and_protocol_defaults() -> None:
    openai = legacy_budget("vision", OPENAI_CHAT, "off", 8000)
    assert openai.role == "vision_ocr" and openai.request_timeout_seconds == 30 and openai.request_max_tokens is None
    anthropic = legacy_budget("vision", ANTHROPIC_MESSAGES, "off", 8000)
    # F-A-19R2: the baseline Anthropic OCR engine sends the fixed OCR constant 2048, so
    # unprofiled (legacy) vision keeps 2048 instead of the summary/calibration 8192.
    assert anthropic.request_timeout_seconds == 90 and anthropic.request_max_tokens == 2048 and anthropic.thinking_budget_tokens == 0
    assert legacy_budget("vision", ANTHROPIC_MESSAGES, "off", 8000, vision_timeout=12).request_timeout_seconds == 12
    assert legacy_budget("vision", OPENAI_CHAT, "off", 8000, vision_timeout=12.5).request_timeout_seconds == 12.5
    high_vision = legacy_budget("vision", ANTHROPIC_MESSAGES, "high", 8000)
    assert high_vision.request_timeout_seconds == 600
    assert high_vision.thinking_budget_tokens == 16384 and high_vision.request_max_tokens == 2048 + 16384
    # summary/calibration legacy Anthropic constants stay 8192 / 8192+16384
    assert legacy_budget("summary", ANTHROPIC_MESSAGES, "off", 8000).request_max_tokens == 8192
    assert legacy_budget("summary", ANTHROPIC_MESSAGES, "high", 8000).request_max_tokens == 8192 + 16384
    assert legacy_budget("calibration", ANTHROPIC_MESSAGES, "high", 8000).request_max_tokens == 8192 + 16384


def test_resolve_budget_uses_legacy_for_none_or_unprofiled_profile() -> None:
    assert resolve_budget(None, "summary", "off", Defaults(), 8000).mode == "legacy"
    unprofiled = ModelProfile(model_ref="x/y", protocol=ANTHROPIC_MESSAGES, context_window=None, max_output_tokens=None, declared=False)
    plan = resolve_budget(unprofiled, "summary", "high", Defaults(), 8000)
    assert plan.mode == "legacy" and plan.model_ref == "x/y" and plan.protocol == ANTHROPIC_MESSAGES
    assert plan.request_max_tokens == 24576 and plan.reasoning_level == "high"
    # legacy ignores declared-only inputs like prompt overhead and defaults
    plan2 = resolve_budget(unprofiled, "summary", "high", Defaults(image_tokens=999, safety_margin_tokens=999), 8000, system_prompt="long" * 100, prompt_template="{transcript}")
    assert plan2.to_dict() == plan.to_dict()
    # unprofiled vision on an anthropic model stays legacy (no image_tokens added)
    vision = resolve_budget(unprofiled, "vision", "off", Defaults(), 8000)
    assert vision.mode == "legacy" and vision.image_tokens == 0 and vision.request_timeout_seconds == 90


def test_resolve_budget_rejects_unknown_protocol_for_declared_profiles() -> None:
    profile = ModelProfile(model_ref="p/m", protocol="magic_protocol", context_window=8000, max_output_tokens=1000, declared=True)
    with pytest.raises(ValueError):
        resolve_budget(profile, "summary", "off", Defaults(), 8000)
    # legacy treats unknown protocol as OpenAI-compatible defaults (no max_tokens)
    legacy = legacy_budget("summary", "magic_protocol", "off", 8000)
    assert legacy.protocol == OPENAI_CHAT and legacy.request_max_tokens is None


def test_combined_char_budget_takes_smallest_declared_only() -> None:
    big = resolve_budget(_exact_profile(OPENAI_CHAT, context=131072, levels="openai"), "summary", "off", Defaults(), 0, system_prompt="", prompt_template="")
    small = resolve_budget(_profile(OPENAI_CHAT, context=8192, max_output=2048, levels=OPENAI_LEVELS), "summary", "off", Defaults(), 0, system_prompt="s", prompt_template="{transcript}")
    cheap = legacy_budget("summary", OPENAI_CHAT, "off", 500)
    assert combined_char_budget([big, small, cheap]) == min(big.effective_char_budget, small.effective_char_budget) == small.effective_char_budget
    assert combined_char_budget([cheap]) is None
    assert combined_char_budget([]) is None
    from app.model_config.budget import BudgetPlan as Plan

    assert isinstance(small, Plan)


def test_catalog_resolved_budgets_match_formula_for_shipped_catalog() -> None:
    loaded = load_catalog(REPO_ROOT / "configs" / "models" / "catalog.json")
    catalog = loaded.catalog
    assert catalog is not None
    summary = resolve_role(catalog, "summary", environ={}, repo_root=REPO_ROOT)
    assert summary.budget is not None and summary.budget.mode == "declared"
    # the default prompt texts drive overhead; verify the invariants rather than a magic number
    plan = summary.budget
    assert plan.context_window == 800000 and plan.visible_output_tokens == 8192 and plan.thinking_budget_tokens == 16384
    assert plan.request_max_tokens == 24576 and plan.safety_margin_tokens == 256
    assert plan.prompt_overhead_tokens > 0
    assert plan.input_token_budget == 800000 - 24576 - 256 - plan.prompt_overhead_tokens
    assert plan.input_token_budget > 700000
    assert plan.effective_char_budget == 8000 and plan.map_note_cap_chars == 3989
    assert plan.request_timeout_seconds == 600
    vision = resolve_role(catalog, "vision", environ={}, repo_root=REPO_ROOT)
    assert vision.budget is not None
    vp = vision.budget
    assert vp.role == "vision_ocr" and vp.visible_output_tokens == 2048 and vp.request_max_tokens == 2048
    assert vp.thinking_budget_tokens == 0 and vp.image_tokens == 2048
    assert vp.prompt_overhead_tokens >= 2048
    assert vp.input_token_budget == 800000 - 2048 - 256 - vp.prompt_overhead_tokens
    assert vp.request_timeout_seconds == 90
    # zero setting frees the char budget for the same selected model
    auto = resolve_role(catalog, "summary", environ={}, repo_root=REPO_ROOT, llm_max_chars=0)
    assert auto.budget is not None and auto.budget.effective_char_budget == auto.budget.input_token_budget
    assert auto.budget.map_note_cap_chars == 4096
