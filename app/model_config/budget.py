from __future__ import annotations

import copy
import math
from dataclasses import dataclass, field
from typing import Any, Mapping

from ..exceptions import VividError
from .schema import (
    ANTHROPIC_MESSAGES,
    OPENAI_CHAT,
    Compat,
    Defaults,
    LevelSpec,
    Model,
    Provider,
    ReasoningSpec,
    Timeouts,
    canonical_protocol,
    legacy_reasoning_level,
    normalize_reasoning_level,
)

"""Context / output / reasoning budget planning for ``vivid-model-config/2``.

All functions are pure and deterministic (no I/O, no network). The legacy
branch reproduces the baseline Vivid constants exactly so existing request
shapes and tests stay unchanged.
"""

TOKEN_ESTIMATOR_ID = "vivid_tokens_v1"
ROLES: tuple[str, ...] = ("summary", "calibration", "vision_ocr")
ROLE_ALIASES: dict[str, str] = {
    "summary": "summary",
    "calibration": "calibration",
    "vision": "vision_ocr",
    "vision_ocr": "vision_ocr",
    "ocr": "vision_ocr",
}

# Legacy (baseline) constants — used only in legacy mode.
LEGACY_SUMMARY_TIMEOUT = 60
LEGACY_CALIBRATION_TIMEOUT = 360
LEGACY_VISION_TIMEOUT_OPENAI = 30
LEGACY_VISION_TIMEOUT_ANTHROPIC = 90
LEGACY_REASONING_FLOOR = 600
LEGACY_ANTHROPIC_OUTPUT_TOKENS = 8192
LEGACY_ANTHROPIC_OCR_OUTPUT_TOKENS = 2048
LEGACY_ANTHROPIC_HIGH_BUDGET = 16384
LEGACY_MAX_CHARS_DEFAULT = 8000
LEGACY_FIT_NOTE_CAP = 800
DECLARED_MAP_NOTE_CAP_MAX = 4096
HIGH_REASONING_BUDGET_TOKENS = 16384

DEFAULT_OCR_PROMPT = "只返回画面中的可读字幕文本。如果没有字幕，返回空字符串。"


class BudgetError(VividError):
    code = "budget_error"


class ContextBudgetExhaustedError(BudgetError):
    """Declared model context cannot fit output + safety margin + prompt overhead + min input."""

    code = "context_budget_exhausted"

    def __init__(self, message: str, *, details: dict[str, Any]) -> None:
        super().__init__(message)
        self.details = dict(details)

    def to_dict(self) -> dict[str, Any]:
        return {"code": self.code, "message": str(self), "retryable": False, "details": copy.deepcopy(self.details)}


class ReasoningLevelUnsupportedError(BudgetError):
    code = "reasoning_level_unsupported"

    def __init__(self, message: str, *, details: dict[str, Any]) -> None:
        super().__init__(message)
        self.details = dict(details)

    def to_dict(self) -> dict[str, Any]:
        return {"code": self.code, "message": str(self), "retryable": False, "details": copy.deepcopy(self.details)}


# --------------------------------------------------------------------------- token estimator
def _is_cjk(code_point: int) -> bool:
    return (
        0x3400 <= code_point <= 0x9FFF
        or 0xF900 <= code_point <= 0xFAFF
        or 0x3040 <= code_point <= 0x30FF
    )


def estimate_tokens(text: str | None) -> int:
    """vivid_tokens_v1: ceil(cjk_chars * 1.0 + other_chars * 0.3)."""
    if not text:
        return 0
    value = str(text)
    cjk = sum(1 for ch in value if _is_cjk(ord(ch)))
    # other_chars is approximated in UTF-16 code units (emoji count as 2), per contract §4.1.
    utf16_units = len(value.encode("utf-16-le", "surrogatepass")) // 2
    other = utf16_units - cjk
    return int(math.ceil(cjk * 1.0 + other * 0.3))


def template_without_placeholder(template: str | None) -> str:
    if not template:
        return ""
    return str(template).replace("{transcript}", "")


def prompt_overhead_tokens(system_prompt: str | None, prompt_template: str | None) -> int:
    """Overhead estimate: system prompt + template text without the transcript placeholder."""
    return estimate_tokens(system_prompt or "") + estimate_tokens(template_without_placeholder(prompt_template))


def normalize_role(role: str) -> str:
    key = str(role or "").strip().lower()
    if key not in ROLE_ALIASES:
        raise ValueError(f"Unknown model role: {role!r} (expected summary, calibration or vision)")
    return ROLE_ALIASES[key]


def default_role_prompts(role: str) -> tuple[str, str]:
    """Return (system_prompt, prompt_template) defaults used for preview overhead."""
    normalized = normalize_role(role)
    try:
        if normalized == "summary":
            from ..subsystems.summary.models import DEFAULT_SUMMARY_SYSTEM_PROMPT, DEFAULT_SUMMARY_USER_PROMPT

            return DEFAULT_SUMMARY_SYSTEM_PROMPT, DEFAULT_SUMMARY_USER_PROMPT
        if normalized == "calibration":
            from ..subsystems.summary.resolver import (
                DEFAULT_CALIBRATION_CN_SYSTEM_PROMPT,
                DEFAULT_CALIBRATION_CN_USER_PROMPT,
            )

            return DEFAULT_CALIBRATION_CN_SYSTEM_PROMPT, DEFAULT_CALIBRATION_CN_USER_PROMPT
    except Exception:  # pragma: no cover - fallback constants keep planning deterministic
        if normalized == "summary":
            return (
                "You summarize video transcripts for a Chinese quickread workflow. "
                "Return valid JSON only with keys title, overview, core_points, controversies, action_suggestions and playful_comment.",
                "请根据下面的逐字稿，输出中文总结。\n\nTranscript:\n{transcript}",
            )
        return (
            "You are a transcript editor. Produce a polished, well-formatted Chinese article.",
            "请根据下面的原始逐字稿，生成中文校准版：\n\nTranscript:\n{transcript}",
        )
    return "", DEFAULT_OCR_PROMPT


# --------------------------------------------------------------------------- profile / plan
@dataclass(slots=True)
class ModelProfile:
    """Capability profile used by the budget planner.

    ``context_window is None`` means unprofiled (legacy behaviour).
    """

    model_ref: str = ""
    protocol: str = OPENAI_CHAT
    context_window: int | None = None
    max_output_tokens: int | None = None  # effective visible output cap (declared or defaulted)
    input_modalities: tuple[str, ...] = ("text",)
    reasoning_default: str = "off"
    reasoning_levels: dict[str, LevelSpec] = field(default_factory=dict)
    reasoning_available: list[str] = field(default_factory=lambda: ["off"])
    timeouts: Timeouts = field(default_factory=Timeouts)
    compat: Compat = field(default_factory=Compat)
    declared: bool = True

    @classmethod
    def from_model(
        cls, provider: Provider, model: Model, defaults: Defaults, *, model_ref: str | None = None
    ) -> "ModelProfile":
        spec = _reasoning_spec(provider, model)
        protocol = canonical_protocol(provider.api) or OPENAI_CHAT
        compat = Compat.merge(protocol, provider.compat, model.compat)
        ref = model_ref or f"{provider.id}/{model.id}"
        if not model.declared:
            return cls(
                model_ref=ref,
                protocol=protocol,
                context_window=None,
                max_output_tokens=None,
                input_modalities=tuple(model.input_modalities or []),
                reasoning_default=spec.default,
                reasoning_levels=spec.levels,
                reasoning_available=spec.available_levels,
                timeouts=model.timeouts,
                compat=compat,
                declared=False,
            )
        return cls(
            model_ref=ref,
            protocol=protocol,
            context_window=int(model.context_window),  # type: ignore[arg-type]
            max_output_tokens=model.effective_max_output_tokens(defaults),
            input_modalities=tuple(model.input_modalities or ["text"]),
            reasoning_default=spec.default,
            reasoning_levels=spec.levels,
            reasoning_available=spec.available_levels,
            timeouts=model.timeouts,
            compat=compat,
            declared=True,
        )

    def public_capabilities(self, defaults: Defaults | None = None) -> dict[str, Any]:
        del defaults
        return {
            "context_window": self.context_window,
            "max_output_tokens": self.max_output_tokens,
            "input_modalities": list(self.input_modalities),
            "available_levels": list(self.reasoning_available),
            "default_reasoning": self.reasoning_default,
        }


def _reasoning_spec(provider: Provider, model: Model) -> ReasoningSpec:
    protocol = canonical_protocol(provider.api) or OPENAI_CHAT
    levels: dict[str, LevelSpec] = {}
    for name, spec in model.reasoning.levels.items():
        normalized = normalize_reasoning_level(name)
        if normalized is None:
            continue
        levels[normalized] = spec
    default = model.reasoning.default_level()
    if default != "off" and default not in levels:
        default = "off"
    available = ["off"] + [lvl for lvl in ("low", "medium", "high", "xhigh", "max") if lvl in levels]
    available.extend(sorted(lvl for lvl in levels if lvl not in available))
    return ReasoningSpec(default=default, levels=levels, available_levels=available)


@dataclass(slots=True)
class BudgetPlan:
    mode: str  # "declared" | "legacy"
    role: str
    model_ref: str
    protocol: str
    reasoning_level: str
    context_window: int | None
    visible_output_tokens: int | None
    thinking_budget_tokens: int
    request_max_tokens: int | None
    safety_margin_tokens: int | None
    prompt_overhead_tokens: int | None
    image_tokens: int
    input_token_budget: int | None
    llm_max_chars_setting: int
    effective_char_budget: int
    map_note_cap_chars: int
    request_timeout_seconds: int | float

    def to_dict(self) -> dict[str, Any]:
        return {
            "mode": self.mode,
            "role": self.role,
            "model_ref": self.model_ref,
            "protocol": self.protocol,
            "reasoning_level": self.reasoning_level,
            "context_window": self.context_window,
            "visible_output_tokens": self.visible_output_tokens,
            "thinking_budget_tokens": int(self.thinking_budget_tokens),
            "request_max_tokens": self.request_max_tokens,
            "safety_margin_tokens": self.safety_margin_tokens,
            "prompt_overhead_tokens": self.prompt_overhead_tokens,
            "image_tokens": int(self.image_tokens),
            "input_token_budget": self.input_token_budget,
            "llm_max_chars_setting": int(self.llm_max_chars_setting),
            "effective_char_budget": int(self.effective_char_budget),
            "map_note_cap_chars": int(self.map_note_cap_chars),
            "request_timeout_seconds": self.request_timeout_seconds,
        }


def _validate_llm_max_chars(llm_max_chars: Any) -> int:
    if isinstance(llm_max_chars, bool) or not isinstance(llm_max_chars, int):
        raise ValueError("llm_max_chars must be an integer >= 0 (0 = auto)")
    if llm_max_chars < 0:
        raise ValueError("llm_max_chars must be >= 0 (0 = auto)")
    return int(llm_max_chars)


def _legacy_fit_note_cap(max_chars: int) -> int:
    half = max(1, (max_chars - 2) // 2)
    return max(1, min(LEGACY_FIT_NOTE_CAP, half - 10))


def _number(value: float) -> int | float:
    as_int = int(value)
    return as_int if float(as_int) == float(value) else float(value)


def _declared_timeout(
    role: str, level: str, timeouts: Timeouts, defaults: Defaults, protocol: str, vision_timeout: int | float | None
) -> int | float:
    if role == "vision_ocr":
        if vision_timeout is not None:
            base: int | float = vision_timeout
        elif timeouts.request_seconds is not None:
            base = timeouts.request_seconds
        elif timeouts.ocr_frame_seconds is not None:
            base = timeouts.ocr_frame_seconds
        else:
            base = LEGACY_VISION_TIMEOUT_ANTHROPIC if protocol == ANTHROPIC_MESSAGES else LEGACY_VISION_TIMEOUT_OPENAI
    else:
        if timeouts.request_seconds is not None:
            base = timeouts.request_seconds
        else:
            base = LEGACY_SUMMARY_TIMEOUT if role == "summary" else LEGACY_CALIBRATION_TIMEOUT
    if level != "off":
        floor = timeouts.reasoning_floor_seconds if timeouts.reasoning_floor_seconds is not None else defaults.reasoning_floor_seconds
        base = max(base, floor)
    return _number(base)


def legacy_budget(
    role: str,
    protocol: str | None,
    reasoning_level: str | None,
    llm_max_chars: int,
    *,
    model_ref: str = "",
    vision_timeout: int | float | None = None,
) -> BudgetPlan:
    """Baseline-compatible plan for unprofiled models / no catalog."""
    normalized_role = normalize_role(role)
    proto = canonical_protocol(protocol) or OPENAI_CHAT
    setting = _validate_llm_max_chars(llm_max_chars)
    level = legacy_reasoning_level(reasoning_level) if reasoning_level is not None else "off"
    # contract §4.2 legacy: effective_char_budget = max(1, llm_max_chars); "0 = auto" is a declared-mode feature
    effective_chars = max(1, setting)
    if normalized_role == "vision_ocr":
        base: int | float
        if vision_timeout is not None:
            base = vision_timeout
        else:
            base = LEGACY_VISION_TIMEOUT_ANTHROPIC if proto == ANTHROPIC_MESSAGES else LEGACY_VISION_TIMEOUT_OPENAI
    elif normalized_role == "summary":
        base = LEGACY_SUMMARY_TIMEOUT
    else:
        base = LEGACY_CALIBRATION_TIMEOUT
    if level != "off":
        base = max(base, LEGACY_REASONING_FLOOR)
    if proto == ANTHROPIC_MESSAGES:
        budget = LEGACY_ANTHROPIC_HIGH_BUDGET if level != "off" else 0
        if normalized_role == "vision_ocr":
            # Baseline Anthropic OCR sends a fixed visible-output allowance of 2048
            # (ANTHROPIC_OCR_MAX_TOKENS), not the summary/calibration 8192. Unprofiled
            # catalog vision must keep that legacy OCR wire constant.
            output_budget = LEGACY_ANTHROPIC_OCR_OUTPUT_TOKENS
        else:
            output_budget = LEGACY_ANTHROPIC_OUTPUT_TOKENS
        request_max_tokens: int | None = output_budget + budget
    else:
        budget = 0
        request_max_tokens = None
    return BudgetPlan(
        mode="legacy",
        role=normalized_role,
        model_ref=model_ref or "legacy",
        protocol=proto,
        reasoning_level=level,
        context_window=None,
        visible_output_tokens=None,
        thinking_budget_tokens=budget,
        request_max_tokens=request_max_tokens,
        safety_margin_tokens=None,
        prompt_overhead_tokens=None,
        image_tokens=0,
        input_token_budget=None,
        llm_max_chars_setting=setting,
        effective_char_budget=effective_chars,
        map_note_cap_chars=_legacy_fit_note_cap(effective_chars),
        request_timeout_seconds=_number(base),
    )


def resolve_budget(
    profile: ModelProfile | None,
    role: str,
    reasoning_level: str | None,
    defaults: Defaults | None,
    llm_max_chars: int,
    *,
    model_ref: str = "",
    system_prompt: str | None = None,
    prompt_template: str | None = None,
    vision_timeout: int | float | None = None,
) -> BudgetPlan:
    """Plan the request budget for one role/model.

    Declared profile (``context_window`` set): C/O/B/R/S/P/K formulas from the
    contract §4.2. Legacy (profile None / unprofiled): baseline constants.
    """
    normalized_role = normalize_role(role)
    effective_defaults = defaults if isinstance(defaults, Defaults) else Defaults()
    setting = _validate_llm_max_chars(llm_max_chars)
    if profile is None or not getattr(profile, "declared", True) or profile.context_window is None:
        protocol = profile.protocol if profile is not None else OPENAI_CHAT
        return legacy_budget(
            normalized_role,
            protocol,
            reasoning_level,
            setting,
            model_ref=model_ref or (profile.model_ref if profile is not None else ""),
            vision_timeout=vision_timeout,
        )
    protocol = canonical_protocol(profile.protocol)
    if protocol is None:
        raise ValueError(f"Unsupported protocol in model profile: {profile.protocol!r}")
    spec = ReasoningSpec(
        default=profile.reasoning_default,
        levels=profile.reasoning_levels,
        available_levels=profile.reasoning_available,
    )
    requested = reasoning_level if reasoning_level is not None else spec.default
    normalized_level = normalize_reasoning_level(requested) if requested is not None else None
    if normalized_level is None or (normalized_level != "off" and normalized_level not in spec.levels) or normalized_level not in spec.available_levels:
        raise ReasoningLevelUnsupportedError(
            f"Reasoning level {reasoning_level!r} is not supported by {profile.model_ref or 'model'} "
            f"(available: {', '.join(spec.available_levels)})",
            details={
                "model_ref": profile.model_ref or model_ref,
                "requested": reasoning_level,
                "available_levels": list(spec.available_levels),
            },
        )
    plan = spec.resolve(normalized_level, protocol)
    level = plan.level
    thinking_budget = int(plan.budget_tokens or 0) if protocol == ANTHROPIC_MESSAGES else 0

    if profile.max_output_tokens is None:
        raise ValueError("declared model profile is missing an effective max_output_tokens")
    max_output = int(profile.max_output_tokens)
    if normalized_role == "vision_ocr":
        visible_output = min(max_output, int(effective_defaults.vision_max_output_tokens))
    else:
        visible_output = max_output
    if visible_output < 1:
        raise ValueError("visible output budget must be >= 1")
    request_max_tokens = visible_output + thinking_budget if protocol == ANTHROPIC_MESSAGES else visible_output
    context_window = int(profile.context_window)
    safety = int(effective_defaults.safety_margin_tokens)
    if system_prompt is None or prompt_template is None:
        default_system, default_template = default_role_prompts(normalized_role)
        actual_system = default_system if system_prompt is None else system_prompt
        actual_template = default_template if prompt_template is None else prompt_template
    else:
        actual_system, actual_template = system_prompt, prompt_template
    overhead = prompt_overhead_tokens(actual_system, actual_template)
    image_tokens = int(effective_defaults.image_tokens) if normalized_role == "vision_ocr" else 0
    prompt_cost = overhead + image_tokens
    input_budget = context_window - request_max_tokens - safety - prompt_cost
    if input_budget < int(effective_defaults.min_input_tokens):
        details = {
            "model_ref": profile.model_ref or model_ref,
            "role": normalized_role,
            "protocol": protocol,
            "reasoning_level": level,
            "context_window": context_window,
            "visible_output_tokens": visible_output,
            "thinking_budget_tokens": thinking_budget,
            "request_max_tokens": request_max_tokens,
            "safety_margin_tokens": safety,
            "prompt_overhead_tokens": prompt_cost,
            "image_tokens": image_tokens,
            "min_input_tokens": int(effective_defaults.min_input_tokens),
            "input_token_budget": input_budget,
        }
        raise ContextBudgetExhaustedError(
            f"Context budget exhausted for {profile.model_ref or model_ref}: "
            f"input token budget {input_budget} < min_input_tokens {effective_defaults.min_input_tokens}",
            details=details,
        )
    effective_chars = min(input_budget, setting) if setting > 0 else input_budget
    map_note_cap = max(1, min(DECLARED_MAP_NOTE_CAP_MAX, (effective_chars - 2) // 2 - 10))
    timeout = _declared_timeout(
        normalized_role, level, profile.timeouts or Timeouts(), effective_defaults, protocol, vision_timeout
    )
    return BudgetPlan(
        mode="declared",
        role=normalized_role,
        model_ref=profile.model_ref or model_ref,
        protocol=protocol,
        reasoning_level=level,
        context_window=context_window,
        visible_output_tokens=visible_output,
        thinking_budget_tokens=thinking_budget,
        request_max_tokens=request_max_tokens,
        safety_margin_tokens=safety,
        prompt_overhead_tokens=prompt_cost,
        image_tokens=image_tokens,
        input_token_budget=input_budget,
        llm_max_chars_setting=setting,
        effective_char_budget=effective_chars,
        map_note_cap_chars=map_note_cap,
        request_timeout_seconds=timeout,
    )


def combined_char_budget(plans: list[BudgetPlan] | tuple[BudgetPlan, ...]) -> int | None:
    """Smallest effective char budget among declared plans (None when no declared plans)."""
    declared = [int(plan.effective_char_budget) for plan in plans if plan.mode == "declared"]
    if not declared:
        return None
    return min(declared)
