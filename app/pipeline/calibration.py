from __future__ import annotations

from typing import Any, Callable

from ..adapters.llm import LlmAdapter, TextRunResult, fallback_calibration
from ..models.calibration import CalibrationResult
from ..models.runtime import RuntimeOptions
from ..models.summary import (
    DegradationCoverage,
    DegradationInfo,
    DegradationReason,
    rule_based_degradation,
)
from ..subsystems.summary.resolver import (
    build_calibration_prompt_configs,
    build_summary_provider_configs,
)
from ..utils.text import split_text_for_llm

QuickreadEventCallback = Callable[[str, str, dict[str, Any] | None], None]


def calibrate_transcript(
    options: RuntimeOptions,
    transcript: str,
    event_callback: QuickreadEventCallback | None = None,
    resume_cn_text: str | None = None,
    checkpoint_callback: Callable[[dict[str, Any]], None] | None = None,
) -> CalibrationResult:
    cn_prompt, en_prompt = build_calibration_prompt_configs(options)
    providers = build_summary_provider_configs(
        options,
        role="calibration",
        system_prompt=cn_prompt.system_prompt,
        prompt_template=cn_prompt.user_prompt_template,
    )
    budgets = {
        provider.provider_id: provider.budget
        for provider in providers
        if getattr(provider, "budget", None) is not None
    }
    adapter = LlmAdapter(
        providers=providers,
        llm_max_chars=options.llm_max_chars,
        summary_system_prompt="",
        summary_user_prompt="",
        event_callback=event_callback,
        budgets=budgets,
    )
    # CONTRACT §4.3: calibration chunking and the adapter's single-vs-hierarchical threshold
    # share the exact same max_chars (declared K_eff or legacy llm_max_chars).
    max_chars = adapter.max_chars
    total = len(transcript)
    expected_chunks = _expected_chunks(transcript, max_chars)
    long_form = expected_chunks > 1
    if long_form:
        _emit_event(
            event_callback,
            "calibration_hierarchical_started",
            "逐字稿超出单次预算，校准按有界分块覆盖全文",
            {
                "strategy": "hierarchical",
                "input_chars": total,
                "llm_max_chars": max_chars,
                "chunks_total": expected_chunks,
            },
        )

    reasons: list[DegradationReason] = []
    truncated = False
    cn_partial = False
    if long_form:
        reasons.append(
            DegradationReason(
                code="input_exceeds_single_pass_budget",
                message=(
                    f"逐字稿 {total} 字符超出单次预算 {max_chars} 字符，"
                    f"校准按 {expected_chunks} 个分块覆盖全文"
                ),
                informational=True,
            )
        )

    # ---------------------------------------------------------------- Chinese
    cn_outcome: TextRunResult | None = None
    if resume_cn_text is not None:
        cn_text = resume_cn_text
        cn_spans: list[tuple[int, int]] = [(0, total)]
        cn_chunks_total = expected_chunks
        cn_chunks_used = expected_chunks
        cn_provider_name: str | None = None
    else:
        _emit_event(
            event_callback,
            "calibration_cn_provider",
            "开始调用校准模型（中文）",
            {"prompt_id": cn_prompt.prompt_id},
        )
        cn_outcome = adapter.request_text_detailed(
            system_prompt=cn_prompt.system_prompt,
            user_prompt_template=cn_prompt.user_prompt_template,
            transcript=transcript,
            language="zh",
        )
        if cn_outcome.provider is None:
            return _calibration_fallback(
                transcript,
                total=total,
                failures=cn_outcome.failures,
                event_callback=event_callback,
                language="zh",
            )
        cn_text = cn_outcome.text
        cn_spans = cn_outcome.covered_spans
        cn_chunks_total = cn_outcome.chunks_total
        cn_chunks_used = len(cn_outcome.chunks_ok)
        cn_provider_name = cn_outcome.provider_name
        if cn_outcome.complete:
            if checkpoint_callback is not None:
                checkpoint_callback({"calibration_cn_text": cn_text})
        else:
            truncated = True
            cn_partial = True
            reasons.append(
                DegradationReason(
                    code="calibration_partial",
                    message=(
                        f"中文校准仅完成部分分块：{cn_chunks_used}/{cn_chunks_total} 个分块成功"
                        '（language: "zh"）；未覆盖内容已丢弃并显式标记'
                    ),
                )
            )
            _emit_event(
                event_callback,
                "calibration_partial",
                "中文校准仅完成部分分块，未覆盖内容已显式标记",
                {
                    "language": "zh",
                    "chunks_total": cn_chunks_total,
                    "chunks_used": cn_chunks_used,
                    "failures": [dict(item) for item in cn_outcome.failures],
                },
            )
    _emit_event(event_callback, "calibration_cn_completed", "中文校准完成")

    # ----------------------------------------------------------------- English
    _emit_event(
        event_callback,
        "calibration_en_provider",
        "开始调用校准模型（英文）",
        {"prompt_id": en_prompt.prompt_id},
    )
    en_outcome = adapter.request_text_detailed(
        system_prompt=en_prompt.system_prompt,
        user_prompt_template=en_prompt.user_prompt_template,
        transcript=transcript,
        language="en",
    )
    en_reasons: list[DegradationReason] = []
    en_truncated = False
    if en_outcome.provider is None:
        en_text = ""
        en_spans: list[tuple[int, int]] = []
        en_chunks_used = 0
        _emit_event(
            event_callback,
            "calibration_failed",
            "英文校准生成失败，已保留中文校准",
            {
                "error_type": "VividError",
                "error": "calibration en failed: " + _failure_message(en_outcome.failures),
                "language": "en",
                "provider_attempts": [dict(item) for item in en_outcome.failures],
            },
        )
        en_reasons.append(
            DegradationReason(
                code="calibration_partial",
                message='英文校准生成失败，已保留中文校准（language: "en"）',
            )
        )
    else:
        en_text = en_outcome.text
        en_spans = en_outcome.covered_spans
        en_chunks_used = len(en_outcome.chunks_ok)
        if not en_outcome.complete:
            en_truncated = True
            en_reasons.append(
                DegradationReason(
                    code="calibration_partial",
                    message=(
                        f"英文校准仅完成部分分块：{en_chunks_used}/{en_outcome.chunks_total} 个分块成功"
                        '（language: "en"）；未覆盖内容已丢弃并显式标记'
                    ),
                )
            )
            _emit_event(
                event_callback,
                "calibration_partial",
                "英文校准仅完成部分分块，未覆盖内容已显式标记",
                {
                    "language": "en",
                    "chunks_total": en_outcome.chunks_total,
                    "chunks_used": en_chunks_used,
                    "failures": [dict(item) for item in en_outcome.failures],
                },
            )
        _emit_event(event_callback, "calibration_en_completed", "英文校准完成")

    truncated = truncated or en_truncated
    reasons.extend(en_reasons)
    covered_chars = _intersection_length(cn_spans, en_spans)
    chunks_total = cn_chunks_total + en_outcome.chunks_total
    chunks_used = cn_chunks_used + en_chunks_used
    complete = covered_chars == total and not cn_partial and not en_reasons
    degradation = DegradationInfo(
        degraded=False,
        provider_fallback=False,
        strategy="hierarchical" if long_form else "single_pass",
        truncated=truncated,
        coverage=DegradationCoverage(
            complete=complete,
            chunks_total=chunks_total,
            chunks_used=chunks_used,
            input_chars=total,
            covered_chars=covered_chars,
        ),
        reasons=reasons,
        legacy=False,
    ).normalized()

    provider_name = (
        en_outcome.provider_name
        or cn_provider_name
        or (providers[0].provider_name if providers else None)
        or "unknown"
    )
    result = CalibrationResult(
        cn_text=cn_text,
        en_text=en_text,
        provider=provider_name,
        degradation=degradation,
    )
    if degradation.degraded:
        if truncated:
            _emit_event(
                event_callback,
                "calibration_truncated",
                "校准仅覆盖部分分块，未覆盖内容已丢弃（已显式标记）",
                {"degradation": degradation.to_dict(), "covered_chars": covered_chars, "input_chars": total},
            )
        _emit_event(
            event_callback,
            "calibration_degraded",
            "校准降级：部分语言或分块未覆盖完整逐字稿",
            {"provider": result.provider, "degradation": degradation.to_dict()},
        )
    _emit_event(
        event_callback,
        "calibration_provider_completed",
        "校准模型返回结果",
        {"provider": result.provider, "degradation": degradation.to_dict()},
    )
    return result


def _calibration_fallback(
    transcript: str,
    *,
    total: int,
    failures: list[dict[str, Any]],
    event_callback: QuickreadEventCallback | None,
    language: str,
) -> CalibrationResult:
    error_message = "calibration cn failed: " + _failure_message(failures)
    _emit_event(
        event_callback,
        "calibration_failed",
        "校准文本生成失败，跳过校准",
        {
            "error_type": "VividError",
            "error": error_message,
            "language": language,
            "provider_attempts": [dict(item) for item in failures],
        },
    )
    if failures:
        reason_code = "calibration_provider_failed"
        reason_message = f"全部 {len(failures)} 次校准模型调用失败，已使用规则回退（原文直出）"
    else:
        reason_code = "calibration_provider_not_configured"
        reason_message = "未配置可用的校准模型 provider，已使用规则回退（原文直出）"
    degradation = rule_based_degradation(
        total,
        reason_code=reason_code,
        reason_message=reason_message,
    )
    result = fallback_calibration(transcript, degradation=degradation)
    attempts = [dict(item) for item in failures]
    _emit_event(
        event_callback,
        "calibration_fallback_used",
        "校准模型全部失败或未配置，已使用规则回退（非 AI 校准）",
        {
            "fallback": "rule_based",
            "provider": result.provider,
            "language": language,
            "failure_count": len(attempts),
            "provider_attempts": attempts,
            "error_categories": sorted({str(item.get("error_type")) for item in attempts}),
            "reasons": [reason.to_dict() for reason in degradation.reasons],
            "degradation": degradation.to_dict(),
        },
    )
    _emit_event(
        event_callback,
        "calibration_degraded",
        "校准降级：规则回退",
        {"provider": result.provider, "degradation": degradation.to_dict()},
    )
    _emit_event(
        event_callback,
        "calibration_provider_completed",
        "校准模型返回结果",
        {"provider": result.provider, "degradation": degradation.to_dict()},
    )
    return result


def _expected_chunks(transcript: str, max_chars: int) -> int:
    text = transcript if isinstance(transcript, str) else str(transcript or "")
    if len(text.strip()) <= max_chars:
        return 1
    return len(split_text_for_llm(text, max_chars))


def _failure_message(failures: list[dict[str, Any]]) -> str:
    parts = [
        f"{item.get('provider_name')} {item.get('model')}: {item.get('message')}"
        for item in failures
    ]
    return "; ".join(parts) if parts else "no provider attempts were made"


def _merged_spans(spans: list[tuple[int, int]]) -> list[tuple[int, int]]:
    ordered = sorted((max(0, int(start)), max(0, int(end))) for start, end in spans if end > start)
    merged: list[tuple[int, int]] = []
    for start, end in ordered:
        if merged and start <= merged[-1][1]:
            merged[-1] = (merged[-1][0], max(merged[-1][1], end))
        else:
            merged.append((start, end))
    return merged


def _intersection_length(left: list[tuple[int, int]], right: list[tuple[int, int]]) -> int:
    a = _merged_spans(left)
    b = _merged_spans(right)
    total = 0
    i = 0
    j = 0
    while i < len(a) and j < len(b):
        low = max(a[i][0], b[j][0])
        high = min(a[i][1], b[j][1])
        if high > low:
            total += high - low
        if a[i][1] < b[j][1]:
            i += 1
        else:
            j += 1
    return total


def _emit_event(
    callback: QuickreadEventCallback | None,
    stage: str,
    message: str,
    data: dict[str, Any] | None = None,
) -> None:
    if callback is None:
        return
    callback(stage, message, data or None)
