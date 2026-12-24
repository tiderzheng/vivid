from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Any, Callable, Iterable, Mapping
from urllib.parse import urlsplit, urlunsplit

import requests

from .gateway import ChatGateway, ChatMessage, ChatRequest
from .anthropic import (
    ANTHROPIC_MESSAGES_PROTOCOL,
    AnthropicConfigurationError,
    AnthropicResponseError,
    anthropic_effective_timeout,
    anthropic_max_tokens,
    normalize_protocol,
    normalize_reasoning,
    post_anthropic_message,
    text_block,
)
from ..exceptions import VividError
from ..models.calibration import CalibrationResult
from ..models.summary import (
    RULE_BASED_FALLBACK_PROVIDER,
    DegradationCoverage,
    DegradationInfo,
    DegradationReason,
    SummaryResult,
    rule_based_degradation,
    single_pass_degradation,
)
from ..subsystems.summary.models import SummaryProviderConfig
from ..utils.json_utils import extract_json_block
from ..utils.logging_utils import log_event, log_exception
from ..utils.openai_compat import chat_completions_url, chat_response_content
from ..utils.text import TextChunk, sentence_split, split_text_for_llm, trim_for_llm, trim_text

EventCallback = Callable[[str, str, dict[str, Any] | None], None]

_MAX_EVENT_ERROR_CHARS = 300

MAP_SYSTEM_PROMPT = (
    "你是长视频逐字稿的分块要点提取器。请完整阅读用户给出的片段（片段边界用 <<<CHUNK ... CHUNK>>> 标出），"
    "用原文语言提取要点笔记：按片段内部顺序列出主要论点、事实、人物/机构、关键数字、例子、争议、结论与转折；"
    "保留必要的原文措辞与限定条件，不编造、不省略片段结尾。"
    "只输出紧凑的要点笔记（条目式纯文本），不要输出 JSON，不要寒暄。"
)

MAP_USER_TEMPLATE = (
    "这是逐字稿的第 {index}/{total} 块，对应原文字符区间 [{start}, {end})。"
    "请只依据本块内容提取要点笔记，供后续全文归并使用。\n\n"
    "<<<CHUNK\n{transcript}\nCHUNK>>>"
)

MERGE_SYSTEM_PROMPT = (
    "你是长视频逐字稿的要点归并器。输入是按原文顺序排列的若干段要点笔记，"
    "请合并为一份去重后的要点笔记：保留每个片段独有的关键事实、论点、数字、争议与结论，"
    "不引入输入中没有的信息。只输出紧凑的要点笔记（纯文本），不要输出 JSON，不要寒暄。"
)

MERGE_USER_TEMPLATE = "以下是按原文顺序排列的要点笔记，请归并并保留每段独有信息：\n\n{transcript}"

_REDUCE_HEADER = "【全文分块要点汇总（按原文顺序）】\n"

_SECRET_PATTERNS = (
    re.compile(r"(?i)bearer\s+[A-Za-z0-9._\-]+"),
    re.compile(r"sk-[A-Za-z0-9_\-]{3,}"),
    re.compile(r"(?i)(api[_-]?key|access[_-]?token|token|authorization|secret)\s*[:=]\s*[^\s,;&\"']+"),
)
_URL_QUERY_PATTERN = re.compile(r"(https?://[^\s?]+)\?[^\s]*")
_URL_USERINFO_PATTERN = re.compile(r"(https?://)[^/@\s]+@")


@dataclass(slots=True)
class _Note:
    """A map/merge note plus the provenance (original chunk indexes) it was derived from."""

    text: str
    chunks: frozenset[int] = field(default_factory=frozenset)


@dataclass(slots=True)
class _BudgetGatewayModel:
    """Gateway model synthesized from a legacy provider config + declared BudgetPlan.

    Used only when a caller injects ``budgets`` directly into ``LlmAdapter`` without
    catalog-resolved candidates; resolver-driven calls pass the real W1 candidate.
    """

    provider_id: str
    provider_name: str
    model_id: str
    model_ref: str
    protocol: str
    base_url: str
    api_key: str
    api_key_env: str | None = None
    api_path: str | None = None
    declared: bool = True
    legacy: bool = False
    headers: dict[str, Any] = field(default_factory=dict)
    compat: Any = None
    credential: Any = None
    reasoning_level: str = "off"
    reasoning_wire: dict[str, Any] = field(default_factory=dict)
    thinking_budget_tokens: int = 0


@dataclass(slots=True)
class TextRunResult:
    """Outcome of one calibration-style raw-text request (single pass or chunked)."""

    text: str
    provider: str | None
    provider_name: str | None
    chunks_total: int
    chunks_ok: list[int] = field(default_factory=list)
    covered_spans: list[tuple[int, int]] = field(default_factory=list)
    failures: list[dict[str, Any]] = field(default_factory=list)
    single_pass: bool = True

    @property
    def complete(self) -> bool:
        return len(self.chunks_ok) == self.chunks_total and self.chunks_total > 0


class LlmAdapter:
    def __init__(
        self,
        *,
        providers: list[SummaryProviderConfig],
        llm_max_chars: int,
        summary_system_prompt: str,
        summary_user_prompt: str,
        event_callback: EventCallback | None = None,
        budgets: Mapping[str, Any] | None = None,
        chat_gateway: Any | None = None,
    ) -> None:
        self.providers = providers
        self._budgets: dict[str, Any] = dict(budgets) if budgets else {}
        declared_plans = [
            plan
            for plan in (self._plan_for(provider) for provider in providers)
            if plan is not None and getattr(plan, "mode", None) == "declared"
        ]
        self._declared_budgets_present = bool(declared_plans)
        if declared_plans:
            # CONTRACT §4.3: K_eff is the smallest declared candidate budget; an unprofiled
            # candidate never shrinks (or enlarges) the shared chunk budget.
            try:
                self.max_chars = max(1, min(int(plan.effective_char_budget) for plan in declared_plans))
            except (TypeError, ValueError, AttributeError):
                self.max_chars = 1
        else:
            try:
                self.max_chars = max(1, int(llm_max_chars))
            except (TypeError, ValueError):
                self.max_chars = 1
        self.llm_max_chars = llm_max_chars
        self.summary_system_prompt = summary_system_prompt
        self.summary_user_prompt = summary_user_prompt
        self.event_callback = event_callback
        self._gateway = chat_gateway if chat_gateway is not None else ChatGateway()
        # Per-summarize() state: any hard truncation of intermediate map/merge notes or of the
        # merge input is recorded here and must surface in the final degradation/diagnostics.
        self._note_truncations: list[dict[str, Any]] = []
        self._truncated_chunk_indexes: set[int] = set()

    # ------------------------------------------------------------------ budgets / routing

    def _plan_for(self, provider: SummaryProviderConfig) -> Any:
        """BudgetPlan for one provider: explicit ``budgets`` mapping, else provider.budget."""
        provider_id = getattr(provider, "provider_id", None)
        if provider_id is not None and provider_id in self._budgets:
            return self._budgets[provider_id]
        return getattr(provider, "budget", None)

    def _map_note_cap_limit(self) -> int:
        """Map-note hard cap: declared planner rule (max 4096) or legacy fit cap (max 800)."""
        if self._declared_budgets_present:
            return max(1, min(4096, (self.max_chars - 2) // 2 - 10))
        return _fit_note_cap(self.max_chars)

    # ------------------------------------------------------------------ summary

    def summarize(self, transcript: str) -> SummaryResult:
        text = transcript if isinstance(transcript, str) else str(transcript or "")
        self._note_truncations = []
        self._truncated_chunk_indexes = set()
        if len(text.strip()) <= self.max_chars:
            return self._summarize_single_pass(text)
        return self._summarize_hierarchical(text)

    def _summarize_single_pass(self, transcript: str) -> SummaryResult:
        total = len(transcript)
        clipped = trim_for_llm(transcript, self.max_chars)
        failures: list[dict[str, Any]] = []
        if not self.providers:
            return self._fallback(
                transcript,
                reason_code="summary_provider_not_configured",
                reason_message="未配置可用的总结模型 provider，已使用规则摘要",
                failures=failures,
                phase="single_pass",
            )
        for provider in self.providers:
            try:
                result = self._request_summary(provider=provider, transcript=clipped)
            except Exception as exc:  # noqa: BLE001 - any provider failure falls through to next provider
                failures.append(self._record_failure(provider, exc, phase="single_pass"))
                continue
            result.degradation = single_pass_degradation(total)
            return result
        return self._fallback(
            transcript,
            reason_code="summary_provider_failed",
            reason_message=f"全部 {len(failures)} 次总结模型调用失败（阶段：single_pass）",
            failures=failures,
            phase="single_pass",
        )

    def _summarize_hierarchical(self, transcript: str) -> SummaryResult:
        total = len(transcript)
        max_chars = self.max_chars
        chunks = split_text_for_llm(transcript, max_chars)
        # CONTRACT.md §5.2 #1: chunks are non-overlapping; report the measured overlap (0).
        overlap = sum(max(0, left.end - right.start) for left, right in zip(chunks, chunks[1:]))
        self._emit(
            "summary_hierarchical_started",
            "逐字稿超出单次预算，开始分块摘要（分层归并）",
            {
                "strategy": "hierarchical",
                "input_chars": total,
                "llm_max_chars": max_chars,
                "chunks_total": len(chunks),
                "overlap_chars": overlap,
            },
        )
        if not self.providers:
            return self._fallback(
                transcript,
                reason_code="summary_provider_not_configured",
                reason_message="未配置可用的总结模型 provider，长文仅使用规则摘要",
                failures=[],
                phase="map",
            )

        failures: list[dict[str, Any]] = []
        notes: list[_Note] = []
        used_chunks: list[TextChunk] = []
        # Map notes are capped conservatively (two always pack into one merge input); any
        # truncation here is recorded and surfaces in the final degradation/diagnostics.
        # Declared budgets use the planner rule (max 4096); legacy keeps the fit cap (max 800).
        map_note_cap = self._map_note_cap_limit()
        for chunk in chunks:
            outcome = self._map_chunk(chunk, len(chunks), failures)
            if outcome is None:
                self._emit(
                    "summary_chunk_failed",
                    "分块要点提取失败，该块不会被后续归并使用",
                    {
                        "chunk_index": chunk.index,
                        "chunks_total": len(chunks),
                        "start": chunk.start,
                        "end": chunk.end,
                        "chars": len(chunk.text),
                    },
                )
                continue
            raw_note, label = outcome
            note = self._compact_note(
                raw_note,
                map_note_cap,
                phase="map",
                chunk_index=chunk.index,
                chunk_indexes=(chunk.index,),
            )
            notes.append(_Note(text=note, chunks=frozenset({chunk.index})))
            used_chunks.append(chunk)
            self._emit(
                "summary_chunk_completed",
                "分块要点提取完成",
                {
                    "chunk_index": chunk.index,
                    "chunks_total": len(chunks),
                    "start": chunk.start,
                    "end": chunk.end,
                    "chars": len(chunk.text),
                    "provider": label,
                },
            )

        if not notes:
            return self._fallback(
                transcript,
                reason_code="summary_provider_failed",
                reason_message=f"全部分块摘要调用失败（{len(chunks)} 个分块，阶段：map）",
                failures=failures,
                phase="map",
            )

        result, failures = self._reduce_notes(notes, failures)
        if result is None:
            return self._fallback(
                transcript,
                reason_code="summary_provider_failed",
                reason_message=f"分层归并调用失败（{len(chunks)} 个分块，阶段：reduce）",
                failures=failures,
                phase="reduce",
            )

        used_indexes = {chunk.index for chunk in used_chunks}
        truncations = list(self._note_truncations)
        truncated_chunk_indexes = sorted(self._truncated_chunk_indexes & used_indexes)
        all_chunks_mapped = len(used_chunks) == len(chunks)
        note_lossy = bool(truncations)
        # Covered chars = original input regions whose map notes survived every reduce step
        # intact. Hard-truncated note lineages no longer contribute to the final summary.
        covered_chars = _union_length(
            [
                (chunk.start, chunk.end)
                for chunk in used_chunks
                if chunk.index not in self._truncated_chunk_indexes
            ]
        )
        complete = all_chunks_mapped and not note_lossy
        reasons: list[DegradationReason] = [
            DegradationReason(
                code="input_exceeds_single_pass_budget",
                message=(
                    f"逐字稿 {total} 字符超出单次预算 {max_chars} 字符，"
                    f"已按 {len(chunks)} 个分块分层归并"
                ),
                informational=True,
            )
        ]
        if complete:
            degradation = DegradationInfo(
                degraded=False,
                provider_fallback=False,
                strategy="hierarchical",
                truncated=False,
                coverage=DegradationCoverage(
                    complete=True,
                    chunks_total=len(chunks),
                    chunks_used=len(used_chunks),
                    input_chars=total,
                    covered_chars=total,
                ),
                reasons=reasons,
            )
        else:
            failed_indexes = [chunk.index for chunk in chunks if chunk.index not in used_indexes]
            if not all_chunks_mapped:
                reasons.append(
                    DegradationReason(
                        code="summary_provider_partial",
                        message=(
                            f"{len(failed_indexes)}/{len(chunks)} 个分块的所有 provider 调用均失败，"
                            "归并只覆盖成功的分块"
                        ),
                    )
                )
                reasons.append(
                    DegradationReason(
                        code="partial_input_coverage",
                        message=f"{len(failed_indexes)} 个分块未进入归并（chunk_index={failed_indexes}）",
                    )
                )
            if note_lossy:
                dropped_chars = sum(int(item.get("dropped_chars") or 0) for item in truncations)
                reasons.append(
                    DegradationReason(
                        code="legacy_truncation",
                        message=(
                            f"要点笔记长度保护触发硬截断 {len(truncations)} 次（丢弃 {dropped_chars} 字符），"
                            f"被截去的笔记尾部未进入后续归并（受影响 chunk_index={truncated_chunk_indexes}）"
                        ),
                    )
                )
                if all_chunks_mapped:
                    reasons.append(
                        DegradationReason(
                            code="partial_input_coverage",
                            message=(
                                f"虽然 {len(used_chunks)}/{len(chunks)} 个分块均完成了 map，"
                                f"但 {len(truncated_chunk_indexes)} 个分块的要点笔记被硬截断，"
                                f"归并输入未包含完整笔记（covered_chars={covered_chars} < input_chars={total}）"
                            ),
                        )
                    )
            degradation = DegradationInfo(
                degraded=True,
                provider_fallback=False,
                strategy="hierarchical",
                truncated=True,
                coverage=DegradationCoverage(
                    complete=False,
                    chunks_total=len(chunks),
                    chunks_used=len(used_chunks),
                    input_chars=total,
                    covered_chars=covered_chars,
                ),
                reasons=reasons,
            )
            self._emit(
                "summary_input_truncated",
                "要点笔记硬截断或分块失败导致部分输入未进入摘要（已显式标记为不完整）",
                {
                    "chunks_total": len(chunks),
                    "chunks_used": len(used_chunks),
                    "input_chars": total,
                    "covered_chars": covered_chars,
                    "failed_chunk_indexes": failed_indexes,
                    "note_truncations": len(truncations),
                    "truncated_chunk_indexes": truncated_chunk_indexes,
                    "degradation": degradation.to_dict(),
                },
            )
        result.degradation = degradation.normalized()
        self._emit(
            "summary_hierarchical_completed",
            "分层摘要完成",
            {
                "strategy": "hierarchical",
                "chunks_total": len(chunks),
                "chunks_used": len(used_chunks),
                "input_chars": total,
                "covered_chars": covered_chars,
                "coverage_complete": complete,
                "note_truncations": len(truncations),
                "degraded": result.degradation.degraded,
                "provider": result.provider,
            },
        )
        if result.degradation.degraded:
            self._emit(
                "summary_degraded",
                "摘要降级：部分输入未被完整覆盖（分块失败或要点笔记被硬截断）",
                {"provider": result.provider, "degradation": result.degradation.to_dict()},
            )
        return result

    def _map_chunk(
        self,
        chunk: TextChunk,
        chunks_total: int,
        failures: list[dict[str, Any]],
    ) -> tuple[str, str] | None:
        user_prompt = MAP_USER_TEMPLATE.format(
            index=chunk.index + 1,
            total=chunks_total,
            start=chunk.start,
            end=chunk.end,
            transcript=chunk.text,
        )
        for provider in self.providers:
            label = _provider_label(provider)
            try:
                raw = self._post_chat(
                    provider,
                    system_prompt=MAP_SYSTEM_PROMPT,
                    user_prompt=user_prompt,
                    temperature=0.2,
                    timeout=60,
                )
            except Exception as exc:  # noqa: BLE001
                failures.append(self._record_failure(provider, exc, phase="map", chunk_index=chunk.index))
                continue
            note = raw.strip()
            if not note:
                exc = VividError(f"{label} returned empty chunk notes.")
                failures.append(self._record_failure(provider, exc, phase="map", chunk_index=chunk.index))
                continue
            return note, label
        return None

    def _reduce_notes(
        self,
        notes: list[_Note],
        failures: list[dict[str, Any]],
    ) -> tuple[SummaryResult | None, list[dict[str, Any]]]:
        max_chars = self.max_chars
        header = _REDUCE_HEADER if len(_REDUCE_HEADER) + 24 <= max_chars else ""
        content_budget = max(1, max_chars - len(header))
        note_cap = _note_cap(max_chars)
        current = [note for note in notes if note.text]
        level = 0
        while True:
            level += 1
            if level > 32:
                return None, failures
            blocks = [note for note in current if note.text]
            if not blocks:
                return None, failures
            joined = "\n\n".join(note.text for note in blocks)
            if len(joined) <= content_budget:
                full = header + joined
                if len(full) > max_chars:
                    all_chunks: set[int] = set()
                    for note in blocks:
                        all_chunks.update(note.chunks)
                    trimmed = full[:max_chars].rstrip()
                    self._record_note_truncation(
                        phase="reduce_final_input",
                        original_chars=len(full),
                        compacted_chars=len(trimmed),
                        dropped_chars=len(full) - len(trimmed),
                        chunk_indexes=all_chunks,
                        level=level,
                        message="最终归并输入超出单次预算，已硬截断要点笔记汇总",
                    )
                    merged = trimmed
                else:
                    merged = full
                result: SummaryResult | None = None
                for provider in self.providers:
                    try:
                        result = self._request_summary(provider=provider, transcript=merged)
                    except Exception as exc:  # noqa: BLE001
                        failures.append(
                            self._record_failure(
                                provider, exc, phase="reduce", extra={"level": level, "step": "final"}
                            )
                        )
                        continue
                    break
                if result is None:
                    return None, failures
                return result, failures

            groups = _group_blocks(blocks, max_chars)
            if len(groups) >= len(blocks):
                # Budget too small for greedy packing: force pair-wise reduction so progress is guaranteed.
                groups = [blocks[i : i + 2] for i in range(0, len(blocks), 2)]
                self._emit(
                    "summary_notes_grouped",
                    "归并预算较小，已强制成对归并要点笔记（不涉及文本截断）",
                    {"phase": "reduce_group", "level": level, "notes_in": len(blocks), "groups": len(groups)},
                )
            next_notes: list[_Note] = []
            for group in groups:
                group_chunks: set[int] = set()
                for note in group:
                    group_chunks.update(note.chunks)
                joined_group = "\n\n".join(note.text for note in group)
                if len(joined_group) > max_chars:
                    trimmed_input = joined_group[:max_chars].rstrip()
                    self._record_note_truncation(
                        phase="reduce_merge_input",
                        original_chars=len(joined_group),
                        compacted_chars=len(trimmed_input),
                        dropped_chars=len(joined_group) - len(trimmed_input),
                        chunk_indexes=group_chunks,
                        level=level,
                        message="中间层归并输入超出单次预算，已硬截断要点笔记",
                    )
                    merged_input = trimmed_input
                else:
                    merged_input = joined_group
                merged_note = self._merge_group(merged_input, failures, level)
                if merged_note is None:
                    return None, failures
                capped = self._compact_note(
                    merged_note,
                    note_cap,
                    phase="reduce_merge",
                    chunk_indexes=group_chunks,
                    level=level,
                )
                next_notes.append(_Note(text=capped, chunks=frozenset(group_chunks)))
            total_before = sum(len(note.text) for note in blocks)
            total_after = sum(len(note.text) for note in next_notes)
            if len(next_notes) >= len(blocks) and total_after >= total_before:
                # No progress this level (e.g. provider keeps returning notes that barely shrink).
                # Force a conservative cap so subsequent levels can pack pairs; any actual
                # truncation is recorded as a visible degradation (never silent).
                fit_cap = self._map_note_cap_limit()
                for note in next_notes:
                    if len(note.text) > fit_cap:
                        note.text = self._compact_note(
                            note.text,
                            fit_cap,
                            phase="reduce_merge",
                            chunk_indexes=note.chunks,
                            level=level,
                        )
            self._emit(
                "summary_reduce_merged",
                "中间层要点归并完成",
                {"level": level, "notes_in": len(blocks), "notes_out": len(next_notes)},
            )
            current = next_notes

    def _merge_group(
        self,
        merged_input: str,
        failures: list[dict[str, Any]],
        level: int,
    ) -> str | None:
        user_prompt = MERGE_USER_TEMPLATE.format(transcript=merged_input)
        for provider in self.providers:
            label = _provider_label(provider)
            try:
                raw = self._post_chat(
                    provider,
                    system_prompt=MERGE_SYSTEM_PROMPT,
                    user_prompt=user_prompt,
                    temperature=0.2,
                    timeout=60,
                )
            except Exception as exc:  # noqa: BLE001
                failures.append(
                    self._record_failure(provider, exc, phase="reduce", extra={"level": level, "step": "merge"})
                )
                continue
            note = raw.strip()
            if not note:
                exc = VividError(f"{label} returned empty merged notes.")
                failures.append(
                    self._record_failure(provider, exc, phase="reduce", extra={"level": level, "step": "merge"})
                )
                continue
            return note
        return None

    def _compact_note(
        self,
        note: str,
        cap: int,
        *,
        phase: str,
        chunk_index: int | None = None,
        chunk_indexes: Iterable[int] | None = None,
        level: int | None = None,
    ) -> str:
        """Cap an intermediate note; any actual truncation is recorded as a visible degradation."""
        text = note.strip()
        if len(text) <= cap:
            return text
        compacted = text[:cap].rstrip()
        dropped = len(text) - len(compacted)
        self._record_note_truncation(
            phase=phase,
            original_chars=len(text),
            compacted_chars=len(compacted),
            dropped_chars=dropped,
            chunk_index=chunk_index,
            chunk_indexes=chunk_indexes,
            level=level,
            message="中间要点笔记过长，已硬截断以适配归并预算；被截去的笔记尾部不会进入后续归并",
        )
        return compacted

    def _record_note_truncation(
        self,
        *,
        phase: str,
        original_chars: int,
        compacted_chars: int,
        dropped_chars: int,
        chunk_index: int | None = None,
        chunk_indexes: Iterable[int] | None = None,
        level: int | None = None,
        message: str = "",
    ) -> None:
        """Record a hard truncation of note text and emit a failure-visible diagnostic event."""
        indexes = {int(item) for item in (chunk_indexes or ())}
        if chunk_index is not None:
            indexes.add(int(chunk_index))
        sorted_indexes = sorted(indexes)
        self._truncated_chunk_indexes.update(sorted_indexes)
        detail = (
            f"{message or '中间要点笔记被硬截断'}: phase={phase}, "
            f"{original_chars} -> {compacted_chars} chars (dropped {dropped_chars})"
            + (f", chunk_index={chunk_index}" if chunk_index is not None else "")
            + (f", level={level}" if level is not None else "")
        )
        data: dict[str, Any] = {
            "phase": phase,
            "original_chars": original_chars,
            "compacted_chars": compacted_chars,
            "dropped_chars": dropped_chars,
            "truncated": True,
            "error": _sanitize_message(detail),
        }
        if chunk_index is not None:
            data["chunk_index"] = chunk_index
        if sorted_indexes:
            data["chunk_indexes"] = sorted_indexes
        if level is not None:
            data["level"] = level
        self._note_truncations.append(
            {
                "phase": phase,
                "original_chars": original_chars,
                "compacted_chars": compacted_chars,
                "dropped_chars": dropped_chars,
                "chunk_indexes": sorted_indexes,
                **({"chunk_index": chunk_index} if chunk_index is not None else {}),
                **({"level": level} if level is not None else {}),
            }
        )
        self._emit(
            "summary_notes_compacted",
            "中间要点笔记过长，已硬截断以适配归并预算（已显式标记为降级）",
            data,
        )

    def _request_summary(self, *, provider: SummaryProviderConfig, transcript: str) -> SummaryResult:
        provider_label = _provider_label(provider)
        system_prompt = self.summary_system_prompt
        user_prompt = self._render_summary_user_prompt(transcript)
        content = self._post_chat(
            provider,
            system_prompt=system_prompt,
            user_prompt=user_prompt,
            temperature=0.2,
            timeout=60,
        )
        parsed = extract_json_block(content)
        title = str(parsed.get("title") or parsed.get("one_line") or "").strip()
        overview = str(
            parsed.get("overview") or parsed.get("detailed_summary") or parsed.get("detailed") or ""
        ).strip()
        core_points = _coerce_str_list(parsed.get("core_points"))
        if not core_points:
            core_points = _coerce_str_list(parsed.get("key_points"))
        controversies = _coerce_str_list(parsed.get("controversies"))
        action_suggestions = _coerce_str_list(parsed.get("action_suggestions"))
        playful_comment = str(parsed.get("playful_comment") or "").strip()
        overview = str(overview).strip()
        title = str(title).strip()
        if not title:
            raise VividError(f"{provider_label} returned no title.")
        if not overview:
            raise VividError(f"{provider_label} returned no overview.")
        if not core_points:
            raise VividError(f"{provider_label} returned no core points.")
        if not controversies:
            raise VividError(f"{provider_label} returned no controversies.")
        if not action_suggestions:
            raise VividError(f"{provider_label} returned no action suggestions.")
        if not playful_comment:
            raise VividError(f"{provider_label} returned no playful comment.")
        log_event(
            "summary_provider_succeeded",
            provider=provider_label,
            provider_id=provider.provider_id,
            key_points=len(core_points),
        )
        return SummaryResult(
            title=title,
            overview=overview,
            core_points=core_points[:5],
            controversies=controversies[:3],
            action_suggestions=action_suggestions[:5],
            playful_comment=playful_comment,
            provider=provider_label,
        )

    def _render_summary_user_prompt(self, transcript: str) -> str:
        return _render_prompt_template(self.summary_user_prompt, transcript)

    def _fallback(
        self,
        transcript: str,
        *,
        reason_code: str,
        reason_message: str,
        failures: list[dict[str, Any]],
        phase: str,
    ) -> SummaryResult:
        total = len(transcript)
        degradation = rule_based_degradation(
            total,
            reason_code=reason_code,
            reason_message=reason_message,
        )
        result = fallback_summary(transcript, degradation=degradation)
        attempts = [dict(item) for item in failures]
        event_data: dict[str, Any] = {
            "fallback": "rule_based",
            "provider": result.provider,
            "phase": phase,
            "failure_count": len(attempts),
            "provider_attempts": attempts,
            "error_categories": sorted({str(item.get("error_type")) for item in attempts}),
            "reasons": [reason.to_dict() for reason in degradation.reasons],
            "degradation": degradation.to_dict(),
        }
        log_event(
            "summary_fallback_used",
            failures=[
                f"{item.get('provider_name')} {item.get('model')}: {item.get('message')}"
                for item in attempts
            ],
            fallback="rule_based",
        )
        self._emit(
            "summary_fallback_used",
            "所有总结模型调用失败或未配置，已使用规则摘要（非 AI 摘要）",
            event_data,
        )
        self._emit(
            "summary_degraded",
            "摘要降级：规则回退",
            {"provider": result.provider, "degradation": degradation.to_dict()},
        )
        return result

    # -------------------------------------------------------------- calibration

    def request_text(
        self,
        *,
        system_prompt: str,
        user_prompt_template: str,
        transcript: str,
    ) -> str:
        """Call LLM with given prompts, return raw text response. Falls back across providers.

        Long inputs are chunked (never silently truncated). Raises ``VividError`` when no
        provider succeeds or when some chunks could not be produced, so partial coverage is
        never returned as if it were complete. Calibration uses ``request_text_detailed`` to
        inspect coverage/failures explicitly.
        """
        outcome = self.request_text_detailed(
            system_prompt=system_prompt,
            user_prompt_template=user_prompt_template,
            transcript=transcript,
        )
        if outcome.provider is None:
            raise VividError("all providers failed for request_text: " + _format_failure_summary(outcome.failures))
        if not outcome.complete:
            raise VividError(
                "request_text could not cover the full transcript: "
                f"{len(outcome.chunks_ok)}/{outcome.chunks_total} chunks succeeded; "
                + _format_failure_summary(outcome.failures)
            )
        return outcome.text

    def request_text_detailed(
        self,
        *,
        system_prompt: str,
        user_prompt_template: str,
        transcript: str,
        language: str = "",
    ) -> TextRunResult:
        text = transcript if isinstance(transcript, str) else str(transcript or "")
        total = len(text)
        failures: list[dict[str, Any]] = []
        if len(text.strip()) <= self.max_chars:
            clipped = trim_for_llm(text, self.max_chars)
            user_prompt = _render_prompt_template(user_prompt_template, clipped)
            for provider in self.providers:
                label = _provider_label(provider)
                try:
                    content = self._post_chat(
                        provider,
                        system_prompt=system_prompt,
                        user_prompt=user_prompt,
                        temperature=0.4,
                        timeout=360,
                        purpose="calibration",
                    )
                except Exception as exc:  # noqa: BLE001
                    failures.append(
                        self._record_failure(
                            provider, exc, phase="calibration", extra={"language": language or None}
                        )
                    )
                    continue
                return TextRunResult(
                    text=content,
                    provider=label,
                    provider_name=provider.provider_name,
                    chunks_total=1,
                    chunks_ok=[0],
                    covered_spans=[(0, total)],
                    failures=failures,
                    single_pass=True,
                )
            return TextRunResult(
                text="",
                provider=None,
                provider_name=None,
                chunks_total=1,
                chunks_ok=[],
                covered_spans=[],
                failures=failures,
                single_pass=True,
            )

        chunks = split_text_for_llm(text, self.max_chars)
        texts: list[str] = []
        ok_indexes: list[int] = []
        spans: list[tuple[int, int]] = []
        provider_label: str | None = None
        provider_name: str | None = None
        for chunk in chunks:
            user_prompt = _render_prompt_template(user_prompt_template, chunk.text)
            succeeded = False
            for provider in self.providers:
                label = _provider_label(provider)
                try:
                    content = self._post_chat(
                        provider,
                        system_prompt=system_prompt,
                        user_prompt=user_prompt,
                        temperature=0.4,
                        timeout=360,
                        purpose="calibration",
                    )
                except Exception as exc:  # noqa: BLE001
                    failures.append(
                        self._record_failure(
                            provider,
                            exc,
                            phase="calibration",
                            chunk_index=chunk.index,
                            extra={"language": language or None},
                        )
                    )
                    continue
                cleaned = content.strip()
                if not cleaned:
                    exc = VividError(f"{label} returned empty calibration text.")
                    failures.append(
                        self._record_failure(
                            provider,
                            exc,
                            phase="calibration",
                            chunk_index=chunk.index,
                            extra={"language": language or None},
                        )
                    )
                    continue
                texts.append(cleaned)
                ok_indexes.append(chunk.index)
                spans.append((chunk.start, chunk.end))
                provider_label = label
                provider_name = provider.provider_name
                succeeded = True
                self._emit(
                    "calibration_chunk_completed",
                    "校准分块完成",
                    {
                        "language": language or None,
                        "chunk_index": chunk.index,
                        "chunks_total": len(chunks),
                        "start": chunk.start,
                        "end": chunk.end,
                        "chars": len(chunk.text),
                        "provider": label,
                    },
                )
                break
            if not succeeded:
                continue
        return TextRunResult(
            text="\n\n".join(texts),
            provider=provider_label,
            provider_name=provider_name,
            chunks_total=len(chunks),
            chunks_ok=ok_indexes,
            covered_spans=spans,
            failures=failures,
            single_pass=False,
        )

    # ----------------------------------------------------------------- internals

    def _post_chat(
        self,
        provider: SummaryProviderConfig,
        *,
        system_prompt: str,
        user_prompt: str,
        temperature: float,
        timeout: int,
        purpose: str = "summary",
    ) -> str:
        label = _provider_label(provider)
        plan = self._plan_for(provider)
        if plan is not None and getattr(plan, "mode", None) == "declared":
            # Catalog-declared models: both protocols go through the single unified gateway.
            return self._post_gateway(
                provider,
                plan,
                purpose=purpose,
                system_prompt=system_prompt,
                user_prompt=user_prompt,
                temperature=temperature,
            )
        protocol = normalize_protocol(getattr(provider, "protocol", None))
        if protocol == ANTHROPIC_MESSAGES_PROTOCOL:
            return self._post_anthropic(
                provider,
                system_prompt=system_prompt,
                user_prompt=user_prompt,
                temperature=temperature,
                timeout=timeout,
            )
        # Legacy OpenAI-compatible chat-completions path: request shape unchanged.
        response = requests.post(
            chat_completions_url(provider.base_url),
            headers=_chat_headers(provider.api_key),
            json={
                "model": provider.model,
                "messages": [
                    {"role": "system", "content": system_prompt},
                    {"role": "user", "content": user_prompt},
                ],
                "temperature": temperature,
                "stream": True,
            },
            timeout=timeout,
            stream=True,
        )
        try:
            response.raise_for_status()
            return _chat_response_content(response, label)
        finally:
            _close_response(response)

    def _gateway_model_for(self, provider: SummaryProviderConfig, plan: Any) -> Any:
        resolved = getattr(provider, "resolved", None)
        if resolved is not None:
            return resolved
        protocol = normalize_protocol(getattr(provider, "protocol", None)) or "openai_chat"
        level = str(getattr(plan, "reasoning_level", "off") or "off")
        budget = int(getattr(plan, "thinking_budget_tokens", 0) or 0)
        if protocol == ANTHROPIC_MESSAGES_PROTOCOL:
            wire: dict[str, Any] = (
                {"thinking": {"type": "enabled", "budget_tokens": budget}}
                if level != "off"
                else {"thinking": {"type": "disabled"}}
            )
        else:
            wire = {"reasoning_effort": level} if level != "off" else {}
        return _BudgetGatewayModel(
            provider_id=provider.provider_id,
            provider_name=provider.provider_name,
            model_id=provider.model,
            model_ref=getattr(provider, "model_ref", None) or f"{provider.provider_id}/{provider.model}",
            protocol=protocol,
            base_url=provider.base_url,
            api_key=provider.api_key or "",
            api_key_env=getattr(provider, "api_key_env", None),
            reasoning_level=level,
            reasoning_wire=wire,
            thinking_budget_tokens=budget,
        )

    def _post_gateway(
        self,
        provider: SummaryProviderConfig,
        plan: Any,
        *,
        purpose: str,
        system_prompt: str,
        user_prompt: str,
        temperature: float,
    ) -> str:
        model = self._gateway_model_for(provider, plan)
        max_tokens = getattr(plan, "request_max_tokens", None)
        timeout_seconds = getattr(plan, "request_timeout_seconds", None)
        request = ChatRequest(
            purpose=purpose,
            model=model,
            system=system_prompt or None,
            messages=[ChatMessage(role="user", text=user_prompt)],
            stream=True,
            temperature=temperature,
            max_tokens=max_tokens,
            timeout_seconds=timeout_seconds,
        )
        response = self._gateway.complete(request)
        text = getattr(response, "text", None)
        if not isinstance(text, str):
            raise VividError(f"{_provider_label(provider)} returned an unexpected gateway response.")
        return text

    def _post_anthropic(
        self,
        provider: SummaryProviderConfig,
        *,
        system_prompt: str,
        user_prompt: str,
        temperature: float,
        timeout: int,
    ) -> str:
        """Anthropic Messages request for a configured provider.

        Reasoning is explicit (``off`` or ``high``); ``high`` uses the DSH
        pi-ai budget (thinking budget 16384 tokens) with a larger output budget
        and a longer timeout so extended thinking has room to finish.
        """
        label = _provider_label(provider)
        try:
            reasoning = normalize_reasoning(getattr(provider, "reasoning", None))
        except ValueError as exc:
            raise AnthropicConfigurationError(f"{label}: {exc}") from exc
        effective_timeout = anthropic_effective_timeout(reasoning, timeout)
        max_tokens = anthropic_max_tokens(reasoning)
        messages = [{"role": "user", "content": [text_block(user_prompt)]}]
        try:
            return post_anthropic_message(
                base_url=provider.base_url,
                api_key=provider.api_key,
                model=provider.model,
                system=system_prompt or None,
                messages=messages,
                max_tokens=max_tokens,
                temperature=temperature,
                reasoning=reasoning,
                timeout=effective_timeout,
                stream=True,
                api_key_env=getattr(provider, "api_key_env", None),
            )
        except (AnthropicResponseError, ValueError) as exc:
            raise VividError(f"{label} returned {exc}") from exc

    def _record_failure(
        self,
        provider: SummaryProviderConfig,
        exc: BaseException,
        *,
        phase: str,
        chunk_index: int | None = None,
        extra: Mapping[str, Any] | None = None,
    ) -> dict[str, Any]:
        record: dict[str, Any] = {
            "provider_id": provider.provider_id,
            "provider_name": provider.provider_name,
            "model": provider.model,
            "phase": phase,
            "error_type": _classify_error(exc),
            "error_class": type(exc).__name__,
            "message": _sanitize_message(str(exc), secrets=(provider.api_key,)),
        }
        # Gateway ProviderFailure carries structured, secret-free metadata (additive fields;
        # legacy exceptions simply lack these attributes and keep the baseline record shape).
        for attr in ("retryable", "http_status", "protocol", "model_ref", "subtype"):
            value = getattr(exc, attr, None)
            if isinstance(value, bool) or isinstance(value, (int, float)) or isinstance(value, str):
                record[attr] = value
        if chunk_index is not None:
            record["chunk_index"] = chunk_index
        if extra:
            for key, value in extra.items():
                if value is not None:
                    record[key] = value
        event_data = dict(record)
        event_data["error"] = record["message"]
        stage = "llm_request_text_failed" if phase == "calibration" else "summary_provider_failed"
        self._emit(stage, "模型调用失败，将尝试下一个 provider 或降级", event_data)
        log_exception(
            stage,
            exc,
            provider=provider.provider_id,
            model=provider.model,
            base_url=_sanitize_url(provider.base_url),
        )
        return record

    def _emit(self, stage: str, message: str, data: dict[str, Any] | None = None) -> None:
        if self.event_callback is None:
            return
        try:
            self.event_callback(stage, message, data or None)
        except Exception:  # noqa: BLE001 - diagnostics callbacks must never break summarization
            return


def _provider_label(provider: SummaryProviderConfig) -> str:
    return f"{provider.provider_name} {provider.model}"


def _coerce_str_list(value: Any) -> list[str]:
    if value is None:
        return []
    if isinstance(value, str):
        text = value.strip()
        return [text] if text else []
    if isinstance(value, (list, tuple)):
        items: list[str] = []
        for item in value:
            if item is None or isinstance(item, (dict, list, tuple)):
                continue
            text = str(item).strip()
            if text:
                items.append(text)
        return items
    return []


def _note_cap(max_chars: int) -> int:
    """Largest intermediate note kept intact.

    Notes up to the final-reduce content budget are never truncated: they fit one final
    reduce request as-is. Only notes beyond that limit hit the (flagged) hard cap.
    """
    header_len = len(_REDUCE_HEADER) if len(_REDUCE_HEADER) + 24 <= max_chars else 0
    return max(1, max_chars - header_len)


def _fit_note_cap(max_chars: int) -> int:
    """Conservative cap used only when reduction makes no progress: two notes fit one merge input."""
    half = max(1, (max_chars - 2) // 2)
    return max(1, min(800, half - 10))


def _group_blocks(blocks: list[_Note], budget: int) -> list[list[_Note]]:
    groups: list[list[_Note]] = []
    current: list[_Note] = []
    current_len = 0
    for block in blocks:
        extra = len(block.text) + (2 if current else 0)
        if current and current_len + extra > budget:
            groups.append(current)
            current = [block]
            current_len = len(block.text)
        else:
            current.append(block)
            current_len += extra
    if current:
        groups.append(current)
    return groups


def _union_length(spans: list[tuple[int, int]]) -> int:
    ordered = sorted((max(0, start), max(0, end)) for start, end in spans if end > start)
    if not ordered:
        return 0
    total = 0
    current_start, current_end = ordered[0]
    for start, end in ordered[1:]:
        if start <= current_end:
            current_end = max(current_end, end)
        else:
            total += current_end - current_start
            current_start, current_end = start, end
    total += current_end - current_start
    return total


def _format_failure_summary(failures: list[dict[str, Any]]) -> str:
    parts = [
        f"{item.get('provider_name')} {item.get('model')}: {item.get('message')}"
        for item in failures
    ]
    return "; ".join(parts) if parts else "no provider attempts were made"


def _classify_error(exc: BaseException) -> str:
    # Unified gateway failures carry their stable error vocabulary in ``code``.
    if hasattr(exc, "retryable") and isinstance(getattr(exc, "code", None), str) and getattr(exc, "code"):
        return str(exc.code)
    if isinstance(exc, (requests.Timeout, TimeoutError)):
        return "timeout"
    if isinstance(exc, requests.HTTPError):
        return "http_error"
    if isinstance(exc, requests.ConnectionError):
        return "connection_error"
    if isinstance(exc, requests.RequestException):
        return "request_error"
    message = str(exc)
    lowered = message.lower()
    if "valid json" in lowered or "json must be an object" in lowered:
        return "invalid_json"
    if "returned no " in message:
        return "missing_fields"
    if "non-json response" in lowered:
        return "non_json_response"
    if "empty" in lowered:
        return "empty_response"
    if isinstance(exc, VividError):
        return "provider_error"
    if isinstance(exc, ValueError):
        return "provider_response_error"
    return type(exc).__name__


def _sanitize_message(text: str, secrets: tuple[str | None, ...] = ()) -> str:
    value = str(text or "")
    for secret in secrets:
        if secret and len(secret) >= 3:
            value = value.replace(secret, "***")
    for pattern in _SECRET_PATTERNS:
        value = pattern.sub("***", value)
    value = _URL_QUERY_PATTERN.sub(r"\1?***", value)
    value = _URL_USERINFO_PATTERN.sub(r"\1", value)
    value = " ".join(value.split())
    if len(value) > _MAX_EVENT_ERROR_CHARS:
        value = value[:_MAX_EVENT_ERROR_CHARS] + "…"
    return value


def _sanitize_url(url: str) -> str:
    try:
        parts = urlsplit(str(url or ""))
    except ValueError:
        return ""
    netloc = parts.netloc.rsplit("@", 1)[-1]
    return urlunsplit((parts.scheme, netloc, parts.path, "", ""))


def _chat_headers(api_key: str | None) -> dict[str, str]:
    headers = {"Content-Type": "application/json"}
    if api_key:
        headers["Authorization"] = f"Bearer {api_key}"
    return headers


def _chat_response_content(response: requests.Response, provider_label: str) -> str:
    try:
        return chat_response_content(response)
    except ValueError as exc:
        detail = str(exc)
        if detail == "non-JSON response":
            detail = f"non-JSON response: {_response_snippet(response)}"
        raise VividError(f"{provider_label} returned {detail}") from exc


def _response_snippet(response: requests.Response) -> str:
    status = getattr(response, "status_code", None)
    prefix = f"HTTP {status}: " if status is not None else ""
    text = str(getattr(response, "text", "") or "").strip()
    return prefix + (text[:300] if text else "empty response")


def _close_response(response: requests.Response) -> None:
    close = getattr(response, "close", None)
    if callable(close):
        close()


def fallback_summary(
    transcript: str,
    *,
    degradation: DegradationInfo | Mapping[str, Any] | None = None,
) -> SummaryResult:
    sentences = sentence_split(transcript)
    paragraphs = [part.strip() for part in transcript.split("\n\n") if part.strip()]
    title_source = sentences[0] if sentences else transcript.strip()
    title = trim_text(title_source, 80) or "未能生成标题。"
    overview = (
        " ".join(sentences[:4]).strip()
        if sentences
        else (paragraphs[0] if paragraphs else transcript[:300].strip())
    )
    core_points: list[str] = []
    for item in sentences[:8]:
        candidate = item.lstrip("- ").strip()
        if candidate and candidate not in core_points:
            core_points.append(candidate)
        if len(core_points) >= 5:
            break
    if not core_points:
        core_points = [title]
    controversies = [
        "逐字稿里没有特别明确的争议点，建议优先核查关键结论的证据来源。",
    ]
    action_suggestions = [
        "把视频提到的人名、机构名、论文名或政策名列出来，优先查一手来源。",
        "补读该主题的综述、教材章节或官方说明，确认基础概念是否准确。",
        "对关键数字、因果关系和结论做交叉验证，避免只依赖单一视频说法。",
    ]
    playful_comment = "这更像一张速读卡片，先拿来开路，别急着当终局答案。"
    return SummaryResult(
        title=title,
        overview=overview,
        core_points=core_points[:5],
        controversies=controversies,
        action_suggestions=action_suggestions,
        playful_comment=playful_comment,
        provider=RULE_BASED_FALLBACK_PROVIDER,
        degradation=degradation,
    )


def _render_prompt_template(template: str, transcript: str) -> str:
    tpl = template.strip()
    if "{transcript}" in tpl:
        return tpl.replace("{transcript}", transcript)
    return f"{tpl}\n\nTranscript:\n{transcript}"


def fallback_calibration(
    transcript: str,
    *,
    degradation: DegradationInfo | Mapping[str, Any] | None = None,
) -> CalibrationResult:
    text = transcript.strip()
    return CalibrationResult(
        cn_text=text,
        en_text=f"[Calibration unavailable — raw transcript]\n\n{text}",
        provider=RULE_BASED_FALLBACK_PROVIDER,
        degradation=degradation,
    )
