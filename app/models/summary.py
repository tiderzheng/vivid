from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Mapping

RULE_BASED_FALLBACK_PROVIDER = "rule-based fallback"

DEGRADATION_STRATEGIES = ("single_pass", "hierarchical", "rule_based_fallback", "unknown")


@dataclass(slots=True)
class DegradationReason:
    """One explicit, machine-readable reason why output is degraded (or an informational note)."""

    code: str
    message: str = ""
    informational: bool = False

    def to_dict(self) -> dict[str, object]:
        payload: dict[str, object] = {"code": self.code, "message": self.message}
        if self.informational:
            payload["informational"] = True
        return payload

    @classmethod
    def from_value(cls, value: Any) -> "DegradationReason":
        if isinstance(value, cls):
            return value
        if isinstance(value, Mapping):
            return cls(
                code=str(value.get("code") or "unknown").strip() or "unknown",
                message=str(value.get("message") or ""),
                informational=bool(value.get("informational", False)),
            )
        if isinstance(value, str):
            return cls(code=value.strip() or "unknown")
        return cls(code="unknown")


@dataclass(slots=True)
class DegradationCoverage:
    """How much of the original input actually reached (and contributed to) model output."""

    complete: bool | None = None
    chunks_total: int | None = None
    chunks_used: int | None = None
    input_chars: int | None = None
    covered_chars: int | None = None

    def to_dict(self) -> dict[str, object]:
        return {
            "complete": self.complete,
            "chunks_total": self.chunks_total,
            "chunks_used": self.chunks_used,
            "input_chars": self.input_chars,
            "covered_chars": self.covered_chars,
        }

    @classmethod
    def from_value(cls, value: Any) -> "DegradationCoverage":
        if isinstance(value, cls):
            return value
        if not isinstance(value, Mapping):
            return cls()
        return cls(
            complete=_optional_bool(value.get("complete")),
            chunks_total=_optional_int(value.get("chunks_total")),
            chunks_used=_optional_int(value.get("chunks_used")),
            input_chars=_optional_int(value.get("input_chars")),
            covered_chars=_optional_int(value.get("covered_chars")),
        )


@dataclass(slots=True)
class DegradationInfo:
    """Structured degradation / truncation / provider-fallback facts for summary and calibration."""

    degraded: bool = False
    provider_fallback: bool = False
    strategy: str = "single_pass"
    truncated: bool | None = False
    coverage: DegradationCoverage = field(default_factory=DegradationCoverage)
    reasons: list[DegradationReason] = field(default_factory=list)
    legacy: bool = False

    def to_dict(self) -> dict[str, object]:
        return {
            "degraded": self.degraded,
            "provider_fallback": self.provider_fallback,
            "strategy": self.strategy if self.strategy in DEGRADATION_STRATEGIES else "unknown",
            "truncated": self.truncated,
            "coverage": self.coverage.to_dict(),
            "reasons": [reason.to_dict() for reason in self.reasons],
            "legacy": self.legacy,
        }

    @classmethod
    def from_value(cls, value: Any) -> "DegradationInfo":
        if isinstance(value, cls):
            return value
        if not isinstance(value, Mapping):
            return cls()
        raw_reasons = value.get("reasons")
        reasons = (
            [DegradationReason.from_value(item) for item in raw_reasons]
            if isinstance(raw_reasons, (list, tuple))
            else []
        )
        info = cls(
            degraded=bool(value.get("degraded", False)),
            provider_fallback=bool(value.get("provider_fallback", False)),
            strategy=str(value.get("strategy") or "single_pass"),
            truncated=_optional_bool(value.get("truncated")),
            coverage=DegradationCoverage.from_value(value.get("coverage")),
            reasons=reasons,
            legacy=bool(value.get("legacy", False)),
        )
        return info.normalized()

    def normalized(self) -> "DegradationInfo":
        """Enforce the invariant: degraded == (provider_fallback or truncated or incomplete coverage)."""
        if self.strategy not in DEGRADATION_STRATEGIES:
            self.strategy = "unknown"
        if self.provider_fallback:
            self.strategy = "rule_based_fallback"
            self.degraded = True
        if self.truncated is True or self.coverage.complete is False:
            self.degraded = True
        return self


def single_pass_degradation(input_chars: int, *, covered_chars: int | None = None) -> DegradationInfo:
    covered = input_chars if covered_chars is None else covered_chars
    return DegradationInfo(
        degraded=False,
        provider_fallback=False,
        strategy="single_pass",
        truncated=False,
        coverage=DegradationCoverage(
            complete=True,
            chunks_total=1,
            chunks_used=1,
            input_chars=input_chars,
            covered_chars=covered,
        ),
        reasons=[],
        legacy=False,
    )


def rule_based_degradation(
    input_chars: int,
    *,
    reason_code: str = "summary_provider_failed",
    reason_message: str = "",
) -> DegradationInfo:
    return DegradationInfo(
        degraded=True,
        provider_fallback=True,
        strategy="rule_based_fallback",
        truncated=False,
        coverage=DegradationCoverage(
            complete=True,
            chunks_total=1,
            chunks_used=1,
            input_chars=input_chars,
            covered_chars=input_chars,
        ),
        reasons=[DegradationReason(code=reason_code, message=reason_message)],
        legacy=False,
    )


def coerce_degradation(
    value: DegradationInfo | Mapping[str, Any] | None,
    *,
    provider: str,
    kind: str = "summary",
) -> DegradationInfo:
    """Normalize a degradation value; derive a conservative default when absent.

    Missing metadata never claims the happy path for a rule-based fallback: a result whose
    provider is ``rule-based fallback`` is always marked as a provider fallback degradation.
    """
    if isinstance(value, DegradationInfo):
        return value.normalized()
    if isinstance(value, Mapping):
        return DegradationInfo.from_value(value)
    if str(provider or "").strip() == RULE_BASED_FALLBACK_PROVIDER:
        if kind == "calibration":
            return rule_based_degradation(
                0,
                reason_code="calibration_provider_failed",
                reason_message="rule-based fallback calibration used",
            )
        return rule_based_degradation(
            0,
            reason_code="summary_provider_failed",
            reason_message="rule-based fallback summary used",
        )
    return single_pass_degradation(0)


def _optional_int(value: Any) -> int | None:
    if value is None or isinstance(value, bool):
        return None
    try:
        return int(value)
    except (TypeError, ValueError):
        return None


def _optional_bool(value: Any) -> bool | None:
    if value is None:
        return None
    if isinstance(value, bool):
        return value
    if isinstance(value, (int, float)):
        return bool(value)
    if isinstance(value, str):
        lowered = value.strip().lower()
        if lowered in {"true", "1", "yes"}:
            return True
        if lowered in {"false", "0", "no"}:
            return False
    return None


@dataclass(slots=True, init=False)
class SummaryResult:
    title: str
    overview: str
    core_points: list[str] = field(default_factory=list)
    controversies: list[str] = field(default_factory=list)
    action_suggestions: list[str] = field(default_factory=list)
    playful_comment: str = ""
    provider: str = "scaffold"
    degradation: DegradationInfo = field(default_factory=DegradationInfo)

    def __init__(
        self,
        *,
        title: str | None = None,
        overview: str | None = None,
        core_points: list[str] | None = None,
        controversies: list[str] | None = None,
        action_suggestions: list[str] | None = None,
        playful_comment: str | None = None,
        provider: str = "scaffold",
        one_line: str | None = None,
        detailed: str | None = None,
        key_points: list[str] | None = None,
        degradation: DegradationInfo | Mapping[str, Any] | None = None,
    ) -> None:
        self.title = str(title or one_line or "").strip()
        self.overview = str(overview or detailed or "").strip()
        self.core_points = [str(item).strip() for item in (core_points or key_points or []) if str(item).strip()]
        self.controversies = [str(item).strip() for item in (controversies or []) if str(item).strip()]
        self.action_suggestions = [str(item).strip() for item in (action_suggestions or []) if str(item).strip()]
        self.playful_comment = str(playful_comment or "").strip()
        self.provider = str(provider or "scaffold").strip() or "scaffold"
        self.degradation = coerce_degradation(degradation, provider=self.provider, kind="summary")

    @property
    def one_line(self) -> str:
        return self.title

    @property
    def key_points(self) -> list[str]:
        return list(self.core_points)

    @property
    def detailed(self) -> str:
        blocks: list[str] = []
        if self.overview:
            blocks.extend(["内容概览", self.overview])
        if self.core_points:
            blocks.extend(["核心观点", *[f"- {item}" for item in self.core_points]])
        if self.controversies:
            blocks.extend(["争议点", *[f"- {item}" for item in self.controversies]])
        if self.action_suggestions:
            blocks.extend(["行动建议", *[f"- {item}" for item in self.action_suggestions]])
        if self.playful_comment:
            blocks.extend(["俏皮点评", self.playful_comment])
        return "\n".join(blocks).strip()

    def to_payload(self) -> dict[str, object]:
        return {
            "title": self.title,
            "overview": self.overview,
            "core_points": list(self.core_points),
            "controversies": list(self.controversies),
            "action_suggestions": list(self.action_suggestions),
            "playful_comment": self.playful_comment,
            "one_line": self.one_line,
            "detailed": self.detailed,
            "key_points": self.key_points,
            "provider": self.provider,
            "degradation": self.degradation.to_dict(),
        }
