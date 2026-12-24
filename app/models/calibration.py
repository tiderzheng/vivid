from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Mapping

from .summary import DegradationInfo, coerce_degradation


@dataclass(slots=True)
class CalibrationResult:
    cn_text: str
    en_text: str
    provider: str = "scaffold"
    degradation: DegradationInfo | Mapping[str, Any] | None = None

    def __post_init__(self) -> None:
        self.degradation = coerce_degradation(self.degradation, provider=self.provider, kind="calibration")

    def to_payload(self) -> dict[str, object]:
        degradation = self.degradation
        if not isinstance(degradation, DegradationInfo):
            degradation = coerce_degradation(degradation, provider=self.provider, kind="calibration")
            self.degradation = degradation
        return {
            "cn_text": self.cn_text,
            "en_text": self.en_text,
            "provider": self.provider,
            "degradation": degradation.to_dict(),
        }
