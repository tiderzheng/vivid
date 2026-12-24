from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any


@dataclass(slots=True)
class JobRecord:
    job_id: str
    status: str
    stage: str
    progress: int
    message: str
    source: str
    title: str | None
    platform: str | None
    request: dict[str, Any]
    fingerprint: str
    idempotency_key: str | None
    relation: dict[str, Any] | None
    parent_job_id: str | None
    created_at: str
    updated_at: str
    started_at: str | None
    finished_at: str | None
    heartbeat_at: str | None
    worker_pid: int | None
    cancel_requested: bool
    error: dict[str, Any] | None
    result_path: str | None
    workdir: str | None
    summary_provider: str | None
    degraded: int | None
    schema_version: int
    rowid: int | None = None


@dataclass(slots=True)
class JobEvent:
    seq: int
    ts: str
    stage: str
    message: str
    job_id: str = ""
    data: dict[str, Any] | None = None

    def to_view(self) -> dict[str, Any]:
        return {
            "seq": int(self.seq),
            "ts": self.ts,
            "stage": self.stage,
            "message": self.message,
            "data": self.data,
        }


@dataclass(slots=True)
class JobStats:
    counts: dict[str, int] = field(default_factory=dict)

    def to_dict(self) -> dict[str, int]:
        return {
            "queued": int(self.counts.get("queued", 0)),
            "running": int(self.counts.get("running", 0)),
            "completed": int(self.counts.get("completed", 0)),
            "failed": int(self.counts.get("failed", 0)),
            "cancelled": int(self.counts.get("cancelled", 0)),
        }
