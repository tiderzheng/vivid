from __future__ import annotations

import dataclasses
import math
import re
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Mapping

from .errors import CONTRACT_VERSION

_SECRET_KEY_RE = re.compile(
    r"(api_key|apikey|secret|password|passwd|authorization|cookie|sessdata|access_token|refresh_token|^token$)",
    re.IGNORECASE,
)
_SECRET_VALUE_PATTERNS: tuple[re.Pattern[str], ...] = (
    re.compile(r"(?i)(bearer\s+)[A-Za-z0-9._\-~+/=]+"),
    re.compile(r"(?i)(sessdata=)[^;\s]+"),
    re.compile(r"(?i)(api[_-]?key\s*[=:]\s*)[^\s,;\"']+"),
    re.compile(r"(?i)(authorization\s*[=:]\s*)[^\s,;\"']+"),
)


def utc_now() -> datetime:
    return datetime.now(timezone.utc)


def now_iso() -> str:
    return format_utc(utc_now())


def format_utc(value: datetime) -> str:
    if value.tzinfo is None:
        value = value.replace(tzinfo=timezone.utc)
    value = value.astimezone(timezone.utc)
    return value.strftime("%Y-%m-%dT%H:%M:%S.") + f"{value.microsecond // 1000:03d}Z"


def parse_utc(value: str | None) -> datetime | None:
    if not value or not isinstance(value, str):
        return None
    text = value.strip()
    if not text:
        return None
    if text.endswith("Z"):
        text = text[:-1] + "+00:00"
    try:
        parsed = datetime.fromisoformat(text)
    except ValueError:
        return None
    if parsed.tzinfo is None:
        parsed = parsed.replace(tzinfo=timezone.utc)
    return parsed.astimezone(timezone.utc)


def jsonable(value: Any) -> Any:
    """Convert a value to strictly JSON-serialisable builtins."""
    if value is None or isinstance(value, (str, bool, int)):
        return value
    if isinstance(value, float):
        return value if math.isfinite(value) else None
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, (datetime,)):
        return format_utc(value)
    if isinstance(value, Mapping):
        return {str(key): jsonable(item) for key, item in value.items()}
    if isinstance(value, (list, tuple, set, frozenset)):
        return [jsonable(item) for item in value]
    if dataclasses.is_dataclass(value) and not isinstance(value, type):
        return jsonable(dataclasses.asdict(value))
    # Exceptions and unknown objects: keep a safe textual representation.
    if isinstance(value, BaseException):
        return f"{type(value).__name__}: {value}"
    return str(value)


def _scrub_string(text: str) -> str:
    result = text
    for pattern in _SECRET_VALUE_PATTERNS:
        result = pattern.sub(lambda match: match.group(1) + "***", result)
    return result


def redact_secrets(value: Any, *, max_string: int | None = None) -> Any:
    """Recursively redact secret-like keys and token-shaped strings."""
    if isinstance(value, Mapping):
        cleaned: dict[str, Any] = {}
        for key, item in value.items():
            name = str(key)
            if _SECRET_KEY_RE.search(name):
                if name.lower() == "idempotency_key":
                    cleaned[name] = redact_secrets(item, max_string=max_string)
                elif name.lower().endswith("token") and name.lower() in {
                    "chunks",
                    "input_tokens",
                    "output_tokens",
                    "prompt_tokens",
                    "completion_tokens",
                    "total_tokens",
                }:
                    cleaned[name] = redact_secrets(item, max_string=max_string)
                else:
                    cleaned[name] = "***"
            else:
                cleaned[name] = redact_secrets(item, max_string=max_string)
        return cleaned
    if isinstance(value, (list, tuple, set, frozenset)):
        return [redact_secrets(item, max_string=max_string) for item in value]
    if isinstance(value, str):
        text = _scrub_string(value)
        if max_string is not None and len(text) > max_string:
            text = text[:max_string] + "... [truncated]"
        return text
    return value


def new_request_id() -> str:
    return uuid.uuid4().hex


def make_envelope(
    command: str,
    *,
    data: Any = None,
    error: Mapping[str, Any] | None = None,
    warnings: list[str] | None = None,
    elapsed_ms: int | None = None,
    request_id: str | None = None,
) -> dict[str, Any]:
    envelope: dict[str, Any] = {
        "schema_version": str(CONTRACT_VERSION),
        "ok": error is None,
        "command": str(command),
        "request_id": request_id or new_request_id(),
    }
    if error is None:
        envelope["data"] = jsonable(data if data is not None else {})
    else:
        envelope["error"] = {
            "code": str(error.get("code") or "internal_error"),
            "message": str(error.get("message") or ""),
            "retryable": bool(error.get("retryable", False)),
            "details": jsonable(error.get("details") or {}),
        }
    envelope["warnings"] = list(warnings or [])
    envelope["meta"] = {
        "elapsed_ms": int(elapsed_ms or 0),
        "contract_version": str(CONTRACT_VERSION),
    }
    return envelope
