from __future__ import annotations

import copy
from dataclasses import dataclass, field
from typing import Any, Mapping

"""Vivid unified model configuration schema (``vivid-model-config/2``).

Pure data structures and small pure helpers (no I/O, no network, no secrets).
See ``docs/agent-native.md`` section 13 and ``configs/models/catalog.example.json``
for the public schema and examples.
"""

SCHEMA_ID = "vivid-model-config/2"

OPENAI_CHAT = "openai_chat"
ANTHROPIC_MESSAGES = "anthropic_messages"
PROTOCOLS: tuple[str, ...] = (OPENAI_CHAT, ANTHROPIC_MESSAGES)

# DSH / legacy spellings accepted in `api` (or legacy `protocol`).
PROTOCOL_ALIASES: dict[str, str] = {
    "openai": OPENAI_CHAT,
    "openai_chat": OPENAI_CHAT,
    "openai-chat": OPENAI_CHAT,
    "openai-completions": OPENAI_CHAT,
    "openai_completions": OPENAI_CHAT,
    "openai_compatible": OPENAI_CHAT,
    "openai-compatible": OPENAI_CHAT,
    "chat-completions": OPENAI_CHAT,
    "chat_completions": OPENAI_CHAT,
    ANTHROPIC_MESSAGES: ANTHROPIC_MESSAGES,
    "anthropic": ANTHROPIC_MESSAGES,
    "anthropic-messages": ANTHROPIC_MESSAGES,
    "messages": ANTHROPIC_MESSAGES,
}

CANONICAL_REASONING_LEVELS: tuple[str, ...] = ("off", "low", "medium", "high", "xhigh", "max")
REASONING_ALIASES: dict[str, str] = {
    "": "off",
    "none": "off",
    "disabled": "off",
    "disable": "off",
    "false": "off",
}

CREDENTIAL_SOURCE_ORDER: tuple[str, ...] = ("env", "secret_store", "dsh_credentials")
DSH_FALLBACK_ENV_NAMES: frozenset[str] = frozenset({"CNKI_API_KEY"})

# Legacy path semantics (baseline normalize_reasoning): max is clamped to high.
LEGACY_REASONING_LEVELS: dict[str, str] = {
    "": "off",
    "off": "off",
    "disabled": "off",
    "disable": "off",
    "none": "off",
    "false": "off",
    "high": "high",
    "max": "high",
}

FORBIDDEN_HEADER_NAMES: frozenset[str] = frozenset(
    {
        "authorization",
        "x-api-key",
        "anthropic-version",
        "content-type",
        "content-length",
        "host",
        "cookie",
        "set-cookie",
        "proxy-authorization",
        "transfer-encoding",
        "connection",
    }
)

SECRET_FIELD_NAMES: frozenset[str] = frozenset(
    {
        "api_key",
        "apikey",
        "secret",
        "secret_key",
        "secretkey",
        "token",
        "access_token",
        "refresh_token",
        "password",
        "authorization",
    }
)

RESERVED_WIRE_KEYS: frozenset[str] = frozenset(
    {
        "model",
        "messages",
        "max_tokens",
        "max_completion_tokens",
        "temperature",
        "system",
        "stream",
        "input",
        "top_p",
        "top_k",
        "n",
        "stop",
        "tools",
        "tool_choice",
        "response_format",
        "metadata",
    }
)

OPENAI_WIRE_KEYS: frozenset[str] = frozenset({"reasoning_effort", "thinking"})
ANTHROPIC_WIRE_KEYS: frozenset[str] = frozenset({"thinking"})

TOP_FIELDS: tuple[str, ...] = ("schema", "revision", "defaults", "selected", "providers")
PROVIDER_FIELDS: tuple[str, ...] = (
    "id",
    "name",
    "enabled",
    "api",
    "base_url",
    "api_path",
    "api_key_env",
    "credential_sources",
    "dsh_ref",
    "headers",
    "compat",
    "models",
)
PROVIDER_ALIASES: dict[str, str] = {
    "protocol": "api",
    "baseURL": "base_url",
    "apiKeyEnv": "api_key_env",
    "displayName": "name",
}
MODEL_FIELDS: tuple[str, ...] = (
    "id",
    "name",
    "enabled",
    "context_window",
    "max_output_tokens",
    "input_modalities",
    "reasoning",
    "timeouts",
    "compat",
)
MODEL_ALIASES: dict[str, str] = {
    "contextWindow": "context_window",
    "maxTokens": "max_output_tokens",
    "input": "input_modalities",
}
DEFAULTS_FIELDS: tuple[str, ...] = (
    "max_output_tokens",
    "safety_margin_tokens",
    "min_input_tokens",
    "image_tokens",
    "vision_max_output_tokens",
    "reasoning_floor_seconds",
)
DEFAULTS_MINIMUMS: dict[str, int] = {
    "max_output_tokens": 1,
    "safety_margin_tokens": 0,
    "min_input_tokens": 1,
    "image_tokens": 1,
    "vision_max_output_tokens": 1,
    "reasoning_floor_seconds": 1,
}
TIMEOUT_FIELDS: tuple[str, ...] = ("request_seconds", "reasoning_floor_seconds", "ocr_frame_seconds")
COMPAT_FIELDS: tuple[str, ...] = (
    "max_tokens_field",
    "supports_reasoning_effort",
    "system_role",
    "anthropic_version",
    "stream",
)
REASONING_FIELDS: tuple[str, ...] = ("default", "levels")
LEVEL_SPEC_FIELDS: tuple[str, ...] = ("wire", "budget_tokens", "description")
SELECTION_FIELDS: tuple[str, ...] = ("model", "reasoning", "fallbacks")
FALLBACK_FIELDS: tuple[str, ...] = ("model", "reasoning")
ROLES: tuple[str, ...] = ("summary", "calibration", "vision")

CONTEXT_WINDOW_MIN = 256
CONTEXT_WINDOW_MAX = 10_000_000
MAX_OUTPUT_MIN = 1
MAX_FALLBACKS = 8
MAX_PROVIDER_NAME = 120
MAX_MODEL_NAME = 160
MAX_MODEL_ID = 200
MAX_BASE_URL = 2048
MAX_HEADER_VALUE = 1024
MAX_DESCRIPTION = 200
MAX_API_PATH = 2048


def canonical_protocol(value: Any) -> str | None:
    """Return the canonical protocol for an alias, or None when unsupported."""
    if not isinstance(value, str):
        return None
    text = value.strip().lower()
    return PROTOCOL_ALIASES.get(text)


def normalize_reasoning_level(value: Any) -> str | None:
    """Normalize a catalog reasoning level; returns None for unknown names."""
    if value is None:
        return "off"
    if not isinstance(value, str):
        return None
    text = value.strip().lower()
    if text in CANONICAL_REASONING_LEVELS:
        return text
    return REASONING_ALIASES.get(text)


def legacy_reasoning_level(value: Any) -> str:
    """Baseline legacy normalization (off/high, max→high). Raises ValueError otherwise."""
    text = "" if value is None else str(value).strip().lower()
    if text in LEGACY_REASONING_LEVELS:
        return LEGACY_REASONING_LEVELS[text]
    raise ValueError(
        f"Unsupported reasoning level: {value!r} (expected 'off' or 'high'; 'max' maps to 'high')"
    )


def implicit_off_wire(protocol: str | None) -> dict[str, Any]:
    if canonical_protocol(protocol) == ANTHROPIC_MESSAGES:
        return {"thinking": {"type": "disabled"}}
    return {}


def make_model_ref(provider_id: str, model_id: str) -> str:
    return f"{provider_id}/{model_id}"


def parse_model_ref(ref: Any) -> tuple[str, str] | None:
    """Split ``provider_id/model_id`` at the first '/'. Returns None when malformed."""
    if not isinstance(ref, str):
        return None
    text = ref.strip()
    if not text or text != ref or "/" not in text:
        return None
    provider_id, model_id = text.split("/", 1)
    if not provider_id or not model_id:
        return None
    if provider_id != provider_id.strip() or model_id != model_id.strip():
        return None
    return provider_id, model_id


# --------------------------------------------------------------------------- issues / validation
@dataclass(slots=True)
class ValidationIssue:
    code: str
    severity: str  # "error" | "warning" | "info"
    path: str
    message: str
    hint: str | None = None

    def to_dict(self) -> dict[str, Any]:
        payload: dict[str, Any] = {
            "code": self.code,
            "severity": self.severity,
            "path": self.path,
            "message": self.message,
        }
        if self.hint:
            payload["hint"] = self.hint
        return payload


@dataclass(slots=True)
class ValidationResult:
    ok: bool
    errors: list[ValidationIssue] = field(default_factory=list)
    warnings: list[ValidationIssue] = field(default_factory=list)

    @property
    def issues(self) -> list[ValidationIssue]:
        return list(self.errors) + list(self.warnings)

    def to_dict(self) -> dict[str, Any]:
        return {
            "ok": bool(self.ok),
            "errors": [issue.to_dict() for issue in self.errors],
            "warnings": [issue.to_dict() for issue in self.warnings],
        }


def dedupe_issues(issues: list[ValidationIssue]) -> list[ValidationIssue]:
    seen: set[tuple[str, str, str, str]] = set()
    unique: list[ValidationIssue] = []
    for issue in issues:
        key = (issue.code, issue.severity, issue.path, issue.message)
        if key in seen:
            continue
        seen.add(key)
        unique.append(issue)
    return unique


# --------------------------------------------------------------------------- defaults / timeouts / compat
@dataclass(slots=True)
class Defaults:
    max_output_tokens: int = 8192
    safety_margin_tokens: int = 256
    min_input_tokens: int = 128
    image_tokens: int = 2048
    vision_max_output_tokens: int = 2048
    reasoning_floor_seconds: int = 600

    def to_dict(self) -> dict[str, int]:
        return {
            "max_output_tokens": int(self.max_output_tokens),
            "safety_margin_tokens": int(self.safety_margin_tokens),
            "min_input_tokens": int(self.min_input_tokens),
            "image_tokens": int(self.image_tokens),
            "vision_max_output_tokens": int(self.vision_max_output_tokens),
            "reasoning_floor_seconds": int(self.reasoning_floor_seconds),
        }


@dataclass(slots=True)
class Timeouts:
    request_seconds: int | None = None
    reasoning_floor_seconds: int | None = None
    ocr_frame_seconds: int | None = None

    def to_dict(self) -> dict[str, int | None]:
        return {
            "request_seconds": self.request_seconds,
            "reasoning_floor_seconds": self.reasoning_floor_seconds,
            "ocr_frame_seconds": self.ocr_frame_seconds,
        }

    def to_declared_dict(self) -> dict[str, int]:
        payload: dict[str, int] = {}
        for name in TIMEOUT_FIELDS:
            value = getattr(self, name)
            if value is not None:
                payload[name] = int(value)
        return payload


@dataclass(slots=True)
class Compat:
    """Effective compatibility switches for one provider+model (protocol specific)."""

    protocol: str = OPENAI_CHAT
    max_tokens_field: str = "max_tokens"
    supports_reasoning_effort: bool = False
    system_role: str = "system"
    anthropic_version: str = "2023-06-01"
    stream: bool = True

    def to_dict(self) -> dict[str, Any]:
        if self.protocol == ANTHROPIC_MESSAGES:
            return {"anthropic_version": self.anthropic_version, "stream": self.stream}
        return {
            "max_tokens_field": self.max_tokens_field,
            "supports_reasoning_effort": self.supports_reasoning_effort,
            "system_role": self.system_role,
            "stream": self.stream,
        }

    @classmethod
    def merge(cls, protocol: str | None, provider_compat: Mapping[str, Any] | None, model_compat: Mapping[str, Any] | None) -> "Compat":
        merged: dict[str, Any] = {}
        for source in (provider_compat or {}, model_compat or {}):
            if isinstance(source, Mapping):
                for key, value in source.items():
                    if key in COMPAT_FIELDS:
                        merged[key] = value
        proto = canonical_protocol(protocol) or OPENAI_CHAT
        compat = cls(protocol=proto)
        if isinstance(merged.get("max_tokens_field"), str) and merged["max_tokens_field"] in {"max_tokens", "max_completion_tokens"}:
            compat.max_tokens_field = merged["max_tokens_field"]
        if isinstance(merged.get("supports_reasoning_effort"), bool):
            compat.supports_reasoning_effort = merged["supports_reasoning_effort"]
        if isinstance(merged.get("system_role"), str) and merged["system_role"] in {"system", "developer"}:
            compat.system_role = merged["system_role"]
        if isinstance(merged.get("anthropic_version"), str) and merged["anthropic_version"].strip():
            compat.anthropic_version = merged["anthropic_version"].strip()
        if isinstance(merged.get("stream"), bool):
            compat.stream = merged["stream"]
        return compat


# --------------------------------------------------------------------------- reasoning
@dataclass(slots=True)
class LevelSpec:
    wire: dict[str, Any] = field(default_factory=dict)
    budget_tokens: int | None = None
    description: str | None = None

    def to_dict(self) -> dict[str, Any]:
        payload: dict[str, Any] = {"wire": copy.deepcopy(self.wire)}
        if self.budget_tokens is not None:
            payload["budget_tokens"] = int(self.budget_tokens)
        if self.description:
            payload["description"] = self.description
        return payload


@dataclass(slots=True)
class ReasoningConfig:
    default: str | None = None
    levels: dict[str, LevelSpec] = field(default_factory=dict)

    def available_levels(self) -> list[str]:
        ordered = ["off"]
        ordered.extend(level for level in CANONICAL_REASONING_LEVELS if level != "off" and level in self.levels)
        ordered.extend(sorted(level for level in self.levels if level not in ordered))
        return ordered

    def default_level(self) -> str:
        if self.default is None:
            return "off"
        normalized = normalize_reasoning_level(self.default)
        return normalized or "off"

    def to_dict(self) -> dict[str, Any]:
        payload: dict[str, Any] = {}
        if self.default is not None:
            payload["default"] = self.default
        payload["levels"] = {name: self.levels[name].to_dict() for name in self.levels}
        return payload


@dataclass(slots=True)
class ReasoningPlan:
    """One request's reasoning decision (contract §3.1)."""

    level: str
    wire: dict[str, Any] = field(default_factory=dict)
    budget_tokens: int | None = None

    def to_dict(self) -> dict[str, Any]:
        return {"level": self.level, "wire": copy.deepcopy(self.wire), "budget_tokens": self.budget_tokens}


@dataclass(slots=True)
class ReasoningSpec:
    """Model-level reasoning declaration compiled for catalog resolution."""

    default: str = "off"
    levels: dict[str, LevelSpec] = field(default_factory=dict)
    available_levels: list[str] = field(default_factory=lambda: ["off"])

    def resolve(self, level: str | None, protocol: str | None) -> ReasoningPlan:
        """Resolve one level to its wire plan (raises KeyError for undeclared levels)."""
        proto = canonical_protocol(protocol) or OPENAI_CHAT
        chosen = self.default if level is None else (normalize_reasoning_level(level) or "")
        if chosen == "off":
            return ReasoningPlan(level="off", wire=implicit_off_wire(proto), budget_tokens=0)
        if chosen not in self.levels:
            raise KeyError(chosen)
        spec = self.levels[chosen]
        wire = copy.deepcopy(spec.wire) if isinstance(spec.wire, dict) else {}
        if proto == ANTHROPIC_MESSAGES:
            budget = self._anthropic_budget(spec, wire)
            return ReasoningPlan(level=chosen, wire=wire, budget_tokens=budget)
        return ReasoningPlan(level=chosen, wire=wire, budget_tokens=0)

    @staticmethod
    def _anthropic_budget(spec: LevelSpec, wire: dict[str, Any]) -> int:
        thinking = wire.get("thinking")
        if isinstance(thinking, Mapping) and thinking.get("type") == "enabled":
            value = thinking.get("budget_tokens")
            if isinstance(value, int) and not isinstance(value, bool):
                return value
        return int(spec.budget_tokens or 0)


def compile_reasoning(model: "Model", protocol: str | None) -> ReasoningSpec:
    proto = canonical_protocol(protocol) or OPENAI_CHAT
    config = model.reasoning
    levels: dict[str, LevelSpec] = {}
    for name, spec in config.levels.items():
        normalized = normalize_reasoning_level(name)
        if normalized is None:
            continue
        levels[normalized] = spec
    default = config.default_level()
    if default != "off" and default not in levels:
        default = "off"
    available = ["off"] + [lvl for lvl in CANONICAL_REASONING_LEVELS if lvl != "off" and lvl in levels]
    available.extend(sorted(lvl for lvl in levels if lvl not in available))
    return ReasoningSpec(default=default, levels=levels, available_levels=available)


# --------------------------------------------------------------------------- models / providers
@dataclass(slots=True)
class Model:
    id: str
    name: str | None = None
    enabled: bool = True
    context_window: int | None = None
    max_output_tokens: int | None = None
    input_modalities: list[str] = field(default_factory=list)
    reasoning: ReasoningConfig = field(default_factory=ReasoningConfig)
    timeouts: Timeouts = field(default_factory=Timeouts)
    compat: dict[str, Any] = field(default_factory=dict)
    # raw declaration flags used for lossless serialization decisions
    _declared_name: bool = True
    _declared_modalities: bool = False

    @property
    def declared(self) -> bool:
        return self.context_window is not None

    @property
    def display_name(self) -> str:
        return self.name or self.id

    def effective_max_output_tokens(self, defaults: Defaults) -> int | None:
        if self.context_window is None:
            return None
        if self.max_output_tokens is not None:
            return int(self.max_output_tokens)
        return min(int(defaults.max_output_tokens), max(256, int(self.context_window) // 4))

    def defaulted_fields(self, defaults: Defaults) -> list[str]:
        if self.context_window is not None and self.max_output_tokens is None:
            return ["max_output_tokens"]
        return []

    def to_dict(self) -> dict[str, Any]:
        payload: dict[str, Any] = {"id": self.id}
        if self.name is not None and self.name != self.id:
            payload["name"] = self.name
        elif self.name is not None and self._declared_name:
            payload["name"] = self.name
        if not self.enabled:
            payload["enabled"] = False
        if self.context_window is not None:
            payload["context_window"] = int(self.context_window)
        if self.max_output_tokens is not None:
            payload["max_output_tokens"] = int(self.max_output_tokens)
        if self._declared_modalities or (self.context_window is not None and self.input_modalities and self.input_modalities != ["text"]):
            payload["input_modalities"] = list(self.input_modalities)
        if self.reasoning.default is not None or self.reasoning.levels:
            payload["reasoning"] = self.reasoning.to_dict()
        timeouts = self.timeouts.to_declared_dict()
        if timeouts:
            payload["timeouts"] = timeouts
        if self.compat:
            payload["compat"] = copy.deepcopy(self.compat)
        return payload


@dataclass(slots=True)
class Provider:
    id: str
    name: str | None = None
    enabled: bool = True
    api: str = OPENAI_CHAT
    base_url: str = ""
    api_path: str | None = None
    api_key_env: str | None = None
    credential_sources: list[str] | None = None
    dsh_ref: str | None = None
    headers: dict[str, Any] = field(default_factory=dict)
    compat: dict[str, Any] = field(default_factory=dict)
    models: list[Model] = field(default_factory=list)
    _declared_name: bool = True

    @property
    def display_name(self) -> str:
        return self.name or self.id

    @property
    def protocol(self) -> str:
        return canonical_protocol(self.api) or self.api

    @property
    def protocol_supported(self) -> bool:
        return canonical_protocol(self.api) is not None

    def effective_credential_sources(self) -> list[str]:
        if self.credential_sources is not None:
            wanted = {str(item).strip().lower() for item in self.credential_sources}
        else:
            wanted = {"env"}
            if self.api_key_env == "CNKI_API_KEY":
                wanted.add("dsh_credentials")
        if self.api_key_env == "CNKI_API_KEY":
            wanted.add("dsh_credentials")
        elif not self.api_key_env and self.dsh_ref and self.credential_sources is None:
            wanted.add("dsh_credentials")
        return [name for name in CREDENTIAL_SOURCE_ORDER if name in wanted]

    def effective_dsh_ref(self) -> str | None:
        if "dsh_credentials" not in self.effective_credential_sources():
            return None
        return self.dsh_ref or self.api_key_env

    def find_model(self, model_id: str) -> Model | None:
        for model in self.models:
            if model.id == model_id:
                return model
        return None

    def to_dict(self) -> dict[str, Any]:
        payload: dict[str, Any] = {"id": self.id}
        if self.name is not None and (self.name != self.id or self._declared_name):
            payload["name"] = self.name
        if not self.enabled:
            payload["enabled"] = False
        payload["api"] = canonical_protocol(self.api) or self.api
        payload["base_url"] = self.base_url
        if self.api_path is not None:
            payload["api_path"] = self.api_path
        if self.api_key_env is not None:
            payload["api_key_env"] = self.api_key_env
        if self.credential_sources is not None:
            payload["credential_sources"] = list(self.credential_sources)
        if self.dsh_ref is not None:
            payload["dsh_ref"] = self.dsh_ref
        if self.headers:
            payload["headers"] = copy.deepcopy(self.headers)
        if self.compat:
            payload["compat"] = copy.deepcopy(self.compat)
        payload["models"] = [model.to_dict() for model in self.models]
        return payload


@dataclass(slots=True)
class Fallback:
    model: str
    reasoning: str | None = None

    def to_dict(self) -> dict[str, Any]:
        payload: dict[str, Any] = {"model": self.model}
        if self.reasoning is not None:
            payload["reasoning"] = self.reasoning
        return payload


@dataclass(slots=True)
class Selection:
    model: str
    reasoning: str | None = None
    fallbacks: list[Fallback] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        payload: dict[str, Any] = {"model": self.model}
        if self.reasoning is not None:
            payload["reasoning"] = self.reasoning
        if self.fallbacks:
            payload["fallbacks"] = [item.to_dict() for item in self.fallbacks]
        return payload


@dataclass(slots=True)
class Catalog:
    schema: str = SCHEMA_ID
    revision: int = 0
    defaults: Defaults = field(default_factory=Defaults)
    selected: dict[str, Selection | None] = field(
        default_factory=lambda: {"summary": None, "calibration": None, "vision": None}
    )
    providers: list[Provider] = field(default_factory=list)
    # names of defaults explicitly present in the source document (preserved on save)
    _declared_defaults: set[str] = field(default_factory=set)

    def find_provider(self, provider_id: str) -> Provider | None:
        for provider in self.providers:
            if provider.id == provider_id:
                return provider
        return None

    def find_model(self, ref: str) -> tuple[Provider, Model] | None:
        parsed = parse_model_ref(ref)
        if parsed is None:
            return None
        provider = self.find_provider(parsed[0])
        if provider is None:
            return None
        model = provider.find_model(parsed[1])
        if model is None:
            return None
        return provider, model

    def to_dict(self, *, include_revision: bool = True) -> dict[str, Any]:
        payload: dict[str, Any] = {"schema": SCHEMA_ID}
        if include_revision:
            payload["revision"] = int(self.revision)
        payload["defaults"] = {
            name: int(getattr(self.defaults, name))
            for name in DEFAULTS_FIELDS
            if name in self._declared_defaults or int(getattr(self.defaults, name)) != int(getattr(Defaults(), name))
        }
        payload["selected"] = {role: (self.selected.get(role).to_dict() if self.selected.get(role) is not None else None) for role in ROLES}
        payload["providers"] = [provider.to_dict() for provider in self.providers]
        return payload


# --------------------------------------------------------------------------- validation helpers shared with validate.py
def redact_value(value: Any) -> str:
    """Never echo secret-like values into issues; keep only the type/shape."""
    return type(value).__name__


def model_ref_valid(ref: Any) -> bool:
    return parse_model_ref(ref) is not None
