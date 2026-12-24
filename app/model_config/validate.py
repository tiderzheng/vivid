from __future__ import annotations

import re
from dataclasses import replace
from typing import Any, Mapping
from urllib.parse import urlsplit

from .schema import (
    ANTHROPIC_MESSAGES,
    ANTHROPIC_WIRE_KEYS,
    CANONICAL_REASONING_LEVELS,
    COMPAT_FIELDS,
    CONTEXT_WINDOW_MAX,
    CONTEXT_WINDOW_MIN,
    CREDENTIAL_SOURCE_ORDER,
    FORBIDDEN_HEADER_NAMES,
    MAX_BASE_URL,
    MAX_DESCRIPTION,
    MAX_FALLBACKS,
    MAX_HEADER_VALUE,
    MAX_MODEL_ID,
    MAX_MODEL_NAME,
    MAX_OUTPUT_MIN,
    MAX_PROVIDER_NAME,
    MAX_API_PATH,
    OPENAI_CHAT,
    OPENAI_WIRE_KEYS,
    RESERVED_WIRE_KEYS,
    ROLES,
    LevelSpec,
    ValidationIssue,
    ValidationResult,
    Catalog,
    Compat,
    Defaults,
    Model,
    Provider,
    dedupe_issues,
    legacy_reasoning_level,
    normalize_reasoning_level,
    parse_model_ref,
)

PROVIDER_ID_RE = re.compile(r"^[a-z0-9][a-z0-9_-]{0,63}$")
ENV_NAME_RE = re.compile(r"^[A-Z][A-Z0-9_]{0,63}$")
HEADER_NAME_RE = re.compile(r"^[A-Za-z0-9!#$%&'*+.^_`|~-]+$")
_LOOPBACK_HOSTS = {"localhost", "127.0.0.1", "::1"}


def _path(path: str, key: str) -> str:
    return f"{path}.{key}" if path else key


def _valid_http_url(value: str) -> bool:
    if not isinstance(value, str) or not value or len(value) > MAX_BASE_URL:
        return False
    if any(ch in value for ch in ("\r", "\n", " ", "\t")):
        return False
    try:
        parts = urlsplit(value)
    except ValueError:
        return False
    if parts.scheme.lower() not in {"http", "https"}:
        return False
    if not parts.netloc or not parts.hostname:
        return False
    if parts.username is not None or parts.password is not None:
        return False
    return True


class _Collector:
    def __init__(self, strict: bool) -> None:
        self.strict = strict
        self.issues: list[ValidationIssue] = []

    def error(self, code: str, path: str, message: str, hint: str | None = None) -> None:
        self.issues.append(ValidationIssue(code=code, severity="error", path=path, message=message, hint=hint))

    def warning(self, code: str, path: str, message: str, hint: str | None = None) -> None:
        if code == "unknown_field" and self.strict:
            self.error(code, path, message, hint)
            return
        self.issues.append(ValidationIssue(code=code, severity="warning", path=path, message=message, hint=hint))


# --------------------------------------------------------------------------- compat / reasoning
def validate_compat(compat: Mapping[str, Any], path: str) -> list[tuple[str, str]]:
    problems: list[tuple[str, str]] = []
    for key, value in compat.items():
        child = _path(path, str(key))
        if key not in COMPAT_FIELDS:
            problems.append(("invalid_compat", f"{child}: unknown compat key"))
        elif key == "max_tokens_field":
            if value not in {"max_tokens", "max_completion_tokens"}:
                problems.append(("invalid_compat", f"{child}: must be 'max_tokens' or 'max_completion_tokens'"))
        elif key == "supports_reasoning_effort":
            if not isinstance(value, bool):
                problems.append(("invalid_compat", f"{child}: must be a boolean"))
        elif key == "system_role":
            if value not in {"system", "developer"}:
                problems.append(("invalid_compat", f"{child}: must be 'system' or 'developer'"))
        elif key == "anthropic_version":
            if not isinstance(value, str) or not value.strip():
                problems.append(("invalid_compat", f"{child}: must be a non-empty string"))
        elif key == "stream":
            if not isinstance(value, bool):
                problems.append(("invalid_compat", f"{child}: must be a boolean"))
    return problems


def validate_reasoning_wire(protocol: str, level: str, spec: LevelSpec) -> list[tuple[str, str]]:
    """Validate one declared reasoning level wire for ``protocol``."""
    problems: list[tuple[str, str]] = []
    wire = spec.wire if isinstance(spec.wire, Mapping) else {}
    if spec.description is not None and len(spec.description) > MAX_DESCRIPTION:
        problems.append(("invalid_reasoning_wire", f"description exceeds {MAX_DESCRIPTION} characters"))
    if spec.budget_tokens is not None:
        if not isinstance(spec.budget_tokens, int) or isinstance(spec.budget_tokens, bool):
            problems.append(("invalid_reasoning_wire", "budget_tokens must be an integer"))
    for key in wire:
        if key in RESERVED_WIRE_KEYS:
            problems.append(("invalid_reasoning_wire", f"wire key '{key}' is reserved and not allowed"))
    if protocol == ANTHROPIC_MESSAGES:
        extra = [key for key in wire if key not in ANTHROPIC_WIRE_KEYS]
        if extra:
            problems.append(("invalid_reasoning_wire", f"wire keys not allowed for anthropic_messages: {', '.join(sorted(extra))}"))
        thinking = wire.get("thinking")
        if not isinstance(thinking, Mapping):
            problems.append(("invalid_reasoning_wire", "anthropic_messages wire requires a 'thinking' object"))
            return problems
        thinking_type = thinking.get("type")
        if thinking_type not in {"disabled", "enabled"}:
            problems.append(("invalid_reasoning_wire", "thinking.type must be 'disabled' or 'enabled'"))
            return problems
        if set(thinking) - {"type", "budget_tokens"}:
            problems.append(("invalid_reasoning_wire", "thinking accepts only 'type' and 'budget_tokens'"))
        if thinking_type == "enabled":
            wire_budget = thinking.get("budget_tokens")
            if not isinstance(wire_budget, int) or isinstance(wire_budget, bool) or wire_budget < 1024:
                problems.append(("invalid_reasoning_wire", "enabled thinking requires integer budget_tokens >= 1024"))
            elif spec.budget_tokens is not None and spec.budget_tokens != wire_budget:
                problems.append(("invalid_reasoning_wire", "budget_tokens must equal wire.thinking.budget_tokens"))
            if level == "off":
                problems.append(("invalid_reasoning_wire", "level 'off' cannot enable thinking"))
            elif spec.budget_tokens is None:
                pass  # wire.thinking.budget_tokens is the canonical source for anthropic_messages
        else:  # disabled
            if "budget_tokens" in thinking:
                problems.append(("invalid_reasoning_wire", "disabled thinking must not carry budget_tokens"))
            if level != "off":
                problems.append(("invalid_reasoning_wire", f"declared level '{level}' must enable thinking"))
            if spec.budget_tokens not in (None, 0):
                problems.append(("invalid_reasoning_wire", "disabled thinking must not declare budget_tokens"))
        return problems
    # openai_chat
    extra = [key for key in wire if key not in OPENAI_WIRE_KEYS]
    if extra:
        problems.append(("invalid_reasoning_wire", f"wire keys not allowed for openai_chat: {', '.join(sorted(extra))}"))
    if spec.budget_tokens is not None:
        problems.append(("invalid_reasoning_wire", "budget_tokens is not allowed for openai_chat (express reasoning via wire)"))
    if "reasoning_effort" in wire:
        effort = wire["reasoning_effort"]
        if effort is not None and not isinstance(effort, str):
            problems.append(("invalid_reasoning_wire", "reasoning_effort must be a string or null"))
        elif effort is not None:
            problems.append(("__supports_reasoning_effort__", "reasoning_effort wire requires compat.supports_reasoning_effort=true"))
    if "thinking" in wire:
        thinking = wire["thinking"]
        if not isinstance(thinking, Mapping):
            problems.append(("invalid_reasoning_wire", "thinking wire must be an object"))
        else:
            if "type" in thinking and not isinstance(thinking.get("type"), str):
                problems.append(("invalid_reasoning_wire", "thinking.type must be a string"))
            if "budget_tokens" in thinking:
                problems.append(("invalid_reasoning_wire", "thinking budget_tokens is not allowed for openai_chat"))
    return problems


def _validate_model_reasoning(
    model: Model, provider: Provider, compat: Compat, path: str, out: _Collector
) -> None:
    protocol = canonical_or_raw(provider)
    reasoning = model.reasoning
    levels_path = _path(path, "reasoning.levels")
    if reasoning.default is not None:
        default_norm = normalize_reasoning_level(reasoning.default)
        if default_norm is None:
            out.error("invalid_reasoning_level", _path(path, "reasoning.default"), f"Unknown reasoning default: {reasoning.default}")
        elif default_norm != "off" and default_norm not in reasoning.levels:
            out.error(
                "invalid_reasoning_level",
                _path(path, "reasoning.default"),
                f"reasoning.default '{reasoning.default}' is not a declared level",
                hint="available levels: off, " + ", ".join(sorted(reasoning.levels)),
            )
    for level, spec in reasoning.levels.items():
        level_path = _path(levels_path, level)
        if level not in CANONICAL_REASONING_LEVELS:
            out.error("invalid_reasoning_level", level_path, f"Unknown reasoning level: {level}")
            continue
        if not isinstance(spec.wire, Mapping) or not spec.wire:
            out.error("invalid_reasoning_wire", _path(level_path, "wire"), "declared reasoning levels require a non-empty wire object")
            continue
        for code, message in validate_reasoning_wire(protocol, level, spec):
            if code == "__supports_reasoning_effort__":
                if not compat.supports_reasoning_effort:
                    out.error(
                        "invalid_reasoning_wire",
                        _path(level_path, "wire"),
                        message,
                        hint="set compat.supports_reasoning_effort=true or use a thinking wire",
                    )
                continue
            target_path = _path(level_path, "wire")
            if message.startswith("budget_tokens"):
                target_path = _path(level_path, "budget_tokens")
            elif message.startswith("thinking budget_tokens"):
                target_path = _path(level_path, "wire.thinking.budget_tokens")
            out.error(code, target_path, message)


def canonical_or_raw(provider: Provider) -> str:
    return provider.protocol if provider.protocol_supported else provider.api


# --------------------------------------------------------------------------- provider-validation helpers
def _validate_headers(headers: Mapping[str, Any], path: str, out: _Collector) -> None:
    for raw_name, value in headers.items():
        name = str(raw_name)
        child = _path(path, name)
        lowered = name.strip().lower()
        if lowered in FORBIDDEN_HEADER_NAMES:
            out.error("forbidden_header", child, f"Header '{name}' is managed by the protocol driver and cannot be set in catalog")
            continue
        if not HEADER_NAME_RE.match(name):
            out.error("forbidden_header", child, "Header name contains illegal characters")
            continue
        if not isinstance(value, str) or not value or len(value) > MAX_HEADER_VALUE:
            out.error("forbidden_header", child, f"Header value must be a non-empty string of at most {MAX_HEADER_VALUE} characters")
            continue
        if "\r" in value or "\n" in value:
            out.error("forbidden_header", child, "Header value must not contain CR/LF characters")
        if "{{" in value or "${" in value:
            out.error("forbidden_header", child, "Header values must be literal (no interpolation)")


def _validate_model_capabilities(
    provider: Provider, model: Model, path: str, defaults: Defaults, seen: set[str], out: _Collector
) -> None:
    if "id" not in dir(model):
        return
    if not model.id:
        out.error("missing_field", _path(path, "id"), "model.id is required")
    else:
        if len(model.id) > MAX_MODEL_ID:
            out.error("invalid_value", _path(path, "id"), f"model.id exceeds {MAX_MODEL_ID} characters")
        if model.id != model.id.strip():
            out.error("invalid_value", _path(path, "id"), "model.id must not have leading/trailing whitespace")
        if model.id in seen:
            out.error("duplicate_model_id", _path(path, "id"), f"Duplicate model id in provider: {model.id}")
        seen.add(model.id)
    if model.name is not None and len(model.name) > MAX_MODEL_NAME:
        out.error("invalid_value", _path(path, "name"), f"model.name exceeds {MAX_MODEL_NAME} characters")
    context = model.context_window
    context_valid = False
    if context is not None:
        if not isinstance(context, int) or isinstance(context, bool):
            out.error("invalid_type", _path(path, "context_window"), "context_window must be an integer or null")
        elif context < CONTEXT_WINDOW_MIN or context > CONTEXT_WINDOW_MAX:
            out.error(
                "invalid_model_capabilities",
                _path(path, "context_window"),
                f"context_window must be between {CONTEXT_WINDOW_MIN} and {CONTEXT_WINDOW_MAX}",
            )
        else:
            context_valid = True
    max_output = model.max_output_tokens
    if context is None:
        if max_output is not None:
            out.error(
                "incomplete_capabilities",
                _path(path, "max_output_tokens"),
                "max_output_tokens requires context_window to be declared",
            )
    elif context_valid:
        effective: int
        if max_output is not None:
            effective = int(max_output)
            if effective < MAX_OUTPUT_MIN or effective >= context:
                out.error(
                    "invalid_model_capabilities",
                    _path(path, "max_output_tokens"),
                    "max_output_tokens must be >= 1 and strictly less than context_window",
                )
        else:
            effective = min(int(defaults.max_output_tokens), max(256, context // 4))
        remaining = context - int(defaults.min_input_tokens) - int(defaults.safety_margin_tokens)
        if effective < context and effective > remaining:
            out.error(
                "invalid_model_capabilities",
                _path(path, "max_output_tokens"),
                "max_output_tokens leaves less than min_input_tokens + safety_margin_tokens of context for input",
            )
    # modalities
    if context is not None or model.input_modalities:
        if not model.input_modalities:
            out.error(
                "invalid_model_capabilities",
                _path(path, "input_modalities"),
                "input_modalities must be a non-empty subset of ['text', 'image']",
            )
        for modality in model.input_modalities:
            if modality not in {"text", "image"}:
                out.error("invalid_value", _path(path, "input_modalities"), f"Unsupported input modality: {modality}")
    # timeouts
    for name in ("request_seconds", "reasoning_floor_seconds", "ocr_frame_seconds"):
        value = getattr(model.timeouts, name)
        if value is not None and (not isinstance(value, int) or isinstance(value, bool) or value < 1):
            out.error("invalid_value", _path(path, f"timeouts.{name}"), f"{name} must be an integer >= 1 or null")
    for code, message in validate_compat(model.compat, _path(path, "compat")):
        out.error(code, _path(path, "compat"), message)
    protocol = canonical_or_raw(provider)
    compat = Compat.merge(protocol if provider.protocol_supported else OPENAI_CHAT, provider.compat, model.compat)
    _validate_model_reasoning(model, provider, compat, path, out)


# --------------------------------------------------------------------------- selection validation
def _validate_selection_entry(
    catalog: Catalog,
    *,
    role: str,
    ref: Any,
    reasoning: Any,
    path: str,
    out: _Collector,
    seen_refs: set[str],
) -> str | None:
    if role == "vision" and reasoning is None:
        pass
    parsed = parse_model_ref(ref)
    if parsed is None:
        out.error("invalid_selection", path, "model must be a reference '<provider_id>/<model_id>'")
        return None
    provider_id, model_id = parsed
    normalized_ref = f"{provider_id}/{model_id}"
    if normalized_ref in seen_refs:
        out.error("duplicate_fallback", path, f"Duplicate model reference: {normalized_ref}")
    seen_refs.add(normalized_ref)
    provider = catalog.find_provider(provider_id)
    if provider is None:
        out.error("unknown_provider", path, f"Unknown provider: {provider_id}")
        return None
    model = provider.find_model(model_id)
    if not provider.enabled:
        out.error("provider_disabled", path, f"Provider '{provider_id}' is disabled")
        return None
    if model is None:
        out.error("unknown_model", path, f"Unknown model: {normalized_ref}")
        return None
    if not model.enabled:
        out.error("model_disabled", path, f"Model '{normalized_ref}' is disabled")
        return None
    if not provider.protocol_supported:
        return None  # unsupported_protocol already reported at provider
    if model.declared:
        required = "image" if role == "vision" else "text"
        if required not in model.input_modalities:
            out.error(
                "capability_unsupported",
                path,
                f"Model '{normalized_ref}' does not declare input modality '{required}' required for role '{role}'",
            )
        level_value = reasoning if reasoning is not None else model.reasoning.default_level()
        level = normalize_reasoning_level(level_value)
        available = ["off"] + sorted(model.reasoning.levels)
        if level is None or (level != "off" and level not in model.reasoning.levels):
            out.error(
                "reasoning_level_unsupported",
                _path(path, "reasoning"),
                f"Reasoning level {reasoning!r} is not supported by '{normalized_ref}' for role '{role}'",
                hint="available levels: " + ", ".join(str(item) for item in model.reasoning.available_levels()),
            )
    else:
        # Unprofiled models resolve reasoning with the legacy contract (off/high; max→high),
        # so the selection may carry the legacy reasoning (e.g. cnki summary high) without a
        # declared capability table.  Unknown levels stay invalid.
        level_value = reasoning if reasoning is not None else "off"
        try:
            legacy_reasoning_level(level_value)
        except ValueError:
            out.error(
                "reasoning_level_unsupported",
                _path(path, "reasoning"),
                f"Reasoning level {reasoning!r} is not supported by '{normalized_ref}' for role '{role}' "
                "(unprofiled model: legacy reasoning accepts off/high; max maps to high)",
                hint="available levels: off, high",
            )
    return normalized_ref


def _validate_selections(catalog: Catalog, out: _Collector) -> None:
    summary = catalog.selected.get("summary")
    calibration = catalog.selected.get("calibration")
    if calibration is not None and summary is None:
        out.error(
            "selection_invalid",
            "selected.calibration",
            "selected.calibration cannot be set independently while selected.summary is null",
        )
    for role in ROLES:
        selection = catalog.selected.get(role)
        if selection is None:
            continue
        base = f"selected.{role}"
        seen: set[str] = set()
        _validate_selection_entry(
            catalog, role=role, ref=selection.model, reasoning=selection.reasoning, path=_path(base, "model"), out=out, seen_refs=seen
        )
        if len(selection.fallbacks) > MAX_FALLBACKS:
            out.error("invalid_selection", _path(base, "fallbacks"), f"At most {MAX_FALLBACKS} fallbacks are allowed")
        for f_index, fallback in enumerate(selection.fallbacks):
            _validate_selection_entry(
                catalog,
                role=role,
                ref=fallback.model,
                reasoning=fallback.reasoning,
                path=f"{base}.fallbacks[{f_index}]",
                out=out,
                seen_refs=seen,
            )


# --------------------------------------------------------------------------- public API
def validate_catalog(
    catalog: Catalog,
    *,
    strict: bool = False,
    structural_issues: list[ValidationIssue] | tuple[ValidationIssue, ...] = (),
) -> ValidationResult:
    """Validate a built Catalog (plus any load-time structural issues)."""
    out = _Collector(strict=strict)
    for issue in structural_issues:
        if issue.code == "unknown_field" and strict:
            out.issues.append(
                ValidationIssue(code=issue.code, severity="error", path=issue.path, message=issue.message, hint=issue.hint)
            )
        else:
            out.issues.append(issue)
    defaults = catalog.defaults
    if not isinstance(defaults, Defaults):
        out.error("invalid_type", "defaults", "defaults has an invalid shape")
    else:
        for name in (
            "max_output_tokens",
            "safety_margin_tokens",
            "min_input_tokens",
            "image_tokens",
            "vision_max_output_tokens",
            "reasoning_floor_seconds",
        ):
            value = getattr(defaults, name)
            minimum = 0 if name == "safety_margin_tokens" else 1
            if not isinstance(value, int) or isinstance(value, bool) or value < minimum:
                out.error("invalid_value", f"defaults.{name}", f"defaults.{name} must be an integer >= {minimum}")
    seen_providers: set[str] = set()
    for index, provider in enumerate(catalog.providers):
        if not isinstance(provider, Provider):
            out.error("invalid_type", f"providers[{index}]", "provider has an invalid shape")
            continue
        path = f"providers[{index}]"
        _validate_provider_shape(provider, path, defaults, seen_providers, out)
    _validate_selections(catalog, out)
    issues = dedupe_issues(out.issues)
    errors = [issue for issue in issues if issue.severity == "error"]
    warnings = [issue for issue in issues if issue.severity != "error"]
    return ValidationResult(ok=not errors, errors=errors, warnings=warnings)


def _validate_provider_shape(
    provider: Provider, path: str, defaults: Defaults, seen_providers: set[str], out: _Collector
) -> None:
    """Validate one provider (id/URL/credentials/headers/compat/models)."""
    if not provider.id:
        out.error("missing_field", _path(path, "id"), "provider.id is required")
    elif not PROVIDER_ID_RE.match(provider.id):
        out.error("invalid_value", _path(path, "id"), "provider.id must match ^[a-z0-9][a-z0-9_-]{0,63}$")
    elif provider.id in seen_providers:
        out.error("duplicate_provider_id", _path(path, "id"), f"Duplicate provider id: {provider.id}")
    if provider.id:
        seen_providers.add(provider.id)
    if provider.name is not None and len(provider.name) > MAX_PROVIDER_NAME:
        out.error("invalid_value", _path(path, "name"), f"provider.name exceeds {MAX_PROVIDER_NAME} characters")
    if not provider.protocol_supported:
        out.error(
            "unsupported_protocol",
            _path(path, "api"),
            f"Unsupported protocol: {provider.api!r} (expected openai_chat or anthropic_messages)",
        )
    if not provider.base_url:
        out.error("missing_field", _path(path, "base_url"), "provider.base_url is required")
    elif not _valid_http_url(provider.base_url):
        out.error("invalid_base_url", _path(path, "base_url"), "base_url must be an http(s) URL with a host, no embedded credentials, and at most 2048 characters")
    if provider.api_path is not None:
        api_path = provider.api_path
        if not isinstance(api_path, str) or not api_path.strip():
            out.error("invalid_value", _path(path, "api_path"), "api_path must be null or a non-empty string")
        elif len(api_path) > MAX_API_PATH or any(ch in api_path for ch in ("\r", "\n", " ", "\t")):
            out.error("invalid_value", _path(path, "api_path"), "api_path contains whitespace/control characters or is too long")
        elif api_path.lower().startswith(("http://", "https://")) and not _valid_http_url(api_path):
            out.error("invalid_base_url", _path(path, "api_path"), "absolute api_path must be a valid http(s) URL")
    if provider.api_key_env is not None and not ENV_NAME_RE.match(provider.api_key_env):
        out.error("invalid_env_name", _path(path, "api_key_env"), "api_key_env must match ^[A-Z][A-Z0-9_]{0,63}$")
    sources = provider.effective_credential_sources()
    if provider.credential_sources is not None:
        for source in provider.credential_sources:
            if source not in CREDENTIAL_SOURCE_ORDER:
                out.error(
                    "invalid_value",
                    _path(path, "credential_sources"),
                    f"Unknown credential source: {source} (allowed: env, secret_store, dsh_credentials)",
                )
    if "dsh_credentials" in sources and not provider.effective_dsh_ref():
        out.error("invalid_value", _path(path, "dsh_ref"), "dsh_credentials requires dsh_ref or api_key_env")
    if provider.dsh_ref is not None and not provider.dsh_ref.strip():
        out.error("invalid_value", _path(path, "dsh_ref"), "dsh_ref must be non-empty when present")
    _validate_headers(provider.headers, _path(path, "headers"), out)
    for code, message in validate_compat(provider.compat, _path(path, "compat")):
        out.error(code, _path(path, "compat"), message)
    try:
        host = (urlsplit(provider.base_url).hostname or "").lower()
    except ValueError:
        host = ""
    has_reference = bool(provider.api_key_env) or "secret_store" in sources or ("dsh_credentials" in sources and bool(provider.dsh_ref))
    if host and host not in _LOOPBACK_HOSTS and not has_reference:
        out.warning(
            "credential_not_referenced",
            _path(path, "api_key_env"),
            "Remote provider does not reference any credential (api_key_env, secret_store or dsh_ref)",
        )
    if (
        provider.credential_sources is None
        and provider.api_key_env
        and provider.api_key_env not in {"CNKI_API_KEY"}
        and provider.dsh_ref
    ):
        out.warning(
            "credential_not_referenced",
            _path(path, "dsh_ref"),
            "dsh_ref is used only when dsh_credentials is listed in credential_sources",
        )
    if not provider.models:
        out.error("missing_field", _path(path, "models"), "provider.models must contain at least one model")
    seen_models: set[str] = set()
    for m_index, model in enumerate(provider.models):
        model_path = f"{path}.models[{m_index}]"
        if not isinstance(model, Model):
            out.error("invalid_type", model_path, "model has an invalid shape")
            continue
        _validate_model_capabilities(provider, model, model_path, defaults, seen_models, out)


def validate_document(raw: Any, *, strict: bool = False) -> tuple[Catalog | None, ValidationResult]:
    """Build + validate a raw JSON document (never raises on shape errors)."""
    from .store import build_catalog

    catalog, structural = build_catalog(raw)
    if catalog is None:
        issues = dedupe_issues(list(structural))
        errors = [issue for issue in issues if issue.severity == "error"]
        warnings = [issue for issue in issues if issue.severity != "error"]
        return None, ValidationResult(ok=False, errors=errors, warnings=warnings)
    return catalog, validate_catalog(catalog, strict=strict, structural_issues=structural)


def validate_loaded(load_result: Any, *, strict: bool = False) -> ValidationResult:
    """Validate a CatalogLoadResult (legacy/missing → ok with info warning)."""
    from .store import CatalogLoadResult

    if not isinstance(load_result, CatalogLoadResult) or load_result.catalog is None:
        issues = list(getattr(load_result, "issues", []) or [])
        errors = [issue for issue in issues if issue.severity == "error"]
        warnings = [issue for issue in issues if issue.severity != "error"]
        return ValidationResult(ok=not errors, errors=errors, warnings=dedupe_issues(warnings))
    return validate_catalog(load_result.catalog, strict=strict, structural_issues=load_result.issues)
