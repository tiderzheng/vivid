from __future__ import annotations

import copy
import json
import os
import tempfile
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Mapping

from .schema import (
    COMPAT_FIELDS,
    CREDENTIAL_SOURCE_ORDER,
    DEFAULTS_FIELDS,
    DEFAULTS_MINIMUMS,
    FALLBACK_FIELDS,
    LEVEL_SPEC_FIELDS,
    MAX_BASE_URL,
    MODEL_ALIASES,
    MODEL_FIELDS,
    PROVIDER_ALIASES,
    PROVIDER_FIELDS,
    REASONING_FIELDS,
    ROLES,
    SCHEMA_ID,
    SECRET_FIELD_NAMES,
    SELECTION_FIELDS,
    TIMEOUT_FIELDS,
    TOP_FIELDS,
    Catalog,
    Defaults,
    Fallback,
    LevelSpec,
    Model,
    Provider,
    ReasoningConfig,
    Selection,
    Timeouts,
    ValidationIssue,
    canonical_protocol,
    normalize_reasoning_level,
)

# --------------------------------------------------------------------------- load result
@dataclass(slots=True)
class CatalogLoadResult:
    """Result of reading a catalog file.

    ``mode``:
      - ``legacy``  – file missing (no error; legacy path applies)
      - ``catalog`` – parsed into a Catalog (may still have semantic issues)
      - ``error``   – hard load error (bad JSON / wrong schema); never fall back
    """

    exists: bool
    mode: str
    path: str | None
    catalog: Catalog | None = None
    issues: list[ValidationIssue] = field(default_factory=list)

    @property
    def ok(self) -> bool:
        return not any(issue.severity == "error" for issue in self.issues)

    @property
    def errors(self) -> list[ValidationIssue]:
        return [issue for issue in self.issues if issue.severity == "error"]

    @property
    def warnings(self) -> list[ValidationIssue]:
        return [issue for issue in self.issues if issue.severity != "error"]

    def to_public_dict(self) -> dict[str, Any]:
        return {
            "exists": self.exists,
            "mode": self.mode,
            "path": self.path,
            "revision": self.catalog.revision if self.catalog is not None else None,
            "issues": [issue.to_dict() for issue in self.issues],
        }


class _Issues:
    def __init__(self) -> None:
        self.items: list[ValidationIssue] = []
        self._seen: set[tuple[str, str, str]] = set()

    def add(self, code: str, path: str, message: str, *, severity: str = "error", hint: str | None = None) -> None:
        key = (code, path, severity)
        if key in self._seen:
            return
        self._seen.add(key)
        self.items.append(ValidationIssue(code=code, severity=severity, path=path, message=message, hint=hint))

    def error(self, code: str, path: str, message: str, *, hint: str | None = None) -> None:
        self.add(code, path, message, severity="error", hint=hint)

    def warning(self, code: str, path: str, message: str, *, hint: str | None = None) -> None:
        self.add(code, path, message, severity="warning", hint=hint)


# --------------------------------------------------------------------------- helpers
def _is_int(value: Any) -> bool:
    return isinstance(value, int) and not isinstance(value, bool)


def _is_number(value: Any) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool)


def _secret_key(key: str) -> bool:
    return str(key).strip().lower() in SECRET_FIELD_NAMES


def _join(path: str, key: str) -> str:
    return f"{path}.{key}" if path else key


def _normalize_compat(raw: Any, path: str, issues: _Issues) -> dict[str, Any]:
    if raw is None:
        return {}
    if not isinstance(raw, Mapping):
        issues.error("invalid_type", path, "compat must be an object")
        return {}
    payload: dict[str, Any] = {}
    for key, value in raw.items():
        key_text = str(key)
        child = _join(path, key_text)
        if key_text not in COMPAT_FIELDS:
            issues.error("invalid_compat", child, f"Unknown compat key: {key_text}")
            continue
        payload[key_text] = copy.deepcopy(value)
    return payload


def _normalize_headers(raw: Any, path: str, issues: _Issues) -> dict[str, Any]:
    if raw is None:
        return {}
    if not isinstance(raw, Mapping):
        issues.error("invalid_type", path, "headers must be an object of string values")
        return {}
    return {str(key): copy.deepcopy(value) for key, value in raw.items()}


def _normalize_timeouts(raw: Any, path: str, issues: _Issues) -> Timeouts:
    timeouts = Timeouts()
    if raw is None:
        return timeouts
    if not isinstance(raw, Mapping):
        issues.error("invalid_type", path, "timeouts must be an object")
        return timeouts
    for key, value in raw.items():
        key_text = str(key)
        child = _join(path, key_text)
        if key_text not in TIMEOUT_FIELDS:
            issues.error("unknown_field", child, f"Unknown timeout field: {key_text}")
            continue
        if value is None:
            continue
        if not _is_int(value):
            issues.error("invalid_type", child, f"{key_text} must be an integer or null")
            continue
        setattr(timeouts, key_text, int(value))
    return timeouts


def _normalize_reasoning(raw: Any, path: str, issues: _Issues) -> ReasoningConfig:
    reasoning = ReasoningConfig()
    if raw is None:
        return reasoning
    if not isinstance(raw, Mapping):
        issues.error("invalid_type", path, "reasoning must be an object")
        return reasoning
    for key, value in raw.items():
        key_text = str(key)
        child = _join(path, key_text)
        if key_text not in REASONING_FIELDS:
            issues.warning("unknown_field", child, f"Unknown reasoning field: {key_text}")
            continue
        if key_text == "default":
            if value is None:
                continue
            if not isinstance(value, str):
                issues.error("invalid_reasoning_level", child, "reasoning.default must be a reasoning level string")
                continue
            reasoning.default = value.strip()
        else:  # levels
            if not isinstance(value, Mapping):
                issues.error("invalid_type", child, "reasoning.levels must be an object")
                continue
            for raw_level, spec in value.items():
                level_path = _join(child, str(raw_level))
                normalized = normalize_reasoning_level(raw_level)
                if normalized is None:
                    issues.error(
                        "invalid_reasoning_level",
                        level_path,
                        f"Unknown reasoning level: {raw_level}",
                        hint="canonical levels: off, low, medium, high, xhigh, max",
                    )
                    continue
                if normalized in reasoning.levels:
                    issues.error("invalid_value", level_path, f"Duplicate reasoning level after normalization: {normalized}")
                    continue
                if not isinstance(spec, Mapping):
                    issues.error("invalid_type", level_path, "reasoning level spec must be an object")
                    continue
                spec_payload: dict[str, Any] = {}
                for spec_key, spec_value in spec.items():
                    spec_key_text = str(spec_key)
                    if spec_key_text not in LEVEL_SPEC_FIELDS:
                        issues.warning("unknown_field", _join(level_path, spec_key_text), f"Unknown reasoning level field: {spec_key_text}")
                        continue
                    spec_payload[spec_key_text] = copy.deepcopy(spec_value)
                wire = spec_payload.get("wire", {})
                if wire is None:
                    wire = {}
                if not isinstance(wire, Mapping):
                    issues.error("invalid_reasoning_wire", _join(level_path, "wire"), "reasoning wire must be an object")
                    wire = {}
                budget = spec_payload.get("budget_tokens")
                if budget is not None and not _is_int(budget):
                    issues.error("invalid_reasoning_wire", _join(level_path, "budget_tokens"), "budget_tokens must be an integer")
                    budget = None
                description = spec_payload.get("description")
                if description is not None and not isinstance(description, str):
                    issues.error("invalid_type", _join(level_path, "description"), "description must be a string")
                    description = None
                reasoning.levels[normalized] = LevelSpec(
                    wire=copy.deepcopy(dict(wire)), budget_tokens=budget, description=description
                )
    return reasoning


def _normalize_model(raw: Any, path: str, issues: _Issues) -> Model | None:
    if not isinstance(raw, Mapping):
        issues.error("invalid_type", path, "model must be an object")
        return None
    canonical: dict[str, Any] = {}
    for key, value in raw.items():
        key_text = str(key)
        child = _join(path, key_text)
        if _secret_key(key_text):
            issues.error("secret_field_forbidden", child, f"Secret-like field is not allowed in catalog: {key_text}")
            continue
        if key_text in MODEL_ALIASES:
            target = MODEL_ALIASES[key_text]
            issues.warning("deprecated_alias", child, f"Alias '{key_text}' is deprecated; use '{target}'")
            if target not in raw:
                canonical[target] = value
            continue
        if key_text not in MODEL_FIELDS:
            issues.warning("unknown_field", child, f"Unknown model field: {key_text}")
            continue
        canonical[key_text] = value
    if "id" not in canonical:
        issues.error("missing_field", _join(path, "id"), "model.id is required")
        model_id = ""
    else:
        model_id = canonical["id"]
        if not isinstance(model_id, str):
            issues.error("invalid_type", _join(path, "id"), "model.id must be a string")
            model_id = ""
        elif not model_id:
            issues.error("missing_field", _join(path, "id"), "model.id must not be empty")
    name = canonical.get("name")
    if name is not None and not isinstance(name, str):
        issues.error("invalid_type", _join(path, "name"), "model.name must be a string")
        name = None
    declared_name = name is not None
    enabled = canonical.get("enabled", True)
    if not isinstance(enabled, bool):
        issues.error("invalid_type", _join(path, "enabled"), "model.enabled must be a boolean")
        enabled = True
    context_window = canonical.get("context_window")
    if context_window is not None and not _is_int(context_window):
        issues.error("invalid_type", _join(path, "context_window"), "context_window must be an integer or null")
        context_window = None
    max_output = canonical.get("max_output_tokens")
    if max_output is not None and not _is_int(max_output):
        issues.error("invalid_type", _join(path, "max_output_tokens"), "max_output_tokens must be an integer or null")
        max_output = None
    raw_modalities = canonical.get("input_modalities")
    has_modalities = "input_modalities" in canonical
    modalities: list[str] = []
    if raw_modalities is not None:
        if not isinstance(raw_modalities, (list, tuple)):
            issues.error("invalid_type", _join(path, "input_modalities"), "input_modalities must be an array of strings")
        else:
            for index, item in enumerate(raw_modalities):
                if not isinstance(item, str):
                    issues.error("invalid_type", f"{path}.input_modalities[{index}]", "input_modalities entries must be strings")
                    continue
                value = item.strip().lower()
                if value and value not in modalities:
                    modalities.append(value)
    if context_window is not None and not has_modalities:
        modalities = ["text"]
    reasoning = _normalize_reasoning(canonical.get("reasoning"), _join(path, "reasoning"), issues)
    timeouts = _normalize_timeouts(canonical.get("timeouts"), _join(path, "timeouts"), issues)
    compat = _normalize_compat(canonical.get("compat"), _join(path, "compat"), issues)
    return Model(
        id=model_id,
        name=name,
        enabled=enabled,
        context_window=context_window,
        max_output_tokens=max_output,
        input_modalities=modalities,
        reasoning=reasoning,
        timeouts=timeouts,
        compat=compat,
        _declared_name=declared_name,
        _declared_modalities=has_modalities,
    )


def _normalize_provider(raw: Any, path: str, issues: _Issues) -> Provider:
    if not isinstance(raw, Mapping):
        issues.error("invalid_type", path, "provider must be an object")
        return Provider(id="")
    canonical: dict[str, Any] = {}
    for key, value in raw.items():
        key_text = str(key)
        child = _join(path, key_text)
        if _secret_key(key_text):
            issues.error("secret_field_forbidden", child, f"Secret-like field is not allowed in catalog: {key_text}")
            continue
        if key_text in PROVIDER_ALIASES:
            target = PROVIDER_ALIASES[key_text]
            issues.warning("deprecated_alias", child, f"Alias '{key_text}' is deprecated; use '{target}'")
            if target not in raw:
                canonical[target] = value
            continue
        if key_text not in PROVIDER_FIELDS:
            issues.warning("unknown_field", child, f"Unknown provider field: {key_text}")
            continue
        canonical[key_text] = value
    provider_id = canonical.get("id", "")
    if "id" not in canonical:
        issues.error("missing_field", _join(path, "id"), "provider.id is required")
        provider_id = ""
    elif not isinstance(provider_id, str):
        issues.error("invalid_type", _join(path, "id"), "provider.id must be a string")
        provider_id = ""
    name = canonical.get("name")
    declared_name = name is not None
    if name is not None and not isinstance(name, str):
        issues.error("invalid_type", _join(path, "name"), "provider.name must be a string")
        name = None
    enabled = canonical.get("enabled", True)
    if not isinstance(enabled, bool):
        issues.error("invalid_type", _join(path, "enabled"), "provider.enabled must be a boolean")
        enabled = True
    raw_api = canonical.get("api", "openai_chat")
    if not isinstance(raw_api, str):
        issues.error("unsupported_protocol", _join(path, "api"), "api must be a protocol alias string")
        raw_api = "openai_chat"
    api = canonical_protocol(raw_api) or raw_api.strip().lower()
    base_url = canonical.get("base_url", "")
    if "base_url" not in canonical:
        issues.error("missing_field", _join(path, "base_url"), "provider.base_url is required")
        base_url = ""
    elif not isinstance(base_url, str):
        issues.error("invalid_type", _join(path, "base_url"), "provider.base_url must be a string")
        base_url = ""
    api_path = canonical.get("api_path")
    if api_path is not None and not isinstance(api_path, str):
        issues.error("invalid_type", _join(path, "api_path"), "provider.api_path must be a string or null")
        api_path = None
    api_key_env = canonical.get("api_key_env")
    if api_key_env is not None:
        if not isinstance(api_key_env, str):
            issues.error("invalid_type", _join(path, "api_key_env"), "api_key_env must be a string or null")
            api_key_env = None
        else:
            api_key_env = api_key_env.strip() or None
    credential_sources = canonical.get("credential_sources")
    if credential_sources is not None:
        if not isinstance(credential_sources, (list, tuple)) or not all(isinstance(item, str) for item in credential_sources):
            issues.error("invalid_type", _join(path, "credential_sources"), "credential_sources must be an array of strings")
            credential_sources = None
        else:
            credential_sources = [item.strip().lower() for item in credential_sources]
    dsh_ref = canonical.get("dsh_ref")
    if dsh_ref is not None:
        if not isinstance(dsh_ref, str):
            issues.error("invalid_type", _join(path, "dsh_ref"), "dsh_ref must be a string or null")
            dsh_ref = None
        else:
            dsh_ref = dsh_ref.strip() or None
    headers = _normalize_headers(canonical.get("headers"), _join(path, "headers"), issues)
    compat = _normalize_compat(canonical.get("compat"), _join(path, "compat"), issues)
    raw_models = canonical.get("models")
    models: list[Model] = []
    if "models" not in canonical:
        issues.error("missing_field", _join(path, "models"), "provider.models is required")
    elif not isinstance(raw_models, (list, tuple)):
        issues.error("invalid_type", _join(path, "models"), "provider.models must be an array")
    elif len(raw_models) == 0:
        issues.error("missing_field", _join(path, "models"), "provider.models must contain at least one model")
    else:
        for index, raw_model in enumerate(raw_models):
            model = _normalize_model(raw_model, f"{path}.models[{index}]", issues)
            if model is not None:
                models.append(model)
    return Provider(
        id=provider_id,
        name=name,
        enabled=enabled,
        api=api,
        base_url=base_url,
        api_path=api_path,
        api_key_env=api_key_env,
        credential_sources=credential_sources,
        dsh_ref=dsh_ref,
        headers=headers,
        compat=compat,
        models=models,
        _declared_name=declared_name,
    )


def _normalize_defaults(raw: Any, path: str, issues: _Issues) -> Defaults:
    defaults = Defaults()
    if raw is None:
        return defaults
    if not isinstance(raw, Mapping):
        issues.error("invalid_type", path, "defaults must be an object")
        return defaults
    for key, value in raw.items():
        key_text = str(key)
        child = _join(path, key_text)
        if key_text not in DEFAULTS_FIELDS:
            issues.error("unknown_field", child, f"Unknown defaults field: {key_text}")
            continue
        if not _is_int(value):
            issues.error("invalid_type", child, f"defaults.{key_text} must be an integer")
            continue
        minimum = DEFAULTS_MINIMUMS[key_text]
        if value < minimum:
            issues.error("invalid_value", child, f"defaults.{key_text} must be >= {minimum}")
            continue
        setattr(defaults, key_text, int(value))
    return defaults


def _normalize_selection(raw: Any, role: str, path: str, issues: _Issues) -> Selection | None:
    if raw is None:
        return None
    if not isinstance(raw, Mapping):
        issues.error("invalid_selection", path, "selection must be an object or null")
        return None
    payload: dict[str, Any] = {}
    for key, value in raw.items():
        key_text = str(key)
        child = _join(path, key_text)
        if _secret_key(key_text):
            issues.error("secret_field_forbidden", child, f"Secret-like field is not allowed in selection: {key_text}")
            continue
        if key_text not in SELECTION_FIELDS:
            issues.error("invalid_selection", child, f"Unknown selection field: {key_text}")
            continue
        payload[key_text] = value
    model_ref: Any = None
    if "model" not in payload or payload["model"] in (None, ""):
        issues.error("invalid_selection", _join(path, "model"), "selection.model is required")
        model_ref = ""
    elif not isinstance(payload["model"], str):
        issues.error("invalid_selection", _join(path, "model"), "selection.model must be a string")
        model_ref = ""
    else:
        raw_model = payload["model"]
        if raw_model != raw_model.strip():
            issues.error("invalid_selection", _join(path, "model"), "selection.model must not contain leading/trailing whitespace")
        model_ref = raw_model.strip()
    reasoning = payload.get("reasoning")
    if reasoning is not None:
        if not isinstance(reasoning, str):
            issues.error("invalid_selection", _join(path, "reasoning"), "selection.reasoning must be a string")
            reasoning = None
        else:
            reasoning = reasoning.strip() or None
    fallbacks: list[Fallback] = []
    raw_fallbacks = payload.get("fallbacks")
    if raw_fallbacks is not None:
        if not isinstance(raw_fallbacks, (list, tuple)):
            issues.error("invalid_selection", _join(path, "fallbacks"), "selection.fallbacks must be an array")
        else:
            if role == "vision" and len(raw_fallbacks) > 0:
                issues.error("invalid_selection", _join(path, "fallbacks"), "selected.vision does not accept fallbacks")
            for index, item in enumerate(raw_fallbacks):
                item_path = f"{path}.fallbacks[{index}]"
                if not isinstance(item, Mapping):
                    issues.error("invalid_selection", item_path, "fallback must be an object")
                    continue
                item_payload: dict[str, Any] = {}
                for key, value in item.items():
                    key_text = str(key)
                    child = _join(item_path, key_text)
                    if _secret_key(key_text):
                        issues.error("secret_field_forbidden", child, f"Secret-like field is not allowed in fallback: {key_text}")
                        continue
                    if key_text not in FALLBACK_FIELDS:
                        issues.error("invalid_selection", child, f"Unknown fallback field: {key_text}")
                        continue
                    item_payload[key_text] = value
                item_model = item_payload.get("model")
                if not isinstance(item_model, str) or not item_model.strip():
                    issues.error("invalid_selection", _join(item_path, "model"), "fallback.model is required")
                    continue
                if item_model != item_model.strip():
                    issues.error("invalid_selection", _join(item_path, "model"), "fallback.model must not contain leading/trailing whitespace")
                item_reasoning = item_payload.get("reasoning")
                if item_reasoning is not None and not isinstance(item_reasoning, str):
                    issues.error("invalid_selection", _join(item_path, "reasoning"), "fallback.reasoning must be a string")
                    item_reasoning = None
                fallbacks.append(Fallback(model=item_model.strip(), reasoning=(item_reasoning or None)))
    return Selection(model=model_ref, reasoning=reasoning, fallbacks=fallbacks)


def build_catalog(raw: Any) -> tuple[Catalog | None, list[ValidationIssue]]:
    """Tolerantly build a Catalog from a parsed JSON document.

    Returns ``(catalog, issues)``; ``catalog`` is None only for top-level shape
    / schema failures (hard load errors). Structural warnings (aliases, unknown
    fields) and structural errors are returned in ``issues``.
    """
    issues = _Issues()
    if not isinstance(raw, Mapping):
        issues.error("model_config_parse_error", "$", "Catalog document must be a JSON object")
        return None, issues.items
    schema = raw.get("schema")
    if schema != SCHEMA_ID:
        issues.error(
            "model_config_unsupported_schema",
            "schema",
            f"Catalog schema must be '{SCHEMA_ID}'",
        )
        return None, issues.items
    canonical: dict[str, Any] = {}
    for key, value in raw.items():
        key_text = str(key)
        child = key_text
        if _secret_key(key_text):
            issues.error("secret_field_forbidden", child, f"Secret-like field is not allowed in catalog: {key_text}")
            continue
        if key_text not in TOP_FIELDS:
            issues.warning("unknown_field", child, f"Unknown top-level field: {key_text}")
            continue
        canonical[key_text] = value
    revision_raw = canonical.get("revision", 0)
    revision = 0
    if revision_raw is None:
        revision = 0
    elif not _is_int(revision_raw) or revision_raw < 0:
        issues.error("invalid_type", "revision", "revision must be a non-negative integer")
    else:
        revision = int(revision_raw)
    defaults = _normalize_defaults(canonical.get("defaults"), "defaults", issues)
    raw_defaults = canonical.get("defaults")
    declared_defaults = {str(key) for key in raw_defaults if str(key) in DEFAULTS_FIELDS} if isinstance(raw_defaults, Mapping) else set()
    selected: dict[str, Selection | None] = {"summary": None, "calibration": None, "vision": None}
    raw_selected = canonical.get("selected")
    if raw_selected is None:
        issues.error("missing_field", "selected", "selected is required (use null values for roles without a selection)")
    elif not isinstance(raw_selected, Mapping):
        issues.error("invalid_type", "selected", "selected must be an object")
    else:
        for key, value in raw_selected.items():
            key_text = str(key)
            if key_text not in ROLES:
                issues.error("invalid_selection", f"selected.{key_text}", f"Unknown selection role: {key_text}")
                continue
            selected[key_text] = _normalize_selection(value, key_text, f"selected.{key_text}", issues)
    providers: list[Provider] = []
    raw_providers = canonical.get("providers")
    if raw_providers is None:
        issues.error("missing_field", "providers", "providers is required")
    elif not isinstance(raw_providers, (list, tuple)):
        issues.error("invalid_type", "providers", "providers must be an array")
    else:
        for index, raw_provider in enumerate(raw_providers):
            providers.append(_normalize_provider(raw_provider, f"providers[{index}]", issues))
    catalog = Catalog(
        schema=SCHEMA_ID,
        revision=revision,
        defaults=defaults,
        selected=selected,
        providers=providers,
        _declared_defaults=declared_defaults,
    )
    return catalog, issues.items


# --------------------------------------------------------------------------- file I/O
def load_catalog(path: str | os.PathLike[str] | None) -> CatalogLoadResult:
    """Load a catalog file.

    Missing file → ``CatalogLoadResult(exists=False, mode="legacy")`` with an
    informational ``catalog_not_configured`` warning. Bad JSON / non-object /
    wrong schema → ``mode="error"`` with ``model_config_parse_error`` or
    ``model_config_unsupported_schema`` (never silently falls back to legacy).
    """
    if path is None:
        return CatalogLoadResult(
            exists=False,
            mode="legacy",
            path=None,
            catalog=None,
            issues=[
                ValidationIssue(
                    code="catalog_not_configured",
                    severity="info",
                    path="",
                    message="No models catalog configured; legacy provider resolution is used.",
                )
            ],
        )
    target = Path(path).expanduser()
    path_text = str(target)
    if not target.exists():
        return CatalogLoadResult(
            exists=False,
            mode="legacy",
            path=path_text,
            catalog=None,
            issues=[
                ValidationIssue(
                    code="catalog_not_configured",
                    severity="info",
                    path="",
                    message=f"Models catalog not found at {path_text}; legacy provider resolution is used.",
                )
            ],
        )
    try:
        text = target.read_text(encoding="utf-8")
    except (OSError, UnicodeError) as exc:
        return CatalogLoadResult(
            exists=True,
            mode="error",
            path=path_text,
            catalog=None,
            issues=[
                ValidationIssue(
                    code="model_config_parse_error",
                    severity="error",
                    path="$",
                    message=f"Catalog file could not be read ({type(exc).__name__}).",
                )
            ],
        )
    try:
        raw = json.loads(text)
    except ValueError as exc:
        return CatalogLoadResult(
            exists=True,
            mode="error",
            path=path_text,
            catalog=None,
            issues=[
                ValidationIssue(
                    code="model_config_parse_error",
                    severity="error",
                    path="$",
                    message=f"Catalog file is not valid JSON: {exc}",
                )
            ],
        )
    catalog, issues = build_catalog(raw)
    if catalog is None:
        return CatalogLoadResult(exists=True, mode="error", path=path_text, catalog=None, issues=issues)
    return CatalogLoadResult(exists=True, mode="catalog", path=path_text, catalog=catalog, issues=issues)


def atomic_write_text(path: Path, text: str) -> Path:
    """Write ``text`` to ``path`` via temp file + fsync + os.replace."""
    target = Path(path).expanduser()
    target.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(prefix=f".{target.name}.", suffix=".tmp", dir=str(target.parent))
    tmp_path = Path(tmp_name)
    try:
        with os.fdopen(fd, "w", encoding="utf-8", newline="\n") as handle:
            handle.write(text)
            handle.flush()
            try:
                os.fsync(handle.fileno())
            except OSError:
                pass
        os.replace(tmp_path, target)
    except BaseException:
        try:
            tmp_path.unlink()
        except OSError:
            pass
        raise
    return target


def dumps_catalog_document(document: Mapping[str, Any]) -> str:
    return json.dumps(document, ensure_ascii=False, indent=2) + "\n"


def save_catalog_document(path: str | os.PathLike[str], document: Mapping[str, Any]) -> Path:
    """Atomically write a catalog document (2-space indent, trailing newline)."""
    return atomic_write_text(Path(path), dumps_catalog_document(document))


# --------------------------------------------------------------------------- serialization helpers
def catalog_to_document(catalog: Catalog, *, revision: int | None = None) -> dict[str, Any]:
    payload = catalog.to_dict(include_revision=True)
    payload["revision"] = int(catalog.revision if revision is None else revision)
    return payload


def clone_catalog(catalog: Catalog) -> Catalog:
    """Round-trip a catalog through its document form to get an independent copy."""
    rebuilt, _issues = build_catalog(catalog_to_document(catalog))
    assert rebuilt is not None
    return rebuilt
