from __future__ import annotations

import copy
import json
import re
import shutil
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Mapping

from .schema import (
    ANTHROPIC_MESSAGES,
    OPENAI_CHAT,
    DEFAULTS_FIELDS,
    MAX_FALLBACKS,
    SCHEMA_ID,
    Catalog,
    Defaults,
    canonical_protocol,
    legacy_reasoning_level,
    normalize_reasoning_level,
)
from .store import atomic_write_text, build_catalog, dumps_catalog_document
from .validate import validate_catalog, validate_document

"""Legacy configuration → ``vivid-model-config/2`` catalog migration.

Reads the legacy Vivid files read-only (``configs/summary/providers.json``,
``configs/vision/api_configs.json``, ``configs/web_ui/preferences.json``) and
produces a catalog document. Secret-looking values (``api_key``,
``summary_api_key``, ...) are never copied into the generated catalog nor
echoed in the migration report.

``apply`` writes only the target catalog file (atomic replace); legacy files
are never modified. An existing target is backed up next to itself before an
explicit overwrite.
"""

PROVIDER_ID_RE = re.compile(r"^[a-z0-9][a-z0-9_-]{0,63}$")
ENV_NAME_RE = re.compile(r"^[A-Z][A-Z0-9_]{0,63}$")
ANTHROPIC_VERSION = "2023-06-01"

# Model capability profiles confirmed by the frozen contract / DSH provider facts.
# Unknown models stay unprofiled (legacy budget mode).
KNOWN_MODEL_PROFILES: dict[tuple[str, str], dict[str, Any]] = {
    ("coder.cnki.net", "deepseek"): {
        "context_window": 800000,
        "max_output_tokens": 8192,
        "input_modalities": ["text", "image"],
        "reasoning": {
            "default": "off",
            "levels": {
                "off": {"wire": {"thinking": {"type": "disabled"}}},
                "high": {
                    "wire": {"thinking": {"type": "enabled", "budget_tokens": 16384}},
                    "budget_tokens": 16384,
                },
                "max": {
                    "wire": {"thinking": {"type": "enabled", "budget_tokens": 16384}},
                    "budget_tokens": 16384,
                },
            },
        },
        "compat": {"anthropic_version": ANTHROPIC_VERSION, "stream": True},
    }
}

DEFAULT_SUMMARY_PROVIDERS = Path("configs") / "summary" / "providers.json"
DEFAULT_VISION_CONFIGS = Path("configs") / "vision" / "api_configs.json"
DEFAULT_PREFERENCES = Path("configs") / "web_ui" / "preferences.json"
DEFAULT_CATALOG = Path("configs") / "models" / "catalog.json"


class MigrationError(ValueError):
    """Raised when migration cannot proceed (missing inputs, existing target, ...)."""

    def __init__(self, code: str, message: str) -> None:
        super().__init__(message)
        self.code = code


@dataclass(slots=True)
class MigrationInputs:
    repo_root: Path
    summary_providers_path: Path
    vision_configs_path: Path
    preferences_path: Path
    target_path: Path


def resolve_inputs(
    repo_root: str | Path | None = None,
    *,
    summary_providers_path: str | Path | None = None,
    vision_configs_path: str | Path | None = None,
    preferences_path: str | Path | None = None,
    target_path: str | Path | None = None,
) -> MigrationInputs:
    root = Path(repo_root).expanduser() if repo_root is not None else Path(__file__).resolve().parents[2]
    return MigrationInputs(
        repo_root=root,
        summary_providers_path=Path(summary_providers_path).expanduser() if summary_providers_path else root / DEFAULT_SUMMARY_PROVIDERS,
        vision_configs_path=Path(vision_configs_path).expanduser() if vision_configs_path else root / DEFAULT_VISION_CONFIGS,
        preferences_path=Path(preferences_path).expanduser() if preferences_path else root / DEFAULT_PREFERENCES,
        target_path=Path(target_path).expanduser() if target_path else root / DEFAULT_CATALOG,
    )


@dataclass(slots=True)
class MigrationResult:
    document: dict[str, Any]
    apply: bool
    written: bool
    target_path: str
    backup_path: str | None = None
    legacy_files: dict[str, str | None] = field(default_factory=dict)
    notes: list[str] = field(default_factory=list)
    dropped_secret_fields: list[str] = field(default_factory=list)
    suggested_profiles: list[dict[str, Any]] = field(default_factory=list)
    validation_ok: bool = True
    validation_errors: list[dict[str, Any]] = field(default_factory=list)
    validation_warnings: list[dict[str, Any]] = field(default_factory=list)

    def summary_dict(self) -> dict[str, Any]:
        doc = self.document
        providers = doc.get("providers", [])
        models = [f"{p['id']}/{m['id']}" for p in providers for m in p.get("models", [])]
        selected = doc.get("selected", {})
        return {
            "schema": doc.get("schema"),
            "revision": doc.get("revision"),
            "providers": [p["id"] for p in providers],
            "models": models,
            "selected": {
                role: (selected.get(role) or {}).get("model") if isinstance(selected.get(role), dict) else None
                for role in ("summary", "calibration", "vision")
            },
            "apply": self.apply,
            "written": self.written,
            "target_path": self.target_path,
            "backup_path": self.backup_path,
            "legacy_files": dict(self.legacy_files),
            "notes": list(self.notes),
            "dropped_secret_fields": list(self.dropped_secret_fields),
            "suggested_profiles": copy.deepcopy(self.suggested_profiles),
            "validation": {
                "ok": self.validation_ok,
                "errors": list(self.validation_errors),
                "warnings": list(self.validation_warnings),
            },
        }

    def to_dict(self) -> dict[str, Any]:
        return {"document": copy.deepcopy(self.document), **self.summary_dict()}


# --------------------------------------------------------------------------- reading legacy inputs
def _read_json(path: Path) -> Any | None:
    if not path.exists():
        return None
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, UnicodeError, ValueError):
        return None


def _slug_provider_id(raw: Any, fallback: str = "provider") -> str:
    text = str(raw or "").strip().lower()
    text = re.sub(r"[^a-z0-9_-]+", "-", text)
    text = text.strip("-_")
    if not text or not text[0].isalnum():
        text = f"p-{text}" if text else fallback
    return text[:64] or fallback


def _unique_provider_id(base: str, used: set[str]) -> str:
    if base not in used:
        used.add(base)
        return base
    index = 2
    while True:
        suffix = f"-{index}"
        candidate = (base[: 64 - len(suffix)] + suffix)
        if candidate not in used:
            used.add(candidate)
            return candidate
        index += 1


def _host_of(url: Any) -> str:
    if not isinstance(url, str) or not url.strip():
        return ""
    text = url.strip().lower()
    for scheme in ("https://", "http://"):
        if text.startswith(scheme):
            text = text[len(scheme) :]
            break
    host = text.split("/", 1)[0]
    host = host.rsplit("@", 1)[-1].split(":", 1)[0].strip()
    return host


def _looks_anthropic(api_base: Any, api_path: Any, protocol_value: Any) -> str:
    canonical = canonical_protocol(protocol_value) if isinstance(protocol_value, str) else None
    if canonical:
        return canonical
    if isinstance(api_path, str) and api_path.strip().lower().rstrip("/").endswith("/v1/messages"):
        return ANTHROPIC_MESSAGES
    return OPENAI_CHAT


def _env_name_or_none(value: Any) -> str | None:
    if isinstance(value, str) and ENV_NAME_RE.match(value.strip()):
        return value.strip()
    return None


def _legacy_reasoning_text(value: Any) -> str | None:
    """Map a legacy reasoning value (off/high/max or empty) to a catalog level."""
    if value is None:
        return None
    if not isinstance(value, str) or not value.strip():
        return None
    normalized = normalize_reasoning_level(value)
    if normalized is not None:
        return normalized
    return None


def _profile_key(api_base: Any, model_id: str) -> tuple[str, str] | None:
    host = _host_of(api_base)
    candidate = (host, str(model_id or "").strip())
    return candidate if candidate in KNOWN_MODEL_PROFILES else None


def _model_document(
    *,
    model_id: str,
    name: Any = None,
    api_base: Any,
    declared_reasoning: Any = None,
    profiles: Mapping[str, Any] | None = None,
    provider_id: str | None = None,
) -> dict[str, Any]:
    payload: dict[str, Any] = {"id": model_id}
    if isinstance(name, str) and name.strip() and name.strip() != model_id:
        payload["name"] = name.strip()
    # Default migration output is always unprofiled (CONTRACT §5.5): only id (and an
    # optional display name) are emitted. Known capability profiles are suggestions
    # surfaced separately (``suggested_profiles``) and are written ONLY when the
    # operator supplies an explicit ``profiles`` table (--profiles FILE).
    _apply_profiles_override(payload, profiles, api_base=api_base, model_id=model_id, provider_id=provider_id)
    return payload


def _apply_profiles_override(
    payload: dict[str, Any],
    profiles: Mapping[str, Any] | None,
    *,
    api_base: Any,
    model_id: str,
    provider_id: str | None = None,
) -> bool:
    """Apply an operator-supplied profile table (``--profiles FILE``).

    Accepted shapes: ``{"<provider-host>/<model_id>": {...}}``,
    ``{"<model_id>": {...}}`` or ``{"profiles": {...}}``. A profile may set
    ``context_window``, ``max_output_tokens``, ``input_modalities``,
    ``reasoning``, ``timeouts`` and ``compat``. Returns True when applied.
    """
    if not isinstance(profiles, Mapping):
        return False
    table = profiles.get("profiles", profiles) if isinstance(profiles.get("profiles"), Mapping) else profiles
    host = _host_of(api_base)
    candidates = [f"{host}/{model_id}"]
    if provider_id:
        candidates.append(f"{provider_id}/{model_id}")
    candidates.extend([model_id, f"{host}:{model_id}"])
    entry = None
    for key in candidates:
        if key in table and isinstance(table[key], Mapping):
            entry = table[key]
            break
    if entry is None:
        return False
    for field in ("context_window", "max_output_tokens", "input_modalities", "reasoning", "timeouts", "compat"):
        if field in entry:
            payload[field] = copy.deepcopy(entry[field])
    if "name" in entry and isinstance(entry["name"], str) and entry["name"].strip():
        payload["name"] = entry["name"].strip()
    return True


def _summary_provider_doc(item: Mapping[str, Any], profiles: Mapping[str, Any] | None = None) -> dict[str, Any]:
    provider_id = _slug_provider_id(item.get("id"))
    model_id = str(item.get("model") or "").strip()
    base_url = str(item.get("base_url") or "").strip()
    api = _looks_anthropic(base_url, None, item.get("protocol"))
    api_key_env = _env_name_or_none(item.get("api_key_env"))
    payload: dict[str, Any] = {"id": provider_id}
    name = item.get("name")
    if isinstance(name, str) and name.strip():
        payload["name"] = name.strip()[:120]
    if item.get("enabled") is False:
        payload["enabled"] = False
    payload["api"] = api
    payload["base_url"] = base_url
    if api_key_env:
        payload["api_key_env"] = api_key_env
    if api_key_env == "CNKI_API_KEY":
        payload["credential_sources"] = ["env", "dsh_credentials"]
        payload["dsh_ref"] = "CNKI_API_KEY"
    payload["models"] = [_model_document(model_id=model_id, api_base=base_url, profiles=profiles, provider_id=provider_id)]
    return payload


def _vision_provider_doc(item: Mapping[str, Any], profiles: Mapping[str, Any] | None = None) -> dict[str, Any]:
    provider_id = _slug_provider_id(item.get("id"))
    model_id = str(item.get("model") or "").strip()
    api_base = str(item.get("api_base") or "").strip()
    api_path = item.get("api_path")
    api = _looks_anthropic(api_base, api_path, item.get("protocol"))
    api_key_env = _env_name_or_none(item.get("api_key_env"))
    payload: dict[str, Any] = {"id": provider_id}
    name = item.get("name")
    if isinstance(name, str) and name.strip():
        payload["name"] = name.strip()[:120]
    payload["api"] = api
    payload["base_url"] = api_base
    if isinstance(api_path, str) and api_path.strip():
        payload["api_path"] = api_path.strip()
    if api_key_env:
        payload["api_key_env"] = api_key_env
    if api_key_env == "CNKI_API_KEY":
        payload["credential_sources"] = ["env", "dsh_credentials"]
        payload["dsh_ref"] = "CNKI_API_KEY"
    payload["models"] = [_model_document(model_id=model_id, api_base=api_base, profiles=profiles, provider_id=provider_id)]
    return payload


def _supported_selection_reasoning(
    providers: list[dict[str, Any]], ref: str, level: Any
) -> str | None:
    """Return the reasoning level to write into a selection for ``ref``.

    Unprofiled targets (default migration without --profiles) keep the legacy reasoning
    contract: ``off`` / ``high`` are carried as-is and ``max`` is clamped to ``high``
    exactly like the baseline runtime (CONTRACT §5.5 step 2/3: selection.summary carries
    the legacy reasoning, e.g. cnki→high).  A declared target (explicit --profiles
    capability table) only accepts levels it actually declares, plus ``off``.
    Returns None when the level cannot be represented for that target.
    """
    if level is None:
        return None
    model_doc: Mapping[str, Any] | None = None
    provider_id, _, model_id = str(ref).partition("/")
    for provider_doc in providers:
        if provider_doc.get("id") != provider_id:
            continue
        for candidate in provider_doc.get("models", []):
            if isinstance(candidate, Mapping) and candidate.get("id") == model_id:
                model_doc = candidate
                break
        break
    if model_doc is None:
        return None
    if model_doc.get("context_window") is None:
        # Unprofiled: legacy semantics (off/high; max→high). Unknown declared-style levels
        # (low/medium/...) are not available on the legacy path.
        try:
            return legacy_reasoning_level(level)
        except ValueError:
            return None
    normalized = normalize_reasoning_level(level)
    if normalized is None:
        return None
    if normalized == "off":
        return "off"
    levels = (model_doc.get("reasoning") or {}).get("levels") or {}
    if isinstance(levels, Mapping) and normalized in levels:
        return normalized
    return None


def _note_reasoning_omitted(notes: list[str], ref: str, level: Any) -> None:
    if level in (None, "off"):
        return
    note = (
        f"Selection reasoning '{level}' for {ref} was not written: the model does not declare that level "
        "(unprofiled models only accept the legacy off/high levels; a declared level needs an explicit "
        "--profiles capability table that declares it)."
    )
    if note not in notes:
        notes.append(note)


# --------------------------------------------------------------------------- build catalog
def build_catalog_document(
    inputs: MigrationInputs,
    *,
    profiles: Mapping[str, Any] | None = None,
) -> tuple[dict[str, Any], list[str], list[str], list[dict[str, Any]]]:
    """Return (document, notes, dropped_secret_fields, suggested_profiles). Reads files only.

    ``profiles`` is an optional operator-supplied capability table; only entries
    explicitly present there are written into the generated models.  Known
    capability profiles (``KNOWN_MODEL_PROFILES``) are returned as non-binding
    suggestions for preview/warnings and never injected by default.
    """
    notes: list[str] = []
    dropped: list[str] = []

    summary_raw = _read_json(inputs.summary_providers_path)
    vision_raw = _read_json(inputs.vision_configs_path)
    preferences_raw = _read_json(inputs.preferences_path) if inputs.preferences_path.exists() else None
    summary_items: list[dict[str, Any]] = []
    if isinstance(summary_raw, Mapping):
        raw_items = summary_raw.get("items", [])
        if isinstance(raw_items, list):
            summary_items = [item for item in raw_items if isinstance(item, Mapping) and item.get("id") and item.get("model")]
    vision_items: list[dict[str, Any]] = []
    if isinstance(vision_raw, Mapping):
        raw_items = vision_raw.get("items", [])
        if isinstance(raw_items, list):
            vision_items = [item for item in raw_items if isinstance(item, Mapping) and item.get("id") and item.get("model")]
    preferences: dict[str, Any] = dict(preferences_raw) if isinstance(preferences_raw, Mapping) else {}

    providers: list[dict[str, Any]] = []
    used_ids: set[str] = set()
    # mapping legacy summary provider id -> (catalog provider id, model id)
    summary_ref_by_legacy_id: dict[str, str] = {}
    summary_ref_by_url_model: dict[tuple[str, str], str] = {}
    provider_meta: dict[str, dict[str, Any]] = {}

    def add_summary_provider(item: Mapping[str, Any]) -> str:
        doc = _summary_provider_doc(item, profiles)
        original_id = str(item.get("id"))
        doc["id"] = _unique_provider_id(doc["id"], used_ids)
        providers.append(doc)
        ref = f"{doc['id']}/{doc['models'][0]['id']}"
        summary_ref_by_legacy_id[original_id] = ref
        summary_ref_by_url_model[(str(item.get("base_url") or "").strip().rstrip("/"), str(item.get("model") or "").strip())] = ref
        provider_meta[doc["id"]] = {
            "source": "legacy_summary",
            "legacy_id": original_id,
            "reasoning": item.get("reasoning"),
            "enabled": item.get("enabled") is not False,
            "order": len(providers),
        }
        return ref

    for item in summary_items:
        add_summary_provider(item)

    # Secondary legacy sources: plaintext secret fields in preferences are intentionally dropped
    # (never copied). Boolean presence flags such as ``has_api_key`` are not secrets.
    def _is_secret_like(key: Any, value: Any) -> bool:
        if not isinstance(key, str):
            return False
        lowered = key.lower()
        if not ("api_key" in lowered or lowered in {"apikey", "token", "secret", "password", "access_token"}):
            return False
        return not isinstance(value, bool)

    for section_name, section in preferences.items():
        if isinstance(section, Mapping):
            for key, value in section.items():
                if _is_secret_like(key, value):
                    name = f"preferences.{section_name}.{key}"
                    if name not in dropped:
                        dropped.append(name)
        elif isinstance(section, list):
            for entry in section:
                if isinstance(entry, Mapping):
                    for key, value in entry.items():
                        if _is_secret_like(key, value):
                            name = f"preferences.{section_name}[].{key}"
                            if name not in dropped:
                                dropped.append(name)

    # ---- summary selection: Web preferences (runtime override) wins if it resolves, else store selection
    selected_summary_ref: str | None = None
    selected_summary_reasoning: str | None = None
    selected_summary_legacy_id: str | None = None
    default_summary = preferences.get("default_summary_openai")
    pref_summary_base = ""
    pref_summary_model = ""
    pref_summary_id = None
    if isinstance(default_summary, Mapping):
        pref_summary_base = str(default_summary.get("summary_api_base") or "").strip()
        pref_summary_model = str(default_summary.get("summary_model") or "").strip()
        pref_summary_id = default_summary.get("summary_provider_id") or None
    selected_pref_id = preferences.get("selected_summary_provider_id") or pref_summary_id
    if isinstance(selected_pref_id, str) and selected_pref_id in summary_ref_by_legacy_id:
        selected_summary_legacy_id = selected_pref_id
        selected_summary_ref = summary_ref_by_legacy_id[selected_pref_id]
    elif pref_summary_base and pref_summary_model:
        key = (pref_summary_base.rstrip("/"), pref_summary_model)
        if key in summary_ref_by_url_model:
            selected_summary_ref = summary_ref_by_url_model[key]
            selected_summary_legacy_id = str(pref_summary_id) if pref_summary_id else None
        else:
            # preferences reference a provider the legacy store no longer lists: create an unprofiled entry
            doc = _summary_provider_doc(
                {
                    "id": pref_summary_id or "web-summary",
                    "name": (default_summary.get("summary_provider_name") if isinstance(default_summary, Mapping) else None) or pref_summary_id or "Web summary",
                    "base_url": pref_summary_base,
                    "model": pref_summary_model,
                    "protocol": ANTHROPIC_MESSAGES if _looks_anthropic(pref_summary_base, None, None) == ANTHROPIC_MESSAGES else None,
                },
                profiles,
            )
            doc["id"] = _unique_provider_id(doc["id"], used_ids)
            providers.append(doc)
            selected_summary_ref = f"{doc['id']}/{doc['models'][0]['id']}"
            selected_summary_legacy_id = str(pref_summary_id or "")
            provider_meta[doc["id"]] = {"source": "legacy_preferences", "legacy_id": pref_summary_id, "reasoning": None, "enabled": True, "order": len(providers)}
            notes.append("Created an unprofiled provider from Web preferences default_summary_openai (no legacy store item matched).")
    if selected_summary_ref is None:
        selected_store_id = summary_raw.get("selected_id") if isinstance(summary_raw, Mapping) else None
        if isinstance(selected_store_id, str) and selected_store_id in summary_ref_by_legacy_id:
            selected_summary_ref = summary_ref_by_legacy_id[selected_store_id]
            selected_summary_legacy_id = selected_store_id
        elif summary_ref_by_legacy_id:
            enabled_ids = [pid for pid, meta in provider_meta.items() if meta.get("source") == "legacy_summary" and meta.get("enabled")]
            first_ref = None
            if enabled_ids:
                first_provider = min(enabled_ids, key=lambda pid: provider_meta[pid]["order"])
                first_ref = next((ref for ref in summary_ref_by_legacy_id.values() if ref.startswith(first_provider + "/")), None)
            selected_summary_ref = first_ref or next(iter(summary_ref_by_legacy_id.values()))
            selected_summary_legacy_id = provider_meta[selected_summary_ref.split("/", 1)[0]].get("legacy_id")
    if selected_summary_legacy_id is not None:
        selected_summary_reasoning = _legacy_reasoning_text(_legacy_item_reasoning(summary_items, selected_summary_legacy_id))
    summary_selection: dict[str, Any] | None = None
    if selected_summary_ref is not None:
        summary_selection = {"model": selected_summary_ref}
        if selected_summary_reasoning is not None:
            supported_reasoning = _supported_selection_reasoning(providers, selected_summary_ref, selected_summary_reasoning)
            if supported_reasoning is not None:
                summary_selection["reasoning"] = supported_reasoning
            else:
                _note_reasoning_omitted(notes, selected_summary_ref, selected_summary_reasoning)
        fallbacks: list[dict[str, Any]] = []
        for provider_doc in providers:
            pid = provider_doc["id"]
            meta = provider_meta.get(pid)
            if not meta or meta.get("source") != "legacy_summary" or not meta.get("enabled"):
                continue
            ref = f"{pid}/{provider_doc['models'][0]['id']}"
            if ref == selected_summary_ref:
                continue
            fallback_reasoning = _legacy_reasoning_text(meta.get("reasoning")) or "off"
            supported_fallback = _supported_selection_reasoning(providers, ref, fallback_reasoning)
            if supported_fallback is not None:
                fallbacks.append({"model": ref, "reasoning": supported_fallback})
            else:
                _note_reasoning_omitted(notes, ref, fallback_reasoning)
                fallbacks.append({"model": ref})
            if len(fallbacks) >= MAX_FALLBACKS:
                break
        if fallbacks:
            summary_selection["fallbacks"] = fallbacks

    # ---- vision selection
    vision_selection: dict[str, Any] | None = None
    selected_vision_id = None
    if isinstance(vision_raw, Mapping):
        selected_vision_id = vision_raw.get("selected_id")
    selected_vision: dict[str, Any] | None = None
    if isinstance(selected_vision_id, str):
        selected_vision = next((item for item in vision_items if str(item.get("id")) == selected_vision_id), None)
    if selected_vision is None and vision_items:
        selected_vision = vision_items[0]
    if selected_vision is not None:
        v_doc = _vision_provider_doc(selected_vision, profiles)
        v_api = v_doc["api"]
        v_base = v_doc["base_url"].rstrip("/")
        v_model = v_doc["models"][0]["id"]
        reused_ref: str | None = None
        for provider_doc in providers:
            if (
                str(provider_doc.get("base_url") or "").rstrip("/") == v_base
                and canonical_protocol(provider_doc.get("api")) == v_api
                and any(m["id"] == v_model for m in provider_doc.get("models", []))
            ):
                reused_ref = f"{provider_doc['id']}/{v_model}"
                break
        if reused_ref is not None:
            selected_vision_ref = reused_ref
            notes.append(f"Vision legacy config '{selected_vision.get('id')}' shares provider/model with {reused_ref}; reused the existing catalog provider.")
        else:
            v_doc["id"] = _unique_provider_id(v_doc["id"], used_ids)
            providers.append(v_doc)
            selected_vision_ref = f"{v_doc['id']}/{v_model}"
            provider_meta[v_doc["id"]] = {
                "source": "legacy_vision",
                "legacy_id": str(selected_vision.get("id")),
                "reasoning": selected_vision.get("reasoning"),
                "enabled": True,
                "order": len(providers),
            }
        vision_selection = {"model": selected_vision_ref}
        v_reasoning = _legacy_reasoning_text(selected_vision.get("reasoning"))
        if v_reasoning is not None:
            supported_vision_reasoning = _supported_selection_reasoning(providers, selected_vision_ref, v_reasoning)
            if supported_vision_reasoning is not None:
                vision_selection["reasoning"] = supported_vision_reasoning
            else:
                _note_reasoning_omitted(notes, selected_vision_ref, v_reasoning)
        # Non-selected legacy vision configs are kept as providers for continuity.
        for item in vision_items:
            if item is selected_vision:
                continue
            other_doc = _vision_provider_doc(item, profiles)
            o_api = other_doc["api"]
            o_base = other_doc["base_url"].rstrip("/")
            o_model = other_doc["models"][0]["id"]
            if any(
                str(p.get("base_url") or "").rstrip("/") == o_base
                and canonical_protocol(p.get("api")) == o_api
                and any(m["id"] == o_model for m in p.get("models", []))
                for p in providers
            ):
                continue
            other_doc["id"] = _unique_provider_id(other_doc["id"], used_ids)
            providers.append(other_doc)
            provider_meta[other_doc["id"]] = {
                "source": "legacy_vision_extra",
                "legacy_id": str(item.get("id")),
                "reasoning": item.get("reasoning"),
                "enabled": True,
                "order": len(providers),
            }

    document: dict[str, Any] = {
        "schema": SCHEMA_ID,
        "revision": 1,
        "defaults": {},
        "selected": {"summary": summary_selection, "calibration": None, "vision": vision_selection},
        "providers": providers,
    }
    web_providers = preferences.get("summary_providers")
    if isinstance(web_providers, list) and web_providers:
        notes.append(
            f"Web preferences summary_providers[] has {len(web_providers)} legacy entry(ies); they stay in the legacy file "
            "and are not migrated (plaintext api_key values are never copied)."
        )
    if isinstance(vision_items, list):
        prompts_left = [item.get("id") for item in vision_items if isinstance(item.get("prompt"), str) and item.get("prompt").strip()]
        if prompts_left:
            notes.append(
                f"OCR prompts for {len(prompts_left)} legacy vision config(s) remain in configs/vision (catalog manages models only)."
            )
    if not isinstance(summary_raw, Mapping) and not vision_items:
        notes.append("No legacy summary/vision provider files were found; an empty catalog skeleton was generated.")
    if not summary_items and summary_selection is None:
        notes.append("No legacy summary provider was selected; selected.summary is null (legacy summary mode).")
    if vision_selection is None:
        notes.append("No legacy vision config was selected; selected.vision is null (legacy vision mode).")

    # Suggestions only: known profiles for models that remain unprofiled. The operator
    # must confirm them explicitly via --profiles (an explicit profile table already
    # wrote declared fields above and is therefore not listed as a suggestion again).
    suggested_profiles: list[dict[str, Any]] = []
    for provider_doc in providers:
        for model_doc in provider_doc.get("models", []):
            if not isinstance(model_doc, Mapping):
                continue
            if model_doc.get("context_window") is not None or model_doc.get("max_output_tokens") is not None or model_doc.get("reasoning"):
                continue
            key = _profile_key(provider_doc.get("base_url"), str(model_doc.get("id") or ""))
            if key is None:
                continue
            suggested_profiles.append(
                {
                    "provider_id": provider_doc.get("id"),
                    "model_id": model_doc.get("id"),
                    "model_ref": f"{provider_doc.get('id')}/{model_doc.get('id')}",
                    "provider_host": key[0],
                    "profile": copy.deepcopy(KNOWN_MODEL_PROFILES[key]),
                    "note": "Suggested capability profile only; not written. Apply explicitly with --profiles FILE.",
                }
            )
    unprofiled_count = sum(
        1 for provider_doc in providers for model_doc in provider_doc.get("models", []) if isinstance(model_doc, Mapping) and model_doc.get("context_window") is None
    )
    if unprofiled_count:
        notes.append(f"Generated {unprofiled_count} model(s) as unprofiled (legacy budget); capability fields are written only from an explicit --profiles table.")
    if suggested_profiles:
        names = ", ".join(item["model_ref"] for item in suggested_profiles)
        notes.append(f"Suggested capability profile(s) available for {names}; review suggested_profiles and re-run with --profiles FILE to confirm.")
    return document, notes, dropped, suggested_profiles


def _legacy_item_reasoning(items: list[dict[str, Any]], legacy_id: str) -> Any:
    for item in items:
        if str(item.get("id")) == legacy_id:
            return item.get("reasoning")
    return None


# --------------------------------------------------------------------------- public migration API
def _backup_target(target: Path) -> Path:
    stamp = time.strftime("%Y%m%d-%H%M%S")
    candidate = target.with_name(f"{target.name}.bak-{stamp}")
    index = 2
    while candidate.exists():
        candidate = target.with_name(f"{target.name}.bak-{stamp}-{index}")
        index += 1
    shutil.copyfile(target, candidate)
    return candidate


def migrate_legacy(
    repo_root: str | Path | None = None,
    *,
    apply: bool = False,
    overwrite: bool = False,
    summary_providers_path: str | Path | None = None,
    vision_configs_path: str | Path | None = None,
    preferences_path: str | Path | None = None,
    target_path: str | Path | None = None,
    profiles: Mapping[str, Any] | None = None,
) -> MigrationResult:
    """Generate a catalog from legacy configs; only writes when ``apply=True``."""
    inputs = resolve_inputs(
        repo_root,
        summary_providers_path=summary_providers_path,
        vision_configs_path=vision_configs_path,
        preferences_path=preferences_path,
        target_path=target_path,
    )
    document, notes, dropped, suggested_profiles = build_catalog_document(inputs, profiles=profiles)
    catalog, validation = validate_document(document)
    if catalog is None or not validation.ok:
        errors = [issue.to_dict() for issue in validation.errors]
        return MigrationResult(
            document=document,
            apply=apply,
            written=False,
            target_path=str(inputs.target_path),
            legacy_files=_legacy_file_presence(inputs),
            notes=notes + ["Generated document failed validation; nothing was written."],
            dropped_secret_fields=dropped,
            suggested_profiles=suggested_profiles,
            validation_ok=False,
            validation_errors=errors,
            validation_warnings=[issue.to_dict() for issue in validation.warnings],
        )
    result = MigrationResult(
        document=document,
        apply=apply,
        written=False,
        target_path=str(inputs.target_path),
        legacy_files=_legacy_file_presence(inputs),
        notes=notes,
        dropped_secret_fields=dropped,
        suggested_profiles=suggested_profiles,
        validation_ok=True,
        validation_errors=[],
        validation_warnings=[issue.to_dict() for issue in validation.warnings],
    )
    if not apply:
        return result
    target = inputs.target_path
    if target.exists() and not overwrite:
        raise MigrationError(
            "catalog_exists",
            f"Catalog already exists at {target}; pass overwrite to replace it (a backup is made first).",
        )
    backup_path: Path | None = None
    if target.exists():
        backup_path = _backup_target(target)
    atomic_write_text(target, dumps_catalog_document(document))
    result.written = True
    result.backup_path = str(backup_path) if backup_path is not None else None
    return result


def _legacy_file_presence(inputs: MigrationInputs) -> dict[str, str | None]:
    return {
        "summary_providers": str(inputs.summary_providers_path) if inputs.summary_providers_path.exists() else None,
        "vision_configs": str(inputs.vision_configs_path) if inputs.vision_configs_path.exists() else None,
        "preferences": str(inputs.preferences_path) if inputs.preferences_path.exists() else None,
    }
