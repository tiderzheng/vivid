from __future__ import annotations

import copy
import json
import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Mapping

from .budget import BudgetPlan, ModelProfile, normalize_role, resolve_budget
from .credentials import (
    credential_status,
    delete_provider_secret,
    provider_secret_configured,
    write_provider_secret,
)
from .migrate import MigrationError, migrate_legacy, resolve_inputs
from .resolve import ResolvedRole, provider_credential_statuses, resolve_catalog, resolve_role
from .schema import (
    DEFAULTS_FIELDS,
    ROLES,
    SCHEMA_ID,
    Catalog,
    Defaults,
    Provider,
    ValidationIssue,
    normalize_reasoning_level,
)
from .store import (
    CatalogLoadResult,
    atomic_write_text,
    build_catalog,
    catalog_to_document,
    dumps_catalog_document,
    load_catalog,
    save_catalog_document,
)
from .validate import validate_catalog, validate_document, validate_loaded

"""Admin service + shared operations for ``vivid-model-config/2``.

Used by ``python -m app.model_admin`` (and later by the web/agent layers).
No network calls; never returns secret values. All mutation is atomic and
guarded by an optimistic ``expected_revision`` check.
"""

SECRET_LOOKING_KEYS = {"api_key", "apikey", "secret", "secret_key", "token", "access_token", "password", "authorization"}


@dataclass(slots=True)
class AdminResult:
    ok: bool
    data: dict[str, Any] = field(default_factory=dict)
    error: dict[str, Any] | None = None

    def to_dict(self) -> dict[str, Any]:
        if self.ok:
            return {"ok": True, **self.data}
        return {"ok": False, "error": self.error or {"code": "internal_error", "message": "Unknown error"}}


class AdminError(Exception):
    """Structured admin failure mapped to CLI exit codes / HTTP-like status."""

    def __init__(
        self,
        code: str,
        message: str,
        *,
        status: int = 400,
        details: Mapping[str, Any] | None = None,
    ) -> None:
        super().__init__(message)
        self.code = code
        self.message = message
        self.status = status
        self.details = dict(details) if details else {}

    def to_dict(self) -> dict[str, Any]:
        payload: dict[str, Any] = {"code": self.code, "message": self.message}
        if self.details:
            payload["details"] = copy.deepcopy(self.details)
        return payload


def _find_secret_fields(value: Any, path: str = "$") -> list[str]:
    found: list[str] = []
    if isinstance(value, Mapping):
        for key, item in value.items():
            key_text = str(key)
            child = f"{path}.{key_text}"
            if key_text.strip().lower() in SECRET_LOOKING_KEYS:
                found.append(child)
            else:
                found.extend(_find_secret_fields(item, child))
    elif isinstance(value, list):
        for index, item in enumerate(value):
            found.extend(_find_secret_fields(item, f"{path}[{index}]"))
    return found


class AdminService:
    """Catalog administration bound to one catalog path."""

    def __init__(
        self,
        repo_root: str | os.PathLike[str] | None = None,
        *,
        catalog_path: str | os.PathLike[str] | None = None,
        environ: Mapping[str, str] | None = None,
    ) -> None:
        root = Path(repo_root).expanduser() if repo_root is not None else Path(__file__).resolve().parents[2]
        self.repo_root = root
        self.catalog_path = Path(catalog_path).expanduser() if catalog_path else root / "configs" / "models" / "catalog.json"
        self.environ = environ

    # ------------------------------------------------------------------ loading
    def load(self) -> CatalogLoadResult:
        return load_catalog(self.catalog_path)

    def _require_catalog(self) -> tuple[CatalogLoadResult, Catalog]:
        loaded = self.load()
        if loaded.mode == "legacy" or loaded.catalog is None:
            if loaded.mode == "error":
                raise AdminError(
                    "model_config_invalid",
                    "Catalog file could not be loaded",
                    status=400,
                    details={"issues": [issue.to_dict() for issue in loaded.issues]},
                )
            raise AdminError(
                "catalog_not_configured",
                f"No models catalog configured at {self.catalog_path}",
                status=404,
                details={"path": str(self.catalog_path)},
            )
        return loaded, loaded.catalog

    # ------------------------------------------------------------------ views
    def catalog_view(self, *, llm_max_chars: int = 8000) -> dict[str, Any]:
        loaded = self.load()
        if loaded.mode == "legacy":
            return {
                "schema": SCHEMA_ID,
                "path": str(self.catalog_path),
                "exists": False,
                "mode": "legacy",
                "revision": 0,
                "defaults": Defaults().to_dict(),
                "providers": [],
                "selected": {"summary": None, "calibration": None, "vision": None},
                "resolved": {"summary": None, "calibration": None, "vision": None},
                "validation": {"ok": True, "errors": [], "warnings": [issue.to_dict() for issue in loaded.issues]},
            }
        if loaded.catalog is None:
            return {
                "schema": SCHEMA_ID,
                "path": str(self.catalog_path),
                "exists": loaded.exists,
                "mode": "error",
                "revision": None,
                "defaults": Defaults().to_dict(),
                "providers": [],
                "selected": {"summary": None, "calibration": None, "vision": None},
                "resolved": {"summary": None, "calibration": None, "vision": None},
                "validation": {
                    "ok": False,
                    "errors": [issue.to_dict() for issue in loaded.issues],
                    "warnings": [],
                },
            }
        catalog = loaded.catalog
        validation = validate_catalog(catalog, structural_issues=loaded.issues)
        statuses = provider_credential_statuses(catalog, repo_root=self.repo_root, environ=self.environ)
        providers_payload: list[dict[str, Any]] = []
        for provider in catalog.providers:
            payload = provider.to_dict()
            payload["api"] = provider.protocol if provider.protocol_supported else provider.api
            payload["name"] = provider.display_name
            payload["credential_sources"] = provider.effective_credential_sources()
            status = statuses.get(provider.id, {})
            status.pop("provider_id", None)
            payload["credential"] = status
            for model in payload.get("models", []):
                model_source = provider.find_model(model["id"])
                assert model_source is not None
                model["model_ref"] = f"{provider.id}/{model_source.id}"
                model["name"] = model_source.display_name
                model["profile"] = "declared" if model_source.declared else "unprofiled"
                if model_source.declared:
                    model["max_output_tokens"] = model_source.effective_max_output_tokens(catalog.defaults)
                    model["defaulted_fields"] = model_source.defaulted_fields(catalog.defaults)
                    from .schema import compile_reasoning

                    spec = compile_reasoning(model_source, provider.protocol)
                    model["reasoning"] = {
                        "default": spec.default,
                        "available_levels": list(spec.available_levels),
                        "levels": {name: level.to_dict() for name, level in spec.levels.items()},
                    }
                else:
                    model["max_output_tokens"] = None
                    model["profile"] = "unprofiled"
                    model["defaulted_fields"] = []
                    from .schema import compile_reasoning

                    spec = compile_reasoning(model_source, provider.protocol)
                    model["reasoning"] = {"default": spec.default, "available_levels": list(spec.available_levels), "levels": {}}
            providers_payload.append(payload)
        resolved_payload: dict[str, Any] = {}
        if validation.ok:
            resolved_roles = resolve_catalog(
                catalog,
                defaults=catalog.defaults,
                llm_max_chars=llm_max_chars,
                repo_root=self.repo_root,
                environ=self.environ,
            )
            for role, resolved in resolved_roles.items():
                resolved_payload[role] = resolved.to_public_dict() if resolved.resolved else None
        else:
            resolved_payload = {"summary": None, "calibration": None, "vision": None}
        selected_payload: dict[str, Any] = {}
        for role in ROLES:
            selection = catalog.selected.get(role)
            if selection is None:
                selected_payload[role] = None
                continue
            item: dict[str, Any] = {
                "model": selection.model,
                "model_ref": selection.model,
                "reasoning": selection.reasoning,
                "fallbacks": [fallback.to_dict() for fallback in selection.fallbacks],
            }
            if "/" in selection.model:
                provider_id, model_id = selection.model.split("/", 1)
                item["provider_id"] = provider_id
                item["model_id"] = model_id
            selected_payload[role] = item
        return {
            "schema": SCHEMA_ID,
            "path": str(self.catalog_path),
            "exists": True,
            "mode": "catalog",
            "revision": int(catalog.revision),
            "defaults": catalog.defaults.to_dict(),
            "providers": providers_payload,
            "selected": selected_payload,
            "resolved": resolved_payload,
            "validation": validation.to_dict(),
        }

    def validate(self, *, strict: bool = False, document: Any | None = None, path: str | os.PathLike[str] | None = None) -> dict[str, Any]:
        if document is not None and path is not None:
            raise AdminError("invalid_request", "Pass either document or path, not both")
        if document is not None:
            catalog, validation = validate_document(document, strict=strict)
            payload: dict[str, Any] = {
                "ok": bool(validation.ok),
                "strict": bool(strict),
                "source": "document",
                "path": None,
                "exists": True,
                "revision": catalog.revision if catalog is not None else None,
                **validation.to_dict(),
            }
            payload["issues"] = [issue.to_dict() for issue in validation.issues]
            return payload
        target = Path(path).expanduser() if path is not None else self.catalog_path
        loaded = load_catalog(target)
        validation = validate_loaded(loaded, strict=strict)
        payload = {
            "ok": bool(validation.ok),
            "strict": bool(strict),
            "source": "file",
            "path": str(target),
            "exists": bool(loaded.exists),
            "mode": loaded.mode,
            "revision": loaded.catalog.revision if loaded.catalog is not None else None,
            **validation.to_dict(),
        }
        payload["issues"] = [issue.to_dict() for issue in validation.issues]
        return payload

    # ------------------------------------------------------------------ save
    def save(self, document: Any, *, expected_revision: int | None = None, strict: bool = False) -> dict[str, Any]:
        if not isinstance(document, Mapping):
            raise AdminError("model_config_invalid", "Catalog document must be a JSON object", details={"issues": [{"code": "model_config_parse_error", "severity": "error", "path": "$", "message": "Catalog document must be a JSON object"}]})
        if _find_secret_fields(document):
            raise AdminError(
                "secret_field_forbidden",
                "Catalog must not contain secret-like fields; use credential_sources instead",
                details={"fields": _find_secret_fields(document)},
            )
        # Unknown fields are never silently dropped on save: re-validate the raw document strictly.
        catalog, validation = validate_document(document, strict=strict)
        if catalog is None or not validation.ok:
            raise AdminError(
                "model_config_invalid",
                "Catalog validation failed",
                details={"issues": [issue.to_dict() for issue in validation.errors]},
            )
        current = self.load()
        if expected_revision is not None:
            if not isinstance(expected_revision, int) or isinstance(expected_revision, bool) or expected_revision < 0:
                raise AdminError("invalid_request", "expected_revision must be a non-negative integer")
            current_revision = current.catalog.revision if current.catalog is not None else 0
            if current.mode == "error":
                raise AdminError("model_config_invalid", "Existing catalog file is invalid; cannot compare revisions")
            if if_revision_mismatch(expected_revision, current_revision):
                raise AdminError(
                    "model_config_revision_conflict",
                    "Catalog revision conflict",
                    status=409,
                    details={"expected_revision": expected_revision, "current_revision": current_revision},
                )
        new_revision = max((current.catalog.revision if current.catalog is not None else 0), 0) + 1
        catalog.revision = new_revision
        new_document = catalog_to_document(catalog, revision=new_revision)
        save_catalog_document(self.catalog_path, new_document)
        return {
            "schema": SCHEMA_ID,
            "path": str(self.catalog_path),
            "revision": new_revision,
            "saved": True,
            "warnings": [issue.to_dict() for issue in validation.warnings],
            "document": new_document,
        }

    # ------------------------------------------------------------------ select
    def select(
        self,
        role: str,
        model: str | None,
        *,
        reasoning: str | None = None,
        fallbacks: list[dict[str, Any]] | None = None,
        expected_revision: int | None = None,
        validate_strict: bool = False,
    ) -> dict[str, Any]:
        try:
            normalized_role = normalize_role(role)
        except ValueError as exc:
            raise AdminError("invalid_request", str(exc)) from exc
        role_key = "vision" if normalized_role == "vision_ocr" else normalized_role
        loaded, catalog = self._require_catalog()
        del loaded
        if expected_revision is not None:
            if not isinstance(expected_revision, int) or isinstance(expected_revision, bool) or expected_revision < 0:
                raise AdminError("invalid_request", "expected_revision must be a non-negative integer")
            if if_revision_mismatch(expected_revision, catalog.revision):
                raise AdminError(
                    "model_config_revision_conflict",
                    "Catalog revision conflict",
                    status=409,
                    details={"expected_revision": expected_revision, "current_revision": catalog.revision},
                )
        # Work on a copy so a failed save never mutates in-memory state.
        document = catalog_to_document(catalog, revision=catalog.revision)
        selected = document["selected"]
        if model is None:
            if role_key == "calibration" and selected.get("summary") is not None:
                raise AdminError("invalid_selection", "selected.calibration cannot be nulled while selected.summary is set; set summary to null first")
            selected[role_key] = None
            if role_key == "summary":
                # calibration cannot stand alone; clearing summary clears the explicit calibration selection too
                selected["calibration"] = None
        else:
            entry: dict[str, Any] = {"model": model}
            if reasoning is not None:
                entry["reasoning"] = reasoning
            if fallbacks:
                entry["fallbacks"] = list(fallbacks)
            if role_key == "vision" and entry.get("fallbacks"):
                raise AdminError(
                    "invalid_selection",
                    "Vision selection does not accept fallbacks",
                    details={"issues": [{"code": "invalid_selection", "severity": "error", "path": "selected.vision.fallbacks", "message": "selected.vision does not accept fallbacks"}]},
                )
            selected[role_key] = entry
        new_catalog, validation = validate_document(document, strict=validate_strict)
        if new_catalog is None or not validation.ok:
            raise AdminError(
                "model_config_invalid",
                "Selection failed validation",
                details={"issues": [issue.to_dict() for issue in validation.errors]},
            )
        new_revision = int(catalog.revision) + 1
        new_document = catalog_to_document(new_catalog, revision=new_revision)
        save_catalog_document(self.catalog_path, new_document)
        resolved_role = resolve_role(
            new_catalog,
            role_key,
            defaults=new_catalog.defaults,
            repo_root=self.repo_root,
            environ=self.environ,
        )
        return {
            "schema": SCHEMA_ID,
            "path": str(self.catalog_path),
            "revision": new_revision,
            "role": role_key,
            "selected": new_document["selected"].get(role_key),
            "resolved": resolved_role.to_public_dict() if resolved_role.resolved else None,
            "selection_errors": resolved_role.selection_errors,
            "warnings": [issue.to_dict() for issue in validation.warnings],
            "document": new_document,
        }

    # ------------------------------------------------------------------ credentials (status only; values never returned)
    def credential_status(
        self,
        provider_id: str | None = None,
        *,
        explicit_key: str | None = None,
    ) -> dict[str, Any]:
        loaded = self.load()
        if loaded.catalog is None:
            if loaded.mode == "error":
                raise AdminError("model_config_invalid", "Catalog file could not be loaded", details={"issues": [issue.to_dict() for issue in loaded.issues]})
            return {"schema": SCHEMA_ID, "path": str(self.catalog_path), "exists": False, "mode": "legacy", "providers": []}
        catalog = loaded.catalog
        statuses: list[dict[str, Any]] = []
        if provider_id is not None:
            provider = catalog.find_provider(provider_id)
            if provider is None:
                raise AdminError("unknown_provider", f"Unknown provider: {provider_id}", status=404)
            status = {"provider_id": provider.id}
            status.update(
                credential_status(provider, explicit_key=explicit_key, repo_root=self.repo_root, environ=self.environ)
            )
            statuses.append(status)
        else:
            all_statuses = provider_credential_statuses(catalog, repo_root=self.repo_root, environ=self.environ)
            statuses = list(all_statuses.values())
        return {"schema": SCHEMA_ID, "path": str(self.catalog_path), "exists": True, "mode": "catalog", "providers": statuses}

    def store_credential(self, provider_id: str, api_key: str) -> dict[str, Any]:
        """Write one provider key into the local secret store; returns status only."""
        loaded, catalog = self._require_catalog()
        del loaded
        provider = catalog.find_provider(provider_id)
        if provider is None:
            raise AdminError("unknown_provider", f"Unknown provider: {provider_id}", status=404)
        if "secret_store" not in provider.effective_credential_sources():
            raise AdminError(
                "secret_store_not_enabled",
                f"Provider '{provider_id}' does not list secret_store in credential_sources",
                details={"credential_sources": provider.effective_credential_sources()},
            )
        if not isinstance(api_key, str) or not api_key.strip():
            raise AdminError("invalid_request", "api_key must be a non-empty string")
        write_provider_secret(provider_id, api_key, repo_root=self.repo_root)
        # Never echo the key or a resolution value; recompute status with no explicit key.
        return self.credential_status(provider_id)["providers"][0]

    def delete_credential(self, provider_id: str) -> dict[str, Any]:
        loaded, catalog = self._require_catalog()
        del loaded
        if catalog.find_provider(provider_id) is None:
            raise AdminError("unknown_provider", f"Unknown provider: {provider_id}", status=404)
        removed = delete_provider_secret(provider_id, repo_root=self.repo_root)
        status = self.credential_status(provider_id)["providers"][0]
        return {"removed": bool(removed), "credential": status}

    # ------------------------------------------------------------------ budget preview
    def budget_preview(
        self,
        role: str,
        *,
        model: str | None = None,
        reasoning: str | None = None,
        llm_max_chars: int = 8000,
        system_prompt: str | None = None,
        prompt_template: str | None = None,
        vision_timeout: int | float | None = None,
    ) -> dict[str, Any]:
        try:
            normalized_role = normalize_role(role)
        except ValueError as exc:
            raise AdminError("invalid_request", str(exc)) from exc
        loaded, catalog = self._require_catalog()
        del loaded
        ref = model
        if ref is None:
            role_key = "vision" if normalized_role == "vision_ocr" else normalized_role
            selection_source = catalog.selected.get(role_key)
            if selection_source is None and role_key == "calibration":
                selection_source = catalog.selected.get("summary")
            if selection_source is None:
                raise AdminError("selection_invalid", f"No catalog model selected for role '{role_key}'")
            ref = selection_source.model
            if reasoning is None:
                reasoning = selection_source.reasoning
        parsed = ref.split("/", 1)
        if len(parsed) != 2:
            raise AdminError("invalid_selection", f"Invalid model reference: {ref!r}")
        provider = catalog.find_provider(parsed[0])
        if provider is None:
            raise AdminError("unknown_provider", f"Unknown provider: {parsed[0]}", status=404)
        model_obj = provider.find_model(parsed[1])
        if model_obj is None:
            raise AdminError("unknown_model", f"Unknown model: {ref}", status=404)
        profile = ModelProfile.from_model(provider, model_obj, catalog.defaults, model_ref=ref)
        budget = resolve_budget(
            profile,
            normalized_role,
            reasoning,
            catalog.defaults,
            llm_max_chars,
            model_ref=ref,
            system_prompt=system_prompt,
            prompt_template=prompt_template,
            vision_timeout=vision_timeout,
        )
        return {
            "role": normalized_role,
            "model_ref": ref,
            "budget": budget.to_dict(),
            "profile": profile.public_capabilities(catalog.defaults) | {"declared": profile.declared},
        }

    # ------------------------------------------------------------------ migration
    def migrate(
        self,
        *,
        apply: bool = False,
        overwrite: bool = False,
        include_document: bool = False,
        profiles: Mapping[str, Any] | None = None,
    ) -> dict[str, Any]:
        inputs = resolve_inputs(self.repo_root, target_path=self.catalog_path)
        try:
            result = migrate_legacy(
                self.repo_root,
                apply=apply,
                overwrite=overwrite,
                summary_providers_path=inputs.summary_providers_path,
                vision_configs_path=inputs.vision_configs_path,
                preferences_path=inputs.preferences_path,
                target_path=self.catalog_path,
                profiles=profiles,
            )
        except MigrationError as exc:
            raise AdminError(exc.code, str(exc), status=409 if exc.code == "catalog_exists" else 400) from exc
        if not result.validation_ok:
            raise AdminError(
                "model_config_invalid",
                "Generated catalog failed validation",
                details={"issues": result.validation_errors},
            )
        payload = result.summary_dict()
        if include_document:
            payload["document"] = copy.deepcopy(result.document)
        return payload


    # ------------------------------------------------------------------ contract-named compatibility helpers
    def validate_catalog(self, document: Any, *, strict: bool = False) -> dict[str, Any]:
        """Alias for ``validate(document=...)`` (contract §6.3 naming)."""
        return self.validate(document=document, strict=strict)

    def save_catalog(self, document: Any, expected_revision: int | None = None, *, strict: bool = False) -> dict[str, Any]:
        """Alias for ``save`` (contract §6.3 naming)."""
        return self.save(document, expected_revision=expected_revision, strict=strict)

    def set_selection(self, role: str, selection: Mapping[str, Any] | None, *, expected_revision: int | None = None) -> dict[str, Any]:
        """Set one role's selection from a mapping (``None`` clears it)."""
        if selection is None:
            return self.select(role, None, expected_revision=expected_revision)
        if not isinstance(selection, Mapping):
            raise AdminError("invalid_selection", "selection must be an object or null")
        if "model" not in selection:
            raise AdminError("invalid_selection", "selection.model is required")
        return self.select(
            role,
            selection.get("model"),
            reasoning=selection.get("reasoning"),
            fallbacks=selection.get("fallbacks"),
            expected_revision=expected_revision,
        )

    def resolve_role(
        self,
        role: str,
        *,
        model: str | None = None,
        reasoning: str | None = None,
        llm_max_chars: int = 8000,
        system_prompt: str | None = None,
        prompt_template: str | None = None,
        vision_timeout: int | float | None = None,
    ) -> dict[str, Any]:
        """Resolve one role from the current catalog selection (no network)."""
        try:
            normalized_role = normalize_role(role)
        except ValueError as exc:
            raise AdminError("invalid_request", str(exc)) from exc
        loaded, catalog = self._require_catalog()
        del loaded
        if model is not None:
            from .schema import Selection
            from .resolve import resolve_selection

            resolved = resolve_selection(
                catalog,
                normalized_role,
                selection=Selection(model=model, reasoning=reasoning),
                selection_source="explicit",
                defaults=catalog.defaults,
                llm_max_chars=llm_max_chars,
                repo_root=self.repo_root,
                environ=self.environ,
                system_prompt=system_prompt,
                prompt_template=prompt_template,
                vision_timeout=vision_timeout,
            )
            return resolved.to_public_dict()
        resolved = resolve_role(
            catalog,
            normalized_role,
            defaults=catalog.defaults,
            llm_max_chars=llm_max_chars,
            repo_root=self.repo_root,
            environ=self.environ,
            system_prompt=system_prompt,
            prompt_template=prompt_template,
            vision_timeout=vision_timeout,
        )
        if not resolved.resolved:
            return {"role": normalized_role, "resolved": False, "mode": resolved.mode, "selection_errors": resolved.selection_errors}
        return resolved.to_public_dict()


# Contract §6.3 names this service ``ModelAdminService``; both names refer to the same class.
ModelAdminService = AdminService


def if_revision_mismatch(expected_revision: int, current_revision: int) -> bool:
    return int(expected_revision) != int(current_revision)


def parse_expected_revision(body: Mapping[str, Any] | None, if_match: str | None = None) -> int | None:
    """Resolve expected revision from an If-Match header or body.expected_revision."""
    candidates: list[int] = []
    if body is not None and body.get("expected_revision") is not None:
        value = body.get("expected_revision")
        if not isinstance(value, int) or isinstance(value, bool) or value < 0:
            raise AdminError("invalid_request", "expected_revision must be a non-negative integer")
        candidates.append(int(value))
    if if_match is not None and str(if_match).strip():
        raw = str(if_match).strip().strip('"')
        if raw.startswith("W/"):
            raw = raw[2:].strip('"')
        if not raw.isdigit():
            raise AdminError("invalid_request", "If-Match must be a non-negative integer revision")
        candidates.append(int(raw))
    if not candidates:
        return None
    if len(set(candidates)) > 1:
        raise AdminError("invalid_request", "If-Match and expected_revision disagree")
    return candidates[0]


def load_document_argument(value: str | None) -> Any:
    """Read a catalog JSON document from a path, '-' (stdin) or inline JSON text."""
    raw = value if value is not None else "-"
    if isinstance(raw, str) and raw.strip().startswith("{"):
        try:
            return json.loads(raw)
        except ValueError as exc:
            raise AdminError("model_config_invalid", f"Document is not valid JSON: {exc}") from exc
    if raw in {"-", ""}:
        import sys

        text = sys.stdin.read()
        if not text.strip():
            raise AdminError("invalid_request", "No JSON document provided on stdin")
        try:
            return json.loads(text)
        except ValueError as exc:
            raise AdminError("model_config_invalid", f"Document is not valid JSON: {exc}") from exc
    path = Path(raw).expanduser()
    try:
        text = path.read_text(encoding="utf-8")
    except OSError as exc:
        raise AdminError("invalid_request", f"Document file could not be read: {path}") from exc
    try:
        return json.loads(text)
    except ValueError as exc:
        raise AdminError("model_config_invalid", f"Document is not valid JSON: {exc}") from exc
