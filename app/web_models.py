from __future__ import annotations

"""Model catalog Web API (``/api/models/*``) — W4 surfaces.

All endpoints are JSON. Errors use the unified envelope
``{"ok": false, "error": {"code", "message", "details"?}}`` with HTTP status
400 (validation/semantic), 404 (unknown resource), 409 (revision conflict),
429 (diagnostic busy) or 500 (internal, no stack traces/secrets).
Secret values are write-only: they are accepted by the diagnostics body
(one-shot, in memory) and ``PUT /api/models/providers/{id}/secret`` (stored
in the local secret store) and are never returned or logged.

The router lives in this module and is included by ``app.web``.
"""

import os
from typing import Any

from fastapi import APIRouter, Request
from fastapi.responses import JSONResponse
from starlette.concurrency import run_in_threadpool

from .agent.errors import AgentError
from .agent.service import (
    _normalize_model_reasoning,
    _normalize_model_role,
    legacy_summary_preview,
    legacy_vision_preview,
    models_catalog_payload,
    models_doctor_summary,
    models_resolve_payload,
    models_select_payload,
    models_test_payload,
    models_validate_payload,
)
from .config import load_settings
from .model_config.admin import AdminError, AdminService, parse_expected_revision
from .model_config.budget import BudgetError
from .model_config.schema import ROLES as _SCHEMA_ROLES
from .model_config.schema import SCHEMA_ID
from .model_config.store import build_catalog

router = APIRouter(prefix="/api/models", tags=["models"])

_LEGACY_ROLE_MAP = {"summary": "summary", "calibration": "calibration", "vision": "vision", "vision_ocr": "vision"}


def _json_error(status: int, code: str, message: str, details: Any = None) -> JSONResponse:
    error: dict[str, Any] = {"code": str(code), "message": str(message)}
    if details:
        error["details"] = details
    return JSONResponse(status_code=status, content={"ok": False, "error": error})


def _admin_error_response(exc: AdminError) -> JSONResponse:
    return _json_error(int(getattr(exc, "status", 400) or 400), exc.code, exc.message, exc.to_dict().get("details"))


def _agent_error_response(exc: AgentError) -> JSONResponse:
    status = {3: 404, 4: 409}.get(exc.exit_code, 400)
    return _json_error(status, exc.code, exc.message, exc.details)


def _settings() -> Any:
    return load_settings()


def _admin(settings: Any) -> AdminService:
    catalog_path = getattr(settings, "models_config_path", None)
    if catalog_path is None:
        catalog_path = settings.repo_root / "configs" / "models" / "catalog.json"
    return AdminService(repo_root=getattr(settings, "repo_root", None), catalog_path=catalog_path, environ=os.environ)


async def _read_json_object(request: Request) -> dict[str, Any]:
    try:
        payload = await request.json()
    except Exception as exc:  # noqa: BLE001 - malformed JSON is a client error
        raise AdminError("invalid_request", "Request body must be valid JSON") from exc
    if not isinstance(payload, dict):
        raise AdminError("invalid_request", "Request body must be a JSON object")
    return payload


def _llm_max_chars(settings: Any, value: Any) -> int:
    if value is None:
        return int(getattr(settings, "llm_max_chars", 8000) or 8000)
    if isinstance(value, bool) or not isinstance(value, int) or value < 0:
        raise AdminError("invalid_request", "llm_max_chars must be an integer >= 0 (0 = auto)")
    return int(value)


def _catalog_with_legacy_preview(settings: Any, view: dict[str, Any], llm: int) -> dict[str, Any]:
    """Fill resolved legacy previews when the catalog file is absent."""
    if view.get("mode") != "legacy":
        return view
    resolved = dict(view.get("resolved") or {})
    resolved["summary"] = legacy_summary_preview(settings, "summary", llm)
    resolved["calibration"] = legacy_summary_preview(settings, "calibration", llm)
    resolved["vision"] = legacy_vision_preview(settings, llm)
    view["resolved"] = resolved
    return view


# --------------------------------------------------------------------------- catalog
@router.get("/catalog")
async def get_catalog(request: Request, provider: str | None = None, role: str | None = None) -> Any:
    try:
        settings = _settings()
        llm = _llm_max_chars(settings, request.query_params.get("llm_max_chars"))
        view = models_catalog_payload(settings, provider=provider, role=role, llm_max_chars=llm)
        view = _catalog_with_legacy_preview(settings, view, llm)
        return {"ok": True, **view}
    except AdminError as exc:
        return _admin_error_response(exc)
    except AgentError as exc:
        return _agent_error_response(exc)
    except BudgetError as exc:
        return _json_error(400, exc.code, str(exc), getattr(exc, "details", None))
    except Exception:  # noqa: BLE001
        return _json_error(500, "internal_error", "Internal error")


@router.put("/catalog")
async def put_catalog(request: Request) -> Any:
    try:
        settings = _settings()
        body = await _read_json_object(request)
        expected = parse_expected_revision(body, request.headers.get("if-match"))
        if "catalog" in body:
            document = body.get("catalog")
        else:
            document = {key: value for key, value in body.items() if key != "expected_revision"}
        if not isinstance(document, dict):
            raise AdminError("model_config_invalid", "Catalog document must be a JSON object", details={"issues": [{"code": "model_config_parse_error", "severity": "error", "path": "$", "message": "Catalog document must be a JSON object"}]})
        admin = _admin(settings)
        saved = admin.save(document, expected_revision=expected, strict=True)
        view = admin.catalog_view(llm_max_chars=int(getattr(settings, "llm_max_chars", 8000) or 8000))
        validation = view.get("validation") or {"ok": True, "errors": [], "warnings": []}
        return {
            "ok": True,
            "revision": saved.get("revision"),
            "validation": validation,
            "catalog": {"ok": True, **view},
        }
    except AdminError as exc:
        return _admin_error_response(exc)
    except AgentError as exc:
        return _agent_error_response(exc)
    except Exception:  # noqa: BLE001
        return _json_error(500, "internal_error", "Internal error")


@router.post("/catalog/validate")
async def validate_catalog(request: Request) -> Any:
    try:
        await _read_json_object(request)  # JSON syntax / object check first
        settings = _settings()
        body = await request.json()
        strict = bool(body.get("strict", False))
        document = body.get("catalog")
        if not isinstance(document, dict):
            raise AdminError("invalid_request", "catalog must be a JSON object")
        catalog, validation = _validate_document(document, strict)
        preview: dict[str, Any] = {"resolved": None}
        if catalog is not None and validation.ok:
            try:
                from .model_config.resolve import resolve_catalog

                resolved_roles = resolve_catalog(
                    catalog,
                    defaults=catalog.defaults,
                    llm_max_chars=int(getattr(settings, "llm_max_chars", 8000) or 8000),
                    repo_root=getattr(settings, "repo_root", None),
                )
                preview["resolved"] = {
                    role: (resolved.to_public_dict() if resolved.resolved else None) for role, resolved in resolved_roles.items()
                }
            except Exception:  # noqa: BLE001 - preview must never turn a validation response into a 500
                preview["resolved"] = None
        return {
            "ok": bool(validation.ok),
            "validation": validation.to_dict(),
            "preview": preview,
        }
    except AdminError as exc:
        return _admin_error_response(exc)
    except Exception:  # noqa: BLE001
        return _json_error(500, "internal_error", "Internal error")


def _validate_document(document: Any, strict: bool):
    from .model_config.validate import validate_document

    return validate_document(document, strict=strict)


@router.post("/catalog/migrate")
async def migrate_catalog(request: Request) -> Any:
    try:
        settings = _settings()
        body = await _read_json_object(request)
        dry_run = bool(body.get("dry_run", True))
        overwrite = bool(body.get("overwrite", False))
        profiles = body.get("profiles") if isinstance(body.get("profiles"), dict) else None
        admin = _admin(settings)
        result = admin.migrate(apply=not dry_run, overwrite=overwrite, include_document=True, profiles=profiles)
        document = result.get("document") or {}
        warnings: list[Any] = []
        for issue in (result.get("validation") or {}).get("warnings") or []:
            warnings.append(issue)
        for note in result.get("notes") or []:
            warnings.append({"code": "migration_note", "severity": "info", "path": "", "message": str(note)})
        catalog_payload: Any
        if dry_run:
            catalog_payload = document
            revision = document.get("revision")
        else:
            view = admin.catalog_view(llm_max_chars=int(getattr(settings, "llm_max_chars", 8000) or 8000))
            catalog_payload = {"ok": True, **view}
            revision = view.get("revision")
        return {
            "ok": True,
            "dry_run": dry_run,
            "written": bool(result.get("written")),
            "revision": revision,
            "backup_path": result.get("backup_path"),
            "warnings": warnings,
            "suggested_profiles": result.get("suggested_profiles") or [],
            "catalog": catalog_payload,
        }
    except AdminError as exc:
        return _admin_error_response(exc)
    except Exception:  # noqa: BLE001
        return _json_error(500, "internal_error", "Internal error")


# --------------------------------------------------------------------------- selection / resolved
@router.post("/selection")
async def set_selection(request: Request) -> Any:
    try:
        settings = _settings()
        body = await _read_json_object(request)
        role = body.get("role")
        if not isinstance(role, str):
            raise AdminError("invalid_request", "role is required")
        try:
            normalized_role = _normalize_model_role(role)
        except AgentError as exc:
            raise AdminError("invalid_request", exc.message) from exc
        if "selection" not in body:
            raise AdminError("invalid_request", "selection is required (object or null)")
        selection = body.get("selection")
        if selection is not None and not isinstance(selection, dict):
            raise AdminError("invalid_request", "selection must be an object or null")
        expected = parse_expected_revision(body, request.headers.get("if-match"))
        if selection is None:
            result = models_select_payload(settings, normalized_role, None, clear=True, expected_revision=expected)
        else:
            result = models_select_payload(
                settings,
                normalized_role,
                selection.get("model"),
                reasoning=selection.get("reasoning"),
                fallbacks=selection.get("fallbacks"),
                expected_revision=expected,
            )
        return {"ok": True, **result}
    except AdminError as exc:
        return _admin_error_response(exc)
    except AgentError as exc:
        return _agent_error_response(exc)
    except Exception:  # noqa: BLE001
        return _json_error(500, "internal_error", "Internal error")


@router.get("/resolved/{role}")
async def get_resolved(role: str, request: Request) -> Any:
    try:
        settings = _settings()
        try:
            normalized_role = _normalize_model_role(role)
        except AgentError as exc:
            raise AdminError("invalid_request", exc.message) from exc
        llm = _llm_max_chars(settings, request.query_params.get("llm_max_chars"))
        view = _catalog_with_legacy_preview(settings, _admin(settings).catalog_view(llm_max_chars=llm), llm)
        resolved = (view.get("resolved") or {}).get(normalized_role)
        if not isinstance(resolved, dict) or not resolved.get("resolved"):
            details = {"role": normalized_role}
            if isinstance(resolved, dict) and resolved.get("selection_errors"):
                details["selection_errors"] = resolved["selection_errors"]
            return _json_error(404, "no_model_selected", f"No usable model is selected for role '{normalized_role}'", details)
        payload = dict(resolved)
        payload["role"] = normalized_role
        capabilities = dict(resolved.get("capabilities") or {})
        if normalized_role != "vision":
            # W1 capabilities keep configured context/output/modalities; add available reasoning levels from the catalog model.
            ref = resolved.get("model_ref")
            for provider in view.get("providers") or []:
                for model in provider.get("models") or []:
                    if model.get("model_ref") == ref:
                        capabilities["available_levels"] = list((model.get("reasoning") or {}).get("available_levels") or ["off"])
        else:
            ref = resolved.get("model_ref")
            for provider in view.get("providers") or []:
                for model in provider.get("models") or []:
                    if model.get("model_ref") == ref:
                        capabilities["available_levels"] = list((model.get("reasoning") or {}).get("available_levels") or ["off"])
        payload["capabilities"] = capabilities
        payload.setdefault("warnings", [])
        return {"ok": True, **payload}
    except AdminError as exc:
        return _admin_error_response(exc)
    except AgentError as exc:
        return _agent_error_response(exc)
    except Exception:  # noqa: BLE001
        return _json_error(500, "internal_error", "Internal error")


# --------------------------------------------------------------------------- diagnostics
@router.post("/diagnostics")
@router.post("/test")
async def diagnose(request: Request) -> Any:
    try:
        settings = _settings()
        body = await _read_json_object(request)
        purpose = body.get("purpose") or body.get("role") or "summary"
        if not isinstance(purpose, str) or purpose.strip().lower() not in {"summary", "vision", "vision_ocr", "calibration"}:
            raise AdminError("invalid_request", "purpose must be 'summary' or 'vision'")
        api_key = body.get("api_key")
        if api_key is not None and not isinstance(api_key, str):
            raise AdminError("invalid_request", "api_key must be a string or null")
        timeout_value = body.get("timeout_seconds")
        if timeout_value is not None:
            import math as _math

            if isinstance(timeout_value, bool) or not isinstance(timeout_value, (int, float)) or not _math.isfinite(float(timeout_value)) or not (1 <= float(timeout_value) <= 120):
                raise AdminError("invalid_request", "timeout_seconds must be a number between 1 and 120", details={"issues": [{"code": "invalid_value", "severity": "error", "path": "timeout_seconds", "message": "timeout_seconds must be between 1 and 120"}]})
        try:
            # The gateway uses synchronous requests (up to timeout_seconds=120). Run it in the
            # threadpool so the event loop stays responsive and a concurrent diagnostic reaches
            # the non-blocking _DIAGNOSTIC_LOCK immediately (429 diagnostic_busy, one upstream call).
            result = await run_in_threadpool(
                models_test_payload,
                settings,
                purpose,
                model_ref=body.get("model_ref"),
                reasoning=body.get("reasoning"),
                timeout_seconds=body.get("timeout_seconds"),
                api_key=api_key,
            )
        except AgentError as exc:
            raise AdminError("invalid_request", exc.message, details=exc.details) from exc
        except BudgetError as exc:
            raise AdminError(exc.code, str(exc), details=getattr(exc, "details", None)) from exc
        error = result.get("error") if isinstance(result, dict) else None
        if result.get("ok") is False and isinstance(error, dict) and error.get("code") == "diagnostic_busy":
            return JSONResponse(status_code=429, content={"ok": False, "error": error})
        # Provider/model failures are HTTP 200 with ok:false (client displays them as diagnostics).
        return result
    except AdminError as exc:
        return _admin_error_response(exc)
    except Exception:  # noqa: BLE001
        return _json_error(500, "internal_error", "Internal error")


# --------------------------------------------------------------------------- credentials (status / write-only secret store)
@router.get("/providers/{provider_id}/credential-status")
async def get_credential_status(provider_id: str) -> Any:
    try:
        settings = _settings()
        result = _admin(settings).credential_status(provider_id)
        providers = result.get("providers") or []
        if not providers:
            return _json_error(404, "unknown_provider", f"Unknown provider: {provider_id}")
        entry = dict(providers[0])
        entry.pop("provider_id", None)
        return {"ok": True, "provider_id": provider_id, **entry}
    except AdminError as exc:
        return _admin_error_response(exc)
    except Exception:  # noqa: BLE001
        return _json_error(500, "internal_error", "Internal error")


@router.put("/providers/{provider_id}/secret")
async def put_provider_secret(provider_id: str, request: Request) -> Any:
    try:
        settings = _settings()
        body = await _read_json_object(request)
        api_key = body.get("api_key")
        if not isinstance(api_key, str) or not api_key.strip():
            raise AdminError("invalid_request", "api_key must be a non-empty string")
        try:
            status = _admin(settings).store_credential(provider_id, api_key)
        except AdminError as exc:
            raise exc
        return {
            "ok": True,
            "provider_id": provider_id,
            "configured": bool(status.get("configured")),
            "source": status.get("source"),
            "env_name": status.get("env_name"),
            "dsh_ref": status.get("dsh_ref"),
            "secret_store_entry": bool(status.get("secret_store_entry")),
        }
    except AdminError as exc:
        return _admin_error_response(exc)
    except Exception:  # noqa: BLE001
        return _json_error(500, "internal_error", "Internal error")


@router.delete("/providers/{provider_id}/secret")
async def delete_provider_secret(provider_id: str) -> Any:
    try:
        settings = _settings()
        result = _admin(settings).delete_credential(provider_id)
        credential = dict(result.get("credential") or {})
        credential.pop("provider_id", None)
        return {"ok": True, "provider_id": provider_id, "removed": bool(result.get("removed")), **credential}
    except AdminError as exc:
        return _admin_error_response(exc)
    except Exception:  # noqa: BLE001
        return _json_error(500, "internal_error", "Internal error")


# --------------------------------------------------------------------------- misc read-only summary (used by bootstrap)
def models_summary_for_bootstrap(settings: Any) -> dict[str, Any]:
    """Secret-free ``models_summary`` for GET /api/bootstrap (additive)."""
    try:
        summary = models_doctor_summary(settings)
        return {
            "selected": summary.get("selected"),
            "validation_ok": bool((summary.get("catalog") or {}).get("validation_ok")),
            "validation": None,
            "summary": summary,
        }
    except Exception:  # noqa: BLE001
        return {"selected": None, "validation_ok": False, "summary": None}
