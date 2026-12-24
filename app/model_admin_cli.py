from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path
from typing import Any, Sequence

from .model_config.admin import AdminError, AdminService, load_document_argument

"""Vivid model configuration admin CLI (``python -m app.model_admin_cli``).

Offline-only operations over a ``vivid-model-config/2`` catalog: view,
validate, save, select, resolve, budget preview, credential status and
legacy migration (dry-run by default). Output is a single JSON envelope:
``{"ok": true, ...}`` on success, ``{"ok": false, "error": {...}}`` on failure.
Secret values are never printed or returned.
"""

EXIT_OK = 0
EXIT_INTERNAL = 1
EXIT_INVALID = 2
EXIT_CONFLICT = 3
EXIT_NOT_FOUND = 4

STATUS_TO_EXIT = {400: EXIT_INVALID, 409: EXIT_CONFLICT, 404: EXIT_NOT_FOUND}


class _Parser(argparse.ArgumentParser):
    def error(self, message: str) -> None:  # type: ignore[override]
        raise AdminError("invalid_request", f"CLI usage error: {message}", status=400)


def build_parser() -> argparse.ArgumentParser:
    common = argparse.ArgumentParser(add_help=False)
    common.add_argument("--repo-root", default=None, help="Project root (defaults to the current checkout).")
    common.add_argument("--catalog", "--catalog-path", dest="catalog_path", default=None, help="Catalog file path.")
    common.add_argument("--compact", action="store_true", help="Print compact single-line JSON.")

    parser = _Parser(prog="python -m app.model_admin_cli", description="Vivid model catalog administration (offline).")
    sub = parser.add_subparsers(dest="command", required=True, parser_class=_Parser)

    # view / catalog
    view = sub.add_parser("view", aliases=["catalog", "list"], parents=[common], help="Show catalog, resolved roles and validation.")
    view.add_argument("--llm-max-chars", type=int, default=8000)

    # validate
    val = sub.add_parser("validate", parents=[common], help="Validate the catalog (or a JSON document).")
    val.add_argument("--strict", action="store_true")
    val.add_argument("--document", default=None, help="Validate this JSON file (or '-' for stdin) instead of the catalog.")
    val.add_argument("--path", default=None, help="Validate a JSON file path instead of the catalog.")

    # migrate
    mig = sub.add_parser("migrate", parents=[common], help="Generate a catalog from legacy configs (dry-run unless --apply).")
    mig.add_argument("--apply", action="store_true", help="Write the generated catalog (atomically).")
    mig.add_argument("--dry-run", action="store_true", help="Explicitly do not write anything (default).")
    mig.add_argument("--overwrite", "--force", dest="overwrite", action="store_true", help="Replace an existing catalog (backs it up first).")
    mig.add_argument("--profiles", default=None, help="Optional operator capability profile table (JSON file) for unprofiled models.")
    mig.add_argument("--summary-providers", default=None)
    mig.add_argument("--vision-configs", default=None)
    mig.add_argument("--preferences", default=None)
    mig.add_argument("--output", default=None, help="Alternative catalog target for this migration run.")
    mig.add_argument("--include-document", action="store_true", help="Include the full generated document in the output.")

    # save
    save = sub.add_parser("save", parents=[common], help="Validate and atomically save a catalog JSON document.")
    save.add_argument("--document", default="-", help="JSON file path, '-' for stdin, or inline JSON.")
    save.add_argument("--expected-revision", type=int, default=None)
    save.add_argument("--strict", action="store_true")
    save.add_argument("--if-match", default=None, help="Expected revision header style value.")

    # select
    sel = sub.add_parser("select", parents=[common], help="Select a model for summary, calibration or vision.")
    sel.add_argument("role", choices=["summary", "calibration", "vision"])
    sel.add_argument("model", nargs="?", default=None, help="Model ref '<provider>/<model>' or 'none' to clear.")
    sel.add_argument("--reasoning", default=None)
    sel.add_argument("--fallback", action="append", default=None, help="Fallback '<provider>/<model>[:level]' (repeatable).")
    sel.add_argument("--clear", action="store_true", help="Set the role selection to null.")
    sel.add_argument("--expected-revision", type=int, default=None)
    sel.add_argument("--if-match", default=None)

    # resolve
    res = sub.add_parser("resolve", parents=[common], help="Resolve one role (or all) to model, wire, credential status and budget.")
    res.add_argument("role", nargs="?", default=None, choices=["summary", "calibration", "vision"])
    res.add_argument("--model", default=None, help="Explicit model ref (overrides selection).")
    res.add_argument("--reasoning", default=None)
    res.add_argument("--llm-max-chars", type=int, default=8000)
    res.add_argument("--system-prompt", default=None)
    res.add_argument("--prompt-template", default=None)
    res.add_argument("--vision-timeout", type=float, default=None)

    # budget
    bud = sub.add_parser("budget", parents=[common], help="Preview the BudgetPlan for a role/model.")
    bud.add_argument("role", choices=["summary", "calibration", "vision", "vision_ocr"])
    bud.add_argument("--model", default=None)
    bud.add_argument("--reasoning", default=None)
    bud.add_argument("--llm-max-chars", type=int, default=None)
    bud.add_argument("--system-prompt", default=None)
    bud.add_argument("--prompt-template", default=None)
    bud.add_argument("--vision-timeout", type=float, default=None)

    # credentials (status only; values never printed)
    cred = sub.add_parser("credential-status", aliases=["credentials"], parents=[common], help="Show secret-free credential status.")
    cred.add_argument("provider", nargs="?", default=None)

    cstore = sub.add_parser("credential-store", parents=[common], help="Store one provider API key in the local secret store (read from stdin).")
    cstore.add_argument("--provider", required=True)
    cstore.add_argument("--stdin", action="store_true", help="Read the key from stdin (required; avoids shell history).")

    cdel = sub.add_parser("credential-delete", parents=[common], help="Delete one provider key from the local secret store.")
    cdel.add_argument("--provider", required=True)

    return parser


def _service(args: argparse.Namespace) -> AdminService:
    return AdminService(
        repo_root=getattr(args, "repo_root", None),
        catalog_path=getattr(args, "catalog_path", None),
    )


def _llm_max_chars(args: argparse.Namespace, *, default: int = 8000) -> int:
    value = getattr(args, "llm_max_chars", None)
    if value is not None:
        return int(value)
    raw = (os.environ.get("VIVID_LLM_MAX_CHARS") or "").strip()
    if raw:
        try:
            return int(raw)
        except ValueError:
            raise AdminError("invalid_request", "VIVID_LLM_MAX_CHARS must be an integer >= 0 (0 = auto)")
    return default


def _parse_fallbacks(values: list[str] | None) -> list[dict[str, Any]] | None:
    if not values:
        return None
    fallbacks: list[dict[str, Any]] = []
    for raw in values:
        if ":" in raw:
            model, reasoning = raw.rsplit(":", 1)
            fallbacks.append({"model": model, "reasoning": reasoning})
        else:
            fallbacks.append({"model": raw})
    return fallbacks


def dispatch(args: argparse.Namespace) -> dict[str, Any]:
    service = _service(args)
    command = args.command
    if command in {"view", "catalog", "list"}:
        return service.catalog_view(llm_max_chars=_llm_max_chars(args))
    if command == "validate":
        if args.document is not None:
            document = load_document_argument(args.document)
            return service.validate(strict=args.strict, document=document)
        return service.validate(strict=args.strict, path=args.path)
    if command == "migrate":
        if args.apply and args.dry_run:
            raise AdminError("invalid_request", "--apply and --dry-run are mutually exclusive")
        if args.output is not None or args.summary_providers or args.vision_configs or args.preferences or args.profiles:
            from .model_config.migrate import migrate_legacy

            profiles_doc = None
            if args.profiles:
                try:
                    profiles_doc = json.loads(Path(args.profiles).read_text(encoding="utf-8"))
                except (OSError, ValueError) as exc:
                    raise AdminError("invalid_request", f"--profiles file could not be read as JSON: {exc}") from exc
                if not isinstance(profiles_doc, dict):
                    raise AdminError("invalid_request", "--profiles must contain a JSON object")
            try:
                result = migrate_legacy(
                    args.repo_root,
                    apply=bool(args.apply),
                    overwrite=bool(args.overwrite),
                    summary_providers_path=args.summary_providers,
                    vision_configs_path=args.vision_configs,
                    preferences_path=args.preferences,
                    target_path=args.output or args.catalog_path,
                    profiles=profiles_doc,
                )
            except Exception as exc:
                code = getattr(exc, "code", "migration_failed")
                status = 409 if code == "catalog_exists" else 400
                raise AdminError(code, str(exc), status=status) from exc
            if not result.validation_ok:
                raise AdminError("model_config_invalid", "Generated catalog failed validation", details={"issues": result.validation_errors})
            payload = result.summary_dict()
            payload["target_path"] = args.output or args.catalog_path or payload["target_path"]
            if args.include_document:
                payload["document"] = result.document
            return payload
        profiles_doc_default = None
        if getattr(args, "profiles", None):
            try:
                profiles_doc_default = json.loads(Path(args.profiles).read_text(encoding="utf-8"))
            except (OSError, ValueError) as exc:
                raise AdminError("invalid_request", f"--profiles file could not be read as JSON: {exc}") from exc
            if not isinstance(profiles_doc_default, dict):
                raise AdminError("invalid_request", "--profiles must contain a JSON object")
        return service.migrate(
            apply=bool(args.apply),
            overwrite=bool(args.overwrite),
            include_document=bool(args.include_document),
            profiles=profiles_doc_default,
        )
    if command == "save":
        document = load_document_argument(args.document)
        expected = args.expected_revision
        if args.if_match is not None:
            from .model_config.admin import parse_expected_revision

            header_value = parse_expected_revision({"expected_revision": expected} if expected is not None else None, args.if_match)
            expected = header_value
        result = service.save(document, expected_revision=expected, strict=args.strict)
        return result
    if command == "select":
        model = args.model
        if args.clear or model in {None, "none"}:
            if args.clear or model == "none":
                model = None
            else:
                raise AdminError("invalid_request", "Provide a model reference or --clear")
        expected = args.expected_revision
        if args.if_match is not None:
            from .model_config.admin import parse_expected_revision

            expected = parse_expected_revision({"expected_revision": expected} if expected is not None else None, args.if_match)
        return service.select(
            args.role,
            model,
            reasoning=args.reasoning,
            fallbacks=_parse_fallbacks(args.fallback),
            expected_revision=expected,
        )
    if command == "budget":
        from .model_config.budget import BudgetError

        try:
            return service.budget_preview(
                args.role,
                model=args.model,
                reasoning=args.reasoning,
                llm_max_chars=_llm_max_chars(args),
                system_prompt=args.system_prompt,
                prompt_template=args.prompt_template,
                vision_timeout=args.vision_timeout,
            )
        except BudgetError as exc:
            raise AdminError(exc.code, str(exc), status=400, details=getattr(exc, "details", None)) from exc
    if command == "resolve":
        return _resolve_command(service, args)
    if command in {"credential-status", "credentials"}:
        return service.credential_status(args.provider)
    if command == "credential-store":
        if not args.stdin:
            raise AdminError("invalid_request", "Pass --stdin and pipe the key on stdin; keys are never accepted as CLI arguments")
        secret = sys.stdin.read().strip()
        if not secret:
            raise AdminError("invalid_request", "No key was provided on stdin")
        return service.store_credential(args.provider, secret)
    if command == "credential-delete":
        return service.delete_credential(args.provider)
    raise AdminError("invalid_request", f"Unknown command: {command}")


def _resolve_command(service: AdminService, args: argparse.Namespace) -> dict[str, Any]:
    from .model_config.resolve import resolve_role
    from .model_config.schema import Selection

    loaded = service.load()
    if loaded.catalog is None:
        if loaded.mode == "error":
            raise AdminError("model_config_invalid", "Catalog file could not be loaded", details={"issues": [issue.to_dict() for issue in loaded.issues]})
        return {"schema": "vivid-model-config/2", "path": str(service.catalog_path), "exists": False, "mode": "legacy", "resolved": None, "warnings": [issue.to_dict() for issue in loaded.warnings]}
    catalog = loaded.catalog
    roles = [args.role] if args.role else ["summary", "calibration", "vision"]
    payload: dict[str, Any] = {
        "schema": "vivid-model-config/2",
        "path": str(service.catalog_path),
        "exists": True,
        "mode": "catalog",
        "revision": int(catalog.revision),
        "llm_max_chars": _llm_max_chars(args),
    }
    if args.role and args.model is not None:
        from .model_config.resolve import resolve_selection

        selection = Selection(model=args.model, reasoning=args.reasoning)
        resolved = resolve_selection(
            catalog,
            args.role,
            selection=selection,
            selection_source="explicit",
            defaults=catalog.defaults,
            llm_max_chars=_llm_max_chars(args),
            repo_root=service.repo_root,
            environ=service.environ,
            system_prompt=args.system_prompt,
            prompt_template=args.prompt_template,
            vision_timeout=args.vision_timeout,
        )
        payload["resolved"] = resolved.to_public_dict()
        return payload
    resolved_map = {}
    for role in roles:
        role_result = resolve_role(
            catalog,
            role,
            defaults=catalog.defaults,
            llm_max_chars=_llm_max_chars(args),
            repo_root=service.repo_root,
            environ=service.environ,
            system_prompt=args.system_prompt,
            prompt_template=args.prompt_template,
            vision_timeout=args.vision_timeout,
        )
        resolved_map[role] = role_result.to_public_dict() if role_result.resolved else {"mode": role_result.mode, "resolved": False, "selection_errors": role_result.selection_errors}
    payload["resolved"] = resolved_map
    return payload


def run(argv: Sequence[str] | None = None) -> tuple[int, dict[str, Any]]:
    parser = build_parser()
    try:
        args = parser.parse_args(list(argv) if argv is not None else None)
    except AdminError as exc:
        return STATUS_TO_EXIT.get(exc.status, EXIT_INVALID), {"ok": False, "error": exc.to_dict()}
    except SystemExit as exc:  # --help
        return int(exc.code or 0), {}
    try:
        data = dispatch(args)
    except AdminError as exc:
        return STATUS_TO_EXIT.get(exc.status, EXIT_INVALID), {"ok": False, "error": exc.to_dict()}
    except Exception as exc:  # noqa: BLE001 - never leak tracebacks or secrets
        return EXIT_INTERNAL, {"ok": False, "error": {"code": "internal_error", "message": f"{type(exc).__name__}: {exc}"}}
    if getattr(args, "command", None) == "validate" and isinstance(data, dict) and data.get("ok") is False:
        return EXIT_INVALID, {"ok": False, **data}
    return EXIT_OK, {"ok": True, **data}


def main(argv: Sequence[str] | None = None) -> int:
    code, payload = run(argv)
    if payload:
        compact = False
        try:
            argv_list = list(argv) if argv is not None else sys.argv[1:]
            compact = "--compact" in argv_list
        except Exception:  # pragma: no cover
            compact = False
        if compact:
            print(json.dumps(payload, ensure_ascii=False, separators=(",", ":")))
        else:
            print(json.dumps(payload, ensure_ascii=False, indent=2))
    return code


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
