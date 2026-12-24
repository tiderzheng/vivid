from __future__ import annotations

from typing import Any

from ...adapters.anthropic import (
    ANTHROPIC_MESSAGES_PROTOCOL,
    anthropic_messages_url,
    normalize_protocol,
    try_normalize_protocol,
)
from ...model_config.budget import DEFAULT_OCR_PROMPT
from ...model_config.resolve import resolve_selection
from ...model_config.schema import Selection
from ...model_config.store import load_catalog
from ...services.api_key_resolver import resolve_api_key_detailed
from ...utils.openai_compat import chat_completions_url
from .models import VisionConfigurationError, VisionRequestConfig
from .store import VisionPromptItem, VisionApiConfig, load_vision_store
from ...models.runtime import RuntimeOptions


def _build_legacy_config(
    options: RuntimeOptions,
    selected_config: VisionApiConfig | None,
    selected_prompt: VisionPromptItem | None,
) -> VisionRequestConfig:
    """Baseline legacy resolution (kept unchanged for no-catalog/override paths)."""
    api_key = options.vision_api_key
    if not api_key and selected_config and selected_config.api_key_env:
        # Environment first; only CNKI_API_KEY falls back to read-only DSH credentials.
        api_key = resolve_api_key_detailed(selected_config.api_key_env).value

    protocol = try_normalize_protocol(
        options.vision_protocol or (selected_config.protocol if selected_config else None)
    )
    reasoning = options.vision_reasoning or (selected_config.reasoning if selected_config else None)

    return VisionRequestConfig(
        api_config_id=options.vision_api_config_id or (selected_config.id if selected_config else None),
        api_base=options.vision_api_base or (selected_config.api_base if selected_config else None),
        api_path=options.vision_api_path or (selected_config.api_path if selected_config else None),
        api_key=api_key,
        api_key_env=(selected_config.api_key_env if selected_config else None),
        model=options.vision_model or (selected_config.model if selected_config else None),
        timeout=options.vision_timeout or (selected_config.timeout if selected_config else None),
        prompt=options.vision_prompt or (selected_prompt.content if selected_prompt else None) or (selected_config.prompt if selected_config else None),
        system_prompt=options.vision_system_prompt or (selected_config.system_prompt if selected_config else None),
        protocol=protocol,
        reasoning=reasoning,
        sample_ms=options.vision_sample_ms,
        min_duration_ms=options.vision_min_duration_ms,
    )


def _compose_url(protocol: str, base: str | None, path: str | None) -> str:
    base_text = str(base or "").strip()
    path_text = str(path or "").strip()
    if protocol == ANTHROPIC_MESSAGES_PROTOCOL:
        if path_text.startswith("http://") or path_text.startswith("https://"):
            return anthropic_messages_url(path_text)
        if path_text:
            if not base_text:
                return anthropic_messages_url(path_text)
            return anthropic_messages_url(base_text.rstrip("/") + "/" + path_text.lstrip("/"))
        return anthropic_messages_url(base_text)
    if path_text.startswith("http://") or path_text.startswith("https://"):
        return path_text
    if path_text:
        if not base_text:
            return path_text
        return chat_completions_url(base_text.rstrip("/") + "/" + path_text.lstrip("/"))
    return chat_completions_url(base_text)


def _normalize_endpoint_text(value: str | None) -> str:
    return str(value or "").strip().rstrip("/")


def _legacy_override_conflicts(options: RuntimeOptions, candidate: Any) -> bool:
    """Whether explicit legacy vision overrides disagree with the catalog model."""
    protocol = str(getattr(candidate, "api", "") or "")
    base_url = str(getattr(candidate, "base_url", "") or "")
    model_id = str(getattr(candidate, "model_id", "") or "")
    api_path = getattr(candidate, "api_path", None)

    override_base = getattr(options, "vision_api_base", None)
    if override_base:
        if _normalize_endpoint_text(override_base) != _normalize_endpoint_text(base_url):
            return True

    override_model = getattr(options, "vision_model", None)
    if override_model and str(override_model).strip() != model_id:
        return True

    override_protocol = getattr(options, "vision_protocol", None)
    if override_protocol:
        try:
            override_canonical = normalize_protocol(str(override_protocol))
        except ValueError:
            return True
        if override_canonical != protocol:
            return True

    override_path = getattr(options, "vision_api_path", None)
    if override_path:
        candidate_url = _compose_url(protocol, base_url, api_path)
        override_url = _compose_url(protocol, override_base or base_url, override_path)
        if override_url != candidate_url:
            return True
    return False


def _legacy_warning_codes(loaded: Any) -> list[str]:
    codes: list[str] = []
    for issue in getattr(loaded, "issues", None) or []:
        if getattr(issue, "severity", None) in {"warning", "info"}:
            code = getattr(issue, "code", None)
            if code and code not in codes:
                codes.append(str(code))
    return codes


def _selection_error(selection_model: str, errors: list[dict[str, Any]]) -> VisionConfigurationError:
    cleaned = [error for error in errors if isinstance(error, dict)] or [
        {"code": "selection_invalid", "message": f"Vision model selection failed for {selection_model}"}
    ]
    first = cleaned[0]
    code = str(first.get("code") or "configuration_error")
    messages = [str(error.get("message") or error) for error in cleaned]
    message = f"Vision OCR model '{selection_model}' is not usable [{code}]: " + "; ".join(messages)
    details: dict[str, Any] = {"errors": cleaned, "model_ref": selection_model}
    for key, value in first.items():
        if key not in {"code", "message", "details"} and key not in details:
            details[key] = value
    first_details = first.get("details")
    if isinstance(first_details, dict):
        details.update(first_details)
    return VisionConfigurationError(message, code=code, details=details)


def build_vision_request_config(options: RuntimeOptions) -> VisionRequestConfig:
    store = load_vision_store(options.vision_api_configs_path, options.vision_prompts_path)
    selected_config = store.get_api_config(options.vision_api_config_id)
    selected_prompt = store.get_prompt(options.vision_prompt_id)
    legacy = _build_legacy_config(options, selected_config, selected_prompt)

    # External Eyes OCR is not catalog-driven.
    if str(getattr(options, "vision_backend", "auto") or "auto") == "eyes_api":
        return legacy

    models_path = getattr(options, "models_config_path", None)
    if models_path is None:
        return legacy

    loaded = load_catalog(models_path)
    if loaded.mode == "error":
        issues = list(getattr(loaded, "issues", None) or [])
        errors = [issue for issue in issues if getattr(issue, "severity", "error") == "error"] or issues
        code = str(getattr(errors[0], "code", "model_config_parse_error")) if errors else "model_config_parse_error"
        detail = "; ".join(
            f"{getattr(issue, 'code', 'error')}: {getattr(issue, 'message', '')}" for issue in errors
        ) or "invalid models catalog"
        raise VisionConfigurationError(
            f"Invalid models catalog at {loaded.path}: {detail}",
            code=code,
            details={
                "path": loaded.path,
                "issues": [issue.to_dict() for issue in issues if hasattr(issue, "to_dict")],
            },
        )

    if loaded.mode != "catalog" or loaded.catalog is None:
        model_ref = getattr(options, "vision_model_ref", None)
        if model_ref:
            raise VisionConfigurationError(
                f"vision_model_ref '{model_ref}' requires a readable models catalog "
                f"(models_config_path={models_path}).",
                code="catalog_not_configured",
                details={"model_ref": model_ref, "models_config_path": str(models_path)},
            )
        warnings = _legacy_warning_codes(loaded)
        if warnings:
            legacy.warnings = warnings
        return legacy

    catalog = loaded.catalog
    selected_vision = (catalog.selected or {}).get("vision")
    explicit_ref = getattr(options, "vision_model_ref", None)
    reasoning_override = getattr(options, "vision_reasoning", None)

    if explicit_ref:
        selection = Selection(model=str(explicit_ref), reasoning=reasoning_override)
        selection_source = "explicit"
    elif selected_vision is not None:
        model_name = selected_vision.model
        reasoning = reasoning_override if reasoning_override is not None else selected_vision.reasoning
        selection = Selection(model=model_name, reasoning=reasoning)
        selection_source = "catalog.selection"
    else:
        return legacy

    actual_prompt = legacy.prompt or DEFAULT_OCR_PROMPT
    actual_system = legacy.system_prompt or ""
    role = resolve_selection(
        catalog,
        "vision_ocr",
        selection=selection,
        selection_source=selection_source,
        defaults=getattr(catalog, "defaults", None),
        llm_max_chars=options.llm_max_chars,
        repo_root=None,
        explicit_key=getattr(options, "vision_api_key", None),
        environ=None,
        system_prompt=actual_system,
        prompt_template=actual_prompt,
        vision_timeout=legacy.timeout,
    )
    candidate = role.candidate
    if selection_source == "catalog.selection" and candidate is not None and _legacy_override_conflicts(options, candidate):
        legacy.warnings = list(
            dict.fromkeys([*legacy.warnings, "legacy_override_shadowed_catalog_selection"])
        )
        return legacy

    budget = role.budget if role.budget is not None else getattr(candidate, "budget", None)
    if not role.ok or candidate is None or budget is None:
        errors = list(role.selection_errors or [])
        if not errors and candidate is not None:
            errors = list(getattr(candidate, "errors", None) or [])
        raise _selection_error(selection.model, errors)

    warnings: list[str] = []
    for warning in [*(role.warnings or []), *(getattr(candidate, "warnings", None) or [])]:
        text = str(warning)
        if text and text not in warnings:
            warnings.append(text)

    credential = getattr(candidate, "credential", None)
    api_key = getattr(credential, "value", None) if credential is not None else None
    if not api_key:
        explicit_key = getattr(options, "vision_api_key", None)
        if explicit_key:
            api_key = explicit_key
    protocol = str(getattr(candidate, "api", "") or getattr(candidate, "protocol", "") or "")
    model_id = str(getattr(candidate, "model_id", "") or getattr(candidate, "wire_model", "") or "")
    budget_timeout = getattr(budget, "request_timeout_seconds", None)
    budget_max_tokens = getattr(budget, "request_max_tokens", None)
    return VisionRequestConfig(
        api_config_id=legacy.api_config_id,
        api_base=str(getattr(candidate, "base_url", "") or ""),
        api_path=getattr(candidate, "api_path", None),
        api_key=api_key,
        api_key_env=getattr(candidate, "api_key_env", None),
        model=model_id or None,
        timeout=legacy.timeout,
        prompt=legacy.prompt,
        system_prompt=legacy.system_prompt,
        protocol=protocol,
        reasoning=str(getattr(candidate, "reasoning_level", "off") or "off"),
        sample_ms=legacy.sample_ms,
        min_duration_ms=legacy.min_duration_ms,
        roi_enabled=legacy.roi_enabled,
        roi_box=legacy.roi_box,
        use_gateway=True,
        resolved_model=candidate,
        budget_plan=budget,
        frame_timeout_seconds=budget_timeout,
        request_max_tokens=budget_max_tokens,
        warnings=warnings,
        _legacy_config=legacy,
    )
