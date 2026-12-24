from __future__ import annotations

import os

from ...adapters.anthropic import (
    ANTHROPIC_MESSAGES_PROTOCOL,
    OPENAI_CHAT_PROTOCOL,
    REASONING_HIGH,
    try_normalize_protocol,
)
from ...constants import DEFAULT_SILICONFLOW_BASE
from ...model_config.resolve import ResolvedCandidate, resolve_selection
from ...model_config.schema import Catalog, Selection
from ...model_config.store import load_catalog
from ...models.runtime import RuntimeOptions
from ...services.api_key_resolver import resolve_api_key_detailed
from .models import (
    DEFAULT_SUMMARY_SYSTEM_PROMPT,
    DEFAULT_SUMMARY_USER_PROMPT,
    SummaryPromptConfig,
    SummaryModelResolutionError,
    SummaryProviderItem,
    SummaryProviderConfig,
)
from .store import load_summary_provider_store, load_summary_store

DEFAULT_CALIBRATION_CN_SYSTEM_PROMPT = (
    "You are a transcript editor. Take a raw video transcript and produce a "
    "polished, well-formatted Chinese article.\n\n"
    "- Clean up speech artifacts (stuttering, filler words, repetitions)\n"
    "- Add proper punctuation throughout\n"
    "- Organize into logical paragraphs with blank lines between them\n"
    "- Preserve all substantive content, facts, and opinions — do not summarize or omit details\n"
    "- Make it read naturally as a well-written article\n\n"
    "Output only the polished Chinese article. Do NOT use Markdown code blocks. Do NOT add any commentary."
)

DEFAULT_CALIBRATION_CN_USER_PROMPT = (
    "请根据下面的原始逐字稿，生成中文校准版：\n\n"
    "清理所有口语化表达、补全标点符号、组织合理的段落分隔，"
    "形成一篇流畅易读的文章。保留全部实质内容，不要做摘要或删减。\n\n"
    "只输出校准后的文章内容，不要加任何说明。\n\n"
    "Transcript:\n{transcript}"
)

DEFAULT_CALIBRATION_EN_SYSTEM_PROMPT = (
    "You are a translator and editor. Take a Chinese video transcript and produce "
    "a polished, well-formatted English article.\n\n"
    "- Translate the content into natural, fluent English prose\n"
    "- Clean up any speech artifacts\n"
    "- Use proper punctuation and logical paragraph breaks\n"
    "- Preserve all substantive content, facts, and opinions — do not summarize or omit details\n\n"
    "Output only the polished English article. Do NOT use Markdown code blocks. Do NOT add any commentary."
)

DEFAULT_CALIBRATION_EN_USER_PROMPT = (
    "Please translate and polish the following Chinese transcript into a natural, "
    "fluent English article.\n\n"
    "Apply proper punctuation, paragraph breaks, and remove speech artifacts. "
    "Preserve all substantive content — do not summarize or omit details.\n\n"
    "Output only the polished English article, nothing else.\n\n"
    "Transcript:\n{transcript}"
)


def build_summary_prompt_config(options: RuntimeOptions) -> SummaryPromptConfig:
    store = load_summary_store(options.summary_prompts_path)
    selected_prompt = store.get_prompt(options.summary_prompt_id)
    return SummaryPromptConfig(
        prompt_id=options.summary_prompt_id or (selected_prompt.id if selected_prompt else None),
        system_prompt=(
            options.summary_system_prompt
            or (selected_prompt.system_prompt if selected_prompt else None)
            or DEFAULT_SUMMARY_SYSTEM_PROMPT
        ),
        user_prompt_template=(
            options.summary_user_prompt
            or (selected_prompt.user_prompt_template if selected_prompt else None)
            or DEFAULT_SUMMARY_USER_PROMPT
        ),
    )


def _normalize_summary_role(role: str) -> str:
    normalized = str(role or "summary").strip().lower()
    if normalized in {"summary", "summarize"}:
        return "summary"
    if normalized in {"calibration", "calibrate"}:
        return "calibration"
    raise ValueError(f"Unsupported summary role: {role!r} (expected 'summary' or 'calibration')")


def _role_ref_and_reasoning(options: RuntimeOptions, role: str) -> tuple[str | None, str | None]:
    summary_ref = getattr(options, "summary_model_ref", None) or None
    summary_reasoning = getattr(options, "summary_reasoning", None) or None
    if role == "summary":
        return summary_ref, summary_reasoning
    calibration_ref = getattr(options, "calibration_model_ref", None) or None
    calibration_reasoning = getattr(options, "calibration_reasoning", None) or None
    if calibration_ref:
        return calibration_ref, calibration_reasoning
    # Calibration inherits the summary model reference (and its reasoning override)
    # unless it explicitly declares its own reference/reasoning.
    return summary_ref, (calibration_reasoning or summary_reasoning)


def _load_catalog_for_summary(options: RuntimeOptions):
    path = getattr(options, "models_config_path", None)
    if not path:
        return None
    result = load_catalog(path)
    if result.mode == "error":
        errors = [
            {"code": getattr(issue, "code", "model_config_error"), "message": getattr(issue, "message", "")}
            for issue in result.issues
            if getattr(issue, "severity", "error") == "error"
        ]
        code = errors[0]["code"] if errors else "model_config_error"
        raise SummaryModelResolutionError(
            f"Models catalog could not be loaded ({code}): "
            + "; ".join(str(item.get("message") or item["code"]) for item in errors),
            code=code,
            details={"catalog_path": str(result.path), "errors": errors},
            errors=errors,
        )
    if result.mode == "legacy" or result.catalog is None:
        return None
    return result.catalog


def _catalog_selection_for(catalog: Catalog, role: str) -> tuple[Selection | None, str]:
    selected = catalog.selected or {}
    if role == "summary":
        return selected.get("summary"), "catalog.selection"
    own = selected.get("calibration")
    if own is not None:
        return own, "catalog.selection"
    return selected.get("summary"), "catalog.inherited_calibration"


def _resolve_catalog_selection(
    catalog: Catalog,
    role: str,
    selection: Selection,
    selection_source: str,
    options: RuntimeOptions,
    *,
    explicit_key: str | None,
    system_prompt: str | None,
    prompt_template: str | None,
) -> list[ResolvedCandidate]:
    resolved = resolve_selection(
        catalog,
        role,
        selection=selection,
        selection_source=selection_source,
        defaults=catalog.defaults,
        llm_max_chars=options.llm_max_chars,
        explicit_key=explicit_key,
        system_prompt=system_prompt,
        prompt_template=prompt_template,
    )
    if not resolved.ok:
        errors = list(resolved.selection_errors)
        if not errors and resolved.candidate is not None:
            errors = list(resolved.candidate.errors)
        code = str(errors[0].get("code")) if errors and isinstance(errors[0], dict) else "model_resolution_failed"
        detail = "; ".join(
            f"{item.get('code')}: {item.get('message')}" if isinstance(item, dict) else str(item)
            for item in errors
        ) or "model selection could not be resolved"
        raise SummaryModelResolutionError(
            f"Cannot resolve {role} model selection '{selection.model}': {detail}",
            code=code,
            details={
                "role": role,
                "model_ref": selection.model,
                "selection_source": selection_source,
                "errors": [dict(item) for item in errors if isinstance(item, dict)],
            },
            errors=[dict(item) for item in errors if isinstance(item, dict)],
        )
    return resolved.ordered_candidates()


def _normalize_base(url: str | None) -> str:
    return str(url or "").strip().rstrip("/")


def _match_declared_catalog_model(catalog: Catalog, override: SummaryProviderConfig):
    for provider in catalog.providers:
        for model in provider.models:
            if not getattr(model, "declared", False):
                continue
            if model.id != override.model:
                continue
            if _normalize_base(provider.base_url) == _normalize_base(override.base_url):
                return provider, model
            if override.provider_id and provider.id == override.provider_id:
                return provider, model
    return None


def _resolve_legacy_override_declared(
    options: RuntimeOptions,
    catalog: Catalog,
    role: str,
    reasoning_override: str | None,
    *,
    explicit_key: str | None,
    system_prompt: str | None,
    prompt_template: str | None,
) -> list[ResolvedCandidate]:
    """Priority 3: legacy explicit override matching a *declared* catalog model."""
    if not getattr(options, "summary_provider_override", False):
        return []
    if not (options.siliconflow_base_url or options.siliconflow_model):
        return []
    store = load_summary_provider_store(options.summary_providers_path)
    override = _build_summary_provider_override(options, store.get_providers())
    if override is None:
        return []
    matched = _match_declared_catalog_model(catalog, override)
    if matched is None:
        return []
    provider, model = matched
    ref = f"{provider.id}/{model.id}"
    effective_reasoning = (
        reasoning_override
        if reasoning_override is not None
        else (override.reasoning or "off")
    )
    selection = Selection(model=ref, reasoning=effective_reasoning)
    return _resolve_catalog_selection(
        catalog,
        role,
        selection,
        "legacy.override.matched_catalog",
        options,
        explicit_key=override.api_key or explicit_key,
        system_prompt=system_prompt,
        prompt_template=prompt_template,
    )


def resolve_summary_models(
    options: RuntimeOptions,
    *,
    role: str = "summary",
    system_prompt: str | None = None,
    prompt_template: str | None = None,
) -> list[ResolvedCandidate]:
    """Resolve summary/calibration models to ``ResolvedModel`` + ``BudgetPlan`` candidates.

    Returns catalog-resolved ``ResolvedCandidate`` objects (main first, fallbacks after),
    each carrying its own ``BudgetPlan``.  An empty list means "no catalog selection /
    unmatched legacy override" and callers must use the legacy provider path unchanged.

    Raises ``SummaryModelResolutionError`` (never silently falls back to legacy) for
    runtime model refs, invalid catalog selections, hard catalog load errors and declared
    models missing capability / reasoning level / context budget.
    """
    normalized_role = _normalize_summary_role(role)
    explicit_ref, reasoning_override = _role_ref_and_reasoning(options, normalized_role)
    explicit_key = getattr(options, "siliconflow_api_key", None) or None
    catalog = _load_catalog_for_summary(options)

    if explicit_ref:
        if catalog is None:
            raise SummaryModelResolutionError(
                f"Cannot resolve {normalized_role} model_ref '{explicit_ref}': "
                "no models catalog is configured (set VIVID_MODELS_CONFIG_FILE or models_config_path).",
                code="model_config_not_configured",
                details={"role": normalized_role, "model_ref": explicit_ref},
            )
        selection = Selection(model=explicit_ref, reasoning=reasoning_override)
        return _resolve_catalog_selection(
            catalog,
            normalized_role,
            selection,
            "runtime.model_ref",
            options,
            explicit_key=explicit_key,
            system_prompt=system_prompt,
            prompt_template=prompt_template,
        )

    if catalog is not None:
        selected, selection_source = _catalog_selection_for(catalog, normalized_role)
        if selected is not None:
            if normalized_role == "calibration" and selection_source == "catalog.selection":
                # Explicit selected.calibration uses calibration_reasoning only; summary_reasoning
                # applies to inherited calibration selections.
                role_reasoning_override = getattr(options, "calibration_reasoning", None) or None
            else:
                role_reasoning_override = reasoning_override
            effective_reasoning = (
                role_reasoning_override if role_reasoning_override is not None else selected.reasoning
            )
            selection = Selection(
                model=selected.model,
                reasoning=effective_reasoning,
                fallbacks=list(selected.fallbacks or []),
            )
            candidates = _resolve_catalog_selection(
                catalog,
                normalized_role,
                selection,
                selection_source,
                options,
                explicit_key=explicit_key,
                system_prompt=system_prompt,
                prompt_template=prompt_template,
            )
            if getattr(options, "summary_provider_override", False) and not _legacy_override_matches_candidate(
                options, candidates[0]
            ):
                for candidate in candidates:
                    if "legacy_override_ignored_catalog_selected" not in candidate.warnings:
                        candidate.warnings.append("legacy_override_ignored_catalog_selected")
            return candidates
        matched = _resolve_legacy_override_declared(
            options,
            catalog,
            normalized_role,
            reasoning_override,
            explicit_key=explicit_key,
            system_prompt=system_prompt,
            prompt_template=prompt_template,
        )
        if matched:
            return matched

    return []


def _legacy_override_matches_candidate(options: RuntimeOptions, candidate: ResolvedCandidate) -> bool:
    """Whether the legacy override fields mirror the resolved catalog candidate."""
    legacy_model = str(getattr(options, "siliconflow_model", None) or "").strip()
    legacy_base = _normalize_base(getattr(options, "siliconflow_base_url", None))
    if not legacy_model and not legacy_base:
        return True
    model_matches = legacy_model == candidate.model_id
    base_matches = not legacy_base or legacy_base == _normalize_base(candidate.base_url)
    provider_matches = bool(
        getattr(options, "summary_provider_id", None)
        and options.summary_provider_id == candidate.provider_id
        and model_matches
    )
    return model_matches and (base_matches or provider_matches)


def _provider_config_from_candidate(candidate: ResolvedCandidate) -> SummaryProviderConfig:
    credential = getattr(candidate, "credential", None)
    api_key = str(getattr(credential, "value", None) or "")
    return SummaryProviderConfig(
        provider_id=candidate.provider_id,
        provider_name=candidate.provider_name or candidate.provider_id,
        base_url=candidate.base_url,
        model=candidate.model_id,
        api_key=api_key,
        protocol=candidate.api or OPENAI_CHAT_PROTOCOL,
        reasoning=candidate.reasoning_level,
        api_key_env=candidate.api_key_env,
        model_ref=candidate.model_ref,
        declared=bool(candidate.declared),
        resolved=candidate,
        budget=candidate.budget,
    )


def build_summary_provider_configs(
    options: RuntimeOptions,
    *,
    role: str = "summary",
    system_prompt: str | None = None,
    prompt_template: str | None = None,
) -> list[SummaryProviderConfig]:
    """Resolve summary/calibration providers (contract §5.2 decision table).

    Catalog runtime model refs / catalog selection take precedence and yield
    ``SummaryProviderConfig`` objects carrying their W1 ``ResolvedCandidate`` (the
    contract's ``ResolvedModel`` duck type) and ``BudgetPlan``.  Without a catalog
    selection (or for catalog-unmatched legacy overrides) the legacy store/env
    resolution below is preserved exactly.
    """
    normalized_role = _normalize_summary_role(role)
    if system_prompt is None or prompt_template is None:
        # Runtime budget overhead uses the actual prompt text (options/store overrides included).
        if normalized_role == "summary":
            actual_prompt = build_summary_prompt_config(options)
        else:
            actual_prompt, _en_prompt = build_calibration_prompt_configs(options)
        if system_prompt is None:
            system_prompt = actual_prompt.system_prompt
        if prompt_template is None:
            prompt_template = actual_prompt.user_prompt_template
    candidates = resolve_summary_models(
        options,
        role=normalized_role,
        system_prompt=system_prompt,
        prompt_template=prompt_template,
    )
    if candidates:
        return [_provider_config_from_candidate(candidate) for candidate in candidates]
    return _build_legacy_summary_provider_configs_runtime(options)


def _build_legacy_summary_provider_configs_runtime(options: RuntimeOptions) -> list[SummaryProviderConfig]:
    """Baseline store/env/override resolution (unchanged legacy behavior)."""
    store = load_summary_provider_store(options.summary_providers_path)
    if options.summary_provider_override:
        override_provider = _build_summary_provider_override(options, store.get_providers())
        return [override_provider] if override_provider else []
    store_providers = store.get_providers()
    disabled_provider_ids = {item.id for item in store.providers if not item.enabled}
    resolved: list[SummaryProviderConfig] = []
    for item in store_providers:
        provider = _build_store_provider_config(item, options)
        if provider:
            _append_provider(resolved, provider)
    if resolved:
        if (
            options.dashscope_api_key
            and options.dashscope_model
            and "dashscope" not in disabled_provider_ids
            and not any(item.provider_id == "dashscope" for item in resolved)
        ):
            resolved.append(
                SummaryProviderConfig(
                    provider_id="dashscope",
                    provider_name="DashScope",
                    base_url=options.dashscope_base_url,
                    model=options.dashscope_model,
                    api_key=options.dashscope_api_key,
                )
            )
        return resolved
    return _build_legacy_summary_provider_configs(options, disabled_provider_ids=disabled_provider_ids)


def _build_summary_provider_override(
    options: RuntimeOptions,
    store_providers: list[SummaryProviderItem],
) -> SummaryProviderConfig | None:
    if not options.siliconflow_base_url or not options.siliconflow_model:
        return None
    matching = _matching_store_provider(
        store_providers,
        provider_id=options.summary_provider_id,
        base_url=options.siliconflow_base_url,
        model=options.siliconflow_model,
    )
    provider_id = options.summary_provider_id or "web-summary"
    provider_name = options.summary_provider_name or "Web UI summary provider"
    if matching is not None:
        protocol = try_normalize_protocol(matching.protocol)
        reasoning = matching.reasoning
        api_key_env = matching.api_key_env
        store_key = _provider_api_key(matching, options, allow_missing_anthropic=True)
    else:
        # Inference for environments whose preferences reference the DSH CNKI
        # provider without a matching store item (e.g. an older report payload).
        is_cnki = provider_id == "cnki" or "coder.cnki.net" in str(options.siliconflow_base_url)
        protocol = ANTHROPIC_MESSAGES_PROTOCOL if is_cnki else OPENAI_CHAT_PROTOCOL
        reasoning = REASONING_HIGH if is_cnki else None
        api_key_env = "CNKI_API_KEY" if is_cnki else None
        store_key = resolve_api_key_detailed(api_key_env).value if api_key_env else None
    return SummaryProviderConfig(
        provider_id=provider_id,
        provider_name=provider_name,
        base_url=options.siliconflow_base_url,
        model=options.siliconflow_model,
        api_key=(options.siliconflow_api_key or store_key or ""),
        protocol=protocol,
        reasoning=reasoning,
        api_key_env=api_key_env,
    )


def _matching_store_provider(
    providers: list[SummaryProviderItem],
    *,
    provider_id: str | None = None,
    base_url: str,
    model: str,
) -> SummaryProviderItem | None:
    if provider_id:
        for provider in providers:
            if provider.id == provider_id:
                return provider
    for provider in providers:
        if provider.base_url == base_url and provider.model == model:
            return provider
    return None


def _build_store_provider_config(
    item: SummaryProviderItem,
    options: RuntimeOptions,
) -> SummaryProviderConfig | None:
    protocol = try_normalize_protocol(item.protocol)
    requires_key_optional = _needs_anthropic_key_message(item, protocol)
    api_key = _provider_api_key(item, options, allow_missing_anthropic=requires_key_optional)
    if not api_key and not requires_key_optional:
        return None
    base_url = item.base_url
    model = item.model
    if item.id == "siliconflow":
        model = options.siliconflow_model or item.model
        if options.siliconflow_base_url != DEFAULT_SILICONFLOW_BASE:
            base_url = options.siliconflow_base_url
    elif item.id == "dashscope":
        model = options.dashscope_model or item.model
    if not model:
        return None
    return SummaryProviderConfig(
        provider_id=item.id,
        provider_name=item.name,
        base_url=base_url,
        model=model,
        api_key=api_key or "",
        protocol=protocol,
        reasoning=item.reasoning,
        api_key_env=item.api_key_env,
    )


def _append_provider(
    providers: list[SummaryProviderConfig],
    provider: SummaryProviderConfig,
) -> None:
    signature = (
        provider.base_url,
        provider.model,
        provider.api_key,
        provider.protocol,
        provider.reasoning,
    )
    for existing in providers:
        if (
            existing.base_url,
            existing.model,
            existing.api_key,
            existing.protocol,
            existing.reasoning,
        ) == signature:
            return
    providers.append(provider)


def _needs_anthropic_key_message(item: SummaryProviderItem, protocol: str) -> bool:
    """Anthropic (CNKI) providers stay in the list without a key so the adapter can
    surface an actionable configuration error instead of silently disappearing."""
    return (
        protocol == ANTHROPIC_MESSAGES_PROTOCOL
        or item.id == "cnki"
        or (item.api_key_env or "").strip().upper() == "CNKI_API_KEY"
    )


def _provider_api_key(
    item: SummaryProviderItem,
    options: RuntimeOptions,
    *,
    allow_missing_anthropic: bool = False,
) -> str | None:
    del allow_missing_anthropic  # kept for call-site clarity; resolution itself never raises
    if item.id == "siliconflow":
        return options.siliconflow_api_key or _resolved_env_key(item.api_key_env)
    if item.id == "dashscope":
        return options.dashscope_api_key or _resolved_env_key(item.api_key_env)
    return _resolved_env_key(item.api_key_env)


def _resolved_env_key(name: str | None) -> str | None:
    """Env first, then read-only DSH credential refs (CNKI_API_KEY only)."""
    return resolve_api_key_detailed(name).value


def _env_text(name: str) -> str | None:
    return (os.environ.get(name) or "").strip() or None


def build_calibration_prompt_configs(options: RuntimeOptions) -> tuple[SummaryPromptConfig, SummaryPromptConfig]:
    store = load_summary_store(options.calibration_prompts_path)
    cn_prompt = store.get_prompt("cn")
    en_prompt = store.get_prompt("en")
    return (
        SummaryPromptConfig(
            prompt_id="cn",
            system_prompt=(
                options.calibration_system_prompt
                or (cn_prompt.system_prompt if cn_prompt else None)
                or DEFAULT_CALIBRATION_CN_SYSTEM_PROMPT
            ),
            user_prompt_template=(
                options.calibration_user_prompt
                or (cn_prompt.user_prompt_template if cn_prompt else None)
                or DEFAULT_CALIBRATION_CN_USER_PROMPT
            ),
        ),
        SummaryPromptConfig(
            prompt_id="en",
            system_prompt=(
                options.calibration_system_prompt
                or (en_prompt.system_prompt if en_prompt else None)
                or DEFAULT_CALIBRATION_EN_SYSTEM_PROMPT
            ),
            user_prompt_template=(
                options.calibration_user_prompt
                or (en_prompt.user_prompt_template if en_prompt else None)
                or DEFAULT_CALIBRATION_EN_USER_PROMPT
            ),
        ),
    )


def _build_legacy_summary_provider_configs(
    options: RuntimeOptions,
    *,
    disabled_provider_ids: set[str] | None = None,
) -> list[SummaryProviderConfig]:
    disabled_provider_ids = disabled_provider_ids or set()
    resolved: list[SummaryProviderConfig] = []
    if (
        "siliconflow" not in disabled_provider_ids
        and options.siliconflow_api_key
        and options.siliconflow_model
    ):
        resolved.append(
            SummaryProviderConfig(
                provider_id="siliconflow",
                provider_name="SiliconFlow",
                base_url=options.siliconflow_base_url,
                model=options.siliconflow_model,
                api_key=options.siliconflow_api_key,
            )
        )
    if "dashscope" not in disabled_provider_ids and options.dashscope_api_key and options.dashscope_model:
        resolved.append(
            SummaryProviderConfig(
                provider_id="dashscope",
                provider_name="DashScope",
                base_url=options.dashscope_base_url,
                model=options.dashscope_model,
                api_key=options.dashscope_api_key,
            )
        )
    return resolved
