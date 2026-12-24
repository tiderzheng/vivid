from __future__ import annotations

import copy
import os
from dataclasses import dataclass, field
from typing import Any, Mapping

from .budget import (
    BudgetPlan,
    ContextBudgetExhaustedError,
    HIGH_REASONING_BUDGET_TOKENS,
    ModelProfile,
    ReasoningLevelUnsupportedError,
    normalize_role,
    resolve_budget,
)
from .credentials import CredentialResolution, credential_status, resolve_provider_credential
from .schema import (
    ANTHROPIC_MESSAGES,
    OPENAI_CHAT,
    ROLES,
    Catalog,
    Compat,
    Defaults,
    Fallback,
    LevelSpec,
    Model,
    Provider,
    ReasoningPlan,
    ReasoningSpec,
    Selection,
    Timeouts,
    canonical_protocol,
    implicit_off_wire,
    legacy_reasoning_level,
    normalize_reasoning_level,
    parse_model_ref,
)

"""Role resolution: catalog selection → concrete ResolvedModel + BudgetPlan.

Pure apart from reading credentials (env / local secret store / read-only DSH
refs). Never logs or returns secret values in public dictionaries.
"""

ROLE_MODALITY: dict[str, str | None] = {"summary": "text", "calibration": "text", "vision_ocr": "image"}


@dataclass(slots=True)
class ResolvedCandidate:
    model_ref: str
    provider_id: str
    model_id: str
    provider_name: str
    model_name: str
    api: str
    base_url: str
    api_path: str | None
    api_key_env: str | None
    dsh_ref: str | None
    credential_sources: list[str]
    credential: CredentialResolution = field(repr=False)
    headers: dict[str, Any] = field(default_factory=dict)
    compat: Compat = field(default_factory=Compat)
    reasoning_level: str = "off"
    reasoning_wire: dict[str, Any] = field(default_factory=dict)
    thinking_budget_tokens: int = 0
    reasoning_levels: list[str] = field(default_factory=lambda: ["off"])
    reasoning_default: str = "off"
    context_window: int | None = None
    max_output_tokens: int | None = None
    input_modalities: list[str] = field(default_factory=list)
    declared: bool = False
    timeouts: Timeouts = field(default_factory=Timeouts)
    budget: BudgetPlan | None = None
    warnings: list[str] = field(default_factory=list)
    errors: list[dict[str, Any]] = field(default_factory=list)

    @property
    def ok(self) -> bool:
        return not self.errors and self.budget is not None

    def to_public_dict(self) -> dict[str, Any]:
        return {
            "model_ref": self.model_ref,
            "provider_id": self.provider_id,
            "model_id": self.model_id,
            "provider_name": self.provider_name,
            "model_name": self.model_name,
            "api": self.api,
            "base_url": self.base_url,
            "api_path": self.api_path,
            "api_key_env": self.api_key_env,
            "dsh_ref": self.dsh_ref,
            "credential_sources": list(self.credential_sources),
            "credential": self.credential.public_dict(),
            "compat": self.compat.to_dict(),
            "reasoning": {
                "level": self.reasoning_level,
                "wire": copy.deepcopy(self.reasoning_wire),
                "thinking_budget_tokens": int(self.thinking_budget_tokens),
                "available_levels": list(self.reasoning_levels),
                "default": self.reasoning_default,
            },
            "capabilities": {
                "declared": bool(self.declared),
                "context_window": self.context_window,
                "max_output_tokens": self.max_output_tokens,
                "input_modalities": list(self.input_modalities),
            },
            "timeouts": self.timeouts.to_declared_dict(),
            "budget": self.budget.to_dict() if self.budget is not None else None,
            "warnings": list(self.warnings),
            "errors": copy.deepcopy(self.errors),
        }


@dataclass(slots=True)
class ResolvedRole:
    role: str  # summary | calibration | vision_ocr
    resolved: bool
    mode: str  # declared | legacy | unresolved
    selection_source: str = "none"  # catalog.selection | catalog.inherited_calibration | none
    model_ref: str | None = None
    candidate: ResolvedCandidate | None = None
    fallbacks: list[ResolvedCandidate] = field(default_factory=list)
    selection_errors: list[dict[str, Any]] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)

    @property
    def ok(self) -> bool:
        return bool(self.resolved and self.candidate is not None and self.candidate.ok)

    @property
    def protocol(self) -> str | None:
        return self.candidate.api if self.candidate is not None else None

    @property
    def reasoning_level(self) -> str | None:
        return self.candidate.reasoning_level if self.candidate is not None else None

    @property
    def credential(self) -> CredentialResolution | None:
        return self.candidate.credential if self.candidate is not None else None

    @property
    def budget(self) -> BudgetPlan | None:
        return self.candidate.budget if self.candidate is not None else None

    @property
    def api(self) -> str | None:
        return self.candidate.api if self.candidate is not None else None

    @property
    def model(self) -> str | None:
        return self.candidate.model_id if self.candidate is not None else None

    @property
    def provider_id(self) -> str | None:
        return self.candidate.provider_id if self.candidate is not None else None

    def ordered_candidates(self) -> list[ResolvedCandidate]:
        if self.candidate is None:
            return []
        return [self.candidate, *self.fallbacks]

    def combined_effective_char_budget(self, llm_max_chars: int) -> int:
        """Smallest character budget across declared candidates; legacy when none declared."""
        budgets = [
            int(c.budget.effective_char_budget)
            for c in self.ordered_candidates()
            if c.budget is not None and c.budget.mode == "declared"
        ]
        if budgets:
            return min(budgets)
        return max(1, int(llm_max_chars))

    def combined_map_note_cap(self) -> int | None:
        caps = [
            int(c.budget.map_note_cap_chars)
            for c in self.ordered_candidates()
            if c.budget is not None and c.budget.mode == "declared"
        ]
        return min(caps) if caps else None

    def to_public_dict(self) -> dict[str, Any]:
        payload: dict[str, Any] = {
            "role": self.role,
            "resolved": bool(self.resolved),
            "mode": self.mode,
            "selection_source": self.selection_source,
            "model_ref": self.model_ref,
            "reasoning_level": self.reasoning_level,
            "reasoning": None,
            "protocol": self.protocol,
            "api": self.api,
            "provider_id": self.provider_id,
            "model_id": self.model,
            "selection_errors": copy.deepcopy(self.selection_errors),
            "warnings": list(self.warnings),
            "fallbacks": [candidate.to_public_dict() for candidate in self.fallbacks],
            "candidate": self.candidate.to_public_dict() if self.candidate is not None else None,
        }
        if self.candidate is not None:
            payload["reasoning"] = {
                "level": self.candidate.reasoning_level,
                "wire": copy.deepcopy(self.candidate.reasoning_wire),
                "thinking_budget_tokens": int(self.candidate.thinking_budget_tokens),
            }
            payload["credential"] = self.candidate.credential.public_dict()
            payload["budget"] = self.candidate.budget.to_dict() if self.candidate.budget is not None else None
            payload["capabilities"] = {
                "declared": bool(self.candidate.declared),
                "context_window": self.candidate.context_window,
                "max_output_tokens": self.candidate.max_output_tokens,
                "input_modalities": list(self.candidate.input_modalities),
            }
            payload["compat"] = self.candidate.compat.to_dict()
        return payload


def _resolve_reasoning_plan(
    provider: Provider, model: Model, level: str | None, *, role: str
) -> tuple[ReasoningPlan, list[str], list[dict[str, Any]]]:
    protocol = canonical_protocol(provider.api) or OPENAI_CHAT
    errors: list[dict[str, Any]] = []
    if not model.declared:
        # Unprofiled models keep the legacy reasoning contract (CONTRACT §5.5 step 3):
        # off/high only, 'max' clamped to high, Anthropic high = enabled thinking with the
        # legacy 16384 budget; OpenAI legacy never sends a reasoning wire.  The declared
        # `reasoning.levels` table is not required (and not consulted) for these models.
        return _resolve_legacy_reasoning_plan(provider, model, level, protocol=protocol, role=role)
    spec = _model_reasoning_spec(provider, model)
    requested = spec.default if level is None else level
    normalized = normalize_reasoning_level(requested) if requested is not None else None
    if normalized is None or (normalized != "off" and normalized not in spec.levels) or normalized not in spec.available_levels:
        errors.append(
            {
                "code": "reasoning_level_unsupported",
                "message": f"Reasoning level {level!r} is not supported by {provider.id}/{model.id} for role '{role}'",
                "requested": level,
                "available_levels": list(spec.available_levels),
            }
        )
        return ReasoningPlan(level=normalized or "off", wire={}, budget_tokens=0), spec.available_levels, errors
    plan = spec.resolve(normalized, protocol)
    return plan, spec.available_levels, errors


def _resolve_legacy_reasoning_plan(
    provider: Provider, model: Model, level: str | None, *, protocol: str, role: str
) -> tuple[ReasoningPlan, list[str], list[dict[str, Any]]]:
    """Legacy reasoning semantics for an unprofiled catalog model."""
    available = ["off", "high"]
    errors: list[dict[str, Any]] = []
    requested = "off" if level is None else level
    try:
        normalized = legacy_reasoning_level(requested)
    except ValueError:
        errors.append(
            {
                "code": "reasoning_level_unsupported",
                "message": (
                    f"Reasoning level {level!r} is not supported by {provider.id}/{model.id} for role '{role}' "
                    "(unprofiled model: legacy reasoning accepts off/high; max maps to high)"
                ),
                "requested": level,
                "available_levels": list(available),
            }
        )
        return ReasoningPlan(level="off", wire=implicit_off_wire(protocol), budget_tokens=0), available, errors
    if normalized == "off":
        return ReasoningPlan(level="off", wire=implicit_off_wire(protocol), budget_tokens=0), available, errors
    if protocol == ANTHROPIC_MESSAGES:
        budget = HIGH_REASONING_BUDGET_TOKENS
        return (
            ReasoningPlan(
                level="high",
                wire={"thinking": {"type": "enabled", "budget_tokens": budget}},
                budget_tokens=budget,
            ),
            available,
            errors,
        )
    # OpenAI-compatible legacy requests never carried a reasoning field.
    return ReasoningPlan(level="high", wire={}, budget_tokens=0), available, errors


def _model_reasoning_spec(provider: Provider, model: Model) -> ReasoningSpec:
    levels: dict[str, LevelSpec] = {}
    for name, spec in model.reasoning.levels.items():
        normalized = normalize_reasoning_level(name)
        if normalized is None:
            continue
        levels[normalized] = spec
    default = model.reasoning.default_level()
    if default != "off" and default not in levels:
        default = "off"
    available = ["off"] + [lvl for lvl in ("low", "medium", "high", "xhigh", "max") if lvl in levels]
    available.extend(sorted(lvl for lvl in levels if lvl not in available))
    return ReasoningSpec(default=default, levels=levels, available_levels=available)


def _resolve_candidate(
    catalog: Catalog,
    *,
    role: str,
    ref: str,
    reasoning: str | None,
    defaults: Defaults,
    llm_max_chars: int,
    repo_root: str | os.PathLike[str] | None,
    explicit_key: str | None,
    environ: Mapping[str, str] | None,
    system_prompt: str | None,
    prompt_template: str | None,
    vision_timeout: int | float | None,
) -> ResolvedCandidate:
    errors: list[dict[str, Any]] = []
    warnings: list[str] = []
    parsed = parse_model_ref(ref)
    if parsed is None:
        placeholder = ResolvedCandidate(
            model_ref=str(ref), provider_id="", model_id="", provider_name="", model_name="", api="",
            base_url="", api_path=None, api_key_env=None, dsh_ref=None, credential_sources=[],
            credential=CredentialResolution(error="Invalid model reference"),
        )
        placeholder.errors.append({"code": "invalid_selection", "message": f"Invalid model reference: {ref!r}"})
        return placeholder
    provider_id, model_id = parsed
    provider = catalog.find_provider(provider_id)
    if provider is None:
        return ResolvedCandidate(
            model_ref=ref, provider_id=provider_id, model_id=model_id, provider_name="", model_name="", api="",
            base_url="", api_path=None, api_key_env=None, dsh_ref=None, credential_sources=[],
            credential=CredentialResolution(error="unknown provider"),
            errors=[{"code": "unknown_provider", "message": f"Unknown provider: {provider_id}"}],
        )
    model = provider.find_model(model_id)
    protocol_raw = provider.api
    protocol = canonical_protocol(protocol_raw)
    if not provider.enabled:
        errors.append({"code": "provider_disabled", "message": f"Provider '{provider_id}' is disabled"})
    if model is None:
        errors.append({"code": "unknown_model", "message": f"Unknown model: {ref}"})
        return ResolvedCandidate(
            model_ref=ref, provider_id=provider_id, model_id=model_id, provider_name=provider.display_name, model_name="",
            api=protocol or protocol_raw, base_url=provider.base_url, api_path=provider.api_path,
            api_key_env=provider.api_key_env, dsh_ref=provider.dsh_ref,
            credential_sources=provider.effective_credential_sources(),
            credential=resolve_provider_credential(provider, explicit_key=explicit_key, repo_root=repo_root, environ=environ),
            headers=dict(provider.headers), errors=errors,
        )
    assert model is not None
    if not model.enabled:
        errors.append({"code": "model_disabled", "message": f"Model '{ref}' is disabled"})
    if protocol is None:
        errors.append({"code": "unsupported_protocol", "message": f"Unsupported protocol: {protocol_raw!r}"})
        protocol = OPENAI_CHAT
    if model.declared:
        required = ROLE_MODALITY.get(role)
        if required and required not in model.input_modalities:
            errors.append(
                {
                    "code": "capability_unsupported",
                    "message": f"Model '{ref}' does not declare input modality '{required}' required for role '{role}'",
                }
            )
    reasoning_plan, available_levels, reasoning_errors = _resolve_reasoning_plan(provider, model, reasoning, role=role)
    errors.extend(reasoning_errors)
    credential = resolve_provider_credential(provider, explicit_key=explicit_key, repo_root=repo_root, environ=environ)
    if not credential.configured:
        warnings.append("credential_missing")
    if not model.declared:
        warnings.append("using_legacy_profile")
    compat = Compat.merge(protocol, provider.compat, model.compat)
    timeouts = model.timeouts or Timeouts()
    budget: BudgetPlan | None = None
    if not any(err.get("code") in {"unsupported_protocol"} for err in errors):
        profile = ModelProfile.from_model(provider, model, defaults, model_ref=ref)
        budget_kwargs: dict[str, Any] = {"model_ref": ref, "vision_timeout": vision_timeout}
        if system_prompt is not None and prompt_template is not None:
            budget_kwargs.update(system_prompt=system_prompt, prompt_template=prompt_template)
        try:
            budget = resolve_budget(
                profile,
                role,
                reasoning_plan.level,
                defaults,
                llm_max_chars,
                **budget_kwargs,
            )
        except ContextBudgetExhaustedError as exc:
            errors.append({"code": exc.code, "message": str(exc), "details": copy.deepcopy(exc.details)})
        except ReasoningLevelUnsupportedError as exc:
            errors.append({"code": exc.code, "message": str(exc), "details": copy.deepcopy(exc.details)})
        except ValueError as exc:
            errors.append({"code": "invalid_model_capabilities", "message": str(exc)})
    return ResolvedCandidate(
        model_ref=ref,
        provider_id=provider_id,
        model_id=model_id,
        provider_name=provider.display_name,
        model_name=model.display_name,
        api=protocol,
        base_url=provider.base_url,
        api_path=provider.api_path,
        api_key_env=provider.api_key_env,
        dsh_ref=provider.dsh_ref,
        credential_sources=provider.effective_credential_sources(),
        credential=credential,
        headers=dict(provider.headers),
        compat=compat,
        reasoning_level=reasoning_plan.level,
        reasoning_wire=copy.deepcopy(reasoning_plan.wire),
        thinking_budget_tokens=int(reasoning_plan.budget_tokens or 0),
        reasoning_levels=available_levels,
        reasoning_default=_model_reasoning_spec(provider, model).default,
        context_window=model.context_window if model.declared else None,
        max_output_tokens=model.effective_max_output_tokens(defaults) if model.declared else None,
        input_modalities=list(model.input_modalities or (["text"] if model.declared else [])),
        declared=bool(model.declared),
        timeouts=timeouts,
        budget=budget,
        warnings=warnings,
        errors=errors,
    )


def resolve_selection(
    catalog: Catalog,
    role: str,
    *,
    selection: Selection | None,
    selection_source: str,
    defaults: Defaults | None = None,
    llm_max_chars: int = 8000,
    repo_root: str | os.PathLike[str] | None = None,
    explicit_key: str | None = None,
    environ: Mapping[str, str] | None = None,
    system_prompt: str | None = None,
    prompt_template: str | None = None,
    vision_timeout: int | float | None = None,
) -> ResolvedRole:
    normalized_role = normalize_role(role)
    effective_defaults = defaults if isinstance(defaults, Defaults) else getattr(catalog, "defaults", Defaults())
    if selection is None:
        return ResolvedRole(role=normalized_role, resolved=False, mode="legacy", selection_source=selection_source)
    main = _resolve_candidate(
        catalog,
        role=normalized_role,
        ref=selection.model,
        reasoning=selection.reasoning,
        defaults=effective_defaults,
        llm_max_chars=llm_max_chars,
        repo_root=repo_root,
        explicit_key=explicit_key,
        environ=environ,
        system_prompt=system_prompt,
        prompt_template=prompt_template,
        vision_timeout=vision_timeout,
    )
    fallbacks: list[ResolvedCandidate] = []
    fallback_errors: list[dict[str, Any]] = []
    seen = {selection.model}
    for fallback in selection.fallbacks:
        if fallback.model in seen:
            fallback_errors.append({"code": "duplicate_fallback", "message": f"Duplicate fallback: {fallback.model}"})
            continue
        seen.add(fallback.model)
        candidate = _resolve_candidate(
            catalog,
            role=normalized_role,
            ref=fallback.model,
            reasoning=(fallback.reasoning if fallback.reasoning is not None else "off"),
            defaults=effective_defaults,
            llm_max_chars=llm_max_chars,
            repo_root=repo_root,
            explicit_key=explicit_key,
            environ=environ,
            system_prompt=system_prompt,
            prompt_template=prompt_template,
            vision_timeout=vision_timeout,
        )
        if candidate.ok:
            fallbacks.append(candidate)
        else:
            fallback_errors.append(
                {
                    "code": candidate.errors[0]["code"] if candidate.errors else "invalid_selection",
                    "message": f"Fallback '{fallback.model}' is not usable in {normalized_role}: "
                    + (candidate.errors[0]["message"] if candidate.errors else "unknown reason"),
                    "model_ref": fallback.model,
                }
            )
    if not main.ok:
        errors = list(main.errors) + fallback_errors
        return ResolvedRole(
            role=normalized_role,
            resolved=False,
            mode="unresolved",
            selection_source=selection_source,
            model_ref=selection.model,
            candidate=main,
            fallbacks=fallbacks,
            selection_errors=errors,
            warnings=list(main.warnings),
        )
    return ResolvedRole(
        role=normalized_role,
        resolved=True,
        mode="declared" if main.declared else "legacy",
        selection_source=selection_source,
        model_ref=selection.model,
        candidate=main,
        fallbacks=fallbacks,
        selection_errors=fallback_errors,
        warnings=list(main.warnings),
    )


def resolve_role(
    catalog: Catalog,
    role: str,
    *,
    defaults: Defaults | None = None,
    llm_max_chars: int = 8000,
    repo_root: str | os.PathLike[str] | None = None,
    explicit_key: str | None = None,
    environ: Mapping[str, str] | None = None,
    system_prompt: str | None = None,
    prompt_template: str | None = None,
    vision_timeout: int | float | None = None,
) -> ResolvedRole:
    """Resolve one role from catalog selections (calibration inherits summary)."""
    normalized_role = normalize_role(role)
    selected = catalog.selected or {}
    if normalized_role == "summary":
        return resolve_selection(
            catalog,
            "summary",
            selection=selected.get("summary"),
            selection_source="catalog.selection",
            defaults=defaults,
            llm_max_chars=llm_max_chars,
            repo_root=repo_root,
            explicit_key=explicit_key,
            environ=environ,
            system_prompt=system_prompt,
            prompt_template=prompt_template,
        )
    if normalized_role == "calibration":
        own = selected.get("calibration")
        if own is not None:
            if selected.get("summary") is None:
                return ResolvedRole(
                    role="calibration",
                    resolved=False,
                    mode="unresolved",
                    selection_source="catalog.selection",
                    model_ref=own.model,
                    selection_errors=[
                        {
                            "code": "selection_invalid",
                            "message": "selected.calibration requires a non-null selected.summary",
                        }
                    ],
                )
            return resolve_selection(
                catalog,
                "calibration",
                selection=own,
                selection_source="catalog.selection",
                defaults=defaults,
                llm_max_chars=llm_max_chars,
                repo_root=repo_root,
                explicit_key=explicit_key,
                environ=environ,
                system_prompt=system_prompt,
                prompt_template=prompt_template,
            )
        inherited = selected.get("summary")
        return resolve_selection(
            catalog,
            "calibration",
            selection=inherited,
            selection_source="catalog.inherited_calibration",
            defaults=defaults,
            llm_max_chars=llm_max_chars,
            repo_root=repo_root,
            explicit_key=explicit_key,
            environ=environ,
            system_prompt=system_prompt,
            prompt_template=prompt_template,
        )
    return resolve_selection(
        catalog,
        "vision_ocr",
        selection=selected.get("vision"),
        selection_source="catalog.selection",
        defaults=defaults,
        llm_max_chars=llm_max_chars,
        repo_root=repo_root,
        explicit_key=explicit_key,
        environ=environ,
        system_prompt=system_prompt,
        prompt_template=prompt_template,
        vision_timeout=vision_timeout,
    )


def resolve_catalog(
    catalog: Catalog,
    *,
    defaults: Defaults | None = None,
    llm_max_chars: int = 8000,
    repo_root: str | os.PathLike[str] | None = None,
    explicit_keys: Mapping[str, str] | None = None,
    environ: Mapping[str, str] | None = None,
) -> dict[str, ResolvedRole]:
    """Resolve summary/calibration/vision roles together (preview overhead)."""
    result: dict[str, ResolvedRole] = {}
    for role in ("summary", "calibration", "vision"):
        explicit = None
        if explicit_keys:
            selected = catalog.selected.get(role) if role != "calibration" or catalog.selected.get("calibration") is not None else catalog.selected.get("summary")
            if selected is not None:
                parsed = parse_model_ref(selected.model)
                if parsed is not None:
                    explicit = explicit_keys.get(parsed[0])
        result[role] = resolve_role(
            catalog,
            role,
            defaults=defaults,
            llm_max_chars=llm_max_chars,
            repo_root=repo_root,
            explicit_key=explicit,
            environ=environ,
        )
    return result


def provider_credential_statuses(
    catalog: Catalog,
    *,
    repo_root: str | os.PathLike[str] | None = None,
    environ: Mapping[str, str] | None = None,
) -> dict[str, dict[str, Any]]:
    """Secret-free credential status for every provider in the catalog."""
    statuses: dict[str, dict[str, Any]] = {}
    for provider in catalog.providers:
        resolution = resolve_provider_credential(provider, repo_root=repo_root, environ=environ)
        status = {"provider_id": provider.id}
        status.update(resolution.public_dict())
        if resolution.error and not resolution.configured:
            status["error"] = resolution.error
        statuses[provider.id] = status
    return statuses
