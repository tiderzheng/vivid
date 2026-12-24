from __future__ import annotations

import json
import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Mapping

from ..services.dsh_credentials import credentials_path, lookup_credential_ref
from .schema import DSH_FALLBACK_ENV_NAMES, Provider
from .store import atomic_write_text

"""Provider credential resolution for ``vivid-model-config/2``.

Order (contract §7.2): ``explicit_key`` → ``env`` → ``secret_store`` →
``dsh_credentials`` (read-only). Only the returned in-memory object carries
the secret value (``repr=False``); error messages and ``public_dict`` never do.
No network access, no logging, no secret values written to the catalog.
"""

SECRET_STORE_RELATIVE = Path("configs") / "secrets" / "provider_keys.json"


def _default_repo_root() -> Path:
    return Path(__file__).resolve().parents[2]


def secret_store_path(repo_root: str | os.PathLike[str] | None = None) -> Path:
    root = Path(repo_root).expanduser() if repo_root is not None else _default_repo_root()
    return root / SECRET_STORE_RELATIVE


@dataclass(slots=True)
class CredentialResolution:
    value: str | None = field(default=None, repr=False)
    source: str | None = None  # explicit | env | secret_store | dsh_credentials | None
    provider_id: str | None = None
    env_name: str | None = None
    dsh_ref: str | None = None
    secret_store_entry: bool = False
    credentials_path: str | None = None
    error: str | None = None

    @property
    def configured(self) -> bool:
        return bool(self.value)

    @property
    def found(self) -> bool:
        return bool(self.value)

    def public_dict(self, *, include_error: bool = False) -> dict[str, Any]:
        """Secret-free status shape (contract §6.1)."""
        payload: dict[str, Any] = {
            "configured": bool(self.value),
            "source": self.source,
            "env_name": self.env_name,
            "dsh_ref": self.dsh_ref,
            "secret_store_entry": bool(self.secret_store_entry),
        }
        if include_error and self.error:
            payload["error"] = self.error
        return payload


def _read_secret_store(path: Path) -> tuple[dict[str, str], str | None]:
    if not path.exists():
        return {}, None
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, UnicodeError) as exc:
        return {}, f"provider secret store is not readable ({type(exc).__name__})"
    except ValueError:
        return {}, "provider secret store is not valid JSON"
    if not isinstance(payload, Mapping):
        return {}, "provider secret store has an invalid shape"
    providers = payload.get("providers")
    if providers is None:
        return {}, None
    if not isinstance(providers, Mapping):
        return {}, "provider secret store 'providers' has an invalid shape"
    result: dict[str, str] = {}
    for key, value in providers.items():
        if isinstance(key, str) and isinstance(value, str) and value.strip():
            result[key] = value.strip()
    return result, None


def read_secret_store(repo_root: str | os.PathLike[str] | None = None) -> tuple[dict[str, str], str | None]:
    """Return ({provider_id: key}, error). Values are secret; never log them."""
    return _read_secret_store(secret_store_path(repo_root))


def secret_store_has(provider_id: str, *, repo_root: str | os.PathLike[str] | None = None) -> bool:
    providers, _error = read_secret_store(repo_root)
    return bool(providers.get(provider_id))


def provider_secret_configured(
    provider_id: str, *, repo_root: str | os.PathLike[str] | None = None
) -> bool:
    """Whether the local provider secret store holds a non-empty key for ``provider_id``."""
    return secret_store_has(provider_id, repo_root=repo_root)


def write_provider_secret(
    provider_id: str, api_key: str, *, repo_root: str | os.PathLike[str] | None = None
) -> None:
    """Write one provider key to the local secret store (write-only; returns nothing)."""
    pid = (provider_id or "").strip()
    key = (api_key or "").strip()
    if not pid:
        raise ValueError("provider_id must be non-empty")
    if not key:
        raise ValueError("api_key must be non-empty")
    path = secret_store_path(repo_root)
    providers, _error = _read_secret_store(path)
    providers[pid] = key
    document = {"providers": {name: providers[name] for name in sorted(providers)}}
    atomic_write_text(path, json.dumps(document, ensure_ascii=False, indent=2) + "\n")
    if os.name != "nt":
        try:
            os.chmod(path, 0o600)
        except OSError:
            pass


def delete_provider_secret(provider_id: str, *, repo_root: str | os.PathLike[str] | None = None) -> bool:
    """Delete one provider key from the local secret store. Returns True when removed."""
    pid = (provider_id or "").strip()
    if not pid:
        raise ValueError("provider_id must be non-empty")
    path = secret_store_path(repo_root)
    providers, _error = _read_secret_store(path)
    if pid not in providers:
        return False
    providers.pop(pid, None)
    document = {"providers": {name: providers[name] for name in sorted(providers)}}
    atomic_write_text(path, json.dumps(document, ensure_ascii=False, indent=2) + "\n")
    if os.name != "nt":
        try:
            os.chmod(path, 0o600)
        except OSError:
            pass
    return True


def resolve_env_credential(
    env_name: str | None,
    *,
    dsh_fallback: bool | None = None,
    environ: Mapping[str, str] | None = None,
    dsh_ref: str | None = None,
    credentials_file: str | os.PathLike[str] | None = None,
) -> CredentialResolution:
    """Legacy-compatible env → read-only DSH refs resolution (no secret store).

    Preserves ``app.services.api_key_resolver`` messages and semantics:
    only ``CNKI_API_KEY`` falls back to DSH unless ``dsh_fallback`` is given.
    """
    env = os.environ if environ is None else environ
    name = (env_name or "").strip()
    if not name:
        return CredentialResolution(
            value=None,
            source=None,
            env_name=None,
            error="No API key environment variable is configured for this provider.",
        )
    env_value = (env.get(name) or "").strip()
    if env_value:
        return CredentialResolution(value=env_value, source="env", env_name=name)
    use_dsh = (name in DSH_FALLBACK_ENV_NAMES) if dsh_fallback is None else bool(dsh_fallback)
    if not use_dsh:
        return CredentialResolution(
            value=None,
            source=None,
            env_name=name,
            error=f"{name} is not set. Set the {name} environment variable.",
        )
    ref = (dsh_ref or name).strip()
    lookup = (
        lookup_credential_ref(ref, credentials_file=Path(credentials_file))
        if credentials_file is not None
        else lookup_credential_ref(ref)
    )
    default_path = credentials_path()
    lookup_path = lookup.path or str(default_path)
    if lookup.found:
        return CredentialResolution(
            value=lookup.value,
            source="dsh_credentials",
            env_name=name,
            dsh_ref=ref,
            credentials_path=lookup_path,
        )
    reason_text = {
        "credentials_file_missing": "DSH credentials file not found",
        "credentials_file_unreadable": "DSH credentials file is not readable",
        "ref_missing": f"refs.{ref} is missing from the DSH credentials file",
    }.get(lookup.reason or "", lookup.error or f"refs.{ref} is unavailable")
    # Compact enough to survive the 300-character diagnostic truncation while
    # still naming the env var, the ref and the exact credentials path.
    error = (
        f"{name} is not configured ({reason_text}). "
        f"Set {name} or add refs.{ref} to {lookup_path} (DSH_HOME)."
    )
    return CredentialResolution(
        value=None,
        source=None,
        env_name=name,
        dsh_ref=ref,
        credentials_path=lookup_path,
        error=error,
    )


def resolve_provider_credential(
    provider: Provider,
    *,
    explicit_key: str | None = None,
    repo_root: str | os.PathLike[str] | None = None,
    environ: Mapping[str, str] | None = None,
) -> CredentialResolution:
    """Resolve one provider's credential in the contract order.

    explicit_key (in-memory only) → env → secret_store (only if listed in
    credential_sources) → dsh_credentials (only if listed; CNKI_API_KEY keeps
    the baseline automatic DSH fallback).
    """
    env = os.environ if environ is None else environ
    provider_id = getattr(provider, "id", "") or ""
    env_name = getattr(provider, "api_key_env", None)
    try:
        sources = list(provider.effective_credential_sources())
    except Exception:  # pragma: no cover - defensive for partial objects
        sources = ["env"]
    secret_allowed = "secret_store" in sources
    dsh_allowed = "dsh_credentials" in sources
    dsh_ref = None
    if dsh_allowed:
        try:
            dsh_ref = provider.effective_dsh_ref()
        except Exception:  # pragma: no cover
            dsh_ref = getattr(provider, "dsh_ref", None) or env_name

    explicit = (explicit_key or "").strip()
    if explicit:
        return CredentialResolution(
            value=explicit,
            source="explicit",
            provider_id=provider_id,
            env_name=env_name,
            dsh_ref=dsh_ref,
            secret_store_entry=bool(secret_allowed and secret_store_has(provider_id, repo_root=repo_root)),
        )

    store_entry = False
    store_error: str | None = None
    if secret_allowed:
        store, store_error = read_secret_store(repo_root)
        store_entry = bool(store.get(provider_id))

    if env_name:
        env_value = (env.get(env_name) or "").strip()
        if env_value:
            return CredentialResolution(
                value=env_value,
                source="env",
                provider_id=provider_id,
                env_name=env_name,
                dsh_ref=dsh_ref,
                secret_store_entry=store_entry,
            )

    if secret_allowed and store_entry:
        store, _err = read_secret_store(repo_root)
        return CredentialResolution(
            value=store.get(provider_id),
            source="secret_store",
            provider_id=provider_id,
            env_name=env_name,
            dsh_ref=dsh_ref,
            secret_store_entry=True,
        )

    lookup = None
    lookup_path: str | None = None
    if dsh_allowed and dsh_ref:
        lookup = lookup_credential_ref(dsh_ref)
        lookup_path = lookup.path or str(credentials_path())
        if lookup.found:
            return CredentialResolution(
                value=lookup.value,
                source="dsh_credentials",
                provider_id=provider_id,
                env_name=env_name,
                dsh_ref=dsh_ref,
                secret_store_entry=store_entry,
                credentials_path=lookup_path,
            )

    # ---- not configured: compose an actionable, secret-free error
    hints: list[str] = []
    if env_name:
        hints.append(f"set the {env_name} environment variable")
    if secret_allowed:
        if store_error:
            hints.append(f"provider secret store problem: {store_error}")
        else:
            hints.append(f"store a key for '{provider_id}' in the Vivid provider secret store")
    if dsh_allowed and dsh_ref:
        hints.append(
            f"add refs.{dsh_ref} to {lookup_path} (DSH_HOME)"
        )
    hint_text = "; or ".join(hints) if hints else "declare api_key_env or credential_sources for this provider"
    if env_name and dsh_allowed and dsh_ref and lookup is not None:
        reason_text = {
            "credentials_file_missing": "DSH credentials file not found",
            "credentials_file_unreadable": "DSH credentials file is not readable",
            "ref_missing": f"refs.{dsh_ref} is missing from the DSH credentials file",
        }.get(lookup.reason or "", lookup.error or f"refs.{dsh_ref} is unavailable")
        error = (
            f"{env_name} is not configured ({reason_text}). "
            f"Set {env_name} or add refs.{dsh_ref} to {lookup_path} (DSH_HOME)."
        )
        if secret_allowed:
            error += f" Provider '{provider_id}' may also use the Vivid provider secret store."
    elif env_name and not dsh_allowed:
        error = (
            f"{env_name} is not set. Set the {env_name} environment variable"
            + (f" or store a key for '{provider_id}' in the Vivid provider secret store." if secret_allowed else ".")
        )
    elif env_name:
        error = (
            f"{env_name} is not configured. " + (f"Options: {hint_text}." if hints else "")
        )
    else:
        error = f"No credential configured for provider '{provider_id}'. Options: {hint_text}."
    return CredentialResolution(
        value=None,
        source=None,
        provider_id=provider_id,
        env_name=env_name,
        dsh_ref=dsh_ref,
        secret_store_entry=store_entry,
        credentials_path=lookup_path,
        error=error,
    )


def credential_status(
    provider: Provider,
    *,
    explicit_key: str | None = None,
    repo_root: str | os.PathLike[str] | None = None,
    environ: Mapping[str, str] | None = None,
) -> dict[str, Any]:
    """Secret-free credential status dict for API/CLI responses."""
    resolution = resolve_provider_credential(
        provider, explicit_key=explicit_key, repo_root=repo_root, environ=environ
    )
    payload: dict[str, Any] = {"provider_id": provider.id}
    payload.update(resolution.public_dict())
    if resolution.error and not resolution.configured:
        payload["error"] = resolution.error
    return payload
