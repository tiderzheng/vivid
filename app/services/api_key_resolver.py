from __future__ import annotations

from dataclasses import dataclass

from .dsh_credentials import DSH_HOME_ENV, credentials_path

"""Resolve legacy API-key environment variables without exposing key values.

This module is kept for backward compatibility and now delegates to the
unified credential layer in ``app.model_config.credentials``.

Resolution order for an API-key environment variable name:

1. the process environment variable itself (for example ``CNKI_API_KEY``);
2. for DSH-backed keys, the read-only DSH credential reference
   ``refs.<NAME>`` from ``<DSH_HOME>/.credentials.yaml``
   (``DSH_HOME`` defaults to ``~/.dsh``).

Only ``CNKI_API_KEY`` falls back to the DSH store on the legacy path. Other
providers keep their previous environment-only behavior so existing
OpenAI-compatible setups are unaffected. Values are never logged; error
messages only name variables and paths. Providers declared in a
``vivid-model-config/2`` catalog use ``app.model_config.credentials`` directly
(env → secret_store → dsh_credentials, gated by ``credential_sources``).
"""


def _credentials_module():
    from ..model_config import credentials as _credentials

    return _credentials


def __getattr__(name: str):
    # Late-bound re-exports (DSH_FALLBACK_ENV_NAMES) avoid an import cycle at module init.
    if name == "DSH_FALLBACK_ENV_NAMES":
        from ..model_config.schema import DSH_FALLBACK_ENV_NAMES

        return DSH_FALLBACK_ENV_NAMES
    raise AttributeError(name)


@dataclass(slots=True)
class ApiKeyResolution:
    value: str | None
    source: str | None  # "env" | "dsh_credentials" | None
    env_name: str | None = None
    credentials_path: str | None = None
    error: str | None = None

    @property
    def found(self) -> bool:
        return bool(self.value)

    def public_dict(self) -> dict[str, object]:
        """Secret-free summary safe for diagnostics/logs and reports."""
        return {
            "found": self.found,
            "source": self.source,
            "env_name": self.env_name,
            "credentials_path": self.credentials_path,
            "error": self.error,
        }


def resolve_api_key_detailed(
    env_name: str | None,
    *,
    dsh_fallback: bool | None = None,
) -> ApiKeyResolution:
    """Legacy signature preserved; delegates to the unified credential resolver."""
    resolution = _credentials_module().resolve_env_credential(env_name, dsh_fallback=dsh_fallback)
    return ApiKeyResolution(
        value=resolution.value,
        source=resolution.source,
        env_name=resolution.env_name,
        credentials_path=resolution.credentials_path,
        error=resolution.error,
    )


def resolve_api_key(env_name: str | None, *, dsh_fallback: bool | None = None) -> str | None:
    """Return the key value or None. Never logs; callers must not print the result."""
    return resolve_api_key_detailed(env_name, dsh_fallback=dsh_fallback).value


def missing_api_key_message(env_name: str | None) -> str:
    """Actionable, secret-free message for a missing provider key."""
    detail = resolve_api_key_detailed(env_name)
    return detail.error or "API key is not configured for this provider."


def dsh_env_hint() -> str:
    import os

    return (
        f"DSH_HOME={os.environ.get(DSH_HOME_ENV, '')}"
        if os.environ.get(DSH_HOME_ENV)
        else f"default {credentials_path().parent}"
    )
