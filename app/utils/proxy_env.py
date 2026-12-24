from __future__ import annotations

import ipaddress
import os
from collections.abc import MutableMapping

NO_PROXY_KEYS = ("NO_PROXY", "no_proxy")


def normalize_no_proxy(value: str | None) -> str:
    """Return a ``NO_PROXY`` value whose bracketed IPv6 tokens are bare.

    Some environments export IPv6 literals in URL-style brackets, for example
    ``localhost,127.0.0.1,::1,[::1]``.  ``httpx`` (used by
    ``huggingface_hub`` when faster-whisper resolves a model) treats each
    ``NO_PROXY`` token as a URL pattern and rejects ``[::1]`` with
    ``InvalidURL: Invalid port: ':1]'``.  Bracketed IPv6 literals are valid
    host syntax for URLs but not for bare ``NO_PROXY`` tokens, so unwrap them
    to their canonical unbracketed text.

    Behaviour:
    - Only tokens that are entirely ``[<IPv6 literal>]`` are unwrapped; the
      spelling inside the brackets is preserved.
    - Bracketed hostnames, bracketed host:port pairs, IPv6 zone ids and
      malformed/invalid bracketed literals are left untouched.
    - Tokens are trimmed, empty tokens are dropped and duplicates are removed
      case-insensitively while keeping the first token's position/spelling.
    - Unbracketed IPv6 literals, domains, wildcards and proxy port forms are
      kept as-is.  ``None`` and empty strings normalise to ``""``.
    - The function is pure and idempotent.
    """

    if not value:
        return ""
    normalized: list[str] = []
    seen: set[str] = set()
    for raw_token in str(value).split(","):
        token = raw_token.strip()
        if not token:
            continue
        candidate = _unwrap_bracketed_ipv6(token)
        key = candidate.casefold()
        if key in seen:
            continue
        seen.add(key)
        normalized.append(candidate)
    return ",".join(normalized)


def normalize_no_proxy_environment(
    environ: MutableMapping[str, str] | None = None,
) -> dict[str, str]:
    """Normalise ``NO_PROXY``/``no_proxy`` in the process environment.

    Only the values of keys that already exist are rewritten, and only when
    their normalised form differs.  Proxy switches such as ``HTTP_PROXY``,
    ``HTTPS_PROXY``, ``ALL_PROXY`` and their lowercase variants are never
    touched, and nothing is written to system/user environment files.

    Returns a mapping of changed keys to their new values (empty when no
    change was needed).  When ``environ`` is omitted, ``os.environ`` of the
    current process is updated in place.
    """

    target = os.environ if environ is None else environ
    changed: dict[str, str] = {}
    for key in NO_PROXY_KEYS:
        if key not in target:
            continue
        original = target.get(key)
        if not isinstance(original, str):
            continue
        normalized = normalize_no_proxy(original)
        if normalized != original:
            target[key] = normalized
            changed[key] = normalized
    return changed


def _unwrap_bracketed_ipv6(token: str) -> str:
    if not (token.startswith("[") and token.endswith("]")):
        return token
    inner = token[1:-1]
    # Zone-scoped IPv6 literals need brackets in URLs and are not portable as
    # bare NO_PROXY tokens, so leave them alone rather than guessing.
    if not inner or ":" not in inner or "%" in inner:
        return token
    try:
        ipaddress.IPv6Address(inner)
    except ValueError:
        return token
    return inner
