from __future__ import annotations

import json
import os
import re
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

"""Read-only access to DSH credential references.

DSH stores credential values under a top-level ``refs`` mapping in
``<DSH_HOME>/.credentials.yaml`` (default ``~/.dsh``). Vivid never writes,
prints, copies or persists these values; it only reads the single requested
reference at request time so the value can be sent directly to the provider.
The parser intentionally supports just the small YAML subset used by the
credentials file (a ``refs:`` block of ``KEY: scalar`` entries) so no new
third-party dependency is required.
"""

DSH_HOME_ENV = "DSH_HOME"
CREDENTIALS_FILENAME = ".credentials.yaml"
DEFAULT_DSH_HOME_DIRNAME = ".dsh"

_TOP_LEVEL_RE = re.compile(r"^([A-Za-z_][A-Za-z0-9_.\-]*)\s*:\s*(.*)$")
_REF_ENTRY_RE = re.compile(r"^([A-Za-z0-9_.\-]+)\s*:\s*(.*)$")
_KEY_LINE_RE = re.compile(r"^[A-Za-z0-9_.\-]+$")


@dataclass(slots=True)
class CredentialLookup:
    """Result of looking up one ref. Never carries secrets in ``error``."""

    value: str | None
    path: str | None = None
    ref: str | None = None
    error: str | None = None
    reason: str | None = None

    @property
    def found(self) -> bool:
        return bool(self.value)

    def public_dict(self) -> dict[str, object]:
        """Secret-free summary suitable for diagnostics/logging."""
        return {"found": self.found, "path": self.path, "ref": self.ref, "error": self.error}


def dsh_home_dir() -> Path:
    raw = (os.environ.get(DSH_HOME_ENV) or "").strip()
    if raw:
        return Path(raw).expanduser()
    return Path.home() / DEFAULT_DSH_HOME_DIRNAME


def credentials_path() -> Path:
    return dsh_home_dir() / CREDENTIALS_FILENAME


def _indent_of(line: str) -> int:
    return len(line) - len(line.lstrip(" "))


def _parse_quoted(raw: str) -> tuple[str, int] | None:
    """Parse a YAML double/single quoted scalar prefix; return (value, consumed)."""
    if not raw:
        return None
    quote = raw[0]
    if quote == '"':
        escaped = False
        for index in range(1, len(raw)):
            char = raw[index]
            if escaped:
                escaped = False
                continue
            if char == "\\":
                escaped = True
                continue
            if char == '"':
                literal = raw[: index + 1]
                try:
                    value = json.loads(literal)
                except ValueError:
                    value = literal[1:-1]
                return str(value), index + 1
        return None
    if quote == "'":
        index = 1
        pieces: list[str] = []
        while index < len(raw):
            char = raw[index]
            if char == "'":
                if index + 1 < len(raw) and raw[index + 1] == "'":
                    pieces.append("'")
                    index += 2
                    continue
                return "".join(pieces), index + 1
            pieces.append(char)
            index += 1
        return None
    return None


def _strip_plain_comment(raw: str) -> str:
    for index, char in enumerate(raw):
        if char == "#" and (index == 0 or raw[index - 1].isspace()):
            return raw[:index]
    return raw


def _parse_scalar(raw: str) -> str | None:
    text = raw.strip()
    if not text:
        return None
    quoted = _parse_quoted(text)
    if quoted is not None:
        value, _consumed = quoted
        return value or None
    text = _strip_plain_comment(text).strip()
    if text in {"", "~", "null", "Null", "NULL"}:
        return None
    return text or None


def _collect_block_scalar(lines: list[str], start: int, parent_indent: int, style: str) -> tuple[str | None, int]:
    collected: list[str] = []
    index = start
    while index < len(lines):
        raw = lines[index]
        if raw.strip() and _indent_of(raw) <= parent_indent:
            break
        collected.append(raw.strip())
        index += 1
    while collected and collected[-1] == "":
        collected.pop()
    if style.startswith(">"):
        value = " ".join(part for part in collected if part)
    else:
        value = "\n".join(collected)
    return (value or None), index


def parse_credentials_refs(text: str) -> dict[str, str]:
    """Extract ``refs`` entries from DSH credentials YAML text.

    Only scalar reference values are returned. Unknown YAML features are
    ignored rather than guessed, and malformed input yields an empty mapping.
    """
    refs: dict[str, str] = {}
    lines = str(text or "").lstrip("\ufeff").splitlines()
    in_refs = False
    refs_indent = -1
    index = 0
    if not lines:
        return refs
    while index < len(lines):
        raw = lines[index]
        stripped = raw.strip()
        if not stripped or stripped.startswith("#") or stripped in {"---", "..."}:
            index += 1
            continue
        indent = _indent_of(raw)
        top = _TOP_LEVEL_RE.match(raw) if indent == 0 else None
        if top is not None:
            key = top.group(1)
            rest = top.group(2).strip()
            if key == "refs":
                rest_no_comment = _strip_plain_comment(rest).strip()
                in_refs = rest_no_comment == ""
                refs_indent = -1
            else:
                in_refs = False
            index += 1
            continue
        if not in_refs:
            index += 1
            continue
        if refs_indent == -1:
            refs_indent = indent
        if indent < refs_indent:
            in_refs = False
            index += 1
            continue
        if indent > refs_indent:
            index += 1
            continue
        entry = _REF_ENTRY_RE.match(stripped)
        if entry is None or not _KEY_LINE_RE.match(entry.group(1)):
            index += 1
            continue
        name = entry.group(1)
        rest = entry.group(2).strip()
        if rest in {"|", ">", "|-", ">-", "|+", ">+", "|2-", ">2-"}:
            value, index = _collect_block_scalar(lines, index + 1, refs_indent, rest)
            if value:
                refs[name] = value
            continue
        value = _parse_scalar(rest)
        if value:
            refs[name] = value
        index += 1
    return refs


@lru_cache(maxsize=8)
def _load_refs_cached(path_text: str, mtime_ns: int, size: int) -> tuple[tuple[str, str], ...]:
    del mtime_ns, size  # part of the cache key only; reloaded when the file changes
    text = Path(path_text).read_text(encoding="utf-8")
    refs = parse_credentials_refs(text)
    return tuple(sorted(refs.items()))


def load_credentials_refs(path: Path | None = None) -> tuple[dict[str, str] | None, str | None]:
    """Return (refs, error). ``refs`` is a cache-backed copy safe for read-only use."""
    target = Path(path) if path is not None else credentials_path()
    try:
        stat = target.stat()
    except FileNotFoundError:
        return None, f"DSH credentials file not found: {target}"
    except OSError as exc:
        return None, f"DSH credentials file is not accessible: {target} ({type(exc).__name__})"
    if not target.is_file():
        return None, f"DSH credentials path is not a file: {target}"
    try:
        cached = _load_refs_cached(str(target), int(stat.st_mtime_ns), int(stat.st_size))
    except (OSError, UnicodeError) as exc:
        return None, f"DSH credentials file could not be read: {target} ({type(exc).__name__})"
    return dict(cached), None


def lookup_credential_ref(ref_name: str, *, credentials_file: Path | None = None) -> CredentialLookup:
    """Read only ``refs.<ref_name>`` from the DSH credentials file."""
    name = (ref_name or "").strip()
    target = Path(credentials_file) if credentials_file is not None else credentials_path()
    if not name:
        return CredentialLookup(
            value=None, path=str(target), ref=None, error="Credential ref name is empty", reason="empty_ref"
        )
    refs, error = load_credentials_refs(target)
    if refs is None:
        detail = error or f"DSH credentials file is unavailable: {target}"
        if "not found" in detail:
            reason = "credentials_file_missing"
        elif "not accessible" in detail:
            reason = "credentials_file_unreadable"
        elif "not a file" in detail:
            reason = "credentials_file_unreadable"
        else:
            reason = "credentials_file_unreadable"
        return CredentialLookup(
            value=None,
            path=str(target),
            ref=name,
            error=detail,
            reason=reason,
        )
    value = refs.get(name)
    if not value:
        return CredentialLookup(
            value=None,
            path=str(target),
            ref=name,
            error=f"refs.{name} is missing from the DSH credentials file: {target}",
            reason="ref_missing",
        )
    return CredentialLookup(value=value, path=str(target), ref=name, error=None, reason=None)


def read_credential_ref(ref_name: str, *, credentials_file: Path | None = None) -> str | None:
    """Convenience wrapper returning only the value (or None). Never logs the value."""
    return lookup_credential_ref(ref_name, credentials_file=credentials_file).value


def clear_credentials_cache() -> None:
    """Drop the in-process parsed-refs cache (used by tests after rewriting a fake file)."""
    _load_refs_cached.cache_clear()
