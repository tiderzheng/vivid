from __future__ import annotations

import re
from pathlib import Path

from ..constants import MEDIA_EXTS
from ..utils.source_policy import normalize_source

_DRIVE_PREFIX = re.compile(r"^[A-Za-z]:")
_URL_SCHEME = re.compile(r"^[A-Za-z][A-Za-z0-9+.\-]*://")
_KNOWN_SITES = (
    ("bilibili", ("bilibili.com", "b23.tv", "bili2233.cn")),
    ("douyin", ("douyin.com", "iesdouyin.com", "v.douyin.com")),
    ("youtube", ("youtube.com", "youtu.be")),
)


def _looks_like_local_path(source: str) -> bool:
    r"""Heuristic: the text is an obvious filesystem path, not a URL or a bare token.

    Windows drive prefix (``D:\...`` / ``D:/...`` / ``D:name``), UNC prefix, any path
    separator, or a known media extension all count. Bare words without a separator and
    without a media extension stay generic.
    """
    text = (source or "").strip()
    if not text:
        return False
    if _DRIVE_PREFIX.match(text) or text.startswith("\\\\") or text.startswith("//"):
        return True
    if "\\" in text or "/" in text:
        return True
    suffix = Path(text).suffix.lower()
    return suffix in MEDIA_EXTS


def detect_platform(source: str, forced_platform: str | None = None) -> str:
    if forced_platform:
        return forced_platform
    # Canonical form: trailing punctuation/whitespace removed, share text
    # reduced to its URL and tracking parameters dropped (F-D-04).  Local
    # paths and bare tokens only lose surrounding whitespace.
    source = normalize_source(source)
    if Path(source).exists():
        return "local"
    lowered = source.lower()
    for platform, needles in _KNOWN_SITES:
        if any(needle in lowered for needle in needles):
            return platform
    if _URL_SCHEME.match(source.strip()):
        # Any explicit URL scheme is a remote/unknown URL, never a local path even when it
        # contains "/" or ends with a media extension.
        return "generic"
    if _looks_like_local_path(source):
        # Obvious local path that does not exist: keep it local so the acquisition layer
        # reports source_not_found instead of handing a drive letter to yt-dlp.
        return "local"
    return "generic"
