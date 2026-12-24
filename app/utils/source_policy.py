from __future__ import annotations

"""Canonical source-string policy shared by request validation, platform detection and adapters.

``normalize_source`` is idempotent and conservative:

* surrounding whitespace and trailing sentence punctuation (ASCII and CJK) are
  stripped;
* when the text is pasted share text or a Markdown link, the first http(s) URL
  inside it is extracted (Douyin shares, "watch this <url>" messages);
* tracking query parameters are removed (``utm_*``, ``spm_id_from``,
  ``vd_source``, share/fbclid style trackers, ...) while identity parameters
  such as ``bvid`` / ``v`` / ``p`` / ``t`` / ``list`` are kept;
* Bilibili video URLs are canonicalised to ``https://www.bilibili.com/video/<id>``
  (BV/av id preserved, trailing slash dropped, mobile/www hosts unified);
* local filesystem paths and other non-URL tokens are only whitespace-trimmed.
"""

import re
from urllib.parse import parse_qsl, urlencode, urlsplit, urlunsplit

_URL_RE = re.compile(r"https?://[^\s<>\"'\[\]()（）【】《》「」『』]+", re.IGNORECASE)
_TRAILING_PUNCTUATION = " \t\r\n\u3000.,!?;:，。！？；：、）】》」』”’\"'`>"

# Trackers that are never part of a resource identity, on any host.
_GENERIC_TRACKING_EXACT = frozenset(
    {
        "spm_id_from",
        "spm_id_to",
        "vd_source",
        "fbclid",
        "gclid",
        "msclkid",
        "mc_cid",
        "mc_eid",
        "igshid",
        "yclid",
        "_hsenc",
        "_hsmi",
        "ref_src",
        "ref_url",
        "si",
        "feature",
        "trk",
        "tracking_id",
        "trackingid",
    }
)
_GENERIC_TRACKING_PREFIXES = ("utm_", "spm_", "vd_", "mc_", "hsa_", "mkt_", "oly_", "vero_", "pk_")

# Additional Bilibili-specific trackers (share/tracking parameters).
_BILIBILI_TRACKING_EXACT = _GENERIC_TRACKING_EXACT | frozenset(
    {
        "from",
        "from_source",
        "from_spm_id",
        "from_client",
        "from_view",
        "from_scene",
        "from_channel",
        "share_source",
        "share_medium",
        "share_plat",
        "share_session_id",
        "share_tag",
        "share_from",
        "share_times",
        "share_id",
        "share_token",
        "bbid",
        "ts",
        "timestamp",
        "unique_k",
        "trackid",
        "web_location",
        "spmid",
        "seid",
        "mid",
        "up_id",
        "is_story_h5",
        "is_story",
        "plat_id",
        "buvid",
        "buvid3",
        "buvid4",
        "broadcast_type",
        "live_from",
        "visit_id",
        "scene",
        "subscene",
    }
)
_BILIBILI_TRACKING_PREFIXES = _GENERIC_TRACKING_PREFIXES + ("buvid", "bb_", "share_", "from_", "spm_", "vd_")

_BILIBILI_CANONICAL_HOSTS = frozenset({"bilibili.com", "m.bilibili.com", "www.bilibili.com", "www.m.bilibili.com"})
_BILIBILI_VIDEO_PATH = re.compile(r"^/video/(BV[0-9A-Za-z]+|av[0-9]+)/?$")


def _strip_trailing_punctuation(text: str) -> str:
    return str(text or "").rstrip(_TRAILING_PUNCTUATION)


def _is_tracking_param(name: str, *, bilibili: bool) -> bool:
    key = str(name or "").strip().lower()
    if not key:
        return False
    exact = _BILIBILI_TRACKING_EXACT if bilibili else _GENERIC_TRACKING_EXACT
    prefixes = _BILIBILI_TRACKING_PREFIXES if bilibili else _GENERIC_TRACKING_PREFIXES
    if key in exact:
        return True
    return any(key.startswith(prefix) for prefix in prefixes)


def _canonical_bilibili_host(host: str) -> str | None:
    lowered = host.lower()
    if lowered in _BILIBILI_CANONICAL_HOSTS:
        return "www.bilibili.com"
    return None


def normalize_source(source: str) -> str:
    """Return the canonical, idempotent form of a task source string."""
    raw = str(source or "").strip()
    if not raw:
        return raw
    lowered = raw.lower()
    if lowered.startswith("http://") or lowered.startswith("https://"):
        candidate = raw
    else:
        match = _URL_RE.search(raw)
        if not match:
            # A local path or a bare token: only whitespace was trimmed.
            return raw
        candidate = match.group(0)
    candidate = _strip_trailing_punctuation(candidate)
    if not candidate:
        return candidate
    try:
        parts = urlsplit(candidate)
        host = (parts.hostname or "").lower()
        port = parts.port
    except ValueError:
        return candidate
    if parts.scheme.lower() not in {"http", "https"} or not host:
        return candidate
    scheme = parts.scheme.lower()
    netloc = host
    bilibili_host = _canonical_bilibili_host(host)
    is_bilibili = bilibili_host is not None or host.endswith(".bilibili.com") or host in {"b23.tv", "bili2233.cn"}
    path = parts.path or "/"
    if is_bilibili:
        scheme = "https"
        if bilibili_host is not None:
            netloc = bilibili_host
        else:
            netloc = host
        video_match = _BILIBILI_VIDEO_PATH.match(path)
        if video_match:
            # BV id / av id is case-sensitive and stays untouched; the trailing
            # slash is not part of the identity.
            path = f"/video/{video_match.group(1)}"
    if port is not None and not ((scheme == "http" and port == 80) or (scheme == "https" and port == 443)):
        netloc = f"{netloc}:{port}"
    query_pairs: list[tuple[str, str]] = []
    if parts.query:
        for key, value in parse_qsl(parts.query, keep_blank_values=True):
            if _is_tracking_param(key, bilibili=is_bilibili):
                continue
            query_pairs.append((key, value))
    query = urlencode(query_pairs, doseq=True)
    return urlunsplit((scheme, netloc, path, query, ""))


def is_http_url(value: str) -> bool:
    """True when ``value`` is an http(s) URL (not a local path or token)."""
    lowered = str(value or "").strip().lower()
    return lowered.startswith("http://") or lowered.startswith("https://")
