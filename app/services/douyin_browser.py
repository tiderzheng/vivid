from __future__ import annotations

import os
import re
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import requests

from ..exceptions import VividError
from ..utils.logging_utils import log_event
from .runtime_temp import configure_project_temp

DETAIL_API_PATH = "/aweme/v1/web/aweme/detail/"

_DETAIL_FETCH_JS = """async (awemeId) => {
  try {
    const response = await fetch(
      `/aweme/v1/web/aweme/detail/?aweme_id=${awemeId}&aid=6383`,
      { credentials: 'include' },
    );
    const text = await response.text();
    if (!response.ok) {
      return { status: response.status, detail: null, error: text.slice(0, 160) };
    }
    let payload = null;
    try {
      payload = JSON.parse(text);
    } catch (error) {
      return { status: response.status, detail: null, error: 'invalid JSON' };
    }
    return { status: response.status, detail: (payload && payload.aweme_detail) || null };
  } catch (error) {
    return { status: 0, detail: null, error: String(error) };
  }
}"""

_DESKTOP_USER_AGENT = (
    "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 "
    "(KHTML, like Gecko) Chrome/139.0.0.0 Safari/537.36"
)

_WINDOWS_BROWSER_CANDIDATES = (
    r"C:\Program Files\Google\Chrome\Application\chrome.exe",
    r"C:\Program Files (x86)\Google\Chrome\Application\chrome.exe",
    r"C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe",
    r"C:\Program Files\Microsoft\Edge\Application\msedge.exe",
)

_AWEME_ID_RE = re.compile(r"(?:/video|/note|/share/video|/share/note)/(\d{6,25})")
_AWEME_MODAL_RE = re.compile(r"modal_id=(\d{6,25})")
_AWEME_BARE_RE = re.compile(r"^(\d{6,25})$")

_DEFAULT_TIMEOUT_SECONDS = 90.0
_CACHE_TTL_SECONDS = 300.0
_MAX_PLAY_URLS = 8
_INFO_CACHE: dict[str, tuple[float, DouyinVideoInfo]] = {}

# Douyin answers the first detail call from a cold browser with a 403 until its
# `__ac_signature` challenge finishes, so the fetch is retried for a while.
_FETCH_RETRY_INTERVAL_MS = 1500
_PER_CALL_TIMEOUT_MS = 20_000


@dataclass(slots=True)
class DouyinVideoInfo:
    """Everything the downloader needs from one Douyin work detail."""

    aweme_id: str
    title: str
    play_urls: list[str] = field(default_factory=list)
    fallback_urls: list[str] = field(default_factory=list)
    author: str | None = None
    duration_ms: int | None = None

    @property
    def duration_seconds(self) -> float | None:
        if not self.duration_ms:
            return None
        return round(self.duration_ms / 1000, 3)

    @property
    def media_urls(self) -> list[str]:
        return [*self.play_urls, *self.fallback_urls]

    def to_payload(self) -> dict[str, Any]:
        return {
            "aweme_id": self.aweme_id,
            "title": self.title,
            "author": self.author,
            "duration_ms": self.duration_ms,
            "media_urls": self.media_urls,
        }


def find_browser_executable(preferred: str | None = None) -> str | None:
    """Return a Chromium-based browser that can execute Douyin's challenge script."""
    choice = (preferred or os.environ.get("VIVID_DOUYIN_BROWSER") or "auto").strip()
    if not choice or choice.lower() in {"auto", "default"}:
        pass
    elif choice.lower() in {"off", "none", "disabled"}:
        return None
    else:
        candidate = Path(choice).expanduser()
        if candidate.is_file():
            return str(candidate)
        named = _named_browser(choice)
        if named:
            return named
    for path in _WINDOWS_BROWSER_CANDIDATES:
        if Path(path).is_file():
            return path
    return None


def _named_browser(name: str) -> str | None:
    lowered = name.strip().lower().removesuffix(".exe")
    if lowered.startswith("chrome"):
        for path in _WINDOWS_BROWSER_CANDIDATES[:2]:
            if Path(path).is_file():
                return path
    if lowered.startswith("edge") or lowered.startswith("msedge"):
        for path in _WINDOWS_BROWSER_CANDIDATES[2:]:
            if Path(path).is_file():
                return path
    return None


def resolve_aweme_id(source: str) -> str:
    """Extract the numeric aweme id from a share link, short link, or pasted share text."""
    text = _extract_url(source)
    for pattern in (_AWEME_ID_RE, _AWEME_MODAL_RE):
        match = pattern.search(text)
        if match:
            return match.group(1)
    bare = _AWEME_BARE_RE.match(text.strip())
    if bare:
        return bare.group(1)
    if not text.lower().startswith(("http://", "https://")):
        raise VividError(f"Unsupported Douyin source: {source[:120]}")
    try:
        response = requests.get(
            text,
            headers={"User-Agent": _DESKTOP_USER_AGENT},
            timeout=20,
            allow_redirects=True,
        )
    except requests.RequestException as exc:
        raise VividError(f"Douyin short link could not be resolved: {exc}") from exc
    for pattern in (_AWEME_ID_RE, _AWEME_MODAL_RE):
        match = pattern.search(response.url) or pattern.search(response.text[:20000])
        if match:
            return match.group(1)
    raise VividError(f"Douyin short link did not resolve to a video id: {response.url}")


def fetch_video_info(
    source: str,
    *,
    timeout: float | None = None,
    headless: bool | None = None,
    browser_path: str | None = None,
) -> DouyinVideoInfo:
    """Read one Douyin video's title and playable URLs through a real browser session."""
    aweme_id = resolve_aweme_id(source)
    cached = _INFO_CACHE.get(aweme_id)
    if cached and time.monotonic() - cached[0] < _CACHE_TTL_SECONDS:
        return cached[1]

    executable = find_browser_executable(browser_path)
    if not executable:
        raise VividError(
            "Douyin video lookup needs a Chromium-based browser (Chrome or Edge); "
            "none was found."
        )

    resolved_timeout = _timeout_seconds(timeout)
    detail = _fetch_detail_payload(
        aweme_id,
        executable=executable,
        timeout=resolved_timeout,
        headless=_headless(headless),
    )
    info = parse_detail_payload(detail, aweme_id)
    _INFO_CACHE[aweme_id] = (time.monotonic(), info)
    return info


def parse_detail_payload(payload: dict[str, Any], aweme_id: str) -> DouyinVideoInfo:
    """Convert the `aweme_detail` JSON object into a normalized video record."""
    if not isinstance(payload, dict):
        raise VividError("Douyin returned an unexpected detail payload.")
    video = payload.get("video") or {}
    title = str(payload.get("desc") or "").strip()
    play_urls = _ranked_play_urls(video)
    fallback_urls = [
        url for url in _url_list(video.get("download_addr")) if url not in play_urls
    ]
    if not play_urls and not fallback_urls:
        raise VividError("Douyin detail payload did not contain any playable URL.")
    author = (payload.get("author") or {}).get("nickname")
    duration = video.get("duration")
    return DouyinVideoInfo(
        aweme_id=str(payload.get("aweme_id") or aweme_id),
        title=title or f"douyin-{aweme_id}",
        play_urls=play_urls,
        fallback_urls=fallback_urls,
        author=str(author) if author else None,
        duration_ms=int(duration) if isinstance(duration, (int, float)) else None,
    )


def download_media_file(
    info: DouyinVideoInfo,
    destination: Path,
    *,
    timeout: float = 60.0,
) -> Path:
    """Stream the best playable URL for `info` into `destination`."""
    destination.parent.mkdir(parents=True, exist_ok=True)
    errors: list[str] = []
    for index, url in enumerate(info.media_urls):
        try:
            _stream_download(url, destination, timeout=timeout)
        except Exception as exc:  # noqa: BLE001
            errors.append(f"url#{index}: {exc}")
            continue
        log_event(
            "douyin_media_downloaded",
            aweme_id=info.aweme_id,
            size=destination.stat().st_size,
            source=url.split("?", 1)[0],
        )
        return destination
    raise VividError(
        f"Douyin media download failed after {len(info.media_urls)} attempt(s): "
        + "; ".join(errors[:3])
    )


def _extract_url(text: str) -> str:
    """Pull the first URL out of pasted Douyin share text."""
    match = re.search(r"https?://[^\s<>\[\]()]+", text)
    if not match:
        return text.strip()
    return match.group(0).rstrip(".,!?;:，。！？；：）】》")


def _ranked_play_urls(video: dict[str, Any]) -> list[str]:
    """Order playable URLs: default web stream, then the best bit-rate gear, then H.264."""
    mirrors = [
        *_url_list(video.get("play_addr")),
        *_url_list((_best_bit_rate(video) or {}).get("play_addr")),
        *_url_list(video.get("play_addr_h264")),
    ]
    urls: list[str] = []
    for url in mirrors:
        if url not in urls:
            urls.append(url)
    return urls[:_MAX_PLAY_URLS]


def _best_bit_rate(video: dict[str, Any]) -> dict[str, Any] | None:
    gears = [item for item in video.get("bit_rate") or [] if isinstance(item, dict)]
    if not gears:
        return None
    return max(gears, key=lambda item: int(item.get("bit_rate") or 0))


def _url_list(address: Any) -> list[str]:
    if not isinstance(address, dict):
        return []
    return [
        url
        for url in address.get("url_list") or []
        if isinstance(url, str) and url.startswith("http")
    ]


def _stream_download(url: str, destination: Path, *, timeout: float) -> None:
    headers = {
        "User-Agent": _DESKTOP_USER_AGENT,
        "Referer": "https://www.douyin.com/",
    }
    partial = destination.with_suffix(destination.suffix + ".part")
    try:
        with requests.get(url, headers=headers, stream=True, timeout=timeout) as response:
            response.raise_for_status()
            content_type = response.headers.get("Content-Type", "")
            if content_type and "video" not in content_type and "octet-stream" not in content_type:
                raise VividError(f"unexpected content type: {content_type}")
            written = 0
            with partial.open("wb") as handle:
                for chunk in response.iter_content(chunk_size=256 * 1024):
                    if chunk:
                        handle.write(chunk)
                        written += len(chunk)
        if written == 0:
            raise VividError("empty response body")
        partial.replace(destination)
    except Exception:
        partial.unlink(missing_ok=True)
        raise


def _fetch_detail_payload(
    aweme_id: str,
    *,
    executable: str,
    timeout: float,
    headless: bool,
) -> dict[str, Any]:
    try:
        from playwright.sync_api import TimeoutError as PlaywrightTimeoutError
        from playwright.sync_api import sync_playwright
    except ImportError as exc:
        raise VividError(
            "Douyin video lookup requires Playwright. Install it with "
            "`pip install playwright` (no browser download is needed when Chrome or Edge "
            "is installed)."
        ) from exc

    configure_project_temp()
    deadline = time.monotonic() + timeout
    last_error = "no detail payload"
    page_url = f"https://www.douyin.com/video/{aweme_id}"
    timeout_ms = int(timeout * 1000)
    log_event("douyin_browser_start", aweme_id=aweme_id, browser=Path(executable).name,
              headless=headless)
    with sync_playwright() as playwright:
        browser = playwright.chromium.launch(
            headless=headless,
            executable_path=executable,
            args=[
                "--disable-blink-features=AutomationControlled",
                "--disable-background-networking",
                "--mute-audio",
                "--no-first-run",
                "--no-default-browser-check",
            ],
            timeout=timeout_ms,
        )
        try:
            context = browser.new_context(
                locale="zh-CN",
                user_agent=_DESKTOP_USER_AGENT,
                viewport={"width": 1280, "height": 900},
            )
            page = context.new_page()
            page.set_default_timeout(_PER_CALL_TIMEOUT_MS)
            page.goto(page_url, wait_until="domcontentloaded", timeout=timeout_ms)
            while time.monotonic() < deadline:
                try:
                    result = page.evaluate(_DETAIL_FETCH_JS, aweme_id)
                except PlaywrightTimeoutError:
                    last_error = "detail request timed out"
                    result = None
                except Exception as exc:  # noqa: BLE001
                    last_error = f"detail request failed: {exc}"
                    result = None
                detail = (result or {}).get("detail")
                if isinstance(detail, dict):
                    return detail
                if result is not None:
                    last_error = str(result.get("error") or result.get("status") or last_error)
                page.wait_for_timeout(_FETCH_RETRY_INTERVAL_MS)
        finally:
            browser.close()
    raise VividError(
        f"Douyin did not return video detail for {aweme_id} within {timeout:.0f}s "
        f"({last_error})."
    )


def _timeout_seconds(value: float | None) -> float:
    if value is not None:
        return max(5.0, float(value))
    raw = os.environ.get("VIVID_DOUYIN_BROWSER_TIMEOUT")
    if raw:
        try:
            return max(5.0, float(raw))
        except ValueError:
            pass
    return _DEFAULT_TIMEOUT_SECONDS


def _headless(value: bool | None) -> bool:
    if value is not None:
        return value
    raw = (os.environ.get("VIVID_DOUYIN_BROWSER_HEADLESS") or "").strip().lower()
    if raw in {"0", "false", "no", "off"}:
        return False
    return True
