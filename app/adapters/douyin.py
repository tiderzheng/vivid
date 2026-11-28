from __future__ import annotations

import os
import re
import shutil
import subprocess
from pathlib import Path

from ..constants import MEDIA_EXTS
from ..exceptions import VividError
from ..services.douyin_browser import download_media_file, fetch_video_info
from ..services.douyin_cookie_store import (
    cookie_header,
    create_anonymous_douyin_session,
    load_douyin_cookies,
)
from ..services.media_store import newest_file
from ..utils.subprocess_utils import run_command
from .ytdlp import YtDlpAdapter

_TITLE_FETCH_TIMEOUT_SECONDS = 8


class DouyinAdapter:
    def __init__(self, script_path: Path | None = None) -> None:
        self.script_path = script_path

    def get_video_title(self, source: str) -> str | None:
        """获取抖音视频标题，用于项目命名"""
        source = _normalize_source(source)
        errors: list[str] = []
        try:
            info = fetch_video_info(source)
        except Exception as exc:  # noqa: BLE001
            errors.append(f"browser: {exc}")
        else:
            if info.title:
                return info.title
            errors.append("browser: empty title")
        try:
            return self._title_from_helper(source)
        except Exception as exc:  # noqa: BLE001
            errors.append(f"helper: {exc}")
        raise VividError("Douyin title fetch failed. " + " | ".join(errors))

    def download_media(self, source: str, workdir: Path) -> Path:
        source = _normalize_source(source)
        outdir = workdir / "media" / "douyin"
        outdir.mkdir(parents=True, exist_ok=True)
        errors: list[str] = []

        # The share page no longer ships `videoInfoRes`, so the helper parser is dead
        # for every new video. A real browser session is what Douyin's detail API
        # accepts today: it solves the `__ac_signature` challenge and then hands back
        # the playable CDN URLs.
        try:
            info = fetch_video_info(source)
        except Exception as exc:  # noqa: BLE001
            errors.append(f"browser: {exc}")
        else:
            try:
                return download_media_file(info, outdir / f"{info.aweme_id}.mp4")
            except Exception as exc:  # noqa: BLE001
                errors.append(f"browser download: {exc}")

        try:
            return self._download_with_helper(source, outdir)
        except Exception as exc:  # noqa: BLE001
            errors.append(f"helper: {exc}")

        try:
            return self._download_with_ytdlp(source, workdir, outdir)
        except Exception as exc:  # noqa: BLE001
            errors.append(f"yt-dlp: {exc}")

        raise VividError("Douyin download failed. " + " | ".join(errors))

    def _title_from_helper(self, source: str) -> str | None:
        script_path = _resolve_script_path(self.script_path)
        if shutil.which("node") is None:
            raise VividError("Missing runtime dependency: node. Douyin title fetch requires Node.js.")
        try:
            result = subprocess.run(
                ["node", str(script_path), "info", source],
                capture_output=True,
                text=True,
                encoding="utf-8",
                errors="replace",
                cwd=script_path.parent,
                timeout=_TITLE_FETCH_TIMEOUT_SECONDS,
            )
        except subprocess.TimeoutExpired as exc:
            raise VividError(
                f"Douyin title fetch timed out after {_TITLE_FETCH_TIMEOUT_SECONDS} seconds."
            ) from exc
        except OSError as exc:
            raise VividError(f"Douyin title fetch failed to start: {exc}") from exc

        if result.returncode != 0:
            detail = _probe_error_detail(result.stdout, result.stderr)
            raise VividError(f"Douyin title fetch failed. {detail}")

        return _parse_title_from_output(result.stdout)

    def _download_with_helper(self, source: str, outdir: Path) -> Path:
        if shutil.which("node") is None:
            raise VividError("Missing runtime dependency: node.")
        script_path = _resolve_script_path(self.script_path)
        run_command(
            ["node", str(script_path), "download", source, "-o", str(outdir)],
            cwd=script_path.parent,
            retries=2,
        )
        return _require_downloaded_media(outdir)

    def _download_with_ytdlp(self, source: str, workdir: Path, outdir: Path) -> Path:
        """yt-dlp can still use the web-detail API, but it needs fresh browser cookies.

        Prefer saved login cookies, then create an ephemeral anonymous session without
        touching the user's browser profile.
        """
        errors: list[str] = []
        saved_cookies = load_douyin_cookies()
        if saved_cookies:
            try:
                YtDlpAdapter().download_media(
                    source,
                    workdir,
                    subdir="douyin",
                    cookies=_scoped_cookie_records(saved_cookies),
                )
            except Exception as error:  # noqa: BLE001
                errors.append(f"saved-cookie: {error}")
            else:
                return _require_downloaded_media(outdir)
        try:
            browser_session = create_anonymous_douyin_session(source)
            YtDlpAdapter().download_media(
                source,
                workdir,
                subdir="douyin",
                cookies=browser_session.cookie_records or None,
                cookie=(
                    None
                    if browser_session.cookie_records
                    else cookie_header(browser_session.cookies)
                ),
                http_headers={
                    "User-Agent": browser_session.user_agent,
                    "Referer": "https://www.douyin.com/",
                },
            )
        except Exception as error:  # noqa: BLE001
            errors.append(f"anonymous-browser: {error}")
        else:
            return _require_downloaded_media(outdir)

        browser = _browser_override(os.environ.get("VIVID_DOUYIN_COOKIES_FROM_BROWSER"))
        if browser:
            try:
                YtDlpAdapter().download_media(
                    source,
                    workdir,
                    subdir="douyin",
                    cookies_from_browser=browser,
                )
            except Exception as error:  # noqa: BLE001
                errors.append(f"{browser}: {error}")
            else:
                return _require_downloaded_media(outdir)
        raise VividError(" | ".join(errors) or "yt-dlp fallback was not attempted.")


def _require_downloaded_media(outdir: Path) -> Path:
    media_path = newest_file(outdir, MEDIA_EXTS)
    if not media_path:
        raise VividError("Douyin downloader completed but no media file was produced.")
    return media_path


def _resolve_script_path(script_path: Path | None) -> Path:
    candidate = (script_path or _default_script_path()).expanduser().resolve()
    if not candidate.exists():
        raise VividError(f"Douyin helper script not found: {candidate}")
    return candidate


def _default_script_path() -> Path:
    repo_root = Path(__file__).resolve().parents[2]
    return repo_root / "tools" / "douyin" / "douyin.js"


def _parse_title_from_output(output: str) -> str | None:
    for line in output.splitlines():
        text = line.strip()
        if not text:
            continue
        match = re.search(r"标题[:：]\s*(.+)$", text)
        if match:
            title = match.group(1).strip()
            if title:
                return title
    return None


def _probe_error_detail(stdout: str, stderr: str) -> str:
    for candidate in [(stderr or "").strip(), (stdout or "").strip()]:
        if candidate:
            return candidate.splitlines()[-1].strip()
    return "helper returned a non-zero exit code."


def _normalize_source(source: str) -> str:
    """Extract a clean Douyin URL from pasted share text or Markdown links."""
    match = re.search(r"https?://[^\s<>\[\]()]+", source)
    if not match:
        return source.strip()
    return match.group(0).rstrip(".,!?;:，。！？；：）】》")


def _browser_override(override: str | None) -> str | None:
    """Use browser-profile cookies only when the user explicitly opts in."""
    if not override:
        return None
    preferred = override.strip().lower()
    return preferred or None


def _scoped_cookie_records(cookies: dict[str, str]) -> list[dict[str, object]]:
    return [
        {
            "name": name,
            "value": value,
            "domain": ".douyin.com",
            "path": "/",
            "secure": True,
        }
        for name, value in cookies.items()
    ]
