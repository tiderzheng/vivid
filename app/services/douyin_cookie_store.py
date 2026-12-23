from __future__ import annotations

import json
import os
import shutil
import subprocess
import tempfile
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from ..exceptions import VividError
from .douyin_browser import find_browser_executable
from .runtime_temp import configure_project_temp

_COOKIE_FILE = Path("configs") / "secrets" / "douyin_cookie.json"
_REQUIRED_COOKIE_KEYS = {"ttwid", "odin_tt", "passport_csrf_token"}
_ANONYMOUS_COOKIE_TIMEOUT_MS = 60_000


@dataclass(slots=True)
class DouyinBrowserSession:
    cookies: dict[str, str]
    user_agent: str
    cookie_records: list[dict[str, Any]] = field(default_factory=list)


def douyin_cookie_path() -> Path:
    override = os.environ.get("VIVID_DOUYIN_COOKIE_FILE")
    if override:
        return Path(override).expanduser().resolve()
    return Path(__file__).resolve().parents[2] / _COOKIE_FILE


def load_douyin_cookies() -> dict[str, str]:
    path = douyin_cookie_path()
    if not path.exists():
        return {}
    try:
        payload: Any = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise VividError(f"Douyin cookie file cannot be read: {path}") from exc
    cookies = payload.get("cookies", payload) if isinstance(payload, dict) else {}
    if not isinstance(cookies, dict):
        return {}
    return {
        str(key): str(value)
        for key, value in cookies.items()
        if str(key).strip() and value is not None and str(value).strip()
    }


def save_douyin_cookies(cookies: dict[str, str], *, path: Path | None = None) -> Path:
    clean = {
        str(key): str(value)
        for key, value in cookies.items()
        if str(key).strip() and value is not None and str(value).strip()
    }
    missing = _REQUIRED_COOKIE_KEYS - clean.keys()
    if missing:
        raise VividError(f"Douyin cookies are incomplete; missing: {', '.join(sorted(missing))}")
    target = (path or douyin_cookie_path()).expanduser().resolve()
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(json.dumps({"cookies": clean}, ensure_ascii=False, indent=2), encoding="utf-8")
    if os.name != "nt":
        os.chmod(target, 0o600)
    return target


def cookie_header(cookies: dict[str, str] | None = None) -> str | None:
    values = cookies if cookies is not None else load_douyin_cookies()
    header = "; ".join(f"{key}={value}" for key, value in values.items())
    return header or None


def find_edge_executable() -> str | None:
    candidates = [
        shutil.which("msedge"),
        os.environ.get("PROGRAMFILES(X86)"),
        os.environ.get("PROGRAMFILES"),
        r"C:\Program Files (x86)",
        r"C:\Program Files",
    ]
    for root in candidates:
        if not root:
            continue
        path = Path(root)
        if path.name.lower() == "msedge.exe" and path.exists():
            return str(path)
        candidate = path / "Microsoft" / "Edge" / "Application" / "msedge.exe"
        if candidate.exists():
            return str(candidate)
    return None


def create_anonymous_douyin_session(source: str) -> DouyinBrowserSession:
    """Create the fresh anonymous browser cookies required by Douyin's web API."""
    failures: list[str] = []
    try:
        return _create_anonymous_session_with_playwright(source)
    except Exception as exc:  # noqa: BLE001
        failures.append(f"Playwright: {exc}")

    # Legacy fallback: raw CDP has no stealth patches, so Douyin's challenge
    # usually rejects it. Kept for machines where Playwright is unavailable.
    try:
        return _create_anonymous_session_with_edge_cdp(source)
    except Exception as exc:  # noqa: BLE001
        failures.append(f"Edge CDP: {exc}")
    raise VividError("Douyin anonymous cookie refresh failed. " + " | ".join(failures))


def _create_anonymous_session_with_edge_cdp(source: str) -> DouyinBrowserSession:
    edge = find_edge_executable()
    if not edge:
        raise VividError("Microsoft Edge was not found.")

    try:
        import requests
        from websockets.sync.client import connect
    except ImportError as exc:
        raise VividError("the bundled HTTP/WebSocket runtime is unavailable") from exc

    creationflags = getattr(subprocess, "CREATE_NEW_PROCESS_GROUP", 0) if os.name == "nt" else 0
    temp_root = configure_project_temp()
    with tempfile.TemporaryDirectory(
        dir=temp_root,
        prefix="vivid-douyin-edge-",
        ignore_cleanup_errors=True,
    ) as profile_dir:
        process = subprocess.Popen(  # noqa: S603
            [
                edge,
                "--headless=new",
                "--disable-gpu",
                "--disable-extensions",
                "--no-first-run",
                "--no-default-browser-check",
                "--remote-debugging-port=0",
                f"--user-data-dir={profile_dir}",
                "about:blank",
            ],
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            creationflags=creationflags,
        )
        try:
            active_port = Path(profile_dir) / "DevToolsActivePort"
            deadline = time.monotonic() + 15
            while time.monotonic() < deadline and not active_port.exists():
                if process.poll() is not None:
                    raise VividError(f"Edge exited before DevTools started ({process.returncode}).")
                time.sleep(0.1)
            if not active_port.exists():
                raise VividError("Edge DevTools did not start within 15 seconds.")

            port = active_port.read_text(encoding="utf-8").splitlines()[0]
            http = requests.Session()
            http.trust_env = False
            targets = http.get(f"http://127.0.0.1:{port}/json/list", timeout=5).json()
            websocket_url = next(
                str(item["webSocketDebuggerUrl"])
                for item in targets
                if item.get("type") == "page" and item.get("webSocketDebuggerUrl")
            )
            with connect(
                websocket_url,
                open_timeout=5,
                proxy=None,
                max_size=8 * 1024 * 1024,
            ) as socket:
                sequence = [0]
                _cdp_command(socket, sequence, "Page.enable")
                _cdp_command(socket, sequence, "Network.enable")
                _cdp_command(socket, sequence, "Page.navigate", {"url": source})

                cookie_records: list[dict[str, Any]] = []
                deadline = time.monotonic() + 20
                while time.monotonic() < deadline:
                    payload = _cdp_command(socket, sequence, "Network.getAllCookies")
                    cookie_records = [
                        dict(item)
                        for item in payload.get("cookies", [])
                        if "douyin.com" in str(item.get("domain", ""))
                        and item.get("name")
                        and item.get("value")
                    ]
                    names = {str(item.get("name")) for item in cookie_records}
                    if {"ttwid", "odin_tt"} <= names:
                        break
                    time.sleep(0.5)
                user_agent_payload = _cdp_command(
                    socket,
                    sequence,
                    "Runtime.evaluate",
                    {"expression": "navigator.userAgent"},
                )
                user_agent = str(
                    ((user_agent_payload.get("result") or {}).get("value")) or ""
                )
        finally:
            process.terminate()
            try:
                process.wait(timeout=5)
            except subprocess.TimeoutExpired:
                process.kill()
                try:
                    process.wait(timeout=5)
                except subprocess.TimeoutExpired:
                    pass

    return _browser_session_from_records(cookie_records, user_agent)


def _cdp_command(socket, sequence: list[int], method: str, params: dict[str, Any] | None = None) -> dict[str, Any]:
    sequence[0] += 1
    request_id = sequence[0]
    socket.send(json.dumps({"id": request_id, "method": method, "params": params or {}}))
    deadline = time.monotonic() + 10
    while time.monotonic() < deadline:
        message = json.loads(socket.recv(timeout=max(0.1, deadline - time.monotonic())))
        if message.get("id") != request_id:
            continue
        if message.get("error"):
            raise VividError(f"Edge DevTools {method} failed: {message['error']}")
        result = message.get("result")
        return result if isinstance(result, dict) else {}
    raise VividError(f"Edge DevTools {method} timed out.")


def _create_anonymous_session_with_playwright(source: str) -> DouyinBrowserSession:
    try:
        from playwright.sync_api import sync_playwright
    except ImportError as exc:
        raise VividError(
            "Douyin cookie refresh requires Playwright. Install it with `pip install playwright`."
        ) from exc

    try:
        configure_project_temp()
        with sync_playwright() as playwright:
            launch_options: dict[str, Any] = {"headless": True}
            browser_binary = find_browser_executable()
            if browser_binary:
                launch_options["executable_path"] = browser_binary
            browser = playwright.chromium.launch(**launch_options)
            try:
                context = browser.new_context(locale="zh-CN")
                page = context.new_page()
                page.goto(
                    source,
                    wait_until="domcontentloaded",
                    timeout=_ANONYMOUS_COOKIE_TIMEOUT_MS,
                )
                # The short-link landing page redirects once more after DOM load.
                # odin_tt is normally issued by that second navigation.
                deadline = time.monotonic() + 12
                while time.monotonic() < deadline:
                    cookie_names = {item.get("name") for item in context.cookies()}
                    if {"ttwid", "odin_tt"} <= cookie_names:
                        break
                    page.wait_for_timeout(500)
                user_agent = str(page.evaluate("navigator.userAgent"))
                state = context.storage_state()
            finally:
                browser.close()
    except Exception as exc:  # noqa: BLE001
        raise VividError(f"Douyin anonymous cookie refresh failed: {exc}") from exc

    cookie_records = [
        dict(item)
        for item in state.get("cookies", [])
        if "douyin.com" in str(item.get("domain", "")) and item.get("name") and item.get("value")
    ]
    return _browser_session_from_records(cookie_records, user_agent)


def _browser_session_from_records(
    cookie_records: list[dict[str, Any]],
    user_agent: str,
) -> DouyinBrowserSession:
    cookies = {
        str(item.get("name")): str(item.get("value"))
        for item in cookie_records
        if item.get("name") and item.get("value")
    }
    missing = {"ttwid", "odin_tt"} - cookies.keys()
    if missing:
        raise VividError(
            f"Douyin browser did not issue the required anonymous cookies: {', '.join(sorted(missing))}"
        )
    return DouyinBrowserSession(
        cookies=cookies,
        user_agent=user_agent,
        cookie_records=cookie_records,
    )


async def capture_douyin_cookies() -> Path:
    try:
        from playwright.async_api import async_playwright
    except ImportError as exc:
        raise VividError(
            "Douyin login requires Playwright. Install it with `pip install playwright` "
            "then run `python -m playwright install chromium`."
        ) from exc

    configure_project_temp()
    async with async_playwright() as playwright:
        launch_options: dict[str, Any] = {"headless": False}
        browser_binary = find_browser_executable()
        if browser_binary:
            launch_options["executable_path"] = browser_binary
        browser = await playwright.chromium.launch(**launch_options)
        context = await browser.new_context(locale="zh-CN")
        page = await context.new_page()
        await page.goto("https://www.douyin.com/", wait_until="domcontentloaded", timeout=120_000)
        print("请在打开的浏览器窗口中完成抖音登录，确认首页已显示登录状态后回到终端按回车。")
        await __import__("asyncio").to_thread(input)
        state = await context.storage_state()
        await context.close()
        await browser.close()

    cookies = {
        str(item.get("name")): str(item.get("value"))
        for item in state.get("cookies", [])
        if "douyin.com" in str(item.get("domain", "")) and item.get("name") and item.get("value")
    }
    return save_douyin_cookies(cookies)
