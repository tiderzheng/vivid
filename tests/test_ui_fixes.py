from __future__ import annotations

"""t51 (repair round 2) — real-browser regressions for the t38 UI audit findings.

Findings of t38 (auditor-ui) covered here:

* F-UI-01  New-task drawer focus trap: Tab / Shift+Tab cycle inside the dialog,
           SVG ``<use href>`` sprite references are never treated as focusable,
           and Escape / the close button / the opener button hand focus back to
           the control that opened the drawer.
* F-UI-06/07  Long unbroken titles / error text / summaries: the task list grid
           is a bounded ``minmax(0, 1fr)`` track, cards wrap or ellipsize inside
           the task column, never cover the detail column or intercept the
           result tabs (real pointer click), and 360/390/1280/1440/1920 show no
           whole-page horizontal overflow and no column overlap.
* F-UI-04  First visit follows ``prefers-color-scheme`` (light and dark, nothing
           persisted); live OS changes are followed until the user toggles;
           an explicit toggle persists and wins over the OS afterwards; theme
           tokens / status colours / canvas colour stay the original values.
* F-UI-05  Selecting or dropping an unsupported extension or a 0-byte file is
           rejected in the UI with an explicit Chinese error and a disabled
           submit; the backend rejects the same files (400) without creating a
           job or leaving an upload behind; valid mp4 / wav still work.
* F-UI-08  At 390x844 every visible button/link/tab/select/checkbox/radio in the
           task list, the open drawer and the task detail is at least 44x44 px
           (or sits inside an equivalent >=44px label hit area, verified with a
           real pointer click for the list checkbox); layout stays intact.

All tests are offline: real uvicorn on loopback + the local Playwright Chromium,
synthetic files in ``tmp_path`` and the shared fake pipeline runner.  The real
``configs/web_ui/preferences.json`` and ``configs/models/*`` are hashed before
and after every test and must not change.
"""

import contextlib
import hashlib
import json
import os
import re
import time
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest
from fastapi.testclient import TestClient

from app.web import app, get_job_manager
from tests.test_ui_browser import (
    EXAMPLE_CATALOG as _BROWSER_EXAMPLE_CATALOG,
    REAL_CATALOG as _BROWSER_REAL_CATALOG,
    REAL_PREFS as _BROWSER_REAL_PREFS,
    LiveServer,
    _find_local_chromium,
    _isolate_pw_temp,
    build_settings,
    fake_run,
    wait_job,
)

REPO_ROOT = Path(__file__).resolve().parents[1]
REAL_PREFS = REPO_ROOT / "configs" / "web_ui" / "preferences.json"
REAL_CATALOG = REPO_ROOT / "configs" / "models" / "catalog.json"
REAL_CATALOG_EXAMPLE = REPO_ROOT / "configs" / "models" / "catalog.example.json"
DIST = REPO_ROOT / "app" / "web_ui_dist"

# Long unbroken fixtures: an XSS-looking title / error (must be rendered as
# literal text) followed by a 240+ char word with no spaces (must wrap/ellipsize,
# never widen the card).  No script may execute from any of it.
LONG_MARKUP = "<img src=x onerror=\"window.__ui_pwn=1\"><script>window.__ui_pwn=1</script>"
LONG_WORD = "A" * 240
LONG_TITLE = LONG_MARKUP + LONG_WORD + "</script>结束"
LONG_ERROR = "超长错误：" + "<svg onload=\"window.__ui_pwn=1\">" + "E" * 260 + " 结束"
LONG_OVERVIEW = "概览：" + "<img src=x onerror=\"window.__ui_pwn=1\">" + "O" * 220 + " 结束"
LONG_POINT = "要点：" + "P" * 220


# --------------------------------------------------------------------------- isolation
def _sha256(path: Path) -> str | None:
    return hashlib.sha256(path.read_bytes()).hexdigest() if path.is_file() else None


@pytest.fixture(autouse=True)
def _real_config_files_unchanged():
    before = {path: _sha256(path) for path in (REAL_PREFS, REAL_CATALOG, REAL_CATALOG_EXAMPLE)}
    yield
    after = {path: _sha256(path) for path in (REAL_PREFS, REAL_CATALOG, REAL_CATALOG_EXAMPLE)}
    assert after == before, "UI fix tests must never modify the real configs/web_ui or configs/models files"


# --------------------------------------------------------------------------- shared helpers
def _prepare(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> SimpleNamespace:
    settings = build_settings(tmp_path)
    monkeypatch.setattr("app.web.load_settings", lambda: settings)
    monkeypatch.setattr("app.web_models.load_settings", lambda: settings)
    monkeypatch.setattr("app.web.run_quickread", fake_run)
    for name in ("SILICONFLOW_API_KEY", "DASHSCOPE_API_KEY", "VIVID_VISION_API_KEY"):
        monkeypatch.delenv(name, raising=False)
    client = TestClient(app)
    return SimpleNamespace(settings=settings, client=client, tmp=tmp_path)


def _create_jobs(client: TestClient) -> tuple[str, str]:
    """Seed one failed job and one completed job through the real API + fake runner."""
    failed = client.post("/api/jobs", data={"source": "https://example.com/fail", "project_name": "长文本任务"}).json()["job"]["job_id"]
    normal = client.post("/api/jobs", data={"source": "https://example.com/slow-lecture", "project_name": "普通任务"}).json()["job"]["job_id"]
    failed_job = wait_job(client, failed)
    normal_job = wait_job(client, normal)
    assert failed_job["status"] == "failed" and normal_job["status"] == "completed"
    return failed, normal


def _inject_long_text(settings: Any, failed_id: str, normal_id: str) -> None:
    manager = get_job_manager(settings)
    with manager.lock:
        failed = manager.records[failed_id]
        failed.title = LONG_TITLE
        failed.project_name = LONG_TITLE
        failed.error = LONG_ERROR
        failed.message = LONG_ERROR
        normal = manager.records[normal_id]
        normal.title = LONG_TITLE
        normal.project_name = LONG_TITLE
        normal.result["summary"]["title"] = LONG_TITLE
        normal.result["summary"]["one_line"] = LONG_TITLE
        normal.result["summary"]["overview"] = LONG_OVERVIEW
        normal.result["summary"]["detailed"] = LONG_OVERVIEW
        normal.result["summary"]["core_points"] = [LONG_POINT, "短要点"]
        normal.result["summary"]["key_points"] = [LONG_POINT, "短要点"]


def _launch(p: Any) -> Any:
    exe = _find_local_chromium()
    if exe is not None:
        return p.chromium.launch(executable_path=str(exe), headless=True)
    try:
        return p.chromium.launch(headless=True)
    except Exception as exc:  # pragma: no cover - environment dependent
        pytest.skip(f"No usable Chromium for Playwright: {exc}")


@contextlib.contextmanager
def _browser_page(sync_api: Any, server: LiveServer, *, viewport: tuple[int, int] = (1440, 900), color_scheme: str = "dark", storage_state: Any = None):
    """Yield (context, page, errors) for a fresh real-browser context on the live server."""
    with sync_api.sync_playwright() as p:
        browser = _launch(p)
        context = browser.new_context(
            viewport={"width": viewport[0], "height": viewport[1]},
            locale="zh-CN",
            color_scheme=color_scheme,
            **({"storage_state": storage_state} if storage_state else {}),
        )
        page = context.new_page()
        errors: dict[str, list[str]] = {"pageerror": [], "console": []}
        page.on("pageerror", lambda exc: errors["pageerror"].append(str(exc)))
        page.on("console", lambda msg: errors["console"].append(msg.text) if msg.type == "error" else None)
        try:
            yield context, page, errors
        finally:
            context.close()
            browser.close()


# JS: the dialog tabbable set (same rule as the product code: real HTML controls only).
_FOCUSABLE_JS = """() => {
  const root = document.getElementById('new-task-sheet');
  if (!root) return null;
  const sel = 'a[href], area[href], button:not([disabled]), input:not([disabled]):not([type=hidden]), select:not([disabled]), textarea:not([disabled]), summary, [contenteditable="true"], [tabindex]:not([tabindex="-1"])';
  const list = Array.from(root.querySelectorAll(sel)).filter((el) => {
    if (!(el instanceof HTMLElement)) return false;
    if (el.namespaceURI !== 'http://www.w3.org/1999/xhtml') return false;
    if (el.tabIndex < 0) return false;
    if (el.hasAttribute('disabled') || el.getAttribute('aria-hidden') === 'true') return false;
    if (el.closest('svg')) return false;
    if (el.closest('[hidden], [aria-hidden="true"], [inert]')) return false;
    const closedDetails = el.closest('details:not([open])');
    if (closedDetails && !(el.tagName === 'SUMMARY' && el.parentElement === closedDetails)) return false;
    const cs = getComputedStyle(el);
    if (cs.display === 'none' || cs.visibility === 'hidden') return false;
    return el.getClientRects().length > 0;
  });
  window.__probe_tabbables = list;
  return list.map((el) => {
    const type = (el.getAttribute('type') || '').toLowerCase();
    return {
      key: el.id || (el.tagName.toLowerCase() + ':' + type + ':' + (el.getAttribute('name') || '')),
      type,
      name: el.getAttribute('name') || '',
      checked: !!el.checked,
    };
  });
}"""

_ACTIVE_JS = """() => {
  const a = document.activeElement;
  const root = document.getElementById('new-task-sheet');
  const list = window.__probe_tabbables || [];
  let key = null;
  if (a) {
    key = a.id || (a.tagName.toLowerCase() + ':' + (a.getAttribute('type') || '') + ':' + (a.getAttribute('name') || ''));
  }
  return {
    tag: a ? a.tagName : null,
    id: a ? a.id : null,
    key,
    inside: !!(root && a && root.contains(a)),
    isBody: a === document.body,
    isSvgUse: a ? String(a.tagName).toLowerCase() === 'use' || !!a.closest('svg') : false,
    index: list.indexOf(a),
  };
}"""


# =========================================================================== F-UI-01
def test_focus_trap_cycle_and_opener_focus_restore_in_real_browser(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    sync_api = pytest.importorskip("playwright.sync_api")
    env = _prepare(tmp_path, monkeypatch)
    _create_jobs(env.client)
    _isolate_pw_temp(monkeypatch, tmp_path)

    with LiveServer(app) as server:
        base = server.base_url
        with _browser_page(sync_api, server, viewport=(1440, 900), color_scheme="dark") as (_ctx, page, errors):
            page.goto(base + "/", wait_until="networkidle")
            page.wait_for_selector(".task-card")

            # --- open via the rail "新建任务" button ---
            rail_opener = page.locator('.rail [data-action="open-new-task"]')
            rail_opener.click()
            page.wait_for_selector("#new-task-sheet")
            page.wait_for_timeout(300)
            assert page.evaluate("() => document.activeElement && document.activeElement.id") == "source-urls"
            # The sprite really is inside the drawer: SVG <use href="#..."> exists and must be ignored.
            assert page.locator("#new-task-sheet svg use[href]").count() > 0
            href_owners = page.evaluate("() => Array.from(document.querySelectorAll('#new-task-sheet [href]')).map((el) => el.tagName.toLowerCase())")
            assert href_owners and set(href_owners) == {"use"}, href_owners  # every [href] inside the drawer is an SVG sprite <use>, never an anchor
            old_selector_hits = page.evaluate("() => document.querySelectorAll('#new-task-sheet button:not([disabled]), #new-task-sheet [href]').length - document.querySelectorAll('#new-task-sheet button:not([disabled]), #new-task-sheet a[href]').length")
            assert old_selector_hits == len(href_owners), "the old [href] selector matched the SVG <use> icons (root cause of F-UI-01)"
            # Give the form a URL so the submit button becomes enabled and is the real last tabbable.
            page.fill("#source-urls", "https://example.com/alpha")
            page.wait_for_timeout(150)
            assert page.locator("#sheet-submit").is_enabled()

            controls = page.evaluate(_FOCUSABLE_JS)
            assert controls is not None and len(controls) >= 8, controls
            all_keys = [item["key"] for item in controls]
            assert all_keys[0] == "sheet-close", controls
            assert all_keys[-1] == "sheet-submit", controls
            assert not any("use" in str(key).lower() or "svg" in str(key).lower() for key in all_keys), all_keys
            assert "source-urls" in all_keys and "srctab-urls" in all_keys and "sheet-cancel" in all_keys
            assert "keep-files" in all_keys and "ai-custom-toggle" in all_keys
            # Native radio-group semantics: within one named radio group only the checked radio is a tab stop.
            order = [item["key"] for item in controls if not (item["type"] == "radio" and not item["checked"])]
            assert order.count("input:radio:preset") == 1, controls
            assert len(order) == len(controls) - 2, controls  # the two unchecked preset radios are skipped by Tab

            # --- real Tab presses: walk the whole cycle twice; focus never leaves the dialog ---
            start = order.index("source-urls")
            seen: list[str] = []
            n = len(order)
            for _ in range(2 * n):
                page.keyboard.press("Tab")
                active = page.evaluate(_ACTIVE_JS)
                assert active["inside"] is True, (seen[-3:], active)
                assert active["isBody"] is False and active["isSvgUse"] is False, active
                assert active["tag"] not in {"BODY", "HTML"}, active
                seen.append(active["key"])
            expected = [order[(start + 1 + i) % n] for i in range(2 * n)]
            assert seen == expected, (seen, expected)
            # explicit wrap edges: after submit -> close; before close (Shift+Tab) -> submit
            wrap_index = (n - 1 - (start + 1)) % n
            assert seen[wrap_index] == "sheet-submit" and seen[wrap_index + 1] == "sheet-close", (seen[wrap_index : wrap_index + 2], order)
            page.focus("#sheet-submit")
            page.keyboard.press("Tab")
            assert page.evaluate("() => document.activeElement.id") == "sheet-close"
            page.focus("#sheet-close")
            page.keyboard.press("Shift+Tab")
            assert page.evaluate("() => document.activeElement.id") == "sheet-submit"
            # Shift+Tab from the middle walks backwards, still inside
            page.focus("#project-name")
            page.keyboard.press("Shift+Tab")
            back = page.evaluate(_ACTIVE_JS)
            assert back["inside"] and back["key"] == order[order.index("project-name") - 1], back

            # Expanding the "高级选项" accordion adds its fields to the cycle (and they stay inside the trap).
            page.click("#new-task-sheet details.form-accordion > summary")
            page.wait_for_timeout(200)
            expanded = page.evaluate(_FOCUSABLE_JS)
            expanded_keys = [item["key"] for item in expanded if not (item["type"] == "radio" and not item["checked"])]
            assert "summary::" in expanded_keys or any(k.startswith("summary") for k in expanded_keys), expanded_keys
            assert "adv-transcribe-model" in expanded_keys and "adv-language" in expanded_keys, expanded_keys
            assert expanded_keys[0] == "sheet-close" and expanded_keys[-1] == "sheet-submit", expanded_keys
            page.focus("#new-task-sheet details.form-accordion > summary")
            page.keyboard.press("Tab")
            after_summary = page.evaluate(_ACTIVE_JS)
            assert after_summary["inside"] and after_summary["key"] == "adv-transcribe-model", after_summary
            page.focus("#sheet-submit")
            page.keyboard.press("Tab")
            assert page.evaluate("() => document.activeElement.id") == "sheet-close"
            page.click("#new-task-sheet details.form-accordion > summary")
            page.wait_for_timeout(150)

            # --- Escape closes and focus returns to the rail opener ---
            page.keyboard.press("Escape")
            page.wait_for_selector("#new-task-sheet", state="hidden")
            page.wait_for_timeout(200)
            after_esc = page.evaluate("() => ({action: document.activeElement && document.activeElement.getAttribute('data-action'), inRail: !!(document.activeElement && document.activeElement.closest('.rail')), tag: document.activeElement && document.activeElement.tagName})")
            assert after_esc == {"action": "open-new-task", "inRail": True, "tag": "BUTTON"}, after_esc

            # --- open via the topbar button, close via the × button: focus returns to the topbar opener ---
            page.locator("button.topbar-new").click()
            page.wait_for_selector("#new-task-sheet")
            page.wait_for_timeout(250)
            assert page.evaluate("() => document.activeElement && document.activeElement.id") == "source-urls"
            page.click("#sheet-close")
            page.wait_for_selector("#new-task-sheet", state="hidden")
            page.wait_for_timeout(200)
            after_close = page.evaluate("() => ({action: document.activeElement && document.activeElement.getAttribute('data-action'), topbar: !!(document.activeElement && document.activeElement.classList.contains('topbar-new'))})")
            assert after_close == {"action": "open-new-task", "topbar": True}, after_close

            # --- opened with the "N" hotkey while nothing is focused: Escape falls back to a visible opener ---
            page.evaluate("() => { if (document.activeElement && document.activeElement.blur) document.activeElement.blur(); }")
            page.keyboard.press("n")
            page.wait_for_selector("#new-task-sheet")
            page.wait_for_timeout(250)
            page.keyboard.press("Escape")
            page.wait_for_selector("#new-task-sheet", state="hidden")
            page.wait_for_timeout(200)
            after_hotkey = page.evaluate("() => ({action: document.activeElement && document.activeElement.getAttribute('data-action'), visible: !!(document.activeElement && document.activeElement.getClientRects().length > 0), isOpener: !!(document.activeElement && document.activeElement.hasAttribute('data-dialog-opener'))})")
            assert after_hotkey == {"action": "open-new-task", "visible": True, "isOpener": True}, after_hotkey

            # --- backdrop click also restores focus ---
            page.locator('.rail [data-action="open-new-task"]').click()
            page.wait_for_selector("#new-task-sheet")
            page.wait_for_timeout(250)
            page.locator(".backdrop").click(position={"x": 20, "y": 20})
            page.wait_for_selector("#new-task-sheet", state="hidden")
            page.wait_for_timeout(200)
            assert page.evaluate("() => document.activeElement && document.activeElement.getAttribute('data-action')") == "open-new-task"

            assert errors["pageerror"] == [], errors["pageerror"]
            assert errors["console"] == [], errors["console"][:5]


# =========================================================================== F-UI-06 / F-UI-07
_LAYOUT_JS = """() => {
  const de = document.documentElement;
  const list = document.querySelector('#task-list');
  const col = document.querySelector('.task-column');
  const det = document.querySelector('.detail-column');
  const colRect = col ? col.getBoundingClientRect() : null;
  const detRect = det ? det.getBoundingClientRect() : null;
  const colStyle = col ? getComputedStyle(col) : null;
  const detStyle = det ? getComputedStyle(det) : null;
  const cards = Array.from(document.querySelectorAll('.task-card')).map((c) => c.getBoundingClientRect());
  const colVisible = !!(colRect && colRect.width > 0 && colRect.left < innerWidth && colStyle.display !== 'none' && colStyle.visibility !== 'hidden');
  const detVisible = !!(detRect && detRect.width > 0 && detRect.left < innerWidth && detStyle.display !== 'none');
  const maxCardRight = cards.length ? Math.max(...cards.map((r) => r.right)) : 0;
  const minCardLeft = cards.length ? Math.min(...cards.map((r) => r.left)) : 0;
  const columnOverlapPx = colVisible && detVisible ? Math.max(0, Math.round(maxCardRight - detRect.left)) : 0;
  const cardsInsideColumn = cards.every((r) => colRect && r.left >= colRect.left - 1 && r.right <= colRect.right + 1);
  const cardsInsideList = cards.every((r) => list && r.right <= list.getBoundingClientRect().right + 1);
  let tabHit = null;
  const tab = document.getElementById('tab-transcript');
  if (tab) {
    const r = tab.getBoundingClientRect();
    const el = document.elementFromPoint(r.left + r.width / 2, r.top + r.height / 2);
    tabHit = !!(el && (el === tab || tab.contains(el)));
  }
  const detail = document.querySelector('.detail');
  return {
    vw: innerWidth,
    scrollWidth: de.scrollWidth,
    clientWidth: de.clientWidth,
    bodyScrollWidth: document.body.scrollWidth,
    listScrollWidth: list ? list.scrollWidth : 0,
    listClientWidth: list ? list.clientWidth : 0,
    taskColumn: colRect ? {left: Math.round(colRect.left), right: Math.round(colRect.right), width: Math.round(colRect.width)} : null,
    detailColumn: detRect ? {left: Math.round(detRect.left), right: Math.round(detRect.right), width: Math.round(detRect.width)} : null,
    colVisible: !!colVisible,
    detVisible: !!detVisible,
    cardsInsideColumn,
    cardsInsideList,
    maxCardRight: Math.round(maxCardRight),
    minCardLeft: Math.round(minCardLeft),
    columnOverlapPx,
    detailRight: detail ? Math.round(detail.getBoundingClientRect().right) : null,
    detailScrollWidth: detail ? detail.scrollWidth : null,
    detailClientWidth: detail ? detail.clientWidth : null,
    tabHit,
    injectedMarkup: document.querySelectorAll('.task-card img, .task-card script, .task-card svg[onload], #detail-pane img, #detail-pane script, #detail-pane svg[onload]').length,
    pwned: typeof window.__ui_pwn !== 'undefined',
  };
}"""

VIEWPORTS = ((360, 800), (390, 844), (1280, 800), (1440, 900), (1920, 1080))


def test_long_unbroken_text_never_breaks_layout_or_blocks_tabs(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    sync_api = pytest.importorskip("playwright.sync_api")
    env = _prepare(tmp_path, monkeypatch)
    failed_id, normal_id = _create_jobs(env.client)
    _inject_long_text(env.settings, failed_id, normal_id)
    _isolate_pw_temp(monkeypatch, tmp_path)

    with LiveServer(app) as server:
        base = server.base_url
        with _browser_page(sync_api, server, viewport=(1440, 900), color_scheme="dark") as (_ctx, page, errors):
            # ---------- 1440x900 desktop: both columns, long text in list + detail, real tab click ----------
            page.set_viewport_size({"width": 1440, "height": 900})
            page.goto(base + "/", wait_until="networkidle")
            page.wait_for_selector("#task-list .task-row")
            page.wait_for_selector("#tab-transcript", timeout=15000)
            page.wait_for_timeout(350)
            m = page.evaluate(_LAYOUT_JS)
            assert m["scrollWidth"] <= 1441 and m["clientWidth"] == 1440, m
            assert m["listScrollWidth"] <= m["listClientWidth"] + 1, m
            assert m["colVisible"] and m["detVisible"], m
            assert m["cardsInsideColumn"] and m["cardsInsideList"], m
            assert m["columnOverlapPx"] == 0, m
            assert m["maxCardRight"] <= m["detailColumn"]["left"] - 1, m
            assert m["taskColumn"]["right"] <= m["detailColumn"]["left"], m
            assert m["tabHit"] is True, m  # elementFromPoint on the transcript tab hits the tab, not a card
            assert m["injectedMarkup"] == 0 and m["pwned"] is False, m

            # Titles/errors are literal text (escaped), not live markup.
            first_title = page.locator("#task-list .task-card .task-title").first.inner_text()
            assert "<img src=x onerror=" in first_title and "onerror" in first_title and "A" * 40 in first_title
            assert page.locator("#task-list .task-card img, #task-list .task-card script").count() == 0

            # A real pointer click (Playwright clicks the centre of #tab-transcript) must reach the tab.
            page.locator("#tab-transcript").click(timeout=5000)
            page.wait_for_selector("#panel-transcript", timeout=5000)
            page.locator("#tab-overview").click(timeout=5000)
            page.wait_for_selector("#panel-overview", timeout=5000)

            # Detail text is long unbroken too: the detail column must not grow the page.
            detail_text = page.inner_text("#detail-pane")
            assert "O" * 40 in detail_text and "P" * 40 in detail_text
            m2 = page.evaluate(_LAYOUT_JS)
            assert m2["scrollWidth"] <= 1441, m2
            assert m2["detailRight"] is not None and m2["detailRight"] <= 1440, m2
            assert m2["detailScrollWidth"] <= m2["detailClientWidth"] + 1, m2
            assert m2["injectedMarkup"] == 0 and m2["pwned"] is False, m2

            # The failed job (with the long error text) renders its detail just as safely.
            page.goto(f"{base}/tasks/{failed_id}?tab=overview", wait_until="networkidle")
            page.wait_for_selector(".detail-title", timeout=15000)
            page.wait_for_timeout(350)
            m_failed = page.evaluate(_LAYOUT_JS)
            assert m_failed["scrollWidth"] <= 1441 and m_failed["detailScrollWidth"] <= m_failed["detailClientWidth"] + 1, m_failed
            assert m_failed["injectedMarkup"] == 0 and m_failed["pwned"] is False, m_failed
            assert "E" * 40 in page.inner_text("#detail-pane")

            # ---------- all required viewports: list, detail and settings ----------
            for width, height in VIEWPORTS:
                page.set_viewport_size({"width": width, "height": height})
                label = f"{width}x{height}"

                # --- task list ---
                page.goto(base + "/", wait_until="networkidle")
                page.wait_for_selector("#task-list .task-row", timeout=15000)
                page.wait_for_timeout(300)
                m = page.evaluate(_LAYOUT_JS)
                assert m["vw"] == width, (label, m)
                assert m["scrollWidth"] <= width + 1 and m["bodyScrollWidth"] <= width + 1, (label, m)
                assert m["listScrollWidth"] <= m["listClientWidth"] + 1, (label, m)
                assert m["cardsInsideColumn"] and m["cardsInsideList"], (label, m)
                assert m["columnOverlapPx"] == 0, (label, m)
                assert m["injectedMarkup"] == 0 and m["pwned"] is False, (label, m)
                if width >= 1280:
                    assert m["colVisible"] and m["detVisible"], (label, m)
                    assert m["maxCardRight"] <= m["detailColumn"]["left"] - 1, (label, m)
                    assert m["taskColumn"]["right"] <= m["detailColumn"]["left"], (label, m)
                    assert m["tabHit"] is True, (label, m)

                # --- task detail (completed job with the long title/overview/points) ---
                page.goto(f"{base}/tasks/{normal_id}?tab=overview", wait_until="networkidle")
                page.wait_for_selector(".detail-title", timeout=15000)
                page.wait_for_selector("#tab-transcript", timeout=15000)
                page.wait_for_timeout(350)
                d = page.evaluate(_LAYOUT_JS)
                assert d["vw"] == width, (label, d)
                assert d["scrollWidth"] <= width + 1 and d["bodyScrollWidth"] <= width + 1, (label, d)
                assert d["detailRight"] is not None and d["detailRight"] <= width + 1, (label, d)
                assert d["detailScrollWidth"] <= d["detailClientWidth"] + 1, (label, d)
                assert d["injectedMarkup"] == 0 and d["pwned"] is False, (label, d)
                title_box = page.locator(".detail-title").bounding_box()
                assert title_box is not None and title_box["x"] >= 0 and title_box["x"] + title_box["width"] <= width + 1, (label, title_box)
                if width >= 1280:
                    assert d["tabHit"] is True, (label, d)

                # --- settings (model catalogue) ---
                page.goto(base + "/settings/models", wait_until="networkidle")
                page.wait_for_selector(".role-card", timeout=15000)
                page.wait_for_timeout(250)
                s = page.evaluate("() => ({vw: innerWidth, scrollWidth: document.documentElement.scrollWidth, clientWidth: document.documentElement.clientWidth})")
                assert s["scrollWidth"] <= width + 1, (label, s)

            assert errors["pageerror"] == [], errors["pageerror"]
            assert errors["console"] == [], errors["console"][:5]


# =========================================================================== F-UI-04
_THEME_JS = """() => {
  const cs = getComputedStyle(document.documentElement);
  const body = getComputedStyle(document.body);
  const done = document.querySelector('.status-pill.is-completed');
  const fail = document.querySelector('.status-pill.is-failed');
  return {
    theme: document.documentElement.dataset.theme,
    stored: localStorage.getItem('vivid-theme'),
    canvasVar: cs.getPropertyValue('--color-bg-canvas').trim().toLowerCase(),
    bodyBg: body.backgroundColor,
    accentDefault: cs.getPropertyValue('--color-accent-default').trim().toLowerCase(),
    accentStrong: cs.getPropertyValue('--color-accent-strong').trim().toLowerCase(),
    successFg: cs.getPropertyValue('--color-success-fg').trim().toLowerCase(),
    warningFg: cs.getPropertyValue('--color-warning-fg').trim().toLowerCase(),
    dangerFg: cs.getPropertyValue('--color-danger-fg').trim().toLowerCase(),
    doneColor: done ? getComputedStyle(done).color : null,
    doneBg: done ? getComputedStyle(done).backgroundColor : null,
    failColor: fail ? getComputedStyle(fail).color : null,
    failBg: fail ? getComputedStyle(fail).backgroundColor : null,
  };
}"""

DARK_TOKENS = {
    "canvas": "#0b0e11",
    "accentDefault": "#5eead4",
    "accentStrong": "#2dd4bf",
    "successFg": "#4ade80",
    "warningFg": "#fbbf24",
    "dangerFg": "#f87171",
}
LIGHT_TOKENS = {
    "canvas": "#f4f6f8",
    "accentDefault": "#0f766e",
    "accentStrong": "#0d9488",
    "successFg": "#15803d",
    "warningFg": "#b45309",
    "dangerFg": "#b91c1c",
}


def _rgb(hex_value: str) -> str:
    raw = hex_value.strip().lstrip("#")
    return f"rgb({int(raw[0:2], 16)}, {int(raw[2:4], 16)}, {int(raw[4:6], 16)})"


def _assert_theme_tokens(info: dict[str, Any], scheme: str) -> None:
    tokens = DARK_TOKENS if scheme == "dark" else LIGHT_TOKENS
    assert info["theme"] == scheme, info
    assert info["canvasVar"] == tokens["canvas"], info
    assert info["bodyBg"] == _rgb(tokens["canvas"]), info
    for key in ("accentDefault", "accentStrong", "successFg", "warningFg", "dangerFg"):
        assert info[key] == tokens[key], (key, info)
    # status colours of real pills resolve from those tokens in both themes
    assert info["doneColor"] == _rgb(tokens["successFg"]), info
    assert info["failColor"] == _rgb(tokens["dangerFg"]), info
    assert info["doneBg"] not in (None, "rgba(0, 0, 0, 0)", "transparent"), info
    assert info["failBg"] not in (None, "rgba(0, 0, 0, 0)", "transparent"), info


def test_theme_follows_prefers_color_scheme_until_explicit_choice_persists(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    sync_api = pytest.importorskip("playwright.sync_api")
    env = _prepare(tmp_path, monkeypatch)
    _create_jobs(env.client)
    _isolate_pw_temp(monkeypatch, tmp_path)

    with LiveServer(app) as server:
        base = server.base_url

        # ---------- 1. first visit on a LIGHT OS: light theme, nothing persisted, live follow ----------
        with _browser_page(sync_api, server, viewport=(1440, 900), color_scheme="light") as (_ctx, page, errors):
            page.goto(base + "/", wait_until="networkidle")
            page.wait_for_selector(".task-card")
            page.wait_for_selector(".status-pill.is-completed")
            page.wait_for_timeout(250)
            info = page.evaluate(_THEME_JS)
            assert info["stored"] is None, info  # first visit never writes an explicit preference
            _assert_theme_tokens(info, "light")

            # The OS flips to dark while the app is open and the user has not chosen: follow it live.
            page.emulate_media(color_scheme="dark")
            page.wait_for_function("() => document.documentElement.dataset.theme === 'dark'", timeout=5000)
            dark_info = page.evaluate(_THEME_JS)
            assert dark_info["stored"] is None, dark_info
            _assert_theme_tokens(dark_info, "dark")

            # OS flips back to light: still following.
            page.emulate_media(color_scheme="light")
            page.wait_for_function("() => document.documentElement.dataset.theme === 'light'", timeout=5000)
            _assert_theme_tokens(page.evaluate(_THEME_JS), "light")

            # Explicit toggle -> dark, persisted; label updates.
            page.click("#theme-toggle")
            page.wait_for_function("() => document.documentElement.dataset.theme === 'dark'", timeout=5000)
            info = page.evaluate(_THEME_JS)
            assert info["stored"] == "dark", info
            _assert_theme_tokens(info, "dark")
            assert page.inner_text("#theme-label") == "浅色主题"

            # After an explicit choice, the OS preference no longer overrides it...
            page.emulate_media(color_scheme="light")
            page.wait_for_timeout(300)
            info = page.evaluate(_THEME_JS)
            assert info["theme"] == "dark" and info["stored"] == "dark", info
            # ...and the persisted choice survives a reload (pre-paint script resolves it before React runs).
            page.reload(wait_until="networkidle")
            page.wait_for_selector(".task-card")
            info = page.evaluate(_THEME_JS)
            assert info["theme"] == "dark" and info["stored"] == "dark", info
            _assert_theme_tokens(info, "dark")
            assert errors["pageerror"] == [] and errors["console"] == [], (errors["pageerror"], errors["console"][:5])

        # ---------- 2. first visit on a DARK OS: dark theme, nothing persisted; toggle persists light ----------
        with _browser_page(sync_api, server, viewport=(1440, 900), color_scheme="dark") as (ctx, page, errors):
            page.goto(base + "/", wait_until="networkidle")
            page.wait_for_selector(".task-card")
            page.wait_for_selector(".status-pill.is-completed")
            page.wait_for_timeout(250)
            info = page.evaluate(_THEME_JS)
            assert info["stored"] is None, info
            _assert_theme_tokens(info, "dark")

            page.click("#theme-toggle")
            page.wait_for_function("() => document.documentElement.dataset.theme === 'light'", timeout=5000)
            info = page.evaluate(_THEME_JS)
            assert info["stored"] == "light", info
            _assert_theme_tokens(info, "light")
            assert page.inner_text("#theme-label") == "深色主题"

            # System is dark, explicit choice is light: light must win, across live OS changes and reloads.
            page.emulate_media(color_scheme="dark")
            page.wait_for_timeout(300)
            assert page.evaluate("() => document.documentElement.dataset.theme") == "light"
            page.reload(wait_until="networkidle")
            page.wait_for_selector(".task-card")
            info = page.evaluate(_THEME_JS)
            assert info["theme"] == "light" and info["stored"] == "light", info
            _assert_theme_tokens(info, "light")

            # A brand new page in the same context (same persisted storage) under a dark OS stays light.
            page2 = ctx.new_page()
            page2.goto(base + "/", wait_until="networkidle")
            page2.wait_for_selector(".task-card")
            info2 = page2.evaluate(_THEME_JS)
            assert info2["theme"] == "light" and info2["stored"] == "light", info2
            _assert_theme_tokens(info2, "light")
            page2.close()

            # And the stored state itself carries the override to a fresh context (dark OS + stored light).
            state = ctx.storage_state()
            assert any(item.get("name") == "vivid-theme" and item.get("value") == "light" for item in state.get("origins", [{}])[0].get("localStorage", []))
            assert errors["pageerror"] == [] and errors["console"] == [], (errors["pageerror"], errors["console"][:5])

        with _browser_page(sync_api, server, viewport=(1440, 900), color_scheme="dark", storage_state=state) as (_ctx3, page3, _errors3):
            page3.goto(base + "/", wait_until="networkidle")
            page3.wait_for_selector(".task-card")
            info3 = page3.evaluate(_THEME_JS)
            assert info3["theme"] == "light" and info3["stored"] == "light", info3
            _assert_theme_tokens(info3, "light")


# =========================================================================== F-UI-08
_SMALL_TARGETS_JS = """() => {
  const out = [];
  for (const el of Array.from(document.querySelectorAll('button, a[href], [role=tab], select, input[type=checkbox], input[type=radio]'))) {
    if (el.classList.contains('skip-link')) continue;
    const cs = getComputedStyle(el);
    if (cs.display === 'none' || cs.visibility === 'hidden') continue;
    const r = el.getBoundingClientRect();
    if (r.width === 0 || r.height === 0) continue;
    if (r.right <= 0 || r.left >= window.innerWidth || r.bottom <= 0 || r.top >= window.innerHeight) continue;
    if (r.width < 44 || r.height < 44) {
      out.push({tag: el.tagName.toLowerCase(), id: el.id, cls: (el.className || '').toString().slice(0, 36), text: (el.textContent || '').trim().slice(0, 18), w: Math.round(r.width), h: Math.round(r.height)});
    }
  }
  return out;
}"""

_TARGET_SIZES_JS = """(selectors) => {
  const result = {};
  for (const sel of selectors) {
    result[sel] = Array.from(document.querySelectorAll(sel)).filter((el) => {
      const cs = getComputedStyle(el);
      return cs.display !== 'none' && cs.visibility !== 'hidden' && el.getClientRects().length > 0;
    }).map((el) => {
      const r = el.getBoundingClientRect();
      return {w: Math.round(r.width * 10) / 10, h: Math.round(r.height * 10) / 10, text: (el.textContent || '').trim().slice(0, 16)};
    });
  }
  return result;
}"""


def test_mobile_390_touch_targets_are_at_least_44px_in_list_sheet_and_detail(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    sync_api = pytest.importorskip("playwright.sync_api")
    env = _prepare(tmp_path, monkeypatch)
    failed_id, normal_id = _create_jobs(env.client)
    _inject_long_text(env.settings, failed_id, normal_id)
    _isolate_pw_temp(monkeypatch, tmp_path)

    def assert_targets(page: Any, selectors: list[str], label: str) -> None:
        sizes = page.evaluate(_TARGET_SIZES_JS, selectors)
        for sel in selectors:
            entries = sizes.get(sel) or []
            assert entries, f"{label}: no visible target for {sel}"
            for entry in entries:
                assert entry["w"] >= 44 and entry["h"] >= 44, f"{label}: {sel} {entry} is below 44x44"

    with LiveServer(app) as server:
        base = server.base_url
        with _browser_page(sync_api, server, viewport=(390, 844), color_scheme="dark") as (_ctx, page, errors):
            # ---------------- task list (dashboard) ----------------
            page.goto(base + "/", wait_until="networkidle")
            page.wait_for_selector("#task-list .task-row", timeout=15000)
            page.wait_for_timeout(350)
            assert page.evaluate("document.body.dataset.view") == "dashboard"
            small = page.evaluate(_SMALL_TARGETS_JS)
            assert small == [], f"dashboard 390x844 has controls below 44x44: {small}"
            assert_targets(page, [
                "button.topbar-new", ".filter-chip", "#theme-toggle", ".rail-item", ".task-select input",
                "label.list-select-all input", ".task-card", ".pagination-row .btn", "#task-sort",
            ], "dashboard")
            over = page.evaluate("() => ({scrollWidth: document.documentElement.scrollWidth, clientWidth: document.documentElement.clientWidth})")
            assert over["scrollWidth"] <= 390 + 1, over

            # Real pointer click inside the 44px label hit area (outside the 22px glyph) toggles the checkbox.
            box = page.locator(".task-select").first.bounding_box()
            assert box is not None and box["width"] >= 44 and box["height"] >= 44, box
            first_checkbox = page.locator("#task-list .task-select input").first
            assert first_checkbox.is_checked() is False
            page.mouse.click(box["x"] + box["width"] - 5, box["y"] + box["height"] - 8)
            page.wait_for_selector(".batch-bar", timeout=5000)
            assert first_checkbox.is_checked() is True
            assert "已选 1 项" in page.inner_text(".batch-bar")
            # the batch actions are >=44 too
            assert_targets(page, [".batch-bar .btn"], "dashboard batch bar")
            page.locator(".batch-bar button:has-text('清空选择')").click()
            page.wait_for_timeout(150)

            # ---------------- new-task drawer open ----------------
            page.locator("button.topbar-new").click()
            page.wait_for_selector("#new-task-sheet", timeout=5000)
            page.wait_for_timeout(450)
            sheet_rect = page.evaluate("() => { const r = document.querySelector('#new-task-sheet').getBoundingClientRect(); return {left: r.left, right: r.right, top: r.top, bottom: r.bottom, vw: innerWidth, vh: innerHeight}; }")
            assert sheet_rect["left"] >= -1 and sheet_rect["right"] <= sheet_rect["vw"] + 1 and sheet_rect["top"] >= -1 and sheet_rect["bottom"] <= sheet_rect["vh"] + 1, sheet_rect
            small = page.evaluate(_SMALL_TARGETS_JS)
            assert small == [], f"drawer open at 390x844 has controls below 44x44: {small}"
            assert_targets(page, [
                "#sheet-close", "#srctab-urls", "#srctab-local", ".preset-card input", "#keep-files", "#ai-custom-toggle",
                "#sheet-cancel", "#sheet-submit", "button.topbar-new", ".filter-chip", "#theme-toggle",
            ], "sheet")
            over = page.evaluate("() => ({scrollWidth: document.documentElement.scrollWidth, clientWidth: document.documentElement.clientWidth})")
            assert over["scrollWidth"] <= 390 + 1, over
            page.keyboard.press("Escape")
            page.wait_for_selector("#new-task-sheet", state="hidden")
            page.wait_for_timeout(200)

            # ---------------- task detail (completed job, all five tabs) ----------------
            page.goto(f"{base}/tasks/{normal_id}?tab=overview", wait_until="networkidle")
            page.wait_for_selector(".detail-title", timeout=15000)
            page.wait_for_selector("#tab-transcript", timeout=15000)
            page.wait_for_timeout(400)
            assert page.evaluate("document.body.dataset.view") == "detail"
            small = page.evaluate(_SMALL_TARGETS_JS)
            assert small == [], f"detail at 390x844 has controls below 44x44: {small}"
            assert_targets(page, [
                ".detail-back", "#tab-overview", "#tab-transcript", "#tab-calibration", "#tab-artifacts", "#tab-events",
                ".detail-actions .btn",
            ], "detail overview")
            over = page.evaluate("() => ({scrollWidth: document.documentElement.scrollWidth, clientWidth: document.documentElement.clientWidth})")
            assert over["scrollWidth"] <= 390 + 1, over
            tabs_box = page.locator(".tabs").bounding_box()
            assert tabs_box is not None and tabs_box["x"] >= 0 and tabs_box["x"] + tabs_box["width"] <= 391, tabs_box

            # Tabs work with a real tap (click) at 390px.
            page.locator("#tab-transcript").click(timeout=5000)
            page.wait_for_selector("#panel-transcript", timeout=5000)
            page.wait_for_timeout(250)
            small = page.evaluate(_SMALL_TARGETS_JS)
            assert small == [], f"detail transcript tab at 390x844 has controls below 44x44: {small}"
            over = page.evaluate("() => ({scrollWidth: document.documentElement.scrollWidth, clientWidth: document.documentElement.clientWidth})")
            assert over["scrollWidth"] <= 390 + 1, over

            # Failed job: banner buttons and the confirm-delete checkbox hit area are >=44 as well.
            page.goto(f"{base}/tasks/{failed_id}?tab=overview", wait_until="networkidle")
            page.wait_for_selector(".detail-title", timeout=15000)
            page.wait_for_timeout(400)
            small = page.evaluate(_SMALL_TARGETS_JS)
            assert small == [], f"failed detail at 390x844 has controls below 44x44: {small}"

            # Settings (model catalogue) at 390px keeps every control >=44 too.
            page.goto(base + "/settings/models", wait_until="networkidle")
            page.wait_for_selector(".role-card", timeout=15000)
            page.wait_for_timeout(400)
            small = page.evaluate(_SMALL_TARGETS_JS)
            assert small == [], f"settings at 390x844 has controls below 44x44: {small}"
            over = page.evaluate("() => ({scrollWidth: document.documentElement.scrollWidth, clientWidth: document.documentElement.clientWidth})")
            assert over["scrollWidth"] <= 390 + 1, over

            assert errors["pageerror"] == [], errors["pageerror"]
            assert errors["console"] == [], errors["console"][:5]

        # 360px (smaller phone) keeps the same target sizes and never overflows.
        with _browser_page(sync_api, server, viewport=(360, 800), color_scheme="dark") as (_ctx2, page2, _errors2):
            page2.goto(base + "/", wait_until="networkidle")
            page2.wait_for_selector("#task-list .task-row", timeout=15000)
            page2.wait_for_timeout(300)
            small = page2.evaluate(_SMALL_TARGETS_JS)
            assert small == [], f"dashboard 360x800 has controls below 44x44: {small}"
            over = page2.evaluate("() => ({scrollWidth: document.documentElement.scrollWidth, clientWidth: document.documentElement.clientWidth})")
            assert over["scrollWidth"] <= 361, over


# =========================================================================== F-UI-05
EMPTY_MP4 = b""
GOOD_MP4 = b"\x00\x00\x00\x18ftypmp42\x00\x00\x00\x00mp42isom"
GOOD_WAV = (
    b"RIFF$\x00\x00\x00WAVEfmt \x10\x00\x00\x00\x01\x00\x01\x00\x40\x1f\x00\x00\x80>\x00\x00\x02\x00\x10\x00data\x00\x00\x00\x00"
)


def test_upload_validation_rejects_unsupported_and_empty_files_in_ui_and_backend(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    sync_api = pytest.importorskip("playwright.sync_api")
    env = _prepare(tmp_path, monkeypatch)
    _create_jobs(env.client)
    _isolate_pw_temp(monkeypatch, tmp_path)
    settings, client = env.settings, env.client
    uploads = settings.data_dir / "web_ui" / "uploads"

    def upload_names() -> list[str]:
        return sorted(p.name for p in uploads.iterdir()) if uploads.exists() else []

    def total_jobs() -> int:
        return client.get("/api/ui/jobs", params={"page_size": 100}).json()["pagination"]["total"]

    # ---------------- backend: unsupported extensions / empty files / active content -> 400, nothing stored ----------------
    jobs_before = total_jobs()
    uploads_before = upload_names()
    rejected = [
        ("wrong.txt", b"not a media file", "不支持的文件类型", ".txt"),
        ("notes.md", b"# notes", "不支持的文件类型", ".md"),
        ("archive.zip", b"PK\x03\x04zip", "不支持的文件类型", ".zip"),
        ("noext", b"abc", "不支持的文件类型", "无扩展名"),
        ("empty.mp4", b"", "0 字节", "空"),
        ("empty.wav", b"", "0 字节", "空"),
        ("image.png", b"\x89PNG\r\n\x1a\n" + b"\x00" * 8, "不支持的文件类型", ".png"),
        ("evil.html", b"<script>window.__xss=1</script>", "active content", "不接受主动内容"),
        ("clip.mp4", b"<!DOCTYPE html><html><script>window.__xss=1</script></html>", "active content", "不接受主动内容"),
        ("evil.svg", b"<svg xmlns='http://www.w3.org/2000/svg' onload='alert(1)'></svg>", "active content", "不接受主动内容"),
    ]
    for name, payload, needle, needle_cn in rejected:
        r = client.post("/api/jobs", data={"output_format": "both"}, files={"media_file": (name, payload, "application/octet-stream")})
        assert r.status_code == 400, (name, r.status_code, r.text[:200])
        detail = r.json()["detail"]
        assert needle in detail and needle_cn in detail, (name, detail)
        # explicit Chinese error text, not a raw traceback/English-only message
        assert re.search(r"[\u4e00-\u9fff]", detail), detail
        assert "Traceback" not in r.text
        assert total_jobs() == jobs_before, f"{name} must not create a job"
        assert upload_names() == uploads_before, f"{name} must not leave an upload behind"
    # an empty file with an unsupported extension reports the extension problem first, still 400
    r = client.post("/api/jobs", data={"output_format": "both"}, files={"media_file": ("empty.txt", b"", "text/plain")})
    assert r.status_code == 400 and "不支持的文件类型" in r.json()["detail"]

    # ---------------- browser: picker + drag & drop use the same rules ----------------
    wrong_txt = tmp_path / "wrong.txt"
    wrong_txt.write_text("not a media file", encoding="utf-8")
    empty_mp4 = tmp_path / "empty.mp4"
    empty_mp4.write_bytes(b"")
    good_mp4 = tmp_path / "good.mp4"
    good_mp4.write_bytes(GOOD_MP4)

    with LiveServer(app) as server:
        base = server.base_url
        with _browser_page(sync_api, server, viewport=(1440, 900), color_scheme="dark") as (_ctx, page, errors):
            page.goto(base + "/", wait_until="networkidle")
            page.wait_for_selector(".task-card")
            page.locator("button.topbar-new").click()
            page.wait_for_selector("#new-task-sheet")
            page.click("#srctab-local")
            page.wait_for_selector("#media-file")
            assert page.locator("#sheet-submit").is_disabled()
            assert page.locator("#file-error").count() == 0

            # -- picker: .txt rejected with an explicit Chinese error, submit stays disabled --
            page.set_input_files("#media-file", str(wrong_txt))
            page.wait_for_selector("#file-error", timeout=5000)
            err = page.inner_text("#file-error")
            assert "不支持的文件类型" in err and ".txt" in err and "wrong.txt" in err, err
            assert page.locator("#sheet-submit").is_disabled()
            assert page.get_attribute("#local-dropzone", "aria-invalid") == "true"
            assert page.locator("#media-file").evaluate("(el) => el.files.length") == 0  # rejected pick is cleared

            # -- picker: 0-byte .mp4 rejected --
            page.set_input_files("#media-file", str(empty_mp4))
            page.wait_for_function("() => (document.getElementById('file-error') || {}).textContent && document.getElementById('file-error').textContent.includes('0 字节')", timeout=5000)
            err = page.inner_text("#file-error")
            assert "0 字节" in err and "empty.mp4" in err and "空的" in err, err
            assert page.locator("#sheet-submit").is_disabled()
            assert page.locator("#media-file").evaluate("(el) => el.files.length") == 0

            # -- drag & drop: wrong extension rejected --
            page.evaluate("""() => {
              const dz = document.getElementById('local-dropzone');
              const dt = new DataTransfer();
              dt.items.add(new File(['hello'], 'dropped.exe', {type: 'application/octet-stream'}));
              dz.dispatchEvent(new DragEvent('drop', {dataTransfer: dt, bubbles: true, cancelable: true}));
            }""")
            page.wait_for_function("() => document.getElementById('file-error') && document.getElementById('file-error').textContent.includes('.exe')", timeout=5000)
            err = page.inner_text("#file-error")
            assert "不支持的文件类型" in err and "dropped.exe" in err, err
            assert page.locator("#sheet-submit").is_disabled()

            # -- drag & drop: 0-byte audio rejected --
            page.evaluate("""() => {
              const dz = document.getElementById('local-dropzone');
              const dt = new DataTransfer();
              dt.items.add(new File([], 'empty-drop.wav', {type: 'audio/wav'}));
              dz.dispatchEvent(new DragEvent('drop', {dataTransfer: dt, bubbles: true, cancelable: true}));
            }""")
            page.wait_for_function("() => document.getElementById('file-error') && document.getElementById('file-error').textContent.includes('empty-drop.wav')", timeout=5000)
            err = page.inner_text("#file-error")
            assert "0 字节" in err and "empty-drop.wav" in err, err
            assert page.locator("#sheet-submit").is_disabled()

            # -- drag & drop: a valid wav is accepted and clears the error --
            page.evaluate("""() => {
              const dz = document.getElementById('local-dropzone');
              const dt = new DataTransfer();
              dt.items.add(new File([new Uint8Array([82, 73, 70, 70, 36, 0, 0, 0, 87, 65, 86, 69, 102, 109, 116, 32])], 'voice.wav', {type: 'audio/wav'}));
              dz.dispatchEvent(new DragEvent('drop', {dataTransfer: dt, bubbles: true, cancelable: true}));
            }""")
            page.wait_for_function("() => document.getElementById('dropzone-title').textContent.includes('voice.wav')", timeout=5000)
            assert page.locator("#file-error").count() == 0
            assert page.get_attribute("#local-dropzone", "aria-invalid") is None
            assert page.locator("#sheet-submit").is_enabled()

            # -- picker: a valid mp4 replaces the file, no error, submit enabled --
            page.set_input_files("#media-file", str(good_mp4))
            page.wait_for_function("() => document.getElementById('dropzone-title').textContent.includes('good.mp4')", timeout=5000)
            assert page.locator("#file-error").count() == 0
            assert page.locator("#sheet-submit").is_enabled()
            assert total_jobs() == jobs_before, "rejected picks/drops must not have created any job"
            assert upload_names() == uploads_before, "rejected picks/drops must not have reached the server"

            # -- submit the valid mp4: one job, one upload ending in -good.mp4, no residue from the rejects --
            page.click("#sheet-submit")
            page.wait_for_selector("#new-task-sheet", state="hidden", timeout=10000)
            deadline = time.monotonic() + 15
            uploaded_job: dict[str, Any] | None = None
            while time.monotonic() < deadline:
                jobs = client.get("/api/ui/jobs", params={"page_size": 100}).json()["jobs"]
                for job in jobs:
                    if "good.mp4" in str(job.get("source", "")):
                        full = client.get(f"/api/jobs/{job['job_id']}").json()["job"]
                        if full["status"] in {"completed", "failed"}:
                            uploaded_job = full
                            break
                if uploaded_job:
                    break
                time.sleep(0.1)
            assert uploaded_job is not None and uploaded_job["status"] == "completed", uploaded_job
            assert total_jobs() == jobs_before + 1
            names = upload_names()
            new_names = [n for n in names if n not in uploads_before]
            assert len(new_names) == 1 and new_names[0].endswith("-good.mp4"), new_names
            assert all(n.endswith((".mp4", ".wav")) for n in names), names
            assert not any(n.lower().endswith((".txt", ".exe", ".part", ".tmp")) for n in names), names
            assert not (settings.data_dir / "wrong.txt").exists() and not (settings.data_dir / "dropped.exe").exists()

            assert errors["pageerror"] == [], errors["pageerror"]
            assert errors["console"] == [], errors["console"][:5]

    # ---------------- backend: legitimate mp4 + wav still submit and complete ----------------
    jobs_before_valid = total_jobs()
    for name, payload, mime in (("ok.mp4", GOOD_MP4, "video/mp4"), ("ok.wav", GOOD_WAV, "audio/wav")):
        r = client.post("/api/jobs", data={"output_format": "both"}, files={"media_file": (name, payload, mime)})
        assert r.status_code == 200, (name, r.status_code, r.text[:300])
        job = wait_job(client, r.json()["job"]["job_id"])
        assert job["status"] == "completed", (name, job.get("error"))
    assert total_jobs() == jobs_before_valid + 2
    names = upload_names()
    assert any(n.endswith("-ok.mp4") for n in names) and any(n.endswith("-ok.wav") for n in names), names
    assert len([n for n in names if n.endswith("-ok.mp4") or n.endswith("-ok.wav")]) == 2
    # path boundary: uploaded files live inside the isolated uploads dir only
    assert all((uploads / n).resolve().is_relative_to(uploads.resolve()) for n in names)
    assert all(".." not in n for n in names)


# =========================================================================== build / source consistency (static)
def test_build_artifacts_sources_and_lockfile_are_consistent() -> None:
    index = (DIST / "index.html").read_text(encoding="utf-8")
    # pre-paint theme resolver: no hard-coded dark attribute, localStorage -> prefers-color-scheme
    assert not re.search(r'<html[^>]*\sdata-theme="dark"', index), "index.html must not hard-code the dark theme"
    assert "localStorage.getItem(\"vivid-theme\")" in index or "localStorage.getItem('vivid-theme')" in index
    assert "(prefers-color-scheme: light)" in index
    assets = re.findall(r"/assets/([A-Za-z0-9_.\-]+)", index)
    assert any(a.endswith(".js") for a in assets) and any(a.endswith(".css") for a in assets), assets
    for name in assets:
        assert (DIST / "assets" / name).is_file() and (DIST / "assets" / name).stat().st_size > 1000, name

    css = "".join((DIST / "assets" / n).read_text(encoding="utf-8") for n in assets if n.endswith(".css"))
    js = "".join((DIST / "assets" / n).read_text(encoding="utf-8") for n in assets if n.endswith(".js"))
    # F-UI-06/07: bounded list track + shrinkable chain
    assert "grid-template-columns:minmax(0,1fr)" in css.replace(" ", "")
    assert ".task-list" in css and "overflow-wrap:anywhere" in css.replace(" ", "")
    assert ".task-row>.task-card" in css.replace(" ", "") and "min-width:0" in css.replace(" ", "")
    # F-UI-08: mobile 44px targets and the drawn checkbox / toggle switch hit boxes are in the built CSS
    assert "@media (max-width:720px)" in css.replace(" ", "") or "@media(max-width:720px)" in css.replace(" ", "")
    assert "min-height:44px" in css.replace(" ", "")
    assert "data:image/svg+xml" in css  # inline checkbox/radio glyphs (no external assets)
    assert ".switch{width:44px;height:44px}" in css.replace(" ", "")
    # F-UI-04: the built JS follows matchMedia and persists an explicit choice
    assert "prefers-color-scheme: light" in js and "vivid-theme" in js
    # F-UI-01: the built dialog code uses real HTML controls, remembers the opener and excludes SVG icons
    assert "data-dialog-opener" in js and "http://www.w3.org/1999/xhtml" in js and "a[href]" in js
    assert "area[href]" in js
    # F-UI-05: the built JS validates uploads client-side
    assert "不支持的文件类型" in js and "0 \u5b57\u8282" in js or "0 字节" in js

    # sources carry the same changes (the dist was rebuilt from these bytes)
    ui_src = (REPO_ROOT / "web" / "src" / "components" / "ui.tsx").read_text(encoding="utf-8")
    assert 'button:not([disabled]), [href]' not in ui_src, "the old [href] selector (matches SVG <use>) must be gone"
    assert "a[href]" in ui_src and "area[href]" in ui_src and "isTabbableElement" in ui_src and "data-dialog-opener" in ui_src
    app_src = (REPO_ROOT / "web" / "src" / "App.tsx").read_text(encoding="utf-8")
    assert "(prefers-color-scheme: light)" in app_src and "matchMedia" in app_src and "explicitThemeRef" in app_src
    sheet_src = (REPO_ROOT / "web" / "src" / "views" / "NewTaskSheet.tsx").read_text(encoding="utf-8")
    assert "validateUploadFile" in sheet_src and "MAX_UPLOAD_BYTES" in sheet_src and 'id="file-error"' in sheet_src
    extra_src = (REPO_ROOT / "web" / "src" / "ui-extra.css").read_text(encoding="utf-8")
    assert "grid-template-columns: minmax(0, 1fr)" in extra_src and "min-height: 44px" in extra_src
    docs = (REPO_ROOT / "docs" / "ui.md").read_text(encoding="utf-8")
    assert "prefers-color-scheme" in docs and "44×44" in docs and "validateUploadFile" in docs and "DIALOG_FOCUSABLE_SELECTOR" in docs

    # package.json / lock file / dist agree (no dependency drift, same package identity)
    pkg = json.loads((REPO_ROOT / "web" / "package.json").read_text(encoding="utf-8"))
    lock = json.loads((REPO_ROOT / "web" / "package-lock.json").read_text(encoding="utf-8"))
    assert pkg["name"] == lock["name"] == "vivid-web" and pkg["version"] == lock["version"]
    assert lock["lockfileVersion"] >= 3
    for dep in ("react", "react-dom", "vite", "typescript"):
        assert dep in pkg["dependencies"] or dep in pkg["devDependencies"]
        assert f"node_modules/{dep}" in lock["packages"], dep
    # no external/CDN resources in the shell or stylesheet
    assert not re.search(r"(?:src|href)=\"https?://", index)
    assert "fonts.googleapis" not in css + js and "cdn.jsdelivr" not in css + js


# =========================================================================== F-CROSS-01 (t61): search inputs at 390px
_SEARCH_HIT_JS = """() => {
  const out = [];
  for (const el of Array.from(document.querySelectorAll('input[type="search"]'))) {
    const cs = getComputedStyle(el);
    if (cs.display === 'none' || cs.visibility === 'hidden') continue;
    const r = el.getBoundingClientRect();
    if (r.width < 1 || r.height < 1) continue;
    if (r.right <= 0 || r.left >= window.innerWidth || r.bottom <= 0 || r.top >= window.innerHeight) continue;
    let ew = r.width, eh = r.height, via = 'self', labelBox = null;
    const lab = el.closest('label');
    if (lab && (lab.htmlFor === el.id || lab.contains(el))) {
      const lr = lab.getBoundingClientRect();
      labelBox = {w: lr.width, h: lr.height};
      if (lr.width >= r.width - 0.5 && lr.height >= r.height - 0.5) { ew = lr.width; eh = lr.height; via = 'label'; }
    }
    out.push({id: el.id, placeholder: el.getAttribute('placeholder') || '', input: {w: r.width, h: r.height}, label: labelBox, effective: {w: ew, h: eh, via}});
  }
  return out;
}"""


def test_mobile_390_transcript_search_hit_area_is_at_least_44px_and_other_targets_do_not_regress(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """F-CROSS-01: at 390px the transcript search box (label.search-inline) was 250x36 and its
    input 205x34 (the only F-UI-08 leftover).  Label hit area, inner input and the auditor's
    effective hit-box rule must all be >=44px; every other control stays >=44px.
    """
    sync_api = pytest.importorskip("playwright.sync_api")
    env = _prepare(tmp_path, monkeypatch)
    failed_id, normal_id = _create_jobs(env.client)
    _inject_long_text(env.settings, failed_id, normal_id)
    _isolate_pw_temp(monkeypatch, tmp_path)

    with LiveServer(app) as server:
        base = server.base_url
        with _browser_page(sync_api, server, viewport=(390, 844), color_scheme="dark") as (_ctx, page, errors):
            # ---------------- dashboard: topbar global search (input[type=search]) ----------------
            page.goto(base + "/", wait_until="networkidle")
            page.wait_for_selector("#task-list .task-row", timeout=15000)
            page.wait_for_timeout(350)
            searches = page.evaluate(_SEARCH_HIT_JS)
            assert [s["id"] for s in searches] == ["global-search"], searches
            for s in searches:
                assert s["label"] is not None and s["label"]["h"] >= 44 - 0.01, s
                assert s["effective"]["h"] >= 44 - 0.01 and s["effective"]["w"] >= 44 - 0.01, s
                assert s["input"]["h"] >= 44 - 0.01, s
            assert page.evaluate(_SMALL_TARGETS_JS) == [], "dashboard controls below 44x44 regressed"

            # ---------------- completed detail → transcript tab: #transcript-search ----------------
            page.goto(f"{base}/tasks/{normal_id}?tab=transcript", wait_until="networkidle")
            page.wait_for_selector("#transcript-search", timeout=15000)
            page.wait_for_selector("#panel-transcript", timeout=15000)
            page.wait_for_timeout(350)
            box = page.evaluate("""() => {
              const input = document.getElementById('transcript-search');
              const label = input.closest('label');
              const ir = input.getBoundingClientRect();
              const lr = label.getBoundingClientRect();
              return {
                labelClass: label.className,
                label: {x: lr.x, y: lr.y, w: lr.width, h: lr.height},
                input: {x: ir.x, y: ir.y, w: ir.width, h: ir.height},
                placeholder: input.getAttribute('placeholder'),
                vw: innerWidth, scrollWidth: document.documentElement.scrollWidth,
              };
            }""")
            assert box["labelClass"] == "search-inline" and box["placeholder"] == "搜索逐字稿内容", box
            # 1) the label is the effective hit area ...
            assert box["label"]["w"] >= 44 and box["label"]["h"] >= 44 - 0.01, f"label.search-inline hit area below 44px: {box}"
            # 2) ... and the inner input itself is >=44px tall as well (46px label -> 44px content box)
            assert box["input"]["w"] >= 44 and box["input"]["h"] >= 44 - 0.01, f"input#transcript-search below 44px: {box}"
            # 3) auditor's effective-hit-box rule (input wrapped/associated with a label uses the label box)
            searches = page.evaluate(_SEARCH_HIT_JS)
            tx = [s for s in searches if s["id"] == "transcript-search"]
            assert len(tx) == 1 and tx[0]["effective"]["via"] == "label", searches
            for s in searches:
                assert s["effective"]["h"] >= 44 - 0.01, s
                assert s["effective"]["w"] >= 44 - 0.01, s
                assert s["input"]["h"] >= 44 - 0.01, s
            # layout intact on the transcript tab at 390px
            assert box["scrollWidth"] <= box["vw"] + 1, box
            assert page.evaluate("document.body.dataset.view") == "detail"
            # every other rendered button/link/tab/select/checkbox/radio still >=44x44
            small = page.evaluate(_SMALL_TARGETS_JS)
            assert small == [], f"other controls regressed below 44x44 on the transcript tab: {small}"
            sizes = page.evaluate(_TARGET_SIZES_JS, ["#tab-overview", "#tab-transcript", "#tab-calibration", "#tab-artifacts", "#tab-events", ".detail-back", ".detail-actions .btn"])
            for sel, entries in sizes.items():
                assert entries, f"no visible target for {sel}"
                for entry in entries:
                    assert entry["w"] >= 44 and entry["h"] >= 44, (sel, entry)

            # 4) real pointer interaction through the label's hit area (click on the label padding,
            #    left of the input text area) focuses the search input; typing filters segments.
            page.mouse.click(box["label"]["x"] + 8, box["label"]["y"] + box["label"]["h"] / 2)
            assert page.evaluate("() => document.activeElement && document.activeElement.id") == "transcript-search"
            page.keyboard.type("街角")
            page.wait_for_function("() => document.getElementById('transcript-count').textContent.includes('匹配 1 / 3')", timeout=5000)
            panel_text = page.inner_text("#panel-transcript")
            assert "街角与停留" in panel_text and "这是第一段转写" not in panel_text, panel_text[:300]
            # still no layout overflow / small targets once the filtered state is rendered
            after = page.evaluate("() => ({vw: innerWidth, scrollWidth: document.documentElement.scrollWidth})")
            assert after["scrollWidth"] <= after["vw"] + 1, after
            assert page.evaluate(_SMALL_TARGETS_JS) == []
            for s in page.evaluate(_SEARCH_HIT_JS):
                assert s["effective"]["h"] >= 44 - 0.01 and s["input"]["h"] >= 44 - 0.01, s

            assert errors["pageerror"] == [], errors["pageerror"]
            assert errors["console"] == [], errors["console"][:5]
