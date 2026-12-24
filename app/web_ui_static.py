from __future__ import annotations

"""Locate and serve the built Vite SPA shipped with the repository.

The frontend source lives in ``web/`` and is built into ``app/web_ui_dist/``
(``npm --prefix web run build``).  At runtime no Node.js toolchain is needed:
FastAPI mounts ``/assets`` from the dist directory and falls back to
``index.html`` for client-side routes.  When the dist is missing (source
checkout without a build), callers can still fall back to the legacy
single-page UI (``/legacy``).

Packaging: ``Vivid.spec`` bundles ``app/web_ui_dist`` as ``app/web_ui_dist``
data inside the PyInstaller bundle; ``_resolve_dist_dir`` checks the frozen
locations (``sys._MEIPASS`` / the executable directory) before the source
checkout location.
"""

import sys
from pathlib import Path

from fastapi.responses import FileResponse, HTMLResponse


def _resolve_dist_dir() -> Path:
    candidates: list[Path] = []
    if getattr(sys, "frozen", False):
        meipass = getattr(sys, "_MEIPASS", None)
        if meipass:
            candidates.append(Path(meipass) / "app" / "web_ui_dist")
            candidates.append(Path(meipass) / "web_ui_dist")
        exe_dir = Path(sys.executable).resolve().parent
        candidates.append(exe_dir / "app" / "web_ui_dist")
        candidates.append(exe_dir / "_internal" / "app" / "web_ui_dist")
    candidates.append(Path(__file__).resolve().parent / "web_ui_dist")
    for candidate in candidates:
        if (candidate / "index.html").is_file():
            return candidate
    return candidates[-1]


_DIST_DIR = _resolve_dist_dir()
_INDEX_HTML = _DIST_DIR / "index.html"
_ASSETS_DIR = _DIST_DIR / "assets"

_MISSING_BUILD_HTML = """<!doctype html>
<html lang="zh-CN"><head><meta charset="utf-8"><title>Vivid · 界面尚未构建</title></head>
<body><h1>Vivid 新版界面尚未构建</h1>
<p>请在仓库根目录运行 <code>npm --prefix web ci</code> 与 <code>npm --prefix web run build</code>（或
<code>scripts/build_web_ui.ps1</code> / <code>scripts/build_web_ui.sh</code>），
或访问 <a href="/legacy">/legacy</a> 使用旧版界面。</p></body></html>
"""


def dist_dir() -> Path:
    return _DIST_DIR


def assets_dir() -> Path:
    return _ASSETS_DIR


def index_path() -> Path:
    return _INDEX_HTML


def has_built_ui() -> bool:
    return _INDEX_HTML.is_file()


def spa_index_response() -> FileResponse | HTMLResponse:
    """Return the built SPA shell, or a helpful 503 page when not built."""
    if has_built_ui():
        return FileResponse(
            _INDEX_HTML,
            media_type="text/html; charset=utf-8",
            headers={"Cache-Control": "no-cache"},
        )
    return HTMLResponse(_MISSING_BUILD_HTML, status_code=503)
