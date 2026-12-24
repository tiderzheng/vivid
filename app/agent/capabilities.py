from __future__ import annotations

import importlib.util
import os
import platform as platform_module
import shutil
import sys
from pathlib import Path
from typing import Any, Mapping

from ..config import Settings
from ..services.ffmpeg_locator import inspect_ffmpeg
from ..services.api_key_resolver import resolve_api_key_detailed
from ..subsystems.transcription.catalog import TRANSCRIPTION_MODELS
from .errors import (
    ACQUISITION_MODES,
    CONTRACT_VERSION,
    OUTPUT_FORMATS,
    RESUME_STAGES,
    SCHEMA_VERSION,
    TRANSCRIPTION_BACKENDS,
    VISION_BACKENDS,
)

SECRET_ENV_VARS = (
    "SILICONFLOW_API_KEY",
    "DASHSCOPE_API_KEY",
    "VIVID_VISION_API_KEY",
    "VIVID_BILI_COOKIE",
    "BILI_SESSDATA",
)


def _module_available(name: str) -> bool:
    try:
        return importlib.util.find_spec(name) is not None
    except (ImportError, ValueError):
        return False


def _find_browser() -> str | None:
    for candidate in ("chrome", "msedge", "chromium", "google-chrome", "chromium-browser"):
        found = shutil.which(candidate)
        if found:
            return found
    if os.name == "nt":
        roots = [
            os.environ.get("PROGRAMFILES"),
            os.environ.get("PROGRAMFILES(X86)"),
            os.environ.get("LOCALAPPDATA"),
        ]
        relative = [
            ("Google", "Chrome", "Application", "chrome.exe"),
            ("Microsoft", "Edge", "Application", "msedge.exe"),
            ("Chromium", "Application", "chrome.exe"),
        ]
        for root in roots:
            if not root:
                continue
            for parts in relative:
                candidate = Path(root).joinpath(*parts)
                if candidate.is_file():
                    return str(candidate)
    return None


def build_doctor_payload(
    settings: Settings,
    *,
    data_dir: Path,
    db_path: Path,
    max_workers: int,
    runner_module: str,
    runner_callable: str,
    queue_counts: dict[str, int],
    include_queue: bool = True,
    db_probe: dict[str, Any] | None = None,
    queue_error: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Read-only, offline capability diagnostics. Never installs or downloads.

    ``db_probe`` is the read-only health snapshot from ``AgentStore.probe_readonly``
    (missing / ok / corrupt / unreadable / schema_newer / schema_incompatible).
    ``queue_error`` replaces the queue counts with an explicit error object when the
    existing database cannot be read (never fake all-zero counts).
    """
    db_probe = dict(db_probe) if isinstance(db_probe, Mapping) else {}
    db_exists = bool(db_probe.get("exists", db_path.is_file()))
    db_state = str(db_probe.get("state") or ("missing" if not db_exists else "unknown"))
    db_readable = bool(db_probe.get("readable", db_state == "missing"))
    db_integrity = str(db_probe.get("integrity") or ("missing" if not db_exists else "unknown"))
    db_schema = dict(db_probe.get("schema") or {})
    if not db_schema:
        db_schema = {
            "supported_version": SCHEMA_VERSION,
            "versions": [],
            "max_version": None,
            "compatible": db_state in {"missing", "ok"},
            "state": db_state,
        }
    db_schema_compatible = bool(db_schema.get("compatible", False))
    ffmpeg_info = inspect_ffmpeg(
        preferred=settings.ffmpeg_bin,
        repo_root=settings.repo_root,
        tools_root=settings.tools_root,
    )
    ffmpeg_ok = bool(ffmpeg_info.get("available"))
    browser_path = _find_browser()
    bili_helper_path = settings.bili_script
    douyin_helper_path = settings.douyin_script
    bili_helper_ok = bool(bili_helper_path and Path(bili_helper_path).is_file())
    douyin_helper_ok = bool(douyin_helper_path and Path(douyin_helper_path).is_file())
    summary_prompts_ok = bool(settings.summary_prompts_path and settings.summary_prompts_path.is_file())
    summary_providers_ok = bool(settings.summary_providers_path and settings.summary_providers_path.is_file())
    vision_api_ok = bool(settings.vision_api_configs_path and settings.vision_api_configs_path.is_file())
    vision_prompts_ok = bool(settings.vision_prompts_path and settings.vision_prompts_path.is_file())
    presets_ok = bool(settings.transcription_presets_path and settings.transcription_presets_path.is_file())
    yt_dlp_ok = _module_available("yt_dlp")
    node_ok = shutil.which("node") is not None

    provider_ids: list[str] = []
    models: list[str] = []
    providers_configured = False
    if summary_providers_ok:
        try:
            from ..subsystems.summary.store import load_summary_provider_store

            provider_store = load_summary_provider_store(settings.summary_providers_path)
            enabled = provider_store.get_providers()
            provider_ids = [str(item.id) for item in enabled]
            models = [str(item.model) for item in enabled if getattr(item, "model", None)]
            for item in enabled:
                env_name = str(getattr(item, "api_key_env", "") or "")
                # Resolve env first, then the read-only DSH credential ref fallback
                # (CNKI_API_KEY). Only booleans/ids/models leave doctor; never values.
                if env_name and resolve_api_key_detailed(env_name).found:
                    providers_configured = True
        except Exception:  # noqa: BLE001 - doctor never fails on a broken config
            provider_ids = []
            models = []
    if os.environ.get("SILICONFLOW_API_KEY") or os.environ.get("DASHSCOPE_API_KEY"):
        providers_configured = True

    checks: list[dict[str, Any]] = [
        {"id": "python", "ok": True, "required": True, "detail": None},
        {
            "id": "ffmpeg",
            "ok": ffmpeg_ok,
            "required": False,
            "detail": {"path": ffmpeg_info.get("resolved"), "source": ffmpeg_info.get("source")},
        },
        {"id": "opencv", "ok": _module_available("cv2"), "required": False, "detail": None},
        {
            "id": "faster_whisper",
            "ok": _module_available("faster_whisper"),
            "required": False,
            "detail": None,
        },
        {
            "id": "ctranslate2",
            "ok": _module_available("ctranslate2"),
            "required": False,
            "detail": None,
        },
        {"id": "funasr", "ok": _module_available("funasr"), "required": False, "detail": None},
        {"id": "modelscope", "ok": _module_available("modelscope"), "required": False, "detail": None},
        {"id": "torch", "ok": _module_available("torch"), "required": False, "detail": None},
        {"id": "torchaudio", "ok": _module_available("torchaudio"), "required": False, "detail": None},
        {"id": "yt_dlp", "ok": yt_dlp_ok, "required": False, "detail": None},
        {"id": "node", "ok": node_ok, "required": False, "detail": None},
        {
            "id": "browser",
            "ok": browser_path is not None,
            "required": False,
            "detail": {"browser": browser_path},
        },
        {
            "id": "bilibili_helper",
            "ok": bili_helper_ok,
            "required": False,
            "detail": {"path": str(bili_helper_path) if bili_helper_path else None},
        },
        {
            "id": "douyin_helper",
            "ok": douyin_helper_ok,
            "required": False,
            "detail": {"path": str(douyin_helper_path) if douyin_helper_path else None},
        },
        {
            "id": "summary_configs",
            "ok": summary_prompts_ok and summary_providers_ok,
            "required": False,
            "detail": {"prompts": summary_prompts_ok, "providers": summary_providers_ok},
        },
        {
            "id": "vision_configs",
            "ok": vision_api_ok and vision_prompts_ok,
            "required": False,
            "detail": {"api_configs": vision_api_ok, "prompts": vision_prompts_ok},
        },
        {
            "id": "transcription_presets",
            "ok": presets_ok,
            "required": False,
            "detail": {"presets": presets_ok},
        },
        {
            "id": "db_readable",
            "ok": db_readable,
            "required": True,
            "detail": {"state": db_state, "exists": db_exists},
        },
        {
            "id": "db_integrity",
            "ok": db_integrity in {"ok", "missing"},
            "required": True,
            "detail": {
                "state": db_integrity,
                "messages": list(db_probe.get("integrity_messages") or []),
            },
        },
        {
            "id": "db_schema",
            "ok": db_schema_compatible,
            "required": True,
            "detail": {
                "state": db_schema.get("state"),
                "compatible": db_schema_compatible,
                "max_version": db_schema.get("max_version"),
                "supported_version": db_schema.get("supported_version", SCHEMA_VERSION),
                "versions": list(db_schema.get("versions") or []),
            },
        },
    ]

    ready = all(check["ok"] for check in checks if check["required"])
    inputs = {
        "local_file": True,
        "bilibili": bili_helper_ok,
        "douyin": douyin_helper_ok or browser_path is not None,
        "youtube": yt_dlp_ok,
        "generic": yt_dlp_ok,
    }
    queue = {
        "queued": 0,
        "running": 0,
        "completed": 0,
        "failed": 0,
        "cancelled": 0,
    }
    if include_queue:
        for key in queue:
            queue[key] = int(queue_counts.get(key, 0))
        if queue_error is not None:
            # Existing DB that cannot be read: explicit error instead of fabricated zeros.
            queue = {"available": False, "error": dict(queue_error)}

    models_summary: dict[str, Any] | None = None
    try:
        from .service import models_doctor_summary

        models_summary = models_doctor_summary(settings)
    except Exception:  # noqa: BLE001 - doctor never fails because of the model catalog
        models_summary = None

    payload = {
        "contract_version": str(CONTRACT_VERSION),
        "schema_version": SCHEMA_VERSION,
        "ready": bool(ready),
        "runtime": {
            "python_version": platform_module.python_version(),
            "platform": sys.platform,
            "repo_root": str(settings.repo_root),
            "data_dir": str(data_dir),
            "db_path": str(db_path),
            "db_exists": db_exists,
            "db_state": db_state,
            "db_readable": db_readable,
            "db_integrity": db_integrity,
            "db_schema": db_schema,
            "db_error": db_probe.get("error"),
            "max_workers": int(max_workers),
            "runner": {"module": runner_module, "callable": runner_callable},
        },
        "queue": queue,
        "checks": checks,
        "inputs": inputs,
        "backends": {
            "output_formats": list(OUTPUT_FORMATS),
            "acquisition_modes": list(ACQUISITION_MODES),
            "transcription_backends": list(TRANSCRIPTION_BACKENDS),
            "vision_backends": list(VISION_BACKENDS),
            "transcription_models": list(TRANSCRIPTION_MODELS),
            "resume_stages": list(RESUME_STAGES),
            "summary": {
                "providers_configured": bool(providers_configured),
                "provider_ids": provider_ids,
                "models": models,
            },
            "models": models_summary,
        },
        "secrets_present": {name: bool(os.environ.get(name)) for name in SECRET_ENV_VARS},
    }
    return payload
