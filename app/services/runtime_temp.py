from __future__ import annotations

import os
import sys
import tempfile
from pathlib import Path

from ..exceptions import VividError

_TEMP_ENV_NAMES = ("TEMP", "TMP", "TMPDIR")


def project_temp_dir(*, repo_root: Path | None = None) -> Path:
    """Create the shared temporary-file root inside the application project."""
    if repo_root is None:
        repo_root = (
            Path(sys.executable).resolve().parent
            if getattr(sys, "frozen", False)
            else Path(__file__).resolve().parents[2]
        )
    directory = repo_root.expanduser().resolve() / "data" / ".vivid" / "tmp"
    try:
        directory.mkdir(parents=True, exist_ok=True)
    except OSError as exc:
        raise VividError(f"Cannot create project temporary directory: {directory}") from exc
    return directory


def project_temp_env(*, repo_root: Path | None = None) -> dict[str, str]:
    """Build temporary-directory overrides for a child process."""
    directory = str(project_temp_dir(repo_root=repo_root))
    return {name: directory for name in _TEMP_ENV_NAMES}


def configure_project_temp(*, repo_root: Path | None = None) -> Path:
    """Configure this process before starting Playwright's Node.js driver.

    Playwright creates artifacts and browser profiles in the driver's temporary
    directory, so browser launch options alone cannot redirect those files.
    Keep the overrides for the lifetime of the process so concurrent sessions
    and their child processes share the same project-local root.
    """
    overrides = project_temp_env(repo_root=repo_root)
    os.environ.update(overrides)
    # Python may already have cached the user directory in gettempdir().
    tempfile.tempdir = overrides["TMPDIR"]
    return Path(tempfile.tempdir)
