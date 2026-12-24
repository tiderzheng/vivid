from __future__ import annotations

import os
import signal
import subprocess
import sys
import time
from pathlib import Path

from ..services.quickread_lock import process_exists


def pid_alive(pid: int | None) -> bool:
    if pid is None:
        return False
    try:
        value = int(pid)
    except (TypeError, ValueError):
        return False
    if value <= 0:
        return False
    return bool(process_exists(value))


def wait_for_pid_exit(pid: int | None, timeout_s: float) -> bool:
    """Return True once the pid is gone (or already was), False on timeout."""
    if not pid_alive(pid):
        return True
    deadline = time.monotonic() + max(0.0, float(timeout_s))
    while time.monotonic() < deadline:
        time.sleep(0.05)
        if not pid_alive(pid):
            return True
    return not pid_alive(pid)


def terminate_process_tree(pid: int | None, *, timeout_s: float = 5.0) -> bool:
    """Terminate a worker process and its children. Returns True if it exited."""
    if pid is None:
        return True
    try:
        pid = int(pid)
    except (TypeError, ValueError):
        return True
    if pid <= 0:
        return True
    if not pid_alive(pid):
        return True
    started = time.monotonic()
    if os.name == "nt":
        try:
            subprocess.run(
                ["taskkill", "/PID", str(pid), "/T", "/F"],
                capture_output=True,
                timeout=max(1.0, float(timeout_s)),
                check=False,
            )
        except (OSError, subprocess.SubprocessError):
            try:
                os.kill(pid, signal.SIGTERM)
            except OSError:
                pass
        remaining = max(0.1, float(timeout_s) - (time.monotonic() - started))
        return wait_for_pid_exit(pid, remaining)
    # POSIX: the worker is spawned with start_new_session=True, so it leads its own group.
    try:
        pgid = os.getpgid(pid)
    except OSError:
        pgid = None
    graceful_deadline = started + max(0.2, float(timeout_s) / 2.0)
    try:
        if pgid is not None:
            os.killpg(pgid, signal.SIGTERM)
        else:
            os.kill(pid, signal.SIGTERM)
    except OSError:
        pass
    while time.monotonic() < graceful_deadline:
        if not pid_alive(pid):
            return True
        time.sleep(0.05)
    try:
        if pgid is not None:
            os.killpg(pgid, signal.SIGKILL)
        else:
            os.kill(pid, signal.SIGKILL)
    except OSError:
        pass
    remaining = max(0.1, float(timeout_s) - (time.monotonic() - started))
    return wait_for_pid_exit(pid, remaining)


def job_run_dir(data_dir: Path, job_id: str) -> Path:
    return Path(data_dir) / "agent" / "jobs" / job_id


def spawn_worker(
    *,
    db_path: Path,
    data_dir: Path,
    job_id: str,
    runner: str | None = None,
    max_workers: int | None = None,
    repo_root: Path | None = None,
) -> int:
    """Start a detached `app.agent_worker` process and return its pid."""
    data_dir = Path(data_dir)
    run_dir = job_run_dir(data_dir, job_id)
    run_dir.mkdir(parents=True, exist_ok=True)
    stdout_path = run_dir / "worker.stdout.log"
    stderr_path = run_dir / "worker.stderr.log"
    command = [
        sys.executable,
        "-m",
        "app.agent_worker",
        "--db",
        str(Path(db_path)),
        "--data-dir",
        str(data_dir),
        "--job-id",
        str(job_id),
    ]
    if runner:
        command.extend(["--runner", str(runner)])
    env = os.environ.copy()
    if max_workers is not None:
        env["VIVID_AGENT_MAX_WORKERS"] = str(int(max_workers))
    cwd = str(repo_root) if repo_root else None
    popen_kwargs: dict = {
        "cwd": cwd,
        "stdin": subprocess.DEVNULL,
        "env": env,
        "close_fds": True,
    }
    if os.name == "nt":
        flags = getattr(subprocess, "DETACHED_PROCESS", 0) | getattr(
            subprocess, "CREATE_NEW_PROCESS_GROUP", 0
        )
        popen_kwargs["creationflags"] = flags
    else:
        popen_kwargs["start_new_session"] = True
    with open(stdout_path, "ab") as stdout_file, open(stderr_path, "ab") as stderr_file:
        process = subprocess.Popen(
            command,
            stdout=stdout_file,
            stderr=stderr_file,
            **popen_kwargs,
        )
    return int(process.pid)
