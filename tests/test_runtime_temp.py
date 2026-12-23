from __future__ import annotations

import asyncio
import os
import sys
import tempfile
from pathlib import Path
from types import SimpleNamespace

import pytest

from app.exceptions import VividError
from app.services import douyin_browser, douyin_cookie_store, runtime_temp

_TEMP_ENV_NAMES = ("TEMP", "TMP", "TMPDIR")


def test_project_temp_env_is_anchored_to_project_root(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    project = tmp_path / "project"
    elsewhere = tmp_path / "elsewhere"
    elsewhere.mkdir()
    monkeypatch.chdir(elsewhere)
    for name in _TEMP_ENV_NAMES:
        monkeypatch.setenv(name, "unwritable-user-temp")

    env = runtime_temp.project_temp_env(repo_root=project)

    expected = project / "data" / ".vivid" / "tmp"
    assert expected.is_dir()
    assert env == {name: str(expected) for name in _TEMP_ENV_NAMES}
    assert all(os.environ[name] == "unwritable-user-temp" for name in _TEMP_ENV_NAMES)


@pytest.mark.parametrize("frozen", [False, True])
def test_project_temp_dir_matches_application_root(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, frozen: bool,
) -> None:
    monkeypatch.setattr(runtime_temp, "__file__", str(tmp_path / "app" / "services" / "runtime_temp.py"))
    monkeypatch.setattr(sys, "frozen", frozen, raising=False)
    monkeypatch.setattr(sys, "executable", str(tmp_path / "dist" / "vivid.exe"))
    root = tmp_path / "dist" if frozen else tmp_path

    assert runtime_temp.project_temp_dir() == root / "data" / ".vivid" / "tmp"


def test_configure_project_temp_replaces_cached_user_directory(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    user_temp = tmp_path / "user-temp"
    for name in _TEMP_ENV_NAMES:
        monkeypatch.setenv(name, str(user_temp))
    monkeypatch.setattr(tempfile, "tempdir", str(user_temp))

    directory = runtime_temp.configure_project_temp(repo_root=tmp_path)

    assert directory == tmp_path / "data" / ".vivid" / "tmp"
    assert Path(tempfile.gettempdir()) == directory
    assert all(os.environ[name] == str(directory) for name in _TEMP_ENV_NAMES)
    with tempfile.TemporaryDirectory(prefix="vivid-douyin-edge-") as profile:
        assert Path(profile).parent == directory
    assert not Path(profile).exists()
    assert not user_temp.exists()


def test_project_temp_dir_reports_creation_failure(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    (tmp_path / "data").write_text("not a directory", encoding="utf-8")
    for name in _TEMP_ENV_NAMES:
        monkeypatch.setenv(name, "user-temp")

    with pytest.raises(VividError, match="Cannot create project temporary directory") as caught:
        runtime_temp.configure_project_temp(repo_root=tmp_path)

    assert isinstance(caught.value.__cause__, OSError)
    assert all(os.environ[name] == "user-temp" for name in _TEMP_ENV_NAMES)


@pytest.mark.parametrize("entrypoint", ["detail", "anonymous", "login"])
def test_douyin_configures_temp_before_starting_playwright(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, entrypoint: str,
) -> None:
    monkeypatch.setattr(runtime_temp, "__file__", str(tmp_path / "app" / "services" / "runtime_temp.py"))
    monkeypatch.setattr(sys, "frozen", False, raising=False)
    for name in _TEMP_ENV_NAMES:
        monkeypatch.setenv(name, "unwritable-user-temp")
    monkeypatch.setattr(tempfile, "tempdir", "cached-user-temp")
    expected = tmp_path / "data" / ".vivid" / "tmp"
    started = []

    def start_driver() -> None:
        # Fail at driver startup after checking its inherited environment.
        assert expected.is_dir()
        assert all(os.environ[name] == str(expected) for name in _TEMP_ENV_NAMES)
        assert Path(tempfile.gettempdir()) == expected
        started.append(True)
        raise RuntimeError("driver startup reached")

    fake_api = SimpleNamespace(
        sync_playwright=start_driver,
        async_playwright=start_driver,
        TimeoutError=TimeoutError,
    )
    monkeypatch.setitem(sys.modules, "playwright.sync_api", fake_api)
    monkeypatch.setitem(sys.modules, "playwright.async_api", fake_api)

    with pytest.raises((RuntimeError, VividError), match="driver startup reached"):
        if entrypoint == "detail":
            douyin_browser._fetch_detail_payload("123456", executable="chrome", timeout=5, headless=True)
        elif entrypoint == "anonymous":
            douyin_cookie_store._create_anonymous_session_with_playwright("https://www.douyin.com/")
        else:
            asyncio.run(douyin_cookie_store.capture_douyin_cookies())

    assert started == [True]
