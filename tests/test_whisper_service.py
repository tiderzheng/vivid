from __future__ import annotations

import os
import sys
import types
from pathlib import Path

import httpx
import pytest

from app.subsystems.transcription.whisper_service import WhisperService


def test_whisper_service_uses_faster_whisper_model(tmp_path, monkeypatch):
    audio_path = tmp_path / "audio.wav"
    audio_path.write_bytes(b"wav")
    calls = []

    class FakeSegment:
        id = 0
        start = 0.0
        end = 1.0
        text = " 你好"

    class FakeInfo:
        language = "zh"

    class FakeWhisperModel:
        def __init__(self, model_name, **kwargs):
            calls.append((model_name, kwargs))

        def transcribe(self, audio, **kwargs):
            assert audio == str(audio_path)
            assert kwargs == {"language": "zh", "task": "transcribe"}
            return [FakeSegment()], FakeInfo()

    fake_module = types.ModuleType("faster_whisper")
    fake_module.WhisperModel = FakeWhisperModel
    monkeypatch.setitem(sys.modules, "faster_whisper", fake_module)

    service = WhisperService(whisper_root=tmp_path / "models")
    result = service.transcribe(
        audio_path,
        model_name="large-v3-turbo",
        device="cpu",
        language="zh",
        task="transcribe",
    )

    assert calls == [
        (
            "large-v3-turbo",
            {
                "device": "cpu",
                "compute_type": "int8",
                "download_root": str(tmp_path / "models"),
            },
        )
    ]
    assert result["text"] == "你好"
    assert result["language"] == "zh"
    assert result["segments"] == [{"id": 0, "start": 0.0, "end": 1.0, "text": " 你好"}]


def test_whisper_service_exposes_real_segment_times_and_duration(tmp_path, monkeypatch):
    audio_path = tmp_path / "audio.wav"
    audio_path.write_bytes(b"wav")

    class FakeSegment:
        def __init__(self, segment_id, start, end, text):
            self.id = segment_id
            self.start = start
            self.end = end
            self.text = text

    class FakeInfo:
        language = "en"
        duration = 12.5

    class FakeWhisperModel:
        def __init__(self, model_name, **kwargs):
            pass

        def transcribe(self, audio, **kwargs):
            return [
                FakeSegment(0, 0.0, 1.25, " Hello"),
                FakeSegment(1, 2.5, 3.75, " world"),
            ], FakeInfo()

    fake_module = types.ModuleType("faster_whisper")
    fake_module.WhisperModel = FakeWhisperModel
    monkeypatch.setitem(sys.modules, "faster_whisper", fake_module)

    service = WhisperService()
    result = service.transcribe(audio_path, "large-v3-turbo", "cpu", "en", "transcribe")

    assert result["text"] == "Hello world"
    assert result["duration"] == 12.5
    assert result["segments"] == [
        {"id": 0, "start": 0.0, "end": 1.25, "text": " Hello"},
        {"id": 1, "start": 2.5, "end": 3.75, "text": " world"},
    ]


def test_whisper_service_uses_float16_on_cuda(tmp_path, monkeypatch):
    audio_path = tmp_path / "audio.wav"
    audio_path.write_bytes(b"wav")
    calls = []

    class FakeWhisperModel:
        def __init__(self, model_name, **kwargs):
            calls.append((model_name, kwargs))

        def transcribe(self, *_args, **_kwargs):
            return [], type("Info", (), {"language": "zh"})()

    fake_module = types.ModuleType("faster_whisper")
    fake_module.WhisperModel = FakeWhisperModel
    monkeypatch.setitem(sys.modules, "faster_whisper", fake_module)

    service = WhisperService()
    service.transcribe(audio_path, "large-v3-turbo", "cuda", None, "transcribe")

    assert calls == [
        (
            "large-v3-turbo",
            {
                "device": "cuda",
                "compute_type": "float16",
            },
        )
    ]


def _set_proxy_environment(monkeypatch, no_proxy_value: str) -> dict[str, str]:
    proxies = {
        "HTTP_PROXY": "http://127.0.0.1:18080",
        "HTTPS_PROXY": "http://127.0.0.1:18080",
        "ALL_PROXY": "http://127.0.0.1:18080",
    }
    for key, value in proxies.items():
        monkeypatch.setenv(key, value)
        monkeypatch.setenv(key.lower(), value)
    monkeypatch.setenv("NO_PROXY", no_proxy_value)
    monkeypatch.setenv("no_proxy", no_proxy_value)
    return proxies


def _install_fake_whisper_module(monkeypatch, model_class) -> None:
    fake_module = types.ModuleType("faster_whisper")
    fake_module.WhisperModel = model_class
    monkeypatch.setitem(sys.modules, "faster_whisper", fake_module)


class _FakeSegment:
    id = 0
    start = 0.0
    end = 1.0
    text = " ok"


class _FakeInfo:
    language = "zh"
    duration = 1.0


def test_whisper_service_normalizes_bracketed_ipv6_no_proxy_before_model_load(tmp_path, monkeypatch):
    audio_path = tmp_path / "audio.wav"
    audio_path.write_bytes(b"wav")
    bad_no_proxy = "localhost,127.0.0.1,::1,[::1]"
    proxies = _set_proxy_environment(monkeypatch, bad_no_proxy)
    calls = []

    # Reproduce the real DSH/pwsh failure: httpx cannot parse NO_PROXY [::1].
    with pytest.raises(httpx.InvalidURL):
        httpx.Client()

    class FakeWhisperModel:
        def __init__(self, model_name, **kwargs):
            calls.append((model_name, kwargs))
            self.seen_no_proxy = os.environ.get("NO_PROXY")
            self.seen_proxies = {key: os.environ.get(key) for key in proxies}
            # Mirrors huggingface_hub building its httpx client during model
            # resolution; this must not raise now that NO_PROXY is normalized.
            with httpx.Client(timeout=0.001):
                pass

        def transcribe(self, audio, **kwargs):
            assert audio == str(audio_path)
            return [_FakeSegment()], _FakeInfo()

    _install_fake_whisper_module(monkeypatch, FakeWhisperModel)
    service = WhisperService(whisper_root=tmp_path / "models")

    result = service.transcribe(audio_path, "large-v3-turbo", "cpu", "zh", "transcribe")

    assert result["text"] == "ok"
    assert calls == [
        (
            "large-v3-turbo",
            {
                "device": "cpu",
                "compute_type": "int8",
                "download_root": str(tmp_path / "models"),
            },
        )
    ]
    assert os.environ["NO_PROXY"] == "localhost,127.0.0.1,::1"
    assert os.environ.get("no_proxy") == "localhost,127.0.0.1,::1"
    for key, value in proxies.items():
        assert os.environ[key] == value
    assert service._models[("large-v3-turbo", "cpu", "int8")].seen_no_proxy == "localhost,127.0.0.1,::1"
    assert service._models[("large-v3-turbo", "cpu", "int8")].seen_proxies == proxies
    with httpx.Client(timeout=0.001):
        pass


def test_whisper_service_leaves_normal_no_proxy_unchanged(tmp_path, monkeypatch):
    audio_path = tmp_path / "audio.wav"
    audio_path.write_bytes(b"wav")
    normal_no_proxy = "localhost,127.0.0.1,::1,*.internal"
    proxies = _set_proxy_environment(monkeypatch, normal_no_proxy)
    seen = []

    class FakeWhisperModel:
        def __init__(self, model_name, **kwargs):
            seen.append((model_name, dict(kwargs), os.environ.get("NO_PROXY")))
            with httpx.Client(timeout=0.001):
                pass

        def transcribe(self, audio, **kwargs):
            return [_FakeSegment()], _FakeInfo()

    _install_fake_whisper_module(monkeypatch, FakeWhisperModel)
    service = WhisperService(whisper_root=tmp_path / "models")

    service.transcribe(audio_path, "base", "cpu", "zh", "transcribe")

    assert seen == [("base", {"device": "cpu", "compute_type": "int8", "download_root": str(tmp_path / "models")}, normal_no_proxy)]
    assert os.environ["NO_PROXY"] == normal_no_proxy
    assert os.environ.get("no_proxy") == normal_no_proxy
    for key, value in proxies.items():
        assert os.environ[key] == value


_FAKE_REVISION = "a" * 40
_FAKE_REPO_ID = "mobiuslabsgmbh/faster-whisper-large-v3-turbo"


def _write_fake_whisper_cache(cache_dir, repo_id: str = _FAKE_REPO_ID):
    repo_dir = cache_dir / ("models--" + repo_id.replace("/", "--"))
    snapshot = repo_dir / "snapshots" / _FAKE_REVISION
    snapshot.mkdir(parents=True)
    (repo_dir / "refs").mkdir()
    (repo_dir / "refs" / "main").write_text(_FAKE_REVISION, encoding="utf-8")
    (snapshot / "config.json").write_text("{}", encoding="utf-8")
    (snapshot / "preprocessor_config.json").write_text("{}", encoding="utf-8")
    (snapshot / "model.bin").write_bytes(b"offline-fake-model-weights")
    (snapshot / "tokenizer.json").write_text("{}", encoding="utf-8")
    (snapshot / "vocabulary.json").write_text("{}", encoding="utf-8")
    return snapshot


def _cache_entries(root):
    return sorted(str(path.relative_to(root)) for path in root.rglob("*"))


def test_whisper_service_uses_complete_local_cache_without_download_or_network(tmp_path, monkeypatch):
    import faster_whisper
    import huggingface_hub
    from faster_whisper import utils as faster_whisper_utils

    audio_path = tmp_path / "audio.wav"
    audio_path.write_bytes(b"wav")
    models_root = tmp_path / "models"
    snapshot = _write_fake_whisper_cache(models_root)
    before = _cache_entries(models_root)
    _set_proxy_environment(monkeypatch, "localhost,127.0.0.1,::1,[::1]")
    calls = []
    network_attempts = []

    def fail_repo_info(*_args, **_kwargs):
        network_attempts.append("repo_info")
        raise AssertionError("cache hit must not query the Hugging Face Hub")

    def fail_send(self, request, *_args, **_kwargs):
        network_attempts.append(str(request.url))
        raise AssertionError("cache hit must not perform HTTP requests")

    monkeypatch.setattr(huggingface_hub.HfApi, "repo_info", fail_repo_info)
    monkeypatch.setattr(httpx.Client, "send", fail_send)

    class FakeCachedWhisperModel:
        def __init__(self, model_name, **kwargs):
            calls.append((model_name, dict(kwargs)))
            self.model_path = faster_whisper_utils.download_model(
                model_name,
                local_files_only=kwargs.get("local_files_only", False),
                cache_dir=kwargs.get("download_root"),
            )
            # huggingface_hub constructs httpx clients from the environment.
            with httpx.Client(timeout=0.001):
                pass

        def transcribe(self, audio, **kwargs):
            return [_FakeSegment()], _FakeInfo()

    monkeypatch.setattr(faster_whisper, "WhisperModel", FakeCachedWhisperModel)
    service = WhisperService(whisper_root=models_root)

    first = service.transcribe(audio_path, "large-v3-turbo", "cpu", "zh", "transcribe")
    second = service.transcribe(audio_path, "large-v3-turbo", "cpu", "zh", "transcribe")

    assert first["text"] == "ok"
    assert second["text"] == "ok"
    assert calls == [
        (
            "large-v3-turbo",
            {
                "device": "cpu",
                "compute_type": "int8",
                "download_root": str(models_root),
                "local_files_only": True,
            },
        )
    ]
    assert network_attempts == []
    assert _cache_entries(models_root) == before
    cached_model = service._models[("large-v3-turbo", "cpu", "int8")]
    assert type(cached_model).__name__ == "FakeCachedWhisperModel"
    assert Path(cached_model.model_path).resolve() == snapshot.resolve()
    assert snapshot.is_dir()
    assert os.environ["NO_PROXY"] == "localhost,127.0.0.1,::1"


def test_whisper_service_incomplete_local_cache_does_not_force_offline_mode(tmp_path, monkeypatch):
    audio_path = tmp_path / "audio.wav"
    audio_path.write_bytes(b"wav")
    models_root = tmp_path / "models"
    repo_dir = models_root / "models--mobiuslabsgmbh--faster-whisper-large-v3-turbo"
    snapshot = repo_dir / "snapshots" / _FAKE_REVISION
    snapshot.mkdir(parents=True)
    (repo_dir / "refs").mkdir()
    (repo_dir / "refs" / "main").write_text(_FAKE_REVISION, encoding="utf-8")
    (snapshot / "config.json").write_text("{}", encoding="utf-8")
    # model.bin / tokenizer.json are missing, so this is not a cache hit.
    _set_proxy_environment(monkeypatch, "localhost,[::1]")
    calls = []

    class FakeWhisperModel:
        def __init__(self, model_name, **kwargs):
            calls.append((model_name, dict(kwargs)))

        def transcribe(self, audio, **kwargs):
            return [_FakeSegment()], _FakeInfo()

    _install_fake_whisper_module(monkeypatch, FakeWhisperModel)
    service = WhisperService(whisper_root=models_root)

    service.transcribe(audio_path, "large-v3-turbo", "cpu", "zh", "transcribe")

    assert calls == [
        (
            "large-v3-turbo",
            {
                "device": "cpu",
                "compute_type": "int8",
                "download_root": str(models_root),
            },
        )
    ]
