from __future__ import annotations

import contextlib
import io
import os
import threading
import wave
from pathlib import Path
from typing import Any

from ...utils.proxy_env import normalize_no_proxy_environment

# Repo ids used by faster-whisper for the model names offered by Vivid.  Used
# only as a fallback for local cache detection when faster_whisper.utils is
# unavailable; the installed package's own mapping takes precedence.
_WHISPER_REPO_IDS = {
    "tiny": "Systran/faster-whisper-tiny",
    "base": "Systran/faster-whisper-base",
    "small": "Systran/faster-whisper-small",
    "medium": "Systran/faster-whisper-medium",
    "large": "Systran/faster-whisper-large-v3",
    "large-v3-turbo": "mobiuslabsgmbh/faster-whisper-large-v3-turbo",
}
_CACHED_MODEL_FILES = ("config.json", "model.bin", "tokenizer.json")

# A WAV whose peak sample stays at or below this int16-scale amplitude is digital
# silence or dither-level noise (about -72 dBFS): Whisper must not be asked to
# transcribe it because it hallucinates slogan text on silent input (F-D-02).
_SILENCE_PEAK_THRESHOLD = 8


def _peak_from_pcm(raw: bytes, width: int) -> int | None:
    """Peak absolute sample on an int16 scale (0..32768) for one PCM chunk."""
    try:
        import numpy as np

        if width == 1:
            samples = (np.frombuffer(raw, dtype=np.uint8).astype(np.int32) - 128) << 8
        elif width == 2:
            samples = np.frombuffer(raw, dtype="<i2").astype(np.int32)
        elif width == 3:
            usable = len(raw) - (len(raw) % 3)
            triplets = np.frombuffer(raw[:usable], dtype=np.uint8).reshape(-1, 3).astype(np.int32)
            samples = ((triplets[:, 0] | (triplets[:, 1] << 8) | (triplets[:, 2] << 16)) << 8 >> 16).astype(np.int32)
        elif width == 4:
            samples = (np.frombuffer(raw, dtype="<i4").astype(np.int64) >> 16).astype(np.int32)
        else:
            return None
        return int(np.max(np.abs(samples))) if samples.size else 0
    except Exception:  # noqa: BLE001 - numpy missing / odd buffer: skip the gate
        return None


def _analyze_wav(path: Path) -> dict[str, Any] | None:
    """Measure duration and peak amplitude of a PCM WAV file (streamed in chunks).

    Returns ``None`` when the file is not a readable PCM WAV (unknown audio:
    callers then simply skip the silence gate).
    """
    try:
        if not path.is_file() or path.suffix.lower() != ".wav":
            return None
        peak = 0
        read_any = False
        with wave.open(str(path), "rb") as reader:
            channels = reader.getnchannels()
            width = reader.getsampwidth()
            rate = reader.getframerate()
            frames = reader.getnframes()
            comptype = reader.getcomptype()
            if channels <= 0 or rate <= 0 or frames <= 0 or comptype != "NONE" or width not in {1, 2, 3, 4}:
                return None
            # Whole frames per chunk, aligned so 24-bit triplets never straddle chunks.
            chunk_frames = 65536 - (65536 % (3 * channels))
            remaining = frames
            while remaining > 0:
                take = min(chunk_frames, remaining)
                chunk = reader.readframes(take)
                if not chunk:
                    break
                read_any = True
                chunk_peak = _peak_from_pcm(chunk, width)
                if chunk_peak is None:
                    return None
                peak = max(peak, chunk_peak)
                remaining -= take
    except (OSError, EOFError, wave.Error, ValueError):
        return None
    if not read_any:
        return None
    return {
        "duration_ms": int(round(frames / float(rate) * 1000)),
        "channels": int(channels),
        "sample_width": int(width),
        "peak": peak,
        "silent": peak <= _SILENCE_PEAK_THRESHOLD,
    }


class WhisperService:
    def __init__(self, whisper_root: Path | None = None) -> None:
        self._whisper_root = whisper_root
        self._model_class: Any | None = None
        self._models: dict[tuple[str, str, str], Any] = {}
        self._lock = threading.Lock()

    def _ensure_model_class(self) -> Any:
        if self._model_class is not None:
            return self._model_class

        try:
            from faster_whisper import WhisperModel  # type: ignore
        except Exception as exc:
            raise RuntimeError(
                "Cannot import faster_whisper module. Install faster-whisper from requirements.txt."
            ) from exc

        self._model_class = WhisperModel
        return WhisperModel

    def _get_model(self, model_name: str, device: str) -> Any:
        compute_type = _compute_type_for_device(device)
        key = (model_name, device, compute_type)
        if key in self._models:
            return self._models[key]

        with self._lock:
            if key in self._models:
                return self._models[key]
            # faster-whisper resolves the model through huggingface_hub, which
            # builds httpx clients from the environment.  Normalise bracketed
            # IPv6 NO_PROXY tokens in-process before that happens so cached
            # models can load under DSH/pwsh environments.
            normalize_no_proxy_environment()
            whisper_model = self._ensure_model_class()
            kwargs: dict[str, Any] = {
                "device": device,
                "compute_type": compute_type,
            }
            if self._whisper_root:
                self._whisper_root.mkdir(parents=True, exist_ok=True)
                kwargs["download_root"] = str(self._whisper_root)
                if _has_cached_model(model_name, self._whisper_root):
                    # A complete local snapshot is already present: let
                    # huggingface_hub resolve it without contacting the Hub.
                    kwargs["local_files_only"] = True
            with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
                model = whisper_model(model_name, **kwargs)
            self._models[key] = model
            return model

    def transcribe(
        self,
        audio_path: Path,
        model_name: str,
        device: str,
        language: str | None,
        task: str,
    ) -> dict[str, Any]:
        if not audio_path.exists():
            raise FileNotFoundError(f"Audio file not found: {audio_path}")

        metrics = _analyze_wav(Path(audio_path))
        effective_language = language or None
        if metrics is not None and metrics["silent"]:
            # Digital silence / dither-level input: skip model loading and Whisper
            # entirely.  Whisper is known to hallucinate boilerplate on silence
            # (F-D-02); an empty transcript lets the caller fail honestly instead
            # of sending fabricated text to a paid summarizer.
            return {
                "text": "",
                "segments": [],
                "language": effective_language,
                "duration": round(metrics["duration_ms"] / 1000.0, 3),
                "silence_detected": True,
                "audio_peak": metrics["peak"],
            }
        model = self._get_model(model_name=model_name, device=device)
        with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
            segments, info = model.transcribe(
                str(audio_path),
                language=language or None,
                task=task,
            )
            segment_payloads = [_segment_to_payload(segment, index) for index, segment in enumerate(segments)]
        duration = getattr(info, "duration", None)
        if duration is None and metrics is not None:
            duration = round(metrics["duration_ms"] / 1000.0, 3)
        return {
            "text": "".join(str(item.get("text") or "") for item in segment_payloads).strip(),
            "segments": segment_payloads,
            "language": getattr(info, "language", None),
            "duration": duration,
            "silence_detected": False,
        }


def _compute_type_for_device(device: str) -> str:
    return "float16" if device == "cuda" else "int8"


def _has_cached_model(model_name: str, cache_dir: Path) -> bool:
    """Return True when ``cache_dir`` holds a complete snapshot for the model."""

    repo_id = _resolve_whisper_repo_id(model_name)
    if not repo_id:
        return False
    repo_dir = cache_dir / ("models--" + repo_id.replace("/", "--"))
    snapshots_dir = repo_dir / "snapshots"
    if not snapshots_dir.is_dir():
        return False
    candidates: list[Path] = []
    ref_path = repo_dir / "refs" / "main"
    if ref_path.is_file():
        try:
            revision = ref_path.read_text(encoding="utf-8").strip()
        except OSError:
            revision = ""
        if revision:
            candidates.append(snapshots_dir / revision)
    if not candidates:
        try:
            candidates = sorted(path for path in snapshots_dir.iterdir() if path.is_dir())
        except OSError:
            return False
    return any(_snapshot_is_complete(snapshot) for snapshot in candidates)


def _resolve_whisper_repo_id(model_name: str) -> str | None:
    if not model_name or os.path.isdir(model_name):
        return None
    if "/" in model_name:
        return model_name
    repo_id = _WHISPER_REPO_IDS.get(model_name)
    try:
        from faster_whisper.utils import _MODELS  # type: ignore
    except Exception:
        return repo_id
    return _MODELS.get(model_name, repo_id)


def _snapshot_is_complete(snapshot: Path) -> bool:
    for name in _CACHED_MODEL_FILES:
        candidate = snapshot / name
        try:
            if not candidate.is_file() or candidate.stat().st_size <= 0:
                return False
        except OSError:
            return False
    return True


def _segment_to_payload(segment: Any, fallback_id: int) -> dict[str, Any]:
    if isinstance(segment, dict):
        payload: dict[str, Any] = {
            "id": segment.get("id", fallback_id),
            "start": segment.get("start"),
            "end": segment.get("end"),
            "text": segment.get("text") or "",
        }
        source = segment
    else:
        payload = {
            "id": getattr(segment, "id", fallback_id),
            "start": getattr(segment, "start", None),
            "end": getattr(segment, "end", None),
            "text": getattr(segment, "text", "") or "",
        }
        source = segment
    # Optional Whisper confidence signals.  They are only attached when the
    # backend provides them so existing fake/alternative backends keep their
    # exact payload shape; the transcription engine uses them to drop
    # hallucinated no-speech segments (F-D-02).
    for key in ("no_speech_prob", "avg_logprob", "compression_ratio"):
        value = source.get(key) if isinstance(source, dict) else getattr(source, key, None)
        if isinstance(value, (int, float)) and not isinstance(value, bool):
            payload[key] = float(value)
    return payload
