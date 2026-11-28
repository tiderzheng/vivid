from __future__ import annotations

from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor, TimeoutError
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from ...exceptions import VividError
from ...services.project_naming import sanitize_name
from ...utils.text import clean_transcript
from .device import resolve_runtime_device, resolve_torch_runtime_device
from .ffmpeg_service import ensure_ffmpeg_available, extract_audio, is_audio_file, split_audio
from .models import TranscriptionRequestConfig
from .paraformer_service import ParaformerService
from .whisper_service import WhisperService


@dataclass(slots=True)
class InternalTranscriptionResult:
    transcript: str
    audio_path: Path
    runtime_device: str


class InternalTranscriptionEngine:
    PARA_FORMER_SEGMENT_SECONDS = 120

    def __init__(self, ffmpeg_bin: str = "ffmpeg", whisper_root: Path | None = None) -> None:
        self.ffmpeg_bin = ffmpeg_bin
        self.whisper = WhisperService(whisper_root=whisper_root)
        self.paraformer = ParaformerService(model_root=whisper_root)

    def transcribe(
        self,
        source_path: Path,
        workdir: Path,
        timeout_seconds: int,
        request_config: TranscriptionRequestConfig,
    ) -> InternalTranscriptionResult:
        audio_path = self._prepare_audio(source_path, workdir, request_config)
        runtime_device = self._resolve_device(request_config)
        transcribe_func, transcribe_args = self._build_transcription_call(
            audio_path,
            workdir,
            runtime_device,
            request_config,
        )
        with ThreadPoolExecutor(max_workers=1) as executor:
            future = executor.submit(
                transcribe_func,
                *transcribe_args,
            )
            try:
                result = future.result(timeout=timeout_seconds)
            except TimeoutError as exc:
                raise VividError(f"Internal transcription timed out after {timeout_seconds}s.") from exc
        transcript = clean_transcript(result.get("text") or "")
        if not transcript:
            raise VividError("Internal transcription completed but returned empty transcript.")
        return InternalTranscriptionResult(
            transcript=transcript,
            audio_path=audio_path,
            runtime_device=runtime_device,
        )

    def _resolve_device(self, request_config: TranscriptionRequestConfig) -> str:
        if request_config.model == ParaformerService.MODEL_NAME:
            return resolve_torch_runtime_device(request_config.device)
        return resolve_runtime_device(request_config.device)

    def _prepare_audio(
        self,
        source_path: Path,
        workdir: Path,
        request_config: TranscriptionRequestConfig,
    ) -> Path:
        if not source_path.exists():
            raise FileNotFoundError(f"Source path does not exist: {source_path}")
        if is_audio_file(source_path) and not request_config.extract_audio:
            return source_path
        ensure_ffmpeg_available(self.ffmpeg_bin)
        audio_name = sanitize_name(source_path.stem, fallback="audio")
        audio_path = workdir / "media" / "audio" / f"{audio_name}.wav"
        return extract_audio(source_path, audio_path, ffmpeg_bin=self.ffmpeg_bin)

    def _transcribe_paraformer(
        self,
        audio_path: Path,
        runtime_device: str,
        language: str | None,
        task: str,
    ) -> dict[str, Any]:
        return self.paraformer.transcribe(
            audio_path,
            runtime_device,
            language=language,
            task=task,
        )

    def _build_transcription_call(
        self,
        audio_path: Path,
        workdir: Path,
        runtime_device: str,
        request_config: TranscriptionRequestConfig,
    ) -> tuple[Callable[..., dict[str, Any]], tuple[Any, ...]]:
        if request_config.model == ParaformerService.MODEL_NAME:
            return self._transcribe_paraformer_chunks, (
                self._prepare_paraformer_audio_chunks(audio_path, workdir),
                runtime_device,
                request_config.language,
                request_config.task,
            )
        return self.whisper.transcribe, (
            audio_path,
            request_config.model,
            runtime_device,
            request_config.language,
            request_config.task,
        )

    def _prepare_paraformer_audio_chunks(self, audio_path: Path, workdir: Path) -> list[Path]:
        ensure_ffmpeg_available(self.ffmpeg_bin)
        chunk_dir_name = sanitize_name(audio_path.stem, fallback="audio")
        return split_audio(
            audio_path,
            workdir / "media" / "audio_chunks" / chunk_dir_name,
            ffmpeg_bin=self.ffmpeg_bin,
            segment_seconds=self.PARA_FORMER_SEGMENT_SECONDS,
        )

    def _transcribe_paraformer_chunks(
        self,
        audio_chunks: list[Path],
        runtime_device: str,
        language: str | None,
        task: str,
    ) -> dict[str, Any]:
        texts: list[str] = []
        segments: list[dict[str, Any]] = []
        for chunk_index, chunk_path in enumerate(audio_chunks):
            result = self.paraformer.transcribe(
                chunk_path,
                runtime_device,
                language=language,
                task=task,
            )
            text = str(result.get("text") or "").strip()
            if text:
                texts.append(text)
            for segment in result.get("segments") or []:
                if isinstance(segment, dict):
                    payload = dict(segment)
                else:
                    payload = {"text": str(segment)}
                payload["chunk_index"] = chunk_index
                segments.append(payload)
            if runtime_device == "cuda":
                _empty_torch_cuda_cache()
        return {
            "text": " ".join(texts).strip(),
            "segments": segments,
            "language": "zh",
        }


def _empty_torch_cuda_cache() -> None:
    try:
        import torch  # type: ignore
    except Exception:
        return
    try:
        torch.cuda.empty_cache()
    except Exception:
        return
