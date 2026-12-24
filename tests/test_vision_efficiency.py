from __future__ import annotations

import json
import time
from typing import Any

import cv2
import numpy as np
import pytest

from app.exceptions import VividError
from app.subsystems.vision import engine as vision_engine
from app.subsystems.vision.engine import (
    InternalVisionEngine,
    InternalVisionResult,
    VisionEntry,
)
from app.subsystems.vision.models import DEFAULT_SUBTITLE_ROI, VisionRequestConfig


def _make_frame(
    shape: tuple[int, int, int],
    glyph: str | None,
    *,
    scene_variant: int = 0,
    band_bgr: tuple[int, int, int] = (16, 16, 16),
    noise: int = 0,
    seed: int = 0,
) -> np.ndarray:
    height, width = shape[0], shape[1]
    frame = np.empty((height, width, 3), dtype=np.uint8)
    frame[:] = (24 + scene_variant * 7, 36, 48 + scene_variant * 5)

    # Some deterministic scene content outside the subtitle band.
    top = max(1, height // 2)
    rect_width = max(4, width // 6)
    x = (scene_variant * 31) % max(1, width - rect_width)
    cv2.rectangle(frame, (x, 6), (x + rect_width, max(10, top // 3)), (80, 140 - scene_variant * 9, 200), -1)

    band_top = int(round(height * 0.5))
    frame[band_top:height, :] = band_bgr
    if glyph:
        font_scale = max(0.55, min(1.4, width / 420.0))
        thickness = 2 if width >= 300 else 1
        baseline_y = int(round(band_top + (height - band_top) * 0.68))
        cv2.putText(
            frame,
            glyph,
            (max(4, width // 10), min(height - 4, baseline_y)),
            cv2.FONT_HERSHEY_SIMPLEX,
            font_scale,
            (240, 240, 240),
            thickness,
            cv2.LINE_AA,
        )
    if noise:
        rng = np.random.default_rng(seed)
        jitter = rng.integers(-noise, noise + 1, size=frame.shape, dtype=np.int16)
        frame = np.clip(frame.astype(np.int16) + jitter, 0, 255).astype(np.uint8)
    return frame


class FakeRecognizer:
    """Offline recognizer: maps the received subtitle area to a registered label."""

    def __init__(
        self,
        full_shape: tuple[int, ...],
        *,
        roi_box: tuple[float, float, float, float] = DEFAULT_SUBTITLE_ROI,
        script: list[Any] | None = None,
        delay_seconds: float = 0.0,
    ) -> None:
        self.full_shape = tuple(full_shape[:2])
        self.roi_box = roi_box
        self.references: list[tuple[np.ndarray, str]] = []
        self.calls: list[np.ndarray] = []
        self.timeouts: list[float | None] = []
        self.script: list[Any] = list(script or [])
        self.delay_seconds = delay_seconds

    def register(self, frame: np.ndarray, text: str) -> "FakeRecognizer":
        self.references.append((self._roi_view(frame).copy(), text))
        return self

    def _roi_view(self, frame: np.ndarray) -> np.ndarray:
        array = np.asarray(frame)
        height, width = array.shape[:2]
        if (height, width) == self.full_shape:
            x0n, y0n, x1n, y1n = self.roi_box
            x0 = int(round(width * x0n))
            x1 = int(round(width * x1n))
            y0 = int(round(height * y0n))
            y1 = int(round(height * y1n))
            return array[y0:y1, x0:x1]
        return array

    def recognize(self, frame: np.ndarray, timeout: float | None = None) -> str:
        array = np.asarray(frame)
        self.calls.append(array.copy())
        self.timeouts.append(timeout)
        if self.script:
            action = self.script.pop(0)
            if isinstance(action, BaseException):
                raise action
            if callable(action):
                return action(array)
            if action is not None:
                return action
        if self.delay_seconds:
            time.sleep(self.delay_seconds)
        view = self._roi_view(frame)
        best_text = ""
        best_diff: float | None = None
        for reference, text in self.references:
            if reference.shape != view.shape:
                continue
            diff = float(np.abs(reference.astype(np.int16) - view.astype(np.int16)).mean())
            if best_diff is None or diff < best_diff:
                best_diff = diff
                best_text = text
        if best_diff is None or best_diff > 25.0:
            return ""
        return best_text


class FakeCapture:
    def __init__(self, frames: list[np.ndarray], fps: float) -> None:
        self.frames = list(frames)
        self.fps = float(fps)
        self.index = 0
        self.released = False

    def isOpened(self) -> bool:
        return True

    def get(self, prop: int) -> float:
        if prop == cv2.CAP_PROP_FPS:
            return self.fps
        if prop == cv2.CAP_PROP_FRAME_COUNT:
            return float(len(self.frames))
        return 0.0

    def read(self) -> tuple[bool, np.ndarray | None]:
        if self.index >= len(self.frames):
            return False, None
        frame = self.frames[self.index]
        self.index += 1
        return True, frame

    def release(self) -> None:
        self.released = True


@pytest.fixture
def install_capture(monkeypatch):
    def _install(frames: list[np.ndarray], fps: float) -> list[FakeCapture]:
        captures: list[FakeCapture] = []

        def factory(_path: str) -> FakeCapture:
            capture = FakeCapture(frames, fps)
            captures.append(capture)
            return capture

        monkeypatch.setattr(cv2, "VideoCapture", factory)
        return captures

    return _install


def _config(**overrides: Any) -> VisionRequestConfig:
    values: dict[str, Any] = {
        "api_base": "http://offline.invalid/v1",
        "model": "fake-vision",
        "timeout": 5,
        "sample_ms": 200,
        "min_duration_ms": 300,
    }
    values.update(overrides)
    return VisionRequestConfig(**values)


def _extract(
    tmp_path,
    install_capture,
    frames: list[np.ndarray],
    fps: float,
    recognizer: FakeRecognizer,
    config: VisionRequestConfig,
    *,
    workdir_name: str = "work",
    timeout_seconds: float = 30,
    **kwargs: Any,
):
    captures = install_capture(frames, fps)
    workdir = tmp_path / workdir_name
    result = InternalVisionEngine().extract_text(
        tmp_path / "clip.mp4",
        workdir,
        timeout_seconds,
        config,
        recognizer=recognizer,
        **kwargs,
    )
    return result, captures[-1]


def test_change_gating_skips_unchanged_frames_and_merges_repeated_subtitles(tmp_path, install_capture):
    shape = (180, 320, 3)
    frame_a = _make_frame(shape, "SUB A")
    frame_b = _make_frame(shape, "SUB B")
    frame_empty = _make_frame(shape, None)
    frames = [frame_empty] * 2 + [frame_a] * 12 + [frame_b] * 8 + [frame_empty] * 10
    config = _config(sample_ms=200, min_duration_ms=300)

    gated_recognizer = FakeRecognizer(shape)
    gated_recognizer.register(frame_a, "第一句对白。").register(frame_b, "第二句对白。").register(frame_empty, "")
    gated, capture = _extract(
        tmp_path, install_capture, frames, 10, gated_recognizer, config, workdir_name="gated"
    )

    per_frame_recognizer = FakeRecognizer(shape)
    per_frame_recognizer.register(frame_a, "第一句对白。").register(frame_b, "第二句对白。").register(frame_empty, "")
    per_frame, _ = _extract(
        tmp_path,
        install_capture,
        frames,
        10,
        per_frame_recognizer,
        config,
        workdir_name="per_frame",
        change_gating=False,
    )

    assert per_frame_recognizer.calls and len(per_frame_recognizer.calls) == 16
    assert len(gated_recognizer.calls) == 4
    assert len(gated_recognizer.calls) < len(per_frame_recognizer.calls)
    assert capture.released is True

    expected_entries = [
        VisionEntry(start=200, end=1400, text="第一句对白。"),
        VisionEntry(start=1400, end=2200, text="第二句对白。"),
    ]
    assert gated.entries == expected_entries
    assert gated.entries == per_frame.entries
    assert gated.transcript == "第一句对白。\n第二句对白。"
    assert gated.transcript == per_frame.transcript

    assert gated.stats["frames_sampled"] == 16
    assert gated.stats["ocr_calls"] == 4
    assert gated.stats["cache_hits"] == 12
    assert gated.stats["heartbeat_calls"] == 0
    assert gated.stats["entries"] == 2
    assert gated.stats["roi_applied"] == 16
    assert gated.stats["empty_results"] == 2
    assert per_frame.stats["ocr_calls"] == 16
    assert per_frame.stats["cache_hits"] == 0

    assert all(call.shape == (90, 320, 3) for call in gated_recognizer.calls)
    assert json.loads(json.dumps(gated.stats)) == gated.stats

    expected_srt = (
        "1\n"
        "00:00:00,200 --> 00:00:01,400\n"
        "第一句对白。\n"
        "\n"
        "2\n"
        "00:00:01,400 --> 00:00:02,200\n"
        "第二句对白。\n"
    )
    assert gated.srt_path is not None and gated.txt_path is not None
    assert gated.srt_path.read_text(encoding="utf-8") == expected_srt
    assert gated.srt_path.read_text(encoding="utf-8") == per_frame.srt_path.read_text(encoding="utf-8")
    assert gated.txt_path.read_text(encoding="utf-8") == "第一句对白。\n第二句对白。"
    assert gated.srt_path.parent == tmp_path / "gated" / "artifacts"


@pytest.mark.parametrize("noise", [1, 2])
def test_near_identical_noisy_frames_do_not_trigger_calls(tmp_path, install_capture, noise):
    shape = (180, 320, 3)
    base = _make_frame(shape, "STEADY")
    frames = [_make_frame(shape, "STEADY", noise=noise, seed=index) for index in range(20)]
    config = _config(sample_ms=200, min_duration_ms=300)

    recognizer = FakeRecognizer(shape).register(base, "保持安静")
    result, _ = _extract(tmp_path, install_capture, frames, 10, recognizer, config)

    baseline = FakeRecognizer(shape).register(base, "保持安静")
    per_frame, _ = _extract(
        tmp_path,
        install_capture,
        frames,
        10,
        baseline,
        config,
        workdir_name="per_frame",
        change_gating=False,
    )

    assert len(baseline.calls) == 10
    assert len(recognizer.calls) == 1
    assert result.entries == per_frame.entries == [VisionEntry(start=0, end=1800, text="保持安静")]
    assert result.transcript == per_frame.transcript == "保持安静"
    assert result.stats["cache_hits"] == 9
    assert result.stats["ocr_calls"] == 1
    result.entries[0].text == "保持安静"


def test_subtitle_changes_are_not_misclassified_as_duplicates(tmp_path, install_capture):
    shape = (180, 320, 3)
    frame_one = _make_frame(shape, "SYNC 1")
    frame_two = _make_frame(shape, "SYNC 2")
    frame_three = _make_frame(shape, "SYNC 3")
    frame_empty = _make_frame(shape, None)
    frames = [frame_empty] + [frame_one] * 4 + [frame_two] * 4 + [frame_three] * 4
    config = _config(sample_ms=100, min_duration_ms=200)

    recognizer = FakeRecognizer(shape)
    recognizer.register(frame_empty, "").register(frame_one, "变化一。").register(frame_two, "变化二。").register(frame_three, "变化三。")
    result, _ = _extract(tmp_path, install_capture, frames, 10, recognizer, config, workdir_name="gated")

    baseline = FakeRecognizer(shape)
    baseline.register(frame_empty, "").register(frame_one, "变化一。").register(frame_two, "变化二。").register(frame_three, "变化三。")
    per_frame, _ = _extract(
        tmp_path,
        install_capture,
        frames,
        10,
        baseline,
        config,
        workdir_name="per_frame",
        change_gating=False,
    )

    expected_entries = [
        VisionEntry(start=100, end=500, text="变化一。"),
        VisionEntry(start=500, end=900, text="变化二。"),
        VisionEntry(start=900, end=1200, text="变化三。"),
    ]
    assert len(baseline.calls) == 13
    assert len(recognizer.calls) == 4
    assert result.entries == expected_entries
    assert result.entries == per_frame.entries
    assert result.transcript == "变化一。\n变化二。\n变化三。"
    assert result.transcript == per_frame.transcript
    assert result.stats["cache_hits"] == 9


def test_repeated_text_after_roi_background_change_merges_interval(tmp_path, install_capture):
    shape = (180, 320, 3)
    frame_blue = _make_frame(shape, "SAME", band_bgr=(18, 22, 52))
    frame_red = _make_frame(shape, "SAME", band_bgr=(52, 18, 22))
    frames = [frame_blue] * 5 + [frame_red] * 5
    config = _config(sample_ms=100, min_duration_ms=300)

    recognizer = FakeRecognizer(shape)
    recognizer.register(frame_blue, "反复出现").register(frame_red, "反复出现")
    result, _ = _extract(tmp_path, install_capture, frames, 10, recognizer, config, workdir_name="gated")

    baseline = FakeRecognizer(shape)
    baseline.register(frame_blue, "反复出现").register(frame_red, "反复出现")
    per_frame, _ = _extract(
        tmp_path,
        install_capture,
        frames,
        10,
        baseline,
        config,
        workdir_name="per_frame",
        change_gating=False,
    )

    assert len(baseline.calls) == 10
    assert len(recognizer.calls) == 2
    assert result.entries == [VisionEntry(start=0, end=900, text="反复出现")]
    assert result.entries == per_frame.entries
    assert result.transcript == "反复出现"
    assert result.stats["cache_hits"] == 8


@pytest.mark.parametrize("shape", [(360, 640, 3), (1080, 1920, 3)])
def test_high_resolution_subtitle_changes_are_detected(tmp_path, install_capture, shape):
    frame_a = _make_frame(shape, "LINE ONE")
    frame_b = _make_frame(shape, "LINE TWO")
    frame_empty = _make_frame(shape, None)
    frames = [frame_empty] + [frame_a] * 2 + [frame_b] * 2
    config = _config(sample_ms=100, min_duration_ms=150)

    recognizer = FakeRecognizer(shape)
    recognizer.register(frame_empty, "").register(frame_a, "高清第一行。").register(frame_b, "高清第二行。")
    result, _ = _extract(tmp_path, install_capture, frames, 10, recognizer, config, workdir_name="gated")

    baseline = FakeRecognizer(shape)
    baseline.register(frame_empty, "").register(frame_a, "高清第一行。").register(frame_b, "高清第二行。")
    per_frame, _ = _extract(
        tmp_path,
        install_capture,
        frames,
        10,
        baseline,
        config,
        workdir_name="per_frame",
        change_gating=False,
    )

    assert len(baseline.calls) == 5
    assert len(recognizer.calls) == 3
    assert result.entries == per_frame.entries
    assert [entry.text for entry in result.entries] == ["高清第一行。", "高清第二行。"]
    assert result.entries[0].start == 100
    assert result.entries[1].start == 300


def test_tiny_pixel_change_inside_roi_is_not_treated_as_unchanged(tmp_path, install_capture):
    shape = (180, 320, 3)
    frame_a = _make_frame(shape, None)
    frame_b = frame_a.copy()
    cv2.rectangle(frame_b, (150, 130), (157, 137), (235, 235, 235), -1)
    frames = [frame_a] * 2 + [frame_b] * 2
    config = _config(sample_ms=100, min_duration_ms=150)

    recognizer = FakeRecognizer(shape, script=["无字画面", "出现标点"])
    result, _ = _extract(tmp_path, install_capture, frames, 10, recognizer, config)

    assert len(recognizer.calls) == 2
    assert result.entries == [VisionEntry(start=200, end=350, text="出现标点")]
    assert result.stats["cache_hits"] == 2


@pytest.mark.parametrize("shape", [(180, 320, 3), (320, 180, 3), (240, 640, 3)])
def test_roi_focuses_ocr_input_across_frame_shapes(tmp_path, install_capture, shape):
    frame_a = _make_frame(shape, "ROI A")
    frame_b = _make_frame(shape, "ROI B")
    frame_empty = _make_frame(shape, None)
    frames = [frame_empty] + [frame_a] * 6 + [frame_b] * 4 + [frame_empty] * 2
    config = _config(sample_ms=100, min_duration_ms=150)

    recognizer = FakeRecognizer(shape)
    recognizer.register(frame_a, "区域一。").register(frame_b, "区域二。").register(frame_empty, "")
    result, _ = _extract(tmp_path, install_capture, frames, 10, recognizer, config, workdir_name="gated")

    baseline = FakeRecognizer(shape)
    baseline.register(frame_a, "区域一。").register(frame_b, "区域二。").register(frame_empty, "")
    per_frame, _ = _extract(
        tmp_path,
        install_capture,
        frames,
        10,
        baseline,
        config,
        workdir_name="per_frame",
        change_gating=False,
    )

    height, width = shape[0], shape[1]
    expected_roi_height = height - int(round(height * 0.5))
    expected_shape = (expected_roi_height, width, 3)
    assert all(call.shape == expected_shape for call in recognizer.calls)
    assert all(call.shape[0] < height for call in recognizer.calls)
    assert len(recognizer.calls) == 4
    assert len(baseline.calls) == 13
    assert len(recognizer.calls) < len(baseline.calls)

    expected_entries = [
        VisionEntry(start=100, end=700, text="区域一。"),
        VisionEntry(start=700, end=1100, text="区域二。"),
    ]
    assert result.entries == expected_entries
    assert result.entries == per_frame.entries
    assert result.transcript == per_frame.transcript == "区域一。\n区域二。"
    assert result.stats["frames_sampled"] == 13
    assert result.stats["roi_applied"] == 13
    assert result.stats["roi_fallbacks"] == 0
    assert result.stats["full_frame_inputs"] == 0


def test_roi_preprocess_failure_falls_back_to_full_frame_and_records(tmp_path, install_capture, monkeypatch):
    shape = (180, 320, 3)
    frame_a = _make_frame(shape, "FALL A")
    frame_b = _make_frame(shape, "FALL B")
    frame_empty = _make_frame(shape, None)
    frames = [frame_empty] + [frame_a] * 4 + [frame_b] * 4
    config = _config(sample_ms=100, min_duration_ms=150)

    def _boom(_frame, _roi_box):
        raise ValueError("synthetic roi failure")

    monkeypatch.setattr(vision_engine, "_crop_subtitle_roi", _boom)

    recognizer = FakeRecognizer(shape)
    recognizer.register(frame_empty, "").register(frame_a, "回退一。").register(frame_b, "回退二。")
    result, _ = _extract(tmp_path, install_capture, frames, 10, recognizer, config)

    assert len(recognizer.calls) == 3
    assert len(recognizer.calls) < len(frames)
    assert all(call.shape == shape for call in recognizer.calls)
    assert result.entries == [
        VisionEntry(start=100, end=500, text="回退一。"),
        VisionEntry(start=500, end=800, text="回退二。"),
    ]
    assert result.transcript == "回退一。\n回退二。"
    assert result.stats["roi_applied"] == 0
    assert result.stats["roi_fallbacks"] == 9
    assert result.stats["full_frame_inputs"] == 9
    assert result.stats["roi_fallback_reasons"] == {"roi_preprocess_failed:synthetic roi failure": 9}


def test_tiny_frame_roi_falls_back_to_full_frame(tmp_path, install_capture):
    shape = (2, 2, 3)
    frame = np.zeros(shape, dtype=np.uint8)
    frames = [frame, frame.copy(), frame.copy()]
    config = _config(sample_ms=100, min_duration_ms=100)

    recognizer = FakeRecognizer(shape, script=["小图"])
    result, capture = _extract(tmp_path, install_capture, frames, 10, recognizer, config)

    assert capture.released is True
    assert len(recognizer.calls) == 1
    assert recognizer.calls[0].shape == shape
    assert result.transcript == "小图"
    assert result.entries == [VisionEntry(start=0, end=200, text="小图")]
    assert result.stats["roi_applied"] == 0
    assert result.stats["roi_fallbacks"] == 3
    assert result.stats["full_frame_inputs"] == 3
    assert any("roi_too_small" in key for key in result.stats["roi_fallback_reasons"])


def test_roi_can_be_disabled_via_request_config(tmp_path, install_capture):
    shape = (180, 320, 3)
    frame_a = _make_frame(shape, "FULL")
    frames = [frame_a] * 6
    config = _config(sample_ms=100, min_duration_ms=100, roi_enabled=False)

    recognizer = FakeRecognizer(shape).register(frame_a, "完整输入")
    result, _ = _extract(tmp_path, install_capture, frames, 10, recognizer, config)

    assert len(recognizer.calls) == 1
    assert recognizer.calls[0].shape == shape
    assert result.transcript == "完整输入"
    assert result.entries == [VisionEntry(start=0, end=500, text="完整输入")]
    assert result.stats["roi_applied"] == 0
    assert result.stats["roi_fallbacks"] == 0
    assert result.stats["full_frame_inputs"] == 6
    assert result.stats["roi_fallback_reasons"] == {}


def test_empty_output_keeps_legacy_error_and_exposes_stats(tmp_path, install_capture):
    shape = (180, 320, 3)
    frame_empty = _make_frame(shape, None)
    frames = [frame_empty] * 20
    config = _config(sample_ms=200, min_duration_ms=300)

    recognizer = FakeRecognizer(shape).register(frame_empty, "")
    captures = install_capture(frames, 10)
    workdir = tmp_path / "empty_work"
    with pytest.raises(VividError) as exc_info:
        InternalVisionEngine().extract_text(
            tmp_path / "clip.mp4", workdir, 30, config, recognizer=recognizer
        )

    assert str(exc_info.value) == "Internal OCR completed but returned empty text."
    stats = exc_info.value.ocr_stats  # type: ignore[attr-defined]
    assert stats["error_reason"] == "empty"
    assert stats["frames_sampled"] == 10
    assert stats["ocr_calls"] == 1
    assert stats["cache_hits"] == 9
    assert stats["empty_results"] == 1
    assert len(recognizer.calls) == 1
    assert captures[-1].released is True
    assert not (workdir / "artifacts").exists()

    filtered = FakeRecognizer(shape).register(frame_empty, "无字幕")
    with pytest.raises(VividError) as filtered_info:
        InternalVisionEngine().extract_text(
            tmp_path / "clip.mp4", workdir, 30, config, recognizer=filtered
        )
    assert str(filtered_info.value) == "Internal OCR completed but returned empty text."
    assert filtered_info.value.ocr_stats["empty_results"] == 1  # type: ignore[attr-defined]


def test_text_cleanup_and_filler_filter_rules_preserved(tmp_path, install_capture):
    shape = (180, 320, 3)
    frame_a = _make_frame(shape, "CLEAN")
    frame_empty = _make_frame(shape, None)
    frames = [frame_empty] + [frame_a] * 3 + [frame_empty] * 3
    config = _config(sample_ms=100, min_duration_ms=100)

    def run(workdir_name: str, change_gating: bool):
        recognizer = FakeRecognizer(shape)
        recognizer.register(frame_a, "  第一句对白。  ")
        recognizer.register(frame_empty, "图中没有文字")
        return _extract(
            tmp_path,
            install_capture,
            frames,
            10,
            recognizer,
            config,
            workdir_name=workdir_name,
            change_gating=change_gating,
        )

    gated, _ = run("gated", True)
    per_frame, _ = run("per_frame", False)

    assert gated.entries == [VisionEntry(start=100, end=400, text="第一句对白。")]
    assert gated.entries == per_frame.entries
    assert gated.transcript == per_frame.transcript == "第一句对白。"
    assert gated.stats["empty_results"] == 2
    assert gated.stats["ocr_calls"] == 3
    assert gated.stats["cache_hits"] == 4


def test_overall_deadline_timeout_keeps_legacy_message_and_attaches_stats(tmp_path, install_capture):
    shape = (180, 320, 3)
    frame_a = _make_frame(shape, "SLOW")
    frames = [frame_a] * 10
    config = _config(sample_ms=100, min_duration_ms=100, timeout=5)

    recognizer = FakeRecognizer(shape, script=[lambda _frame: (time.sleep(0.08), "太慢")[1]])
    captures = install_capture(frames, 10)
    with pytest.raises(VividError) as exc_info:
        InternalVisionEngine().extract_text(
            tmp_path / "clip.mp4", tmp_path / "work", 0.05, config, recognizer=recognizer
        )

    assert str(exc_info.value) == "Internal OCR timed out after 0.05s."
    stats = exc_info.value.ocr_stats  # type: ignore[attr-defined]
    assert stats["error_reason"] == "timeout"
    assert stats["ocr_calls"] == 1
    assert stats["frames_sampled"] == 1
    assert recognizer.timeouts and recognizer.timeouts[0] is not None
    assert 0 < recognizer.timeouts[0] <= 0.06
    assert captures[-1].released is True


def test_zero_timeout_fails_before_reading_frames(tmp_path, install_capture):
    shape = (180, 320, 3)
    frames = [_make_frame(shape, "ZERO")] * 4
    config = _config(sample_ms=100, min_duration_ms=100)
    recognizer = FakeRecognizer(shape)
    captures = install_capture(frames, 10)

    with pytest.raises(VividError) as exc_info:
        InternalVisionEngine().extract_text(
            tmp_path / "clip.mp4", tmp_path / "work", 0, config, recognizer=recognizer
        )

    assert str(exc_info.value) == "Internal OCR timed out after 0s."
    assert exc_info.value.ocr_stats["error_reason"] == "timeout"  # type: ignore[attr-defined]
    assert exc_info.value.ocr_stats["ocr_calls"] == 0  # type: ignore[attr-defined]
    assert recognizer.calls == []
    assert captures[-1].released is True


def test_transient_recognition_error_retries_then_succeeds(tmp_path, install_capture):
    shape = (180, 320, 3)
    frame_a = _make_frame(shape, "RETRY")
    frames = [frame_a] * 6
    config = _config(sample_ms=100, min_duration_ms=100)

    recognizer = FakeRecognizer(shape, script=[TimeoutError("simulated transient timeout"), None])
    recognizer.register(frame_a, "重试成功")
    result, _ = _extract(
        tmp_path,
        install_capture,
        frames,
        10,
        recognizer,
        config,
        max_attempts=2,
        retry_backoff_seconds=0.0,
    )

    assert len(recognizer.calls) == 2
    assert result.transcript == "重试成功"
    assert result.entries == [VisionEntry(start=0, end=500, text="重试成功")]
    assert result.stats["ocr_calls"] == 2
    assert result.stats["recognize_failures"] == 1
    assert result.stats["recognize_retries"] == 1
    assert result.stats["cache_hits"] == 5


def test_non_retryable_recognition_error_fails_fast_with_context(tmp_path, install_capture):
    shape = (180, 320, 3)
    frames = [_make_frame(shape, "ERR")] * 4
    config = _config(sample_ms=100, min_duration_ms=100)

    recognizer = FakeRecognizer(shape, script=[RuntimeError("boom")])
    captures = install_capture(frames, 10)
    with pytest.raises(VividError) as exc_info:
        InternalVisionEngine().extract_text(
            tmp_path / "clip.mp4", tmp_path / "work", 30, config, recognizer=recognizer
        )

    message = str(exc_info.value)
    assert "Internal OCR recognition failed at 0ms after 1 attempt(s)" in message
    assert "RuntimeError: boom" in message
    stats = exc_info.value.ocr_stats  # type: ignore[attr-defined]
    assert stats["error_reason"] == "recognition_failed"
    assert stats["ocr_calls"] == 1
    assert stats["recognize_failures"] == 1
    assert stats["recognize_retries"] == 0
    assert len(recognizer.calls) == 1
    assert captures[-1].released is True


def test_retry_exhaustion_is_visible_and_not_silently_skipped(tmp_path, install_capture):
    shape = (180, 320, 3)
    frames = [_make_frame(shape, "EXHAUST")] * 4
    config = _config(sample_ms=100, min_duration_ms=100)

    recognizer = FakeRecognizer(
        shape,
        script=[TimeoutError("slow call 1"), TimeoutError("slow call 2")],
    )
    install_capture(frames, 10)
    with pytest.raises(VividError) as exc_info:
        InternalVisionEngine().extract_text(
            tmp_path / "clip.mp4",
            tmp_path / "work",
            30,
            config,
            recognizer=recognizer,
            max_attempts=2,
            retry_backoff_seconds=0.0,
        )

    message = str(exc_info.value)
    assert "after 2 attempt(s)" in message
    assert "TimeoutError" in message
    assert len(recognizer.calls) == 2
    stats = exc_info.value.ocr_stats  # type: ignore[attr-defined]
    assert stats["error_reason"] == "recognition_failed"
    assert stats["ocr_calls"] == 2
    assert stats["recognize_failures"] == 2
    assert stats["recognize_retries"] == 1


def test_heartbeat_revalidates_static_frames_without_extra_entries(tmp_path, install_capture):
    shape = (180, 320, 3)
    frame_a = _make_frame(shape, "BEAT")
    frames = [frame_a] * 20
    config = _config(sample_ms=100, min_duration_ms=100)

    with_beat = FakeRecognizer(shape).register(frame_a, "持续稳定")
    result, _ = _extract(
        tmp_path,
        install_capture,
        frames,
        10,
        with_beat,
        config,
        workdir_name="beat",
        heartbeat_ms=500,
    )

    without_beat = FakeRecognizer(shape).register(frame_a, "持续稳定")
    quiet, _ = _extract(
        tmp_path,
        install_capture,
        frames,
        10,
        without_beat,
        config,
        workdir_name="quiet",
        heartbeat_ms=0,
    )

    assert len(with_beat.calls) == 4
    assert len(without_beat.calls) == 1
    assert result.stats["ocr_calls"] == 4
    assert result.stats["heartbeat_calls"] == 3
    assert result.stats["cache_hits"] == 16
    assert quiet.stats["heartbeat_calls"] == 0
    assert result.entries == quiet.entries == [VisionEntry(start=0, end=1900, text="持续稳定")]
    assert result.transcript == quiet.transcript == "持续稳定"


def test_real_encoded_video_reduces_calls_and_preserves_subtitles(tmp_path):
    shape = (180, 320, 3)
    frame_a = _make_frame(shape, "REAL A")
    frame_b = _make_frame(shape, "REAL B")
    frame_empty = _make_frame(shape, None)
    frames = [frame_empty] * 2 + [frame_a] * 12 + [frame_b] * 12
    video_path = tmp_path / "real.mp4"
    writer = cv2.VideoWriter(str(video_path), cv2.VideoWriter_fourcc(*"mp4v"), 10, (320, 180))
    assert writer.isOpened()
    try:
        for frame in frames:
            writer.write(frame)
    finally:
        writer.release()

    config = _config(sample_ms=200, min_duration_ms=200)

    def run(recognizer: FakeRecognizer, workdir_name: str, **kwargs: Any):
        workdir = tmp_path / workdir_name
        result = InternalVisionEngine().extract_text(
            video_path, workdir, 30, config, recognizer=recognizer, **kwargs
        )
        return result

    gated_recognizer = FakeRecognizer(shape)
    gated_recognizer.register(frame_empty, "").register(frame_a, "真实一句。").register(frame_b, "真实二句。")
    gated = run(gated_recognizer, "gated")

    per_frame_recognizer = FakeRecognizer(shape)
    per_frame_recognizer.register(frame_empty, "").register(frame_a, "真实一句。").register(frame_b, "真实二句。")
    per_frame = run(per_frame_recognizer, "per_frame", change_gating=False)

    assert len(gated_recognizer.calls) < len(per_frame_recognizer.calls)
    assert len(gated_recognizer.calls) == 3
    assert len(per_frame_recognizer.calls) == 13
    assert gated.entries == per_frame.entries
    assert gated.entries == [
        VisionEntry(start=200, end=1400, text="真实一句。"),
        VisionEntry(start=1400, end=2400, text="真实二句。"),
    ]
    assert gated.transcript == per_frame.transcript == "真实一句。\n真实二句。"
    assert gated.stats["cache_hits"] > 0
    assert gated.stats["roi_applied"] > 0


def test_internal_vision_result_keeps_backward_compatible_constructor():
    entry = VisionEntry(start=0, end=100, text="旧接口")
    positional = InternalVisionResult("旧接口", None, None, [entry])
    assert positional.transcript == "旧接口"
    assert positional.srt_path is None
    assert positional.txt_path is None
    assert positional.entries == [entry]
    assert positional.stats == {}

    keyword = InternalVisionResult(transcript="另一个", srt_path=None, txt_path=None, entries=[])
    keyword.stats["ocr_calls"] = 1
    assert positional.stats == {}
