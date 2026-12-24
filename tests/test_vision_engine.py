from __future__ import annotations

import cv2
import numpy as np
import pytest
import requests

from app.exceptions import VividError
from app.subsystems.vision import engine as vision_engine
from app.subsystems.vision.engine import (
    GatewayOCREngine,
    InternalVisionEngine,
    OpenAIOCREngine,
    VisionRecognitionError,
)
from app.subsystems.vision.models import VisionConfigurationError, VisionRequestConfig


def test_openai_ocr_engine_uses_streaming_chat_response(monkeypatch):
    captured = {}

    class FakeResponse:
        status_code = 200
        text = ""
        closed = False

        def raise_for_status(self):
            return None

        def iter_lines(self, decode_unicode=False):
            del decode_unicode
            yield 'data: {"choices":[{"delta":{"content":"字幕"}}]}'
            yield 'data: {"choices":[{"delta":{"content":"内容"}}]}'
            yield "data: [DONE]"

        def close(self):
            self.closed = True

    response = FakeResponse()

    class FakeSession:
        def post(self, url, headers=None, json=None, timeout=None, stream=False):
            captured["url"] = url
            captured["headers"] = headers
            captured["json"] = json
            captured["timeout"] = timeout
            captured["stream"] = stream
            return response

    engine = OpenAIOCREngine(
        endpoint="https://vision.example.com",
        api_key="sk-vision",
        model="vision-model",
        prompt="只返回字幕",
        timeout=7,
    )
    engine.session = FakeSession()
    monkeypatch.setattr(engine, "_encode_image", lambda image_bgr: "data:image/png;base64,AA==")

    text = engine.recognize(object())

    assert text == "字幕内容"
    assert captured["url"] == "https://vision.example.com/v1/chat/completions"
    assert captured["headers"]["Authorization"] == "Bearer sk-vision"
    assert captured["json"]["stream"] is True
    assert captured["stream"] is True
    assert captured["timeout"] == 7
    assert response.closed is True


class _FakeStreamResponse:
    def __init__(self, status_code=200, lines=None, close_calls=None):
        self.status_code = status_code
        self.lines = lines or ['data: {"choices":[{"delta":{"content":"字幕"}}]}', "data: [DONE]"]
        self.close_calls = close_calls if close_calls is not None else []
        self.text = ""

    def raise_for_status(self):
        if self.status_code >= 400:
            error = requests.HTTPError(f"{self.status_code} Client Error")
            error.response = self
            raise error

    def iter_lines(self, decode_unicode=False):
        del decode_unicode
        yield from self.lines

    def close(self):
        self.close_calls.append("closed")


def _engine_with_response(monkeypatch, response=None, exc=None):
    captured = {}

    class FakeSession:
        def post(self, url, headers=None, json=None, timeout=None, stream=False):
            captured["url"] = url
            captured["json"] = json
            captured["timeout"] = timeout
            captured["stream"] = stream
            if exc is not None:
                raise exc
            return response

    engine = OpenAIOCREngine(
        endpoint="https://vision.example.com",
        api_key="sk-vision-secret",
        model="vision-model",
        prompt="只返回字幕",
        timeout=7,
    )
    engine.session = FakeSession()
    monkeypatch.setattr(engine, "_encode_image", lambda image_bgr: "data:image/png;base64,AA==")
    return engine, captured


def test_openai_ocr_engine_bounded_timeout_kwarg_is_forwarded(monkeypatch):
    response = _FakeStreamResponse()
    engine, captured = _engine_with_response(monkeypatch, response=response)

    text = engine.recognize(object(), timeout=1.5)

    assert text == "字幕"
    assert captured["timeout"] == 1.5
    assert response.close_calls == ["closed"]


@pytest.mark.parametrize("status_code,retryable", [(429, True), (503, True), (408, True), (400, False), (401, False)])
def test_openai_ocr_engine_maps_http_errors(monkeypatch, status_code, retryable):
    response = _FakeStreamResponse(status_code=status_code)
    engine, _ = _engine_with_response(monkeypatch, response=response)

    with pytest.raises(VisionRecognitionError) as exc_info:
        engine.recognize(object())

    assert isinstance(exc_info.value, VividError)
    assert exc_info.value.retryable is retryable
    assert exc_info.value.status_code == status_code
    assert "OpenAI OCR request failed" in str(exc_info.value)
    assert response.close_calls == ["closed"]
    assert "sk-vision-secret" not in str(exc_info.value)


def test_openai_ocr_engine_maps_timeout_and_bad_value(monkeypatch):
    engine, _ = _engine_with_response(monkeypatch, exc=requests.Timeout("timed out"))
    with pytest.raises(VisionRecognitionError) as timeout_info:
        engine.recognize(object())
    assert timeout_info.value.retryable is True
    assert "OpenAI OCR request failed" in str(timeout_info.value)

    bad_response = _FakeStreamResponse(lines=["not-json-payload"])
    engine2, _ = _engine_with_response(monkeypatch, response=bad_response)
    with pytest.raises(VisionRecognitionError) as value_info:
        engine2.recognize(object())
    assert value_info.value.retryable is True
    assert "OpenAI OCR returned" in str(value_info.value)
    assert bad_response.close_calls == ["closed"]


def test_openai_ocr_engine_invalid_url_is_not_retryable(monkeypatch):
    engine, _ = _engine_with_response(
        monkeypatch, exc=requests.exceptions.InvalidURL("bad url")
    )
    with pytest.raises(VisionRecognitionError) as exc_info:
        engine.recognize(object())
    assert exc_info.value.retryable is False


class _RecordingCapture:
    def __init__(self, frames):
        self.frames = list(frames)
        self.index = 0
        self.released = False

    def isOpened(self):
        return True

    def get(self, prop):
        if prop == cv2.CAP_PROP_FPS:
            return 10.0
        if prop == cv2.CAP_PROP_FRAME_COUNT:
            return float(len(self.frames))
        return 0.0

    def read(self):
        if self.index >= len(self.frames):
            return False, None
        frame = self.frames[self.index]
        self.index += 1
        return True, frame

    def release(self):
        self.released = True


def _frame_with_band(text_pipe, shape=(180, 320, 3), fill=0):
    frame = np.full(shape, fill, dtype=np.uint8)
    band_top = int(shape[0] * 0.5)
    frame[band_top:, :] = 12
    return frame


def test_extract_text_default_engine_path_passes_roi_and_bounded_timeout(tmp_path, monkeypatch):
    shape = (180, 320, 3)
    frame_a = _frame_with_band(0)
    frame_b = np.zeros(shape, dtype=np.uint8)
    frame_b[90:, :] = 40
    frame_empty = np.full(shape, 60, dtype=np.uint8)
    frames = [frame_empty] + [frame_a] * 4 + [frame_b] * 4
    capture = _RecordingCapture(frames)
    monkeypatch.setattr(cv2, "VideoCapture", lambda _path: capture)

    calls = []
    scripts = iter(["", "开场白。", "下一段对白。"])

    class FakeOpenAIEngine:
        def __init__(self, **kwargs):
            self.kwargs = kwargs
            self.api_key = kwargs.get("api_key")

        def recognize(self, frame, timeout=None):
            calls.append((frame.shape, timeout))
            return next(scripts)

        @property
        def session(self):
            raise AssertionError("network session must not be used in offline test")

    monkeypatch.setattr(vision_engine, "OpenAIOCREngine", FakeOpenAIEngine)
    config = VisionRequestConfig(
        api_base="http://offline.invalid/v1",
        api_key="sk-offline-secret",
        model="vision-model",
        timeout=2,
        sample_ms=100,
        min_duration_ms=100,
    )
    result = InternalVisionEngine().extract_text(tmp_path / "clip.mp4", tmp_path / "work", 30, config)

    assert len(calls) == 3
    assert all(shape_seen == (90, 320, 3) for shape_seen, _ in calls)
    assert all(timeout is not None and 0 < timeout <= 2 for _, timeout in calls)
    assert result.transcript == "开场白。\n下一段对白。"
    assert [entry.text for entry in result.entries] == ["开场白。", "下一段对白。"]
    assert [(entry.start, entry.end) for entry in result.entries] == [(100, 500), (500, 800)]
    assert result.stats["roi_applied"] == 9
    assert result.stats["cache_hits"] == 6
    assert result.stats["ocr_calls"] == 3
    assert "sk-offline-secret" not in repr(result.stats)
    assert capture.released is True


def test_extract_text_accepts_plain_callable_recognizer_without_timeout_kwarg(tmp_path, monkeypatch):
    shape = (180, 320, 3)
    frame = np.full(shape, 30, dtype=np.uint8)
    capture = _RecordingCapture([frame] * 3)
    monkeypatch.setattr(cv2, "VideoCapture", lambda _path: capture)
    seen = []

    def recognize(frame_arg):
        seen.append(frame_arg.shape)
        return "可调用识别器。"

    config = VisionRequestConfig(
        api_base="http://offline.invalid/v1",
        model="vision-model",
        timeout=3,
        sample_ms=100,
        min_duration_ms=100,
    )
    result = InternalVisionEngine().extract_text(
        tmp_path / "clip.mp4", tmp_path / "work", 30, config, recognizer=recognize
    )

    assert seen == [(90, 320, 3)]
    assert result.transcript == "可调用识别器。"
    assert len(result.entries) == 1


def test_extract_text_object_recognizer_without_timeout_kwarg_is_supported(tmp_path, monkeypatch):
    shape = (64, 80, 3)
    frame = np.full(shape, 10, dtype=np.uint8)
    capture = _RecordingCapture([frame])
    monkeypatch.setattr(cv2, "VideoCapture", lambda _path: capture)
    calls = []

    class LegacyRecognizer:
        def recognize(self, image_bgr):
            calls.append(image_bgr.shape)
            return "旧识别器。"

    config = VisionRequestConfig(
        api_base="http://offline.invalid/v1",
        model="vision-model",
        timeout=3,
        sample_ms=100,
        min_duration_ms=100,
    )
    result = InternalVisionEngine().extract_text(
        tmp_path / "clip.mp4", tmp_path / "work", 30, config, recognizer=LegacyRecognizer()
    )

    assert calls == [(32, 80, 3)]
    assert result.transcript == "旧识别器。"


def test_extract_text_missing_config_fields_keeps_original_error(tmp_path):
    config = VisionRequestConfig(api_base=None, model=None)
    with pytest.raises(VividError) as exc_info:
        InternalVisionEngine().extract_text(tmp_path / "clip.mp4", tmp_path / "work", 30, config)
    assert str(exc_info.value) == "Internal OCR requires api_base and model."


def test_extract_text_rejects_broken_recognizer_with_visible_error(tmp_path, monkeypatch):
    shape = (64, 80, 3)
    frame = np.full(shape, 10, dtype=np.uint8)
    capture = _RecordingCapture([frame])
    monkeypatch.setattr(cv2, "VideoCapture", lambda _path: capture)
    config = VisionRequestConfig(
        api_base="http://offline.invalid/v1",
        model="vision-model",
        timeout=3,
        sample_ms=100,
        min_duration_ms=100,
    )
    with pytest.raises(VividError) as exc_info:
        InternalVisionEngine().extract_text(
            tmp_path / "clip.mp4", tmp_path / "work", 30, config, recognizer=object()
        )
    assert "Internal OCR recognition failed at 0ms after 1 attempt(s)" in str(exc_info.value)
    assert exc_info.value.ocr_stats["error_reason"] == "recognition_failed"  # type: ignore[attr-defined]


def test_gateway_ocr_engine_default_constructor_honors_gateway_module_patch(monkeypatch):
    from types import SimpleNamespace

    from app.adapters import gateway as gateway_module

    created = []

    class FakeGateway:
        def __init__(self):
            self.requests = []
            created.append(self)

        def complete(self, request):
            self.requests.append(request)
            return gateway_module.ChatResponse(
                text="网关识别结果。",
                protocol="anthropic_messages",
                model_ref="acme-claude/vision-claude",
                streamed=bool(request.stream),
            )

    monkeypatch.setattr(gateway_module, "ChatGateway", FakeGateway)
    model = SimpleNamespace(
        api="anthropic_messages",
        protocol="anthropic_messages",
        provider_id="acme-claude",
        model_id="vision-claude",
        model_ref="acme-claude/vision-claude",
        declared=True,
        legacy=False,
        reasoning_level="off",
        reasoning_wire={"thinking": {"type": "disabled"}},
        thinking_budget_tokens=0,
        compat=SimpleNamespace(stream=False),
    )
    budget = SimpleNamespace(request_max_tokens=18432, request_timeout_seconds=45)
    config = VisionRequestConfig(
        api_base="https://gateway.example.test",
        model="vision-claude",
        prompt="只读字幕",
        system_prompt="ocr-system",
        timeout=99,
        use_gateway=True,
        resolved_model=model,
        budget_plan=budget,
    )
    engine = GatewayOCREngine(request_config=config, resolved_model=model, budget_plan=budget)
    monkeypatch.setattr(engine, "_encode_image", lambda _frame: "QUJD")

    text = engine.recognize(object(), timeout=12.5)

    assert text == "网关识别结果。"
    assert engine.timeout == 45.0
    assert engine.max_tokens == 18432
    assert len(created) == 1
    request = created[0].requests[0]
    assert request.purpose == "vision_ocr"
    assert request.model is model
    assert request.system == "ocr-system"
    assert request.allow_empty is True
    assert request.temperature == 0
    assert request.max_tokens == 18432
    assert request.timeout_seconds == 12.5
    assert request.stream is False  # derived from model compat.stream
    assert request.reasoning.wire == {"thinking": {"type": "disabled"}}
    message = request.messages[0]
    assert message.role == "user" and message.text == "只读字幕"
    assert message.images[0].media_type == "image/png"
    assert message.images[0].data_base64 == "QUJD"


def test_extract_text_gateway_flag_without_attachment_is_clear_configuration_error(tmp_path):
    config = VisionRequestConfig(
        api_base="https://gateway.example.test",
        model="vision-claude",
        use_gateway=True,
        resolved_model=None,
        budget_plan=None,
    )
    with pytest.raises(VisionConfigurationError) as exc_info:
        InternalVisionEngine().extract_text(tmp_path / "clip.mp4", tmp_path / "work", 30, config)
    assert exc_info.value.code == "configuration_error"
    assert "resolved_model and budget_plan" in str(exc_info.value)


def test_openai_ocr_engine_empty_stream_still_retryable_error(monkeypatch):
    # Legacy OpenAI-compatible OCR keeps its previous empty-response behavior (t23 relaxes only Anthropic OCR).
    response = _FakeStreamResponse(lines=['data: {"choices":[{"delta":{"content":""}}]}', "data: [DONE]"])
    engine, _captured = _engine_with_response(monkeypatch, response=response)
    with pytest.raises(VisionRecognitionError) as exc_info:
        engine.recognize(object())
    assert exc_info.value.retryable is True
    assert "OpenAI OCR returned" in str(exc_info.value)
    assert response.close_calls == ["closed"]
