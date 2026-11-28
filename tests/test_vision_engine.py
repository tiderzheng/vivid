from __future__ import annotations

from app.subsystems.vision.engine import OpenAIOCREngine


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
