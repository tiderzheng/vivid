from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import pytest
import requests

from app.adapters import anthropic as anthropic_adapter
from app.adapters.anthropic import (
    ANTHROPIC_MESSAGES_PROTOCOL,
    ANTHROPIC_VERSION,
    HIGH_REASONING_BUDGET_TOKENS,
    OPENAI_CHAT_PROTOCOL,
    AnthropicConfigurationError,
    AnthropicResponseError,
    anthropic_effective_timeout,
    anthropic_image_block,
    anthropic_max_tokens,
    anthropic_messages_url,
    anthropic_response_text,
    anthropic_stream_text,
    build_anthropic_headers,
    build_anthropic_payload,
    extract_anthropic_text,
    normalize_protocol,
    normalize_reasoning,
    post_anthropic_message,
)
from app.adapters.llm import LlmAdapter
from app.config import load_settings
from app.models.runtime import RuntimeOptions
from app.runtime_factory import build_runtime_options
from app.services import dsh_credentials
from app.services.api_key_resolver import (
    missing_api_key_message,
    resolve_api_key,
    resolve_api_key_detailed,
)
from app.services.dsh_credentials import (
    lookup_credential_ref,
    parse_credentials_refs,
    read_credential_ref,
)
from app.subsystems.summary.models import SummaryProviderConfig
from app.subsystems.summary.resolver import build_summary_provider_configs
from app.subsystems.summary.store import load_summary_provider_store
from app.subsystems.vision import engine as vision_engine
from app.subsystems.vision.engine import (
    AnthropicOCREngine,
    InternalVisionEngine,
    VisionRecognitionError,
)
from app.subsystems.vision.models import VisionRequestConfig
from app.subsystems.vision.resolver import build_vision_request_config
from app.subsystems.vision.store import load_vision_store

CNKI_BASE = "https://coder.cnki.net/KCoder-Claude"
REPO_ROOT = Path(__file__).resolve().parents[1]
FAKE_DSH_KEY = "fake-dsh-cnki-key-0001"
FAKE_ENV_KEY = "fake-env-cnki-key-0002"

_SUMMARY_JSON = {
    "title": "离线测试标题",
    "overview": "离线测试概览",
    "core_points": ["要点一", "要点二", "要点三"],
    "controversies": ["争议一"],
    "action_suggestions": ["建议一", "建议二", "建议三"],
    "playful_comment": "离线点评",
}


@pytest.fixture(autouse=True)
def _isolate_provider_env(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    """Never read real DSH credentials or ambient provider keys in these tests."""
    for name in ("CNKI_API_KEY", "SILICONFLOW_API_KEY", "DASHSCOPE_API_KEY", "OCR_API_KEY", "CUSTOM_API_KEY"):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setenv("DSH_HOME", str(tmp_path / "dsh-home"))
    monkeypatch.setenv("VIVID_DATA_DIR", str(tmp_path / "data"))
    dsh_credentials.clear_credentials_cache()
    yield
    dsh_credentials.clear_credentials_cache()


def _write_fake_dsh(tmp_path: Path, refs: dict[str, str]) -> Path:
    home = tmp_path / "dsh-home"
    home.mkdir(parents=True, exist_ok=True)
    lines = ["version: 1", "refs:"]
    for key, value in refs.items():
        lines.append(f"  {key}: {json.dumps(value)}")
    lines += ["records:", "  CNKI_API_KEY:", "    nested: ignored"]
    path = home / ".credentials.yaml"
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    dsh_credentials.clear_credentials_cache()
    return path


def _options(tmp_path: Path, **overrides: Any) -> RuntimeOptions:
    defaults: dict[str, Any] = dict(
        source="test",
        project_name=None,
        data_dir=tmp_path,
        output_format="both",
        whisper_model="base",
        forced_platform=None,
        ffmpeg_bin="ffmpeg",
        whisper_root=None,
        ears4_api="http://localhost",
        eyes_api="http://localhost",
        language="zh",
        transcription_preset_id=None,
        acquisition_mode="auto",
        transcription_backend="auto",
        transcription_device=None,
        transcription_task=None,
        transcription_extract_audio=None,
        transcription_output_dir=None,
        transcribe_timeout=1800,
        ocr_timeout=1800,
        llm_max_chars=8000,
        siliconflow_api_key=None,
        dashscope_api_key=None,
        siliconflow_base_url="https://api.siliconflow.cn/v1/chat/completions",
        dashscope_base_url="https://api.example.com",
        siliconflow_model=None,
        dashscope_model=None,
        bili_script=tmp_path / "bili.py",
        douyin_script=tmp_path / "douyin.js",
        vision_api_config_id=None,
        vision_backend="auto",
        vision_api_base=None,
        vision_api_path=None,
        vision_api_key=None,
        vision_model=None,
        vision_timeout=None,
        vision_prompt_id=None,
        vision_prompt=None,
        vision_system_prompt=None,
        vision_sample_ms=900,
        vision_min_duration_ms=1300,
        vision_api_configs_path=tmp_path / "api-configs.json",
        vision_prompts_path=tmp_path / "vision-prompts.json",
        transcription_presets_path=tmp_path / "presets.json",
        keep_files=True,
    )
    defaults.update(overrides)
    return RuntimeOptions(**defaults)


def _write_summary_store(tmp_path: Path) -> Path:
    path = tmp_path / "summary-providers.json"
    path.write_text(
        json.dumps(
            {
                "selected_id": "cnki",
                "items": [
                    {
                        "id": "cnki",
                        "name": "CNKI",
                        "base_url": CNKI_BASE,
                        "model": "deepseek",
                        "api_key_env": "CNKI_API_KEY",
                        "protocol": "anthropic_messages",
                        "reasoning": "high",
                        "enabled": True,
                    },
                    {
                        "id": "siliconflow",
                        "name": "SiliconFlow",
                        "base_url": "https://api.siliconflow.cn/v1/chat/completions",
                        "model": "legacy-model",
                        "api_key_env": "SILICONFLOW_API_KEY",
                        "enabled": True,
                    },
                    {
                        "id": "custom",
                        "name": "Custom",
                        "base_url": "https://custom.example.com/v1/chat/completions",
                        "model": "custom-model",
                        "api_key_env": "CUSTOM_API_KEY",
                        "enabled": True,
                    },
                ],
            },
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )
    return path


def _write_vision_store(tmp_path: Path, *, selected_id: str = "cnki-deepseek") -> tuple[Path, Path]:
    api_configs = tmp_path / "api-configs.json"
    prompts = tmp_path / "vision-prompts.json"
    api_configs.write_text(
        json.dumps(
            {
                "items": [
                    {
                        "id": "cnki-deepseek",
                        "name": "CNKI deepseek OCR",
                        "api_base": CNKI_BASE,
                        "api_path": "/v1/messages",
                        "model": "deepseek",
                        "timeout": 90,
                        "group": "dsh",
                        "note": "fake test config",
                        "prompt": "只返回画面中的可读字幕文本。",
                        "system_prompt": "ocr-system",
                        "api_key_env": "CNKI_API_KEY",
                        "protocol": "anthropic_messages",
                        "reasoning": "off",
                    },
                    {
                        "id": "legacy-vl",
                        "name": "Legacy VL",
                        "api_base": "http://localhost:1234",
                        "api_path": "/v1/chat/completions",
                        "model": "legacy-model",
                        "timeout": 30,
                        "prompt": "legacy-prompt",
                        "system_prompt": "",
                        "api_key_env": "OCR_API_KEY",
                    },
                ],
                "selected_id": selected_id,
            },
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )
    prompts.write_text(json.dumps([{"id": "default", "name": "默认", "content": "prompt-content"}], ensure_ascii=False), encoding="utf-8")
    return api_configs, prompts


# --------------------------------------------------------------------------- protocol helpers
def test_protocol_reasoning_normalization_urls_and_budgets() -> None:
    assert normalize_protocol(None) == OPENAI_CHAT_PROTOCOL
    assert normalize_protocol("") == OPENAI_CHAT_PROTOCOL
    assert normalize_protocol("openai-chat") == OPENAI_CHAT_PROTOCOL
    assert normalize_protocol("openai_compatible") == OPENAI_CHAT_PROTOCOL
    assert normalize_protocol("anthropic-messages") == ANTHROPIC_MESSAGES_PROTOCOL
    assert normalize_protocol("anthropic_messages") == ANTHROPIC_MESSAGES_PROTOCOL
    assert normalize_protocol("ANTHROPIC") == ANTHROPIC_MESSAGES_PROTOCOL
    with pytest.raises(ValueError):
        normalize_protocol("grpc")

    assert normalize_reasoning(None) == "off"
    for value in ("off", "disabled", "none", "false", "OFF"):
        assert normalize_reasoning(value) == "off"
    for value in ("high", "HIGH", "max"):
        assert normalize_reasoning(value) == "high"
    with pytest.raises(ValueError):
        normalize_reasoning("medium")

    assert anthropic_messages_url(CNKI_BASE) == f"{CNKI_BASE}/v1/messages"
    assert anthropic_messages_url("https://api.example.com") == "https://api.example.com/v1/messages"
    assert anthropic_messages_url("https://api.example.com/") == "https://api.example.com/v1/messages"
    assert anthropic_messages_url("https://api.example.com/v1") == "https://api.example.com/v1/messages"
    assert anthropic_messages_url(f"{CNKI_BASE}/v1/messages") == f"{CNKI_BASE}/v1/messages"
    assert anthropic_messages_url("") == ""

    assert HIGH_REASONING_BUDGET_TOKENS == 16384
    assert anthropic_max_tokens("high") == 16384 + 8192
    assert anthropic_max_tokens("high") > HIGH_REASONING_BUDGET_TOKENS > anthropic_max_tokens("off")
    assert anthropic_max_tokens("max", output_tokens=2048) == 16384 + 2048
    assert anthropic_max_tokens("off", output_tokens=2048) == 2048
    assert anthropic_effective_timeout("high", 60) == 600.0
    assert anthropic_effective_timeout("off", 60) == 60


def test_build_anthropic_payload_explicit_thinking_and_content_blocks() -> None:
    base_messages = [{"role": "user", "content": [{"type": "text", "text": "hello"}]}]
    disabled = build_anthropic_payload(
        model="deepseek",
        system="system prompt",
        messages=base_messages,
        max_tokens=4096,
        temperature=0.2,
        reasoning=None,
    )
    assert disabled["model"] == "deepseek"
    assert disabled["max_tokens"] == 4096
    assert disabled["system"] == "system prompt"
    assert disabled["thinking"] == {"type": "disabled"}
    assert disabled["temperature"] == 0.2
    assert disabled["stream"] is True
    assert disabled["messages"] == [{"role": "user", "content": [{"type": "text", "text": "hello"}]}]

    enabled = build_anthropic_payload(
        model="deepseek",
        system="sys",
        messages=base_messages,
        max_tokens=anthropic_max_tokens("high"),
        temperature=0.2,
        reasoning="high",
    )
    assert enabled["thinking"] == {"type": "enabled", "budget_tokens": 16384}
    assert enabled["max_tokens"] > enabled["thinking"]["budget_tokens"]
    assert "temperature" not in enabled
    assert enabled["system"] == "sys"

    with pytest.raises(ValueError):
        build_anthropic_payload(model="deepseek", messages=base_messages, max_tokens=16384, reasoning="high")
    with pytest.raises(ValueError):
        build_anthropic_payload(model="deepseek", messages=base_messages, max_tokens=100, reasoning="medium")
    with pytest.raises(ValueError):
        build_anthropic_payload(model="", messages=base_messages, max_tokens=100)

    # a system-role message is lifted to the top-level system field, never left in messages
    lifted = build_anthropic_payload(
        model="deepseek",
        messages=[{"role": "system", "content": "from-messages"}, {"role": "user", "content": "hi"}],
        max_tokens=100,
        reasoning="off",
        stream=False,
    )
    assert lifted["system"] == "from-messages"
    assert [m["role"] for m in lifted["messages"]] == ["user"]
    assert lifted["messages"][0]["content"] == [{"type": "text", "text": "hi"}]
    assert "stream" not in lifted

    # text + base64 image block (raw base64 or data URL)
    image_block = anthropic_image_block("QUJDRA==", "image/png")
    assert image_block == {
        "type": "image",
        "source": {"type": "base64", "media_type": "image/png", "data": "QUJDRA=="},
    }
    from_url = anthropic_image_block("data:image/png;base64,QUJDRA==")
    assert from_url == image_block
    with pytest.raises(ValueError):
        anthropic_image_block("data:image/png,not-base64")
    multimodal = build_anthropic_payload(
        model="deepseek",
        messages=[{"role": "user", "content": [{"type": "text", "text": "读字幕"}, from_url]}],
        max_tokens=2048,
        temperature=0,
        reasoning="off",
    )
    content = multimodal["messages"][0]["content"]
    assert content[0] == {"type": "text", "text": "读字幕"}
    assert content[1]["type"] == "image" and content[1]["source"]["type"] == "base64"
    assert content[1]["source"]["media_type"] == "image/png"
    assert content[1]["source"]["data"] == "QUJDRA=="
    assert multimodal["thinking"] == {"type": "disabled"}

    headers = build_anthropic_headers("fake-key")
    assert headers == {
        "Content-Type": "application/json",
        "anthropic-version": ANTHROPIC_VERSION,
        "x-api-key": "fake-key",
    }
    assert "x-api-key" not in build_anthropic_headers(None)


# --------------------------------------------------------------------------- response parsing
class _FakeResponse:
    def __init__(self, *, payload: Any = None, lines: list[str] | None = None, status_code: int = 200) -> None:
        self.status_code = status_code
        self._payload = payload
        self._lines = lines
        self.text = json.dumps(payload, ensure_ascii=False) if payload is not None else ""
        self.closed = False

    def raise_for_status(self) -> None:
        if self.status_code >= 400:
            error = requests.HTTPError(f"{self.status_code} Error", response=self)
            raise error

    def iter_lines(self, decode_unicode: bool = False):
        del decode_unicode
        if self._lines is not None:
            yield from self._lines
        else:
            yield from self.text.splitlines()

    def json(self) -> Any:
        return self._payload

    def close(self) -> None:
        self.closed = True


class _FakeSession:
    def __init__(self, response: Any = None, exc: BaseException | None = None) -> None:
        self.response = response
        self.exc = exc
        self.calls: list[dict[str, Any]] = []

    def post(self, url: str, **kwargs: Any) -> Any:
        self.calls.append({"url": url, **kwargs})
        if self.exc is not None:
            raise self.exc
        return self.response


def _sse(event_type: str, payload: dict[str, Any]) -> list[str]:
    return [f"event: {event_type}", f"data: {json.dumps(payload, ensure_ascii=False)}", ""]


def _anthropic_sse_lines(
    *,
    thinking: str = "THINKING_MUST_NOT_LEAK",
    text_parts: list[str] | None = None,
    include_redacted: bool = True,
) -> list[str]:
    lines: list[str] = []
    lines += _sse("message_start", {"type": "message_start", "message": {"id": "msg_1", "role": "assistant", "content": []}})
    lines += _sse("content_block_start", {"type": "content_block_start", "index": 0, "content_block": {"type": "thinking", "thinking": ""}})
    if include_redacted:
        lines += _sse("content_block_delta", {"type": "content_block_delta", "index": 0, "delta": {"type": "thinking_delta", "thinking": thinking}})
        lines += _sse("content_block_delta", {"type": "content_block_delta", "index": 0, "delta": {"type": "signature_delta", "signature": "sig-opaque"}})
    lines += _sse("content_block_stop", {"type": "content_block_stop", "index": 0})
    lines += _sse("content_block_start", {"type": "content_block_start", "index": 1, "content_block": {"type": "redacted_thinking", "data": "REDACTED_MUST_NOT_LEAK"}})
    lines += _sse("content_block_stop", {"type": "content_block_stop", "index": 1})
    lines += _sse("content_block_start", {"type": "content_block_start", "index": 2, "content_block": {"type": "text", "text": ""}})
    for part in text_parts if text_parts is not None else ["字幕", "内容"]:
        lines += _sse("content_block_delta", {"type": "content_block_delta", "index": 2, "delta": {"type": "text_delta", "text": part}})
    lines += _sse("content_block_stop", {"type": "content_block_stop", "index": 2})
    lines += _sse("message_delta", {"type": "message_delta", "delta": {"stop_reason": "end_turn", "stop_sequence": None}, "usage": {"output_tokens": 5}})
    lines += _sse("message_stop", {"type": "message_stop"})
    return lines


def test_post_anthropic_message_json_and_sse_extract_only_text_blocks() -> None:
    json_response = _FakeResponse(
        payload={
            "id": "msg_json",
            "type": "message",
            "role": "assistant",
            "content": [
                {"type": "thinking", "thinking": "THINKING_MUST_NOT_LEAK", "signature": "sig"},
                {"type": "redacted_thinking", "data": "REDACTED_MUST_NOT_LEAK"},
                {"type": "text", "text": "第一段"},
                {"type": "text", "text": "第二段"},
            ],
            "stop_reason": "end_turn",
        }
    )
    session = _FakeSession(response=json_response)
    text = post_anthropic_message(
        base_url=CNKI_BASE,
        api_key="fake-key",
        model="deepseek",
        system="system prompt",
        messages=[{"role": "user", "content": "hello"}],
        max_tokens=anthropic_max_tokens("high"),
        temperature=0.2,
        reasoning="high",
        timeout=600,
        session=session,
        api_key_env="CNKI_API_KEY",
    )
    assert text == "第一段第二段"
    call = session.calls[0]
    assert call["url"] == f"{CNKI_BASE}/v1/messages"
    assert call["headers"]["x-api-key"] == "fake-key"
    assert call["headers"]["anthropic-version"] == ANTHROPIC_VERSION
    assert call["headers"]["Content-Type"] == "application/json"
    assert call["json"]["model"] == "deepseek"
    assert call["json"]["system"] == "system prompt"
    assert call["json"]["thinking"] == {"type": "enabled", "budget_tokens": 16384}
    assert call["json"]["max_tokens"] > 16384
    assert "temperature" not in call["json"]
    assert call["json"]["stream"] is True
    assert call["timeout"] == 600
    assert call["stream"] is True
    assert json_response.closed is True

    sse_response = _FakeResponse(lines=_anthropic_sse_lines())
    sse_session = _FakeSession(response=sse_response)
    streamed = post_anthropic_message(
        base_url=CNKI_BASE,
        api_key="fake-key",
        model="deepseek",
        system=None,
        messages=[{"role": "user", "content": [{"type": "text", "text": "hi"}]}],
        max_tokens=2048,
        temperature=0,
        reasoning="off",
        timeout=90,
        session=sse_session,
    )
    assert streamed == "字幕内容"
    assert "THINKING" not in streamed and "REDACTED" not in streamed
    payload = sse_session.calls[0]["json"]
    assert payload["thinking"] == {"type": "disabled"}
    assert payload["temperature"] == 0
    assert payload["max_tokens"] == 2048
    assert "system" not in payload
    assert sse_response.closed is True


def test_anthropic_stream_and_payload_error_cases() -> None:
    # bare data lines without blank separators
    bare_lines = [
        'data: {"type":"content_block_start","index":0,"content_block":{"type":"text","text":""}}',
        'data: {"type":"content_block_delta","index":0,"delta":{"type":"text_delta","text":"O"}}',
        'data: {"type":"content_block_delta","index":0,"delta":{"type":"text_delta","text":"K"}}',
    ]
    assert anthropic_stream_text(lambda decode_unicode=True: iter(bare_lines)) == "OK"

    # bare lines that are non-SSE pretty JSON still parse as a normal message payload
    plain_json_lines = json.dumps(
        {"type": "message", "content": [{"type": "thinking", "thinking": "hidden"}, {"type": "text", "text": "纯JSON"}]},
        ensure_ascii=False,
        indent=2,
    ).splitlines()
    assert anthropic_stream_text(lambda: iter(plain_json_lines)) == "纯JSON"
    assert anthropic_response_text(_FakeResponse(payload={"content": [{"type": "thinking", "thinking": "hidden"}, {"type": "text", "text": "直接JSON"}]})) == "直接JSON"

    # error payloads
    with pytest.raises(AnthropicResponseError) as api_error:
        extract_anthropic_text({"type": "error", "error": {"type": "overloaded_error", "message": "Overloaded"}})
    assert "API error: Overloaded" in str(api_error.value)
    error_lines = _sse("error", {"type": "error", "error": {"type": "overloaded_error", "message": "Stream overloaded"}})
    with pytest.raises(AnthropicResponseError) as stream_error:
        anthropic_stream_text(lambda decode_unicode=True: iter(error_lines))
    assert "Stream overloaded" in str(stream_error.value)

    # empty / thinking-only / malformed responses are rejected
    with pytest.raises(ValueError) as thinking_only:
        extract_anthropic_text({"content": [{"type": "thinking", "thinking": "only thought"}]})
    assert "empty response" in str(thinking_only.value)
    with pytest.raises(ValueError) as stream_thinking_only:
        anthropic_stream_text(lambda decode_unicode=True: iter(_anthropic_sse_lines(text_parts=[])))
    assert "empty" in str(stream_thinking_only.value)
    with pytest.raises(ValueError) as invalid_chunk:
        anthropic_stream_text(lambda decode_unicode=True: iter(['data: {"type": "content_block_delta", broken']))
    assert "invalid stream chunk" in str(invalid_chunk.value)
    with pytest.raises(ValueError) as unexpected:
        extract_anthropic_text(["not", "a", "dict"])
    assert "unexpected response shape" in str(unexpected.value)
    with pytest.raises(ValueError) as no_content:
        extract_anthropic_text({"type": "message", "role": "assistant"})
    assert "no content blocks" in str(no_content.value)


def test_post_anthropic_message_missing_key_is_actionable_and_never_posts() -> None:
    session = _FakeSession(exc=AssertionError("must not post without a key"))
    with pytest.raises(AnthropicConfigurationError) as exc_info:
        post_anthropic_message(
            base_url=CNKI_BASE,
            api_key="",
            model="deepseek",
            messages=[{"role": "user", "content": "hi"}],
            api_key_env="CNKI_API_KEY",
            session=session,
        )
    message = str(exc_info.value)
    assert "CNKI_API_KEY" in message
    assert ".credentials.yaml" in message
    assert "DSH_HOME" in message
    assert session.calls == []


# --------------------------------------------------------------------------- credentials
def test_dsh_credentials_parser_and_lookup_are_read_only_and_secret_free(tmp_path: Path) -> None:
    home = tmp_path / "dsh-home"
    home.mkdir()
    path = home / ".credentials.yaml"
    path.write_text(
        "\n".join(
            [
                "version: 1",
                "refs:",
                "  CNKI_API_KEY: \"fake-dsh-key-001\"  # trailing comment",
                "  PLAIN_KEY: plain-value",
                "  SINGLE_KEY: 'single''quoted'",
                "  EMPTY_KEY: \"\"",
                "  NULL_KEY: null",
                "records:",
                "  CNKI_API_KEY:",
                "    nested: \"must-not-be-read\"",
                "other: value",
            ]
        )
        + "\n",
        encoding="utf-8",
    )
    refs = parse_credentials_refs(path.read_text(encoding="utf-8"))
    assert refs["CNKI_API_KEY"] == "fake-dsh-key-001"
    assert refs["PLAIN_KEY"] == "plain-value"
    assert refs["SINGLE_KEY"] == "single'quoted"
    assert "EMPTY_KEY" not in refs and "NULL_KEY" not in refs
    assert "nested" not in refs and "must-not-be-read" not in refs.values()

    lookup = lookup_credential_ref("CNKI_API_KEY")
    assert lookup.found is True
    assert lookup.value == "fake-dsh-key-001"
    assert lookup.path == str(path)
    assert lookup.error is None
    public = lookup.public_dict()
    assert set(public) == {"found", "path", "ref", "error"}
    assert "fake-dsh-key-001" not in json.dumps(public)
    assert read_credential_ref("CNKI_API_KEY") == "fake-dsh-key-001"

    missing_ref = lookup_credential_ref("ABSENT_API_KEY")
    assert missing_ref.value is None
    assert "refs.ABSENT_API_KEY" in (missing_ref.error or "")
    assert read_credential_ref("ABSENT_API_KEY") is None

    # cache is keyed by file stat: rewriting the fake file with a new value is picked up
    path.write_text('refs:\n  CNKI_API_KEY: "fake-dsh-key-rotated-002"\n', encoding="utf-8")
    assert read_credential_ref("CNKI_API_KEY") == "fake-dsh-key-rotated-002"

    # missing file and a non-directory DSH_HOME never crash and never leak values
    empty_home = tmp_path / "no-such-dsh"
    lookup_missing = lookup_credential_ref("CNKI_API_KEY", credentials_file=empty_home / ".credentials.yaml")
    assert lookup_missing.value is None
    assert "not found" in (lookup_missing.error or "")
    not_a_dir = tmp_path / "dsh-home-is-a-file"
    not_a_dir.write_text("x", encoding="utf-8")
    lookup_bad = lookup_credential_ref("CNKI_API_KEY", credentials_file=not_a_dir / ".credentials.yaml")
    assert lookup_bad.value is None and lookup_bad.error


def test_api_key_resolver_prefers_env_then_fake_dsh_refs_only_for_cnki(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _write_fake_dsh(tmp_path, {"CNKI_API_KEY": FAKE_DSH_KEY, "OTHER_API_KEY": "fake-other-key"})

    from_dsh = resolve_api_key_detailed("CNKI_API_KEY")
    assert from_dsh.found is True
    assert from_dsh.value == FAKE_DSH_KEY
    assert from_dsh.source == "dsh_credentials"
    assert from_dsh.credentials_path == str(tmp_path / "dsh-home" / ".credentials.yaml")
    assert from_dsh.error is None
    public = from_dsh.public_dict()
    assert FAKE_DSH_KEY not in json.dumps(public)
    assert set(public) == {"found", "source", "env_name", "credentials_path", "error"}
    assert resolve_api_key("CNKI_API_KEY") == FAKE_DSH_KEY

    monkeypatch.setenv("CNKI_API_KEY", FAKE_ENV_KEY)
    from_env = resolve_api_key_detailed("CNKI_API_KEY")
    assert from_env.found is True
    assert from_env.value == FAKE_ENV_KEY
    assert from_env.source == "env"
    assert resolve_api_key("CNKI_API_KEY") == FAKE_ENV_KEY
    assert FAKE_ENV_KEY not in json.dumps(from_env.public_dict())

    # non-CNKI env vars never fall back to the DSH store (legacy providers unchanged)
    monkeypatch.delenv("CNKI_API_KEY", raising=False)
    other = resolve_api_key_detailed("OTHER_API_KEY")
    assert other.value is None and other.source is None
    assert "OTHER_API_KEY" in (other.error or "")
    assert resolve_api_key("OTHER_API_KEY") is None

    # missing env + missing fake DSH file -> None plus actionable, secret-free error
    missing_home = tmp_path / "missing-dsh-home"
    monkeypatch.setenv("DSH_HOME", str(missing_home))
    dsh_credentials.clear_credentials_cache()
    missing = resolve_api_key_detailed("CNKI_API_KEY")
    assert missing.value is None and missing.found is False
    message = missing.error or ""
    assert "CNKI_API_KEY" in message
    assert "refs.CNKI_API_KEY" in message
    assert ".credentials.yaml" in message
    assert "DSH_HOME" in message
    assert str(missing_home) in message
    assert missing_api_key_message("CNKI_API_KEY") == message
    assert resolve_api_key("CNKI_API_KEY") is None
    assert resolve_api_key_detailed(None).value is None


# --------------------------------------------------------------------------- summary resolver / LLM adapter
def test_summary_resolver_cnki_protocol_reasoning_and_key_resolution(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    providers_path = _write_summary_store(tmp_path)
    _write_fake_dsh(tmp_path, {"CNKI_API_KEY": FAKE_DSH_KEY})
    options = _options(tmp_path, summary_providers_path=providers_path)

    resolved = build_summary_provider_configs(options)
    assert [item.provider_id for item in resolved] == ["cnki"]
    cnki = resolved[0]
    assert cnki.provider_name == "CNKI"
    assert cnki.base_url == CNKI_BASE
    assert cnki.model == "deepseek"
    assert cnki.protocol == ANTHROPIC_MESSAGES_PROTOCOL
    assert cnki.reasoning == "high"
    assert cnki.api_key_env == "CNKI_API_KEY"
    assert cnki.api_key == FAKE_DSH_KEY

    # legacy OpenAI-compatible provider remains a fallback when its key is available
    monkeypatch.setenv("SILICONFLOW_API_KEY", "fake-sf-key")
    with_fallback = build_summary_provider_configs(options)
    assert [item.provider_id for item in with_fallback] == ["cnki", "siliconflow"]
    sf = with_fallback[1]
    assert sf.protocol == OPENAI_CHAT_PROTOCOL and sf.reasoning is None and sf.api_key == "fake-sf-key"
    assert sf.base_url.endswith("/v1/chat/completions")

    # environment variable wins over the fake DSH credential
    monkeypatch.setenv("CNKI_API_KEY", FAKE_ENV_KEY)
    assert build_summary_provider_configs(options)[0].api_key == FAKE_ENV_KEY
    monkeypatch.delenv("CNKI_API_KEY", raising=False)

    # no key anywhere: CNKI stays configured (so the adapter can emit an actionable
    # missing-key error) instead of silently falling back
    monkeypatch.delenv("SILICONFLOW_API_KEY", raising=False)
    monkeypatch.setenv("DSH_HOME", str(tmp_path / "empty-dsh"))
    dsh_credentials.clear_credentials_cache()
    no_key = build_summary_provider_configs(options)
    assert [item.provider_id for item in no_key] == ["cnki"]
    assert no_key[0].api_key == "" and no_key[0].protocol == ANTHROPIC_MESSAGES_PROTOCOL
    assert no_key[0].reasoning == "high"


def test_summary_store_loads_protocol_aliases_and_defaults(tmp_path: Path) -> None:
    path = tmp_path / "providers.json"
    path.write_text(
        json.dumps(
            {
                "items": [
                    {
                        "id": "legacy",
                        "name": "Legacy",
                        "base_url": "https://legacy.example.com/v1/chat/completions",
                        "model": "gpt",
                        "api_key_env": "LEGACY_API_KEY",
                    },
                    {
                        "id": "cnki-alias",
                        "name": "CNKI alias",
                        "base_url": CNKI_BASE,
                        "model": "deepseek",
                        "api_key_env": "CNKI_API_KEY",
                        "api": "anthropic-messages",
                        "reasoning_effort": "high",
                    },
                ]
            }
        ),
        encoding="utf-8",
    )
    store = load_summary_provider_store(path)
    by_id = {item.id: item for item in store.providers}
    assert by_id["legacy"].protocol == OPENAI_CHAT_PROTOCOL and by_id["legacy"].reasoning is None
    assert by_id["cnki-alias"].protocol == ANTHROPIC_MESSAGES_PROTOCOL and by_id["cnki-alias"].reasoning == "high"


def test_web_override_inherits_cnki_protocol_reasoning_and_key(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    providers_path = _write_summary_store(tmp_path)
    _write_fake_dsh(tmp_path, {"CNKI_API_KEY": FAKE_DSH_KEY})
    options = _options(
        tmp_path,
        summary_providers_path=providers_path,
        summary_provider_override=True,
        summary_provider_id="cnki",
        summary_provider_name="CNKI",
        siliconflow_api_key=None,
        siliconflow_base_url=CNKI_BASE,
        siliconflow_model="deepseek",
    )
    resolved = build_summary_provider_configs(options)
    assert [item.provider_id for item in resolved] == ["cnki"]
    assert resolved[0].protocol == ANTHROPIC_MESSAGES_PROTOCOL
    assert resolved[0].reasoning == "high"
    assert resolved[0].api_key == FAKE_DSH_KEY
    assert resolved[0].api_key_env == "CNKI_API_KEY"

    monkeypatch.setenv("CNKI_API_KEY", FAKE_ENV_KEY)
    assert build_summary_provider_configs(options)[0].api_key == FAKE_ENV_KEY
    monkeypatch.delenv("CNKI_API_KEY", raising=False)

    # legacy Web/OpenAI override path is unchanged: OpenAI protocol, runtime key
    legacy = _options(
        tmp_path,
        summary_providers_path=tmp_path / "missing-providers.json",
        summary_provider_override=True,
        summary_provider_id="manual",
        summary_provider_name="Manual",
        siliconflow_base_url="https://manual.example.com/v1/chat/completions",
        siliconflow_model="manual-model",
        siliconflow_api_key="fake-manual-key",
    )
    legacy_resolved = build_summary_provider_configs(legacy)
    assert legacy_resolved[0].protocol == OPENAI_CHAT_PROTOCOL
    assert legacy_resolved[0].reasoning is None
    assert legacy_resolved[0].api_key == "fake-manual-key"

    # unknown store item but cnki-shaped override still uses Anthropic Messages + DSH key
    _write_fake_dsh(tmp_path, {"CNKI_API_KEY": FAKE_DSH_KEY})
    inferred = _options(
        tmp_path,
        summary_providers_path=tmp_path / "missing-providers.json",
        summary_provider_override=True,
        summary_provider_id="cnki",
        summary_provider_name="CNKI",
        siliconflow_base_url=CNKI_BASE,
        siliconflow_model="deepseek",
    )
    inferred_resolved = build_summary_provider_configs(inferred)
    assert inferred_resolved[0].protocol == ANTHROPIC_MESSAGES_PROTOCOL
    assert inferred_resolved[0].reasoning == "high"
    assert inferred_resolved[0].api_key == FAKE_DSH_KEY


class _OpenAIJSONResponse:
    def __init__(self, content: str) -> None:
        self.status_code = 200
        self.text = content
        self.closed = False
        self._content = content

    def raise_for_status(self) -> None:
        return None

    def json(self) -> dict[str, Any]:
        return {"choices": [{"message": {"content": self._content}}]}

    def close(self) -> None:
        self.closed = True


def test_llm_adapter_anthropic_summary_and_calibration_use_high_reasoning(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    calls: list[dict[str, Any]] = []

    def fake_post(url: str, **kwargs: Any) -> Any:
        body = kwargs["json"]
        calls.append({"url": url, **kwargs})
        system = body.get("system") or ""
        if system == "calibration-system":
            return _FakeResponse(lines=_anthropic_sse_lines(text_parts=["校准", "正文"]))
        summary_text = json.dumps(_SUMMARY_JSON, ensure_ascii=False)
        midpoint = len(summary_text) // 2
        return _FakeResponse(lines=_anthropic_sse_lines(text_parts=[summary_text[:midpoint], summary_text[midpoint:]]))

    monkeypatch.setattr(requests, "post", fake_post)
    provider = SummaryProviderConfig(
        provider_id="cnki",
        provider_name="CNKI",
        base_url=CNKI_BASE,
        model="deepseek",
        api_key="fake-cnki-request-key",
        protocol="anthropic_messages",
        reasoning="high",
        api_key_env="CNKI_API_KEY",
    )
    adapter = LlmAdapter(
        providers=[provider],
        llm_max_chars=8000,
        summary_system_prompt="summary-system",
        summary_user_prompt="summarize:\n{transcript}",
    )
    result = adapter.summarize("这是一段用于离线测试的逐字稿。")
    assert result.provider == "CNKI deepseek"
    assert result.title == "离线测试标题"
    assert result.overview == "离线测试概览"
    assert result.core_points == ["要点一", "要点二", "要点三"]
    assert "THINKING_MUST_NOT_LEAK" not in json.dumps(result.to_payload(), ensure_ascii=False)
    assert result.degradation.strategy == "single_pass" and result.degradation.degraded is False

    assert len(calls) == 1
    call = calls[0]
    assert call["url"] == f"{CNKI_BASE}/v1/messages"
    assert call["headers"]["x-api-key"] == "fake-cnki-request-key"
    assert call["headers"]["anthropic-version"] == ANTHROPIC_VERSION
    body = call["json"]
    assert body["model"] == "deepseek"
    assert body["system"] == "summary-system"
    assert body["thinking"] == {"type": "enabled", "budget_tokens": 16384}
    assert body["max_tokens"] > 16384
    assert "temperature" not in body
    assert body["stream"] is True
    assert body["messages"] == [{"role": "user", "content": [{"type": "text", "text": "summarize:\n这是一段用于离线测试的逐字稿。"}]}]
    assert call["timeout"] >= 600
    assert call["stream"] is True

    calibration = adapter.request_text_detailed(
        system_prompt="calibration-system",
        user_prompt_template="校准:\n{transcript}",
        transcript="短逐字稿",
        language="zh",
    )
    assert calibration.provider == "CNKI deepseek"
    assert calibration.text == "校准正文"
    assert calibration.complete is True
    cal_call = calls[1]
    assert cal_call["url"] == f"{CNKI_BASE}/v1/messages"
    assert cal_call["json"]["thinking"] == {"type": "enabled", "budget_tokens": 16384}
    assert cal_call["json"]["max_tokens"] > 16384
    assert cal_call["json"]["messages"][0]["content"][0]["text"] == "校准:\n短逐字稿"
    assert cal_call["timeout"] >= 600


def test_llm_adapter_legacy_openai_path_is_unchanged_and_used_as_fallback(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    calls: list[dict[str, Any]] = []

    def fake_post(url: str, **kwargs: Any) -> Any:
        calls.append({"url": url, **kwargs})
        if url.endswith("/v1/messages"):
            raise requests.ConnectionError("cnki offline using fake key fake-cnki-key")
        return _OpenAIJSONResponse(json.dumps(_SUMMARY_JSON, ensure_ascii=False))

    monkeypatch.setattr(requests, "post", fake_post)
    openai_provider = SummaryProviderConfig(
        provider_id="openai-legacy",
        provider_name="OpenAI",
        base_url="https://api.example.com",
        model="gpt-legacy",
        api_key="sk-openai-fake-key",
    )
    assert openai_provider.protocol == OPENAI_CHAT_PROTOCOL and openai_provider.reasoning is None

    # legacy provider alone: byte-for-byte old request shape (no thinking/reasoning fields)
    legacy_adapter = LlmAdapter(
        providers=[openai_provider],
        llm_max_chars=8000,
        summary_system_prompt="legacy-system",
        summary_user_prompt="legacy:\n{transcript}",
    )
    legacy_result = legacy_adapter.summarize("旧路径逐字稿")
    assert legacy_result.provider == "OpenAI gpt-legacy"
    legacy_call = calls[-1]
    assert legacy_call["url"] == "https://api.example.com/v1/chat/completions"
    assert legacy_call["headers"] == {
        "Content-Type": "application/json",
        "Authorization": "Bearer sk-openai-fake-key",
    }
    assert set(legacy_call["json"]) == {"model", "messages", "temperature", "stream"}
    assert legacy_call["json"]["model"] == "gpt-legacy"
    assert legacy_call["json"]["stream"] is True
    assert legacy_call["timeout"] == 60
    assert "thinking" not in legacy_call["json"]

    # CNKI first, legacy OpenAI second: CNKI failure falls back to the OpenAI path
    calls.clear()
    cnki_provider = SummaryProviderConfig(
        provider_id="cnki",
        provider_name="CNKI",
        base_url=CNKI_BASE,
        model="deepseek",
        api_key="fake-cnki-key",
        protocol="anthropic_messages",
        reasoning="high",
        api_key_env="CNKI_API_KEY",
    )
    events: list[tuple[str, str, Any]] = []
    adapter = LlmAdapter(
        providers=[cnki_provider, openai_provider],
        llm_max_chars=8000,
        summary_system_prompt="mixed-system",
        summary_user_prompt="mixed:\n{transcript}",
        event_callback=lambda stage, message, data=None: events.append((stage, message, data)),
    )
    mixed = adapter.summarize("混合路径逐字稿")
    assert [call["url"] for call in calls] == [
        f"{CNKI_BASE}/v1/messages",
        "https://api.example.com/v1/chat/completions",
    ]
    assert calls[0]["json"]["thinking"] == {"type": "enabled", "budget_tokens": 16384}
    assert set(calls[1]["json"]) == {"model", "messages", "temperature", "stream"}
    assert mixed.provider == "OpenAI gpt-legacy"
    failed = [event for event in events if event[0] == "summary_provider_failed"]
    assert failed and failed[0][2]["provider_id"] == "cnki"
    assert failed[0][2]["error_type"] == "connection_error"
    assert "fake-cnki-key" not in json.dumps(failed[0][2], ensure_ascii=False)


def test_llm_adapter_missing_cnki_key_reports_actionable_error_without_secret_or_request(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    def fail_post(*_args: Any, **_kwargs: Any) -> Any:
        raise AssertionError("no HTTP request may be made without a CNKI API key")

    monkeypatch.setattr(requests, "post", fail_post)
    provider = SummaryProviderConfig(
        provider_id="cnki",
        provider_name="CNKI",
        base_url=CNKI_BASE,
        model="deepseek",
        api_key="",
        protocol="anthropic_messages",
        reasoning="high",
        api_key_env="CNKI_API_KEY",
    )
    events: list[tuple[str, str, Any]] = []
    adapter = LlmAdapter(
        providers=[provider],
        llm_max_chars=8000,
        summary_system_prompt="sys",
        summary_user_prompt="user:\n{transcript}",
        event_callback=lambda stage, message, data=None: events.append((stage, message, data)),
    )
    result = adapter.summarize("短逐字稿用于触发缺少密钥的失败。")
    assert result.provider == "rule-based fallback"
    assert result.degradation.provider_fallback is True and result.degradation.degraded is True
    assert [reason.code for reason in result.degradation.reasons] == ["summary_provider_failed"]
    failed = [event for event in events if event[0] == "summary_provider_failed"]
    assert failed and failed[0][2]["error_type"] == "provider_error"
    message = failed[0][2]["message"]
    assert "CNKI_API_KEY" in message
    assert "refs.CNKI_API_KEY" in message
    assert ".credentials.yaml" in message
    assert "DSH_HOME" in message
    assert str(tmp_path / "dsh-home") in message


# --------------------------------------------------------------------------- OCR path
def test_anthropic_ocr_engine_sends_thinking_disabled_and_base64_image(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    response = _FakeResponse(lines=_anthropic_sse_lines(text_parts=["字幕", "文本"]))
    session = _FakeSession(response=response)
    engine = AnthropicOCREngine(
        endpoint=CNKI_BASE,
        api_key="fake-ocr-key",
        model="deepseek",
        prompt="只返回画面中的可读字幕文本。",
        system_prompt="ocr-system",
        api_path="/v1/messages",
        timeout=90,
        reasoning=None,
        api_key_env="CNKI_API_KEY",
    )
    engine.session = session
    monkeypatch.setattr(engine, "_encode_image", lambda image_bgr: "QUJDREVG")

    text = engine.recognize(object())

    assert text == "字幕文本"
    assert "THINKING" not in text and "REDACTED" not in text
    call = session.calls[0]
    assert call["url"] == f"{CNKI_BASE}/v1/messages"
    assert call["headers"]["x-api-key"] == "fake-ocr-key"
    assert call["headers"]["anthropic-version"] == ANTHROPIC_VERSION
    body = call["json"]
    assert body["model"] == "deepseek"
    assert body["thinking"] == {"type": "disabled"}
    assert body["stream"] is True
    assert body["temperature"] == 0
    assert body["max_tokens"] > 0
    assert body["system"] == "ocr-system"
    content = body["messages"][0]["content"]
    assert body["messages"][0]["role"] == "user"
    assert {"type": "text", "text": "只返回画面中的可读字幕文本。"} in content
    image_blocks = [block for block in content if block.get("type") == "image"]
    assert image_blocks == [
        {
            "type": "image",
            "source": {"type": "base64", "media_type": "image/png", "data": "QUJDREVG"},
        }
    ]
    assert call["timeout"] == 90 and call["stream"] is True
    assert response.closed is True


@pytest.mark.parametrize(
    "status_code,retryable",
    [(429, True), (503, True), (408, True), (400, False), (401, False), (404, False)],
)
def test_anthropic_ocr_engine_maps_http_errors(
    monkeypatch: pytest.MonkeyPatch, status_code: int, retryable: bool
) -> None:
    response = _FakeResponse(status_code=status_code)
    session = _FakeSession(response=response)
    engine = AnthropicOCREngine(endpoint=CNKI_BASE, api_key="fake-ocr-secret", model="deepseek", prompt="p", timeout=7)
    engine.session = session
    monkeypatch.setattr(engine, "_encode_image", lambda image_bgr: "QUJD")
    with pytest.raises(VisionRecognitionError) as exc_info:
        engine.recognize(object())
    error = exc_info.value
    assert error.retryable is retryable
    assert error.status_code == status_code
    assert "Anthropic OCR request failed" in str(error)
    assert "fake-ocr-secret" not in str(error)
    assert response.closed is True


def test_anthropic_ocr_engine_maps_timeout_bad_payload_and_missing_key(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    timeout_engine = AnthropicOCREngine(endpoint=CNKI_BASE, api_key="fake-key", model="deepseek", prompt="p", timeout=7)
    timeout_engine.session = _FakeSession(exc=requests.Timeout("timed out"))
    monkeypatch.setattr(timeout_engine, "_encode_image", lambda image_bgr: "QUJD")
    with pytest.raises(VisionRecognitionError) as timeout_info:
        timeout_engine.recognize(object(), timeout=1.5)
    assert timeout_info.value.retryable is True
    assert "Anthropic OCR request failed" in str(timeout_info.value)
    assert timeout_engine.session.calls[0]["timeout"] == 1.5

    bad_response = _FakeResponse(lines=["data: not-json"])
    bad_engine = AnthropicOCREngine(endpoint=CNKI_BASE, api_key="fake-key", model="deepseek", prompt="p", timeout=7)
    bad_engine.session = _FakeSession(response=bad_response)
    monkeypatch.setattr(bad_engine, "_encode_image", lambda image_bgr: "QUJD")
    with pytest.raises(VisionRecognitionError) as bad_info:
        bad_engine.recognize(object())
    assert bad_info.value.retryable is True
    assert "Anthropic OCR returned" in str(bad_info.value)
    assert bad_response.closed is True

    empty_response = _FakeResponse(lines=_anthropic_sse_lines(text_parts=[]))
    empty_engine = AnthropicOCREngine(endpoint=CNKI_BASE, api_key="fake-key", model="deepseek", prompt="p", timeout=7)
    empty_engine.session = _FakeSession(response=empty_response)
    monkeypatch.setattr(empty_engine, "_encode_image", lambda image_bgr: "QUJD")
    # thinking-only / no-text streams are a valid "no subtitle on this frame" result for OCR
    assert empty_engine.recognize(object()) == ""
    assert empty_response.closed is True
    assert empty_engine.session.calls[0]["json"]["thinking"] == {"type": "disabled"}

    missing_session = _FakeSession(exc=AssertionError("must not post"))
    missing_engine = AnthropicOCREngine(
        endpoint=CNKI_BASE, api_key="", model="deepseek", prompt="p", timeout=7, api_key_env="CNKI_API_KEY"
    )
    missing_engine.session = missing_session
    monkeypatch.setattr(missing_engine, "_encode_image", lambda image_bgr: "QUJD")
    with pytest.raises(VisionRecognitionError) as missing_info:
        missing_engine.recognize(object())
    message = str(missing_info.value)
    assert missing_info.value.retryable is False
    assert "CNKI_API_KEY" in message and ".credentials.yaml" in message
    assert missing_session.calls == []

    with pytest.raises(VisionRecognitionError) as reasoning_info:
        AnthropicOCREngine(
            endpoint=CNKI_BASE, api_key="fake-key", model="deepseek", prompt="p", reasoning="medium"
        )
    assert reasoning_info.value.retryable is False
    assert "Unsupported reasoning level" in str(reasoning_info.value)


def test_internal_vision_engine_selects_anthropic_ocr_engine_for_cnki_protocol(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    class _Capture:
        def __init__(self) -> None:
            self.released = False
            self.reads = 0

        def isOpened(self) -> bool:
            return True

        def get(self, prop: int) -> float:
            if prop == cv2.CAP_PROP_FPS:
                return 10.0
            if prop == cv2.CAP_PROP_FRAME_COUNT:
                return 1.0
            return 0.0

        def read(self):
            if self.reads:
                return False, None
            self.reads += 1
            return True, np.full((180, 320, 3), 90, dtype=np.uint8)

        def release(self) -> None:
            self.released = True

    capture = _Capture()
    monkeypatch.setattr(cv2, "VideoCapture", lambda _path: capture)
    created: list[dict[str, Any]] = []

    class FakeAnthropicEngine:
        def __init__(self, **kwargs: Any) -> None:
            self.kwargs = kwargs
            created.append(kwargs)

        def recognize(self, frame: Any, timeout: float | None = None) -> str:
            return "开场白。"

    class _ForbiddenOpenAIEngine:
        def __init__(self, **kwargs: Any) -> None:
            raise AssertionError("OpenAIOCREngine must not be used for anthropic_messages")

    monkeypatch.setattr(vision_engine, "AnthropicOCREngine", FakeAnthropicEngine)
    monkeypatch.setattr(vision_engine, "OpenAIOCREngine", _ForbiddenOpenAIEngine)
    config = VisionRequestConfig(
        api_config_id="cnki-deepseek",
        api_base=CNKI_BASE,
        api_path="/v1/messages",
        api_key="fake-ocr-key",
        api_key_env="CNKI_API_KEY",
        model="deepseek",
        timeout=90,
        prompt="只返回字幕",
        system_prompt="ocr-system",
        protocol="anthropic_messages",
        reasoning="off",
        sample_ms=100,
        min_duration_ms=100,
    )
    result = InternalVisionEngine().extract_text(tmp_path / "clip.mp4", tmp_path / "work", 30, config)
    assert len(created) == 1
    kwargs = created[0]
    assert kwargs["endpoint"] == CNKI_BASE
    assert kwargs["api_path"] == "/v1/messages"
    assert kwargs["model"] == "deepseek"
    assert kwargs["api_key"] == "fake-ocr-key"
    assert kwargs["api_key_env"] == "CNKI_API_KEY"
    assert kwargs["reasoning"] == "off"
    assert kwargs["timeout"] == 90
    assert result.transcript == "开场白。"
    assert [entry.text for entry in result.entries] == ["开场白。"]
    assert result.stats["ocr_calls"] == 1
    assert "fake-ocr-key" not in repr(result.stats)
    assert capture.released is True


def test_vision_resolver_cnki_protocol_reasoning_and_key_resolution(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    api_configs, prompts = _write_vision_store(tmp_path)
    _write_fake_dsh(tmp_path, {"CNKI_API_KEY": FAKE_DSH_KEY})
    options = _options(tmp_path, vision_api_configs_path=api_configs, vision_prompts_path=prompts)
    resolved = build_vision_request_config(options)
    assert resolved.api_config_id == "cnki-deepseek"
    assert resolved.api_base == CNKI_BASE
    assert resolved.api_path == "/v1/messages"
    assert resolved.model == "deepseek"
    assert resolved.protocol == ANTHROPIC_MESSAGES_PROTOCOL
    assert resolved.reasoning == "off"
    assert resolved.api_key_env == "CNKI_API_KEY"
    assert resolved.api_key == FAKE_DSH_KEY
    assert resolved.timeout == 90
    assert resolved.prompt == "只返回画面中的可读字幕文本。"
    assert resolved.system_prompt == "ocr-system"

    monkeypatch.setenv("CNKI_API_KEY", FAKE_ENV_KEY)
    assert build_vision_request_config(options).api_key == FAKE_ENV_KEY
    monkeypatch.delenv("CNKI_API_KEY", raising=False)

    # legacy selected config without protocol keeps OpenAI-compatible defaults
    legacy = build_vision_request_config(_options(
        tmp_path, vision_api_configs_path=api_configs, vision_prompts_path=prompts, vision_api_config_id="legacy-vl"
    ))
    assert legacy.protocol == OPENAI_CHAT_PROTOCOL and legacy.reasoning is None
    assert legacy.api_path == "/v1/chat/completions" and legacy.model == "legacy-model"
    assert legacy.api_key is None  # OCR_API_KEY is not set; legacy env-only behavior

    # explicit override can force the OpenAI protocol even when CNKI is selected
    forced = build_vision_request_config(_options(
        tmp_path,
        vision_api_configs_path=api_configs,
        vision_prompts_path=prompts,
        vision_protocol="openai_chat",
        vision_reasoning="off",
    ))
    assert forced.protocol == OPENAI_CHAT_PROTOCOL and forced.reasoning == "off"


# --------------------------------------------------------------------------- real defaults / Web / Agent
def test_real_configs_and_preferences_select_cnki_deepseek() -> None:
    summary_store = load_summary_provider_store(REPO_ROOT / "configs" / "summary" / "providers.json")
    assert summary_store.selected_provider_id == "cnki"
    ordered = summary_store.get_providers()
    assert ordered[0].id == "cnki"
    cnki = ordered[0]
    assert cnki.name == "CNKI"
    assert cnki.base_url == CNKI_BASE
    assert cnki.model == "deepseek"
    assert cnki.api_key_env == "CNKI_API_KEY"
    assert cnki.protocol == ANTHROPIC_MESSAGES_PROTOCOL
    assert cnki.reasoning == "high"
    assert cnki.enabled is True
    siliconflow = next(item for item in ordered if item.id == "siliconflow")
    assert siliconflow.enabled is True
    assert siliconflow.protocol == OPENAI_CHAT_PROTOCOL and siliconflow.reasoning is None
    assert siliconflow.base_url.endswith("/v1/chat/completions")

    vision_store = load_vision_store(
        REPO_ROOT / "configs" / "vision" / "api_configs.json",
        REPO_ROOT / "configs" / "vision" / "prompts.json",
    )
    assert vision_store.selected_api_config_id == "cnki-deepseek"
    selected = vision_store.get_api_config(None)
    assert selected is not None
    assert selected.id == "cnki-deepseek"
    assert selected.api_base == CNKI_BASE
    assert selected.api_path == "/v1/messages"
    assert selected.model == "deepseek"
    assert selected.protocol == ANTHROPIC_MESSAGES_PROTOCOL
    assert selected.reasoning == "off"
    assert selected.api_key_env == "CNKI_API_KEY"
    assert selected.timeout and selected.timeout >= 60
    legacy_ids = {item.id: item for item in vision_store.api_configs}
    assert {"local-qwen-vl", "siliconflow-paddleocr-vl"} <= set(legacy_ids)
    for legacy_id in ("local-qwen-vl", "siliconflow-paddleocr-vl"):
        assert legacy_ids[legacy_id].protocol == OPENAI_CHAT_PROTOCOL
        assert legacy_ids[legacy_id].api_path == "/v1/chat/completions"

    preferences = json.loads((REPO_ROOT / "configs" / "web_ui" / "preferences.json").read_text(encoding="utf-8"))
    assert preferences["selected_summary_provider_id"] == "cnki"
    pref_cnki = next(item for item in preferences["summary_providers"] if item.get("id") == "cnki")
    assert pref_cnki["base_url"] == CNKI_BASE and pref_cnki["model"] == "deepseek"
    assert pref_cnki["enabled"] is True
    assert not pref_cnki.get("api_key"), "CNKI credentials must never be copied into preferences.json"
    default_summary = preferences["default_summary_openai"]
    assert default_summary["summary_provider_id"] == "cnki"
    assert default_summary["summary_api_base"] == CNKI_BASE
    assert default_summary["summary_model"] == "deepseek"
    assert not default_summary.get("summary_api_key")

    env_example = (REPO_ROOT / ".env.example").read_text(encoding="utf-8")
    assert "CNKI_API_KEY" in env_example
    assert "DSH_HOME" in env_example
    readme = (REPO_ROOT / "README.md").read_text(encoding="utf-8")
    assert "CNKI" in readme and "Anthropic" in readme
    docs = (REPO_ROOT / "docs" / "agent-native.md").read_text(encoding="utf-8")
    assert "CNKI_API_KEY" in docs and ("Anthropic Messages" in docs or "anthropic_messages" in docs)


def test_cli_and_agent_default_runtime_options_resolve_cnki_and_fake_dsh_key(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _write_fake_dsh(tmp_path, {"CNKI_API_KEY": FAKE_DSH_KEY})
    settings = load_settings()
    settings.data_dir = tmp_path / "data"
    settings.vision_api_configs_path = REPO_ROOT / "configs" / "vision" / "api_configs.json"
    settings.vision_prompts_path = REPO_ROOT / "configs" / "vision" / "prompts.json"
    settings.summary_providers_path = REPO_ROOT / "configs" / "summary" / "providers.json"
    settings.summary_prompts_path = REPO_ROOT / "configs" / "summary" / "prompts.json"
    settings.siliconflow_api_key = None

    options = build_runtime_options(settings, {"source": "https://example.com/video"})
    providers = build_summary_provider_configs(options)
    assert providers and providers[0].provider_id == "cnki"
    assert providers[0].model == "deepseek"
    assert providers[0].base_url == CNKI_BASE
    assert providers[0].protocol == ANTHROPIC_MESSAGES_PROTOCOL
    assert providers[0].reasoning == "high"
    assert providers[0].api_key == FAKE_DSH_KEY

    vision = build_vision_request_config(options)
    assert vision.api_config_id == "cnki-deepseek"
    assert vision.model == "deepseek"
    assert vision.api_base == CNKI_BASE
    assert vision.protocol == ANTHROPIC_MESSAGES_PROTOCOL
    assert vision.reasoning == "off"
    assert vision.api_key == FAKE_DSH_KEY


def test_web_ui_default_values_and_job_values_use_cnki_anthropic_provider(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _write_fake_dsh(tmp_path, {"CNKI_API_KEY": FAKE_DSH_KEY})
    settings = load_settings()
    settings.data_dir = tmp_path / "data"
    settings.vision_api_configs_path = REPO_ROOT / "configs" / "vision" / "api_configs.json"
    settings.vision_prompts_path = REPO_ROOT / "configs" / "vision" / "prompts.json"
    settings.summary_providers_path = REPO_ROOT / "configs" / "summary" / "providers.json"
    settings.summary_prompts_path = REPO_ROOT / "configs" / "summary" / "prompts.json"
    settings.siliconflow_api_key = None

    from app import web as web_module

    defaults = web_module._default_summary_openai_values(settings)
    assert defaults["summary_provider_id"] == "cnki"
    assert defaults["summary_provider_name"] == "CNKI"
    assert defaults["summary_api_base"] == CNKI_BASE
    assert defaults["summary_model"] == "deepseek"
    assert not defaults.get("summary_api_key")

    options_payload = web_module._options_payload(settings)
    assert options_payload["vision_api_configs"]["selected_id"] == "cnki-deepseek"
    assert options_payload["summary_providers"]["selected_id"] == "cnki"
    for item in options_payload["summary_providers"]["items"]:
        assert "api_key" not in item, "Web UI provider payload must never expose API keys"

    form = {"summary_provider_id": "cnki"}
    job_values = web_module._job_summary_openai_values(form, {}, settings)
    assert job_values["summary_provider_id"] == "cnki"
    assert job_values["summary_provider_name"] == "CNKI"
    assert job_values["summary_api_base"] == CNKI_BASE
    assert job_values["summary_model"] == "deepseek"
    assert not job_values.get("summary_api_key")

    runtime = build_runtime_options(
        settings,
        {
            **job_values,
            "source": "https://example.com/video",
            "vision_api_config_id": options_payload["vision_api_configs"]["selected_id"],
        },
    )
    providers = build_summary_provider_configs(runtime)
    assert providers and providers[0].provider_id == "cnki"
    assert providers[0].protocol == ANTHROPIC_MESSAGES_PROTOCOL
    assert providers[0].reasoning == "high"
    assert providers[0].api_key == FAKE_DSH_KEY

    vision = build_vision_request_config(runtime)
    assert vision.api_config_id == "cnki-deepseek"
    assert vision.protocol == ANTHROPIC_MESSAGES_PROTOCOL
    assert vision.reasoning == "off"
    assert vision.api_key == FAKE_DSH_KEY


def test_agent_doctor_reports_cnki_secret_presence_and_configured_provider_without_secret(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _write_fake_dsh(tmp_path, {"CNKI_API_KEY": FAKE_DSH_KEY})
    from app.agent.service import AgentService

    service = AgentService(None, data_dir=tmp_path / "data", db_path=tmp_path / "data" / "agent.db", max_workers=1)
    payload = service.doctor()
    text = json.dumps(payload, ensure_ascii=False)
    assert FAKE_DSH_KEY not in text
    assert set(payload["secrets_present"]) == {
        "SILICONFLOW_API_KEY",
        "DASHSCOPE_API_KEY",
        "VIVID_VISION_API_KEY",
        "VIVID_BILI_COOKIE",
        "BILI_SESSDATA",
    }
    assert "cnki" in payload["backends"]["summary"]["provider_ids"]
    assert payload["backends"]["summary"]["providers_configured"] is True
    monkeypatch.setenv("CNKI_API_KEY", FAKE_ENV_KEY)
    env_payload = service.doctor()
    assert FAKE_ENV_KEY not in json.dumps(env_payload, ensure_ascii=False)


# --------------------------------------------------------------------------- t23: OCR valid empty responses
def _empty_skeleton_lines() -> list[str]:
    lines: list[str] = []
    lines += _sse("message_start", {"type": "message_start", "message": {"id": "msg_empty", "type": "message", "role": "assistant", "content": [], "stop_reason": None}})
    lines += _sse("message_delta", {"type": "message_delta", "delta": {"stop_reason": "end_turn", "stop_sequence": None}, "usage": {"output_tokens": 0}})
    lines += _sse("message_stop", {"type": "message_stop"})
    return lines


class _JSONOnlyResponse:
    """Response object exposing only .json() (no iter_lines), like simple test doubles."""

    def __init__(self, payload: Any, status_code: int = 200) -> None:
        self._payload = payload
        self.status_code = status_code
        self.closed = False

    def raise_for_status(self) -> None:
        if self.status_code >= 400:
            raise requests.HTTPError(f"{self.status_code} Error", response=self)

    def json(self) -> Any:
        return self._payload

    def close(self) -> None:
        self.closed = True


def test_anthropic_text_allow_empty_flag_is_opt_in_and_keeps_errors() -> None:
    empty_payload = {"type": "message", "role": "assistant", "content": []}
    thinking_payload = {"type": "message", "content": [{"type": "thinking", "thinking": "hidden"}]}
    blank_payload = {"type": "message", "content": [{"type": "text", "text": "   "}]}

    # default (summary/calibration path): empty is still an error
    for payload in (empty_payload, thinking_payload, blank_payload):
        with pytest.raises(ValueError) as exc_info:
            extract_anthropic_text(payload)
        assert "empty response" in str(exc_info.value)
        assert extract_anthropic_text(payload, allow_empty=True) == ""
    with pytest.raises(ValueError) as stream_default:
        anthropic_stream_text(lambda decode_unicode=True: iter(_anthropic_sse_lines(text_parts=[])))
    assert "empty" in str(stream_default.value)
    assert anthropic_stream_text(lambda decode_unicode=True: iter(_anthropic_sse_lines(text_parts=[])), allow_empty=True) == ""

    # allow_empty never masks malformed payloads or error objects
    with pytest.raises(ValueError) as no_content:
        extract_anthropic_text({"type": "message", "role": "assistant"}, allow_empty=True)
    assert "no content blocks" in str(no_content.value)
    with pytest.raises(AnthropicResponseError) as api_error:
        extract_anthropic_text({"type": "error", "error": {"message": "boom"}}, allow_empty=True)
    assert "API error: boom" in str(api_error.value)
    with pytest.raises(AnthropicResponseError) as stream_error:
        anthropic_stream_text(lambda decode_unicode=True: iter(_sse("error", {"type": "error", "error": {"message": "overloaded"}})), allow_empty=True)
    assert "overloaded" in str(stream_error.value)
    for bad_line in ('data: {"type": "content_block_delta", broken', "data: [1, 2]", "data: {}", "<html>not json</html>"):
        with pytest.raises(ValueError):
            anthropic_stream_text(lambda decode_unicode=True, line=bad_line: iter([line]), allow_empty=True)

    # post_anthropic_message defaults to strict text; allow_empty=True is OCR-only opt-in
    strict_session = _FakeSession(response=_FakeResponse(lines=_anthropic_sse_lines(text_parts=[])))
    with pytest.raises(ValueError) as strict_error:
        post_anthropic_message(
            base_url=CNKI_BASE,
            api_key="fake-key",
            model="deepseek",
            messages=[{"role": "user", "content": "hi"}],
            reasoning="off",
            session=strict_session,
        )
    assert "empty" in str(strict_error.value)
    lenient_session = _FakeSession(response=_FakeResponse(payload=empty_payload))
    assert (
        post_anthropic_message(
            base_url=CNKI_BASE,
            api_key="fake-key",
            model="deepseek",
            messages=[{"role": "user", "content": "hi"}],
            reasoning="off",
            session=lenient_session,
            allow_empty=True,
        )
        == ""
    )


@pytest.mark.parametrize(
    "make_response",
    [
        lambda: _FakeResponse(lines=_empty_skeleton_lines()),
        lambda: _FakeResponse(lines=_anthropic_sse_lines(text_parts=[])),
        lambda: _FakeResponse(lines=_anthropic_sse_lines(text_parts=["", "   "])),
        lambda: _FakeResponse(lines=_anthropic_sse_lines(text_parts=["   "])),
        lambda: _FakeResponse(lines=[]),
        lambda: _FakeResponse(payload={"id": "msg_1", "type": "message", "role": "assistant", "content": [], "stop_reason": "end_turn"}),
        lambda: _FakeResponse(
            payload={
                "type": "message",
                "role": "assistant",
                "content": [
                    {"type": "thinking", "thinking": "THINKING_MUST_NOT_LEAK"},
                    {"type": "redacted_thinking", "data": "REDACTED_MUST_NOT_LEAK"},
                ],
            }
        ),
        lambda: _FakeResponse(payload={"type": "message", "content": [{"type": "text", "text": "   "}]}),
        lambda: _JSONOnlyResponse({"type": "message", "role": "assistant", "content": []}),
        lambda: _JSONOnlyResponse({"type": "message", "content": [{"type": "thinking", "thinking": "hidden"}]}),
    ],
    ids=[
        "sse_skeleton_only",
        "sse_thinking_and_redacted_only",
        "sse_empty_text_deltas",
        "sse_whitespace_text_delta",
        "sse_empty_body_200",
        "json_empty_content",
        "json_thinking_and_redacted_only",
        "json_blank_text",
        "json_only_empty_content",
        "json_only_thinking_only",
    ],
)
def test_anthropic_ocr_valid_empty_responses_return_empty_string(
    monkeypatch: pytest.MonkeyPatch, make_response: Any
) -> None:
    response = make_response()
    session = _FakeSession(response=response)
    engine = AnthropicOCREngine(
        endpoint=CNKI_BASE,
        api_key="fake-ocr-empty-key",
        model="deepseek",
        prompt="只返回画面中的可读字幕文本。",
        timeout=7,
        reasoning="off",
    )
    engine.session = session
    monkeypatch.setattr(engine, "_encode_image", lambda image_bgr: "QUJD")

    text = engine.recognize(object())

    assert text == ""
    assert len(session.calls) == 1, "a valid empty response must not be retried inside the engine"
    assert session.calls[0]["url"] == f"{CNKI_BASE}/v1/messages"
    assert session.calls[0]["json"]["thinking"] == {"type": "disabled"}
    assert session.calls[0]["headers"]["x-api-key"] == "fake-ocr-empty-key"
    assert response.closed is True
    assert "THINKING" not in text and "REDACTED" not in text


@pytest.mark.parametrize(
    "make_response,expected_fragment",
    [
        (lambda: _FakeResponse(lines=['data: {"type": "content_block_delta", broken']), "invalid stream chunk"),
        (lambda: _FakeResponse(lines=["data: [1, 2, 3]"]), "invalid stream event"),
        (lambda: _FakeResponse(lines=['data: {"delta": {"type": "text_delta", "text": "x"}}']), "invalid stream event"),
        (
            lambda: _FakeResponse(
                lines=_sse("error", {"type": "error", "error": {"type": "overloaded_error", "message": "Overloaded during OCR"}})
            ),
            "stream error: Overloaded during OCR",
        ),
        (lambda: _FakeResponse(lines=["<html>gateway error</html>"]), "non-JSON response"),
        (lambda: _FakeResponse(payload={"type": "message", "role": "assistant"}), "no content blocks"),
        (lambda: _FakeResponse(payload=["not", "an", "object"]), "unexpected response shape"),
        (
            lambda: _FakeResponse(payload={"type": "error", "error": {"type": "invalid_request_error", "message": "bad image"}}),
            "API error: bad image",
        ),
        (lambda: _JSONOnlyResponse(["not", "an", "object"]), "unexpected response shape"),
    ],
    ids=[
        "sse_invalid_json",
        "sse_non_object_event",
        "sse_event_missing_type",
        "sse_error_event",
        "non_json_raw_body",
        "json_missing_content",
        "json_non_object_payload",
        "json_api_error_payload",
        "json_only_non_object_payload",
    ],
)
def test_anthropic_ocr_malformed_protocol_responses_remain_retryable_errors(
    monkeypatch: pytest.MonkeyPatch, make_response: Any, expected_fragment: str
) -> None:
    response = make_response()
    session = _FakeSession(response=response)
    engine = AnthropicOCREngine(endpoint=CNKI_BASE, api_key="fake-ocr-secret", model="deepseek", prompt="p", timeout=7)
    engine.session = session
    monkeypatch.setattr(engine, "_encode_image", lambda image_bgr: "QUJD")

    with pytest.raises(VisionRecognitionError) as exc_info:
        engine.recognize(object())

    error = exc_info.value
    assert error.retryable is True
    assert "Anthropic OCR returned" in str(error)
    assert expected_fragment in str(error)
    assert "fake-ocr-secret" not in str(error)
    assert len(session.calls) == 1
    assert response.closed is True


class _FrameCapture:
    def __init__(self, frames: list[Any]) -> None:
        self.frames = list(frames)
        self.index = 0
        self.released = False

    def isOpened(self) -> bool:
        return True

    def get(self, prop: int) -> float:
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

    def release(self) -> None:
        self.released = True


class _SequenceSession:
    def __init__(self, responses: list[Any]) -> None:
        self.responses = list(responses)
        self.calls: list[dict[str, Any]] = []

    def post(self, url: str, **kwargs: Any) -> Any:
        self.calls.append({"url": url, **kwargs})
        item = self.responses[min(len(self.calls) - 1, len(self.responses) - 1)]
        if isinstance(item, BaseException):
            raise item
        return item


def _anthropic_ocr_config() -> VisionRequestConfig:
    return VisionRequestConfig(
        api_config_id="cnki-deepseek",
        api_base=CNKI_BASE,
        api_path="/v1/messages",
        api_key="fake-ocr-key",
        api_key_env="CNKI_API_KEY",
        model="deepseek",
        timeout=90,
        prompt="只返回画面中的可读字幕文本。",
        system_prompt="",
        protocol="anthropic_messages",
        reasoning="off",
        sample_ms=100,
        min_duration_ms=100,
    )


def test_internal_ocr_blank_first_frame_does_not_abort_and_later_subtitle_is_produced(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    frames = [
        np.full((180, 320, 3), 10, dtype=np.uint8),
        np.full((180, 320, 3), 120, dtype=np.uint8),
    ]
    capture = _FrameCapture(frames)
    monkeypatch.setattr(cv2, "VideoCapture", lambda _path: capture)
    first = _FakeResponse(lines=_anthropic_sse_lines(text_parts=[]))  # valid empty: no subtitle on 0ms frame
    second = _FakeResponse(lines=_anthropic_sse_lines(text_parts=["第一句", "对白。"]))
    session = _SequenceSession([first, second])
    monkeypatch.setattr(vision_engine.requests, "Session", lambda: session)
    monkeypatch.setattr(AnthropicOCREngine, "_encode_image", lambda self, image_bgr: "QUJD")

    result = InternalVisionEngine().extract_text(
        tmp_path / "clip.mp4", tmp_path / "work", 30, _anthropic_ocr_config(), retry_backoff_seconds=0.0
    )

    assert len(session.calls) == 2, "one request per blank/text frame; no retry for the valid empty frame"
    assert all(call["url"] == f"{CNKI_BASE}/v1/messages" for call in session.calls)
    for call in session.calls:
        assert call["json"]["thinking"] == {"type": "disabled"}
        content = call["json"]["messages"][0]["content"]
        assert any(block.get("type") == "image" for block in content)
    assert result.transcript == "第一句对白。"
    assert [entry.text for entry in result.entries] == ["第一句对白。"]
    assert result.entries[0].start == 100 and result.entries[0].end == 200
    assert result.stats["ocr_calls"] == 2
    assert result.stats["recognize_failures"] == 0
    assert result.stats["recognize_retries"] == 0
    assert result.stats["empty_results"] == 1
    assert result.stats["entries"] == 1
    assert "fake-ocr-key" not in repr(result.stats)
    assert first.closed is True and second.closed is True
    assert capture.released is True


def test_internal_ocr_retries_anthropic_malformed_response_then_succeeds(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    capture = _FrameCapture([np.full((180, 320, 3), 40, dtype=np.uint8)])
    monkeypatch.setattr(cv2, "VideoCapture", lambda _path: capture)
    bad = _FakeResponse(lines=['data: {"type": "content_block_delta", broken'])
    good = _FakeResponse(lines=_anthropic_sse_lines(text_parts=["补回对白。"]))
    session = _SequenceSession([bad, good])
    monkeypatch.setattr(vision_engine.requests, "Session", lambda: session)
    monkeypatch.setattr(AnthropicOCREngine, "_encode_image", lambda self, image_bgr: "QUJD")

    result = InternalVisionEngine().extract_text(
        tmp_path / "clip.mp4", tmp_path / "work", 30, _anthropic_ocr_config(), retry_backoff_seconds=0.0
    )

    assert len(session.calls) == 2
    assert result.transcript == "补回对白。"
    assert [entry.text for entry in result.entries] == ["补回对白。"]
    assert result.stats["ocr_calls"] == 2
    assert result.stats["recognize_failures"] == 1
    assert result.stats["recognize_retries"] == 1
    assert result.stats["empty_results"] == 0
    assert bad.closed is True and good.closed is True


def test_llm_adapter_anthropic_valid_empty_response_still_fails_and_degrades(monkeypatch: pytest.MonkeyPatch) -> None:
    calls: list[dict[str, Any]] = []

    def fake_post(url: str, **kwargs: Any) -> Any:
        calls.append({"url": url, **kwargs})
        return _FakeResponse(lines=_anthropic_sse_lines(text_parts=[]))

    monkeypatch.setattr(requests, "post", fake_post)
    provider = SummaryProviderConfig(
        provider_id="cnki",
        provider_name="CNKI",
        base_url=CNKI_BASE,
        model="deepseek",
        api_key="fake-cnki-key",
        protocol="anthropic_messages",
        reasoning="high",
        api_key_env="CNKI_API_KEY",
    )
    events: list[tuple[str, str, Any]] = []
    adapter = LlmAdapter(
        providers=[provider],
        llm_max_chars=8000,
        summary_system_prompt="sys",
        summary_user_prompt="user:\n{transcript}",
        event_callback=lambda stage, message, data=None: events.append((stage, message, data)),
    )
    result = adapter.summarize("这是一段逐字稿。")
    assert result.provider == "rule-based fallback"
    assert result.degradation.provider_fallback is True
    assert result.degradation.degraded is True
    assert [reason.code for reason in result.degradation.reasons] == ["summary_provider_failed"]
    failed = [event for event in events if event[0] == "summary_provider_failed"]
    assert failed and failed[0][2]["provider_id"] == "cnki"
    assert failed[0][2]["error_type"] == "empty_response"
    assert "empty" in failed[0][2]["message"]
    assert "THINKING_MUST_NOT_LEAK" not in str(result.to_payload())
    assert len(calls) == 1 and calls[0]["json"]["thinking"] == {"type": "enabled", "budget_tokens": 16384}

    calibration = adapter.request_text_detailed(
        system_prompt="calibration-system",
        user_prompt_template="calib:\n{transcript}",
        transcript="短逐字稿",
        language="zh",
    )
    assert calibration.provider is None
    assert calibration.text == ""
    assert calibration.failures and calibration.failures[0]["error_type"] == "empty_response"
    assert len(calls) == 2
