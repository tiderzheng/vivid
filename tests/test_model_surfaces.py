from __future__ import annotations

import copy
import json
import sys
from pathlib import Path
from typing import Any

import pytest

from app.adapters.drivers import ProviderFailure
from app.adapters.gateway import ChatResponse
from app.agent import service as agent_service_module
from app.agent.errors import AgentError
from app.agent.service import (
    MODEL_REASONING_LEVELS,
    AgentService,
    models_doctor_summary,
    models_test_payload,
    validate_request,
)
from app.agent_cli import _request_from_args, build_parser as build_agent_parser
from app.config import Settings
from app.mcp_server import TOOL_SCHEMAS, TOOLS, McpServer, validate_arguments

SCHEMA = "vivid-model-config/2"


def make_settings(tmp_path: Path) -> Settings:
    settings = Settings(
        repo_root=tmp_path,
        tools_root=tmp_path,
        data_dir=tmp_path / "data",
        ffmpeg_bin="ffmpeg",
        whisper_root=None,
        ears4_api="http://127.0.0.1:7860",
        eyes_api="http://127.0.0.1:9531",
        default_format="both",
        default_model="large-v3-turbo",
        language="zh",
        transcription_preset_id=None,
        acquisition_mode="auto",
        transcription_backend="internal",
        transcription_device=None,
        transcription_task=None,
        transcription_extract_audio=True,
        transcription_output_dir=None,
        transcribe_timeout=1800,
        ocr_timeout=600,
        llm_max_chars=8000,
        siliconflow_base_url="https://api.siliconflow.cn/v1/chat/completions",
        dashscope_base_url="https://dashscope.aliyuncs.com/compatible-mode/v1/chat/completions",
        siliconflow_model=None,
        dashscope_model="model-b",
        siliconflow_api_key=None,
        dashscope_api_key=None,
        bili_script=tmp_path / "bili.py",
        douyin_script=tmp_path / "douyin.js",
        vision_api_config_id="cfg-1",
        vision_backend="internal",
        vision_api_base=None,
        vision_api_path=None,
        vision_api_key=None,
        vision_model=None,
        vision_timeout=60,
        vision_prompt_id="default",
        vision_prompt=None,
        vision_system_prompt=None,
        vision_sample_ms=1000,
        vision_min_duration_ms=1200,
        vision_api_configs_path=tmp_path / "configs" / "vision" / "api_configs.json",
        vision_prompts_path=tmp_path / "configs" / "vision" / "prompts.json",
        transcription_presets_path=tmp_path / "configs" / "transcription" / "presets.json",
        summary_providers_path=tmp_path / "configs" / "summary" / "providers.json",
        summary_prompts_path=tmp_path / "configs" / "summary" / "prompts.json",
        summary_prompt_id=None,
    )
    settings.data_dir.mkdir(parents=True, exist_ok=True)
    return settings


def base_catalog() -> dict[str, Any]:
    return {
        "schema": SCHEMA,
        "revision": 3,
        "defaults": {},
        "selected": {
            "summary": {"model": "alpha/deepseek", "reasoning": "high"},
            "calibration": None,
            "vision": {"model": "alpha/deepseek", "reasoning": "off"},
        },
        "providers": [
            {
                "id": "alpha",
                "name": "Alpha",
                "api": "anthropic_messages",
                "base_url": "https://alpha.example.test",
                "api_key_env": "ALPHA_API_KEY",
                "models": [
                    {
                        "id": "deepseek",
                        "context_window": 64000,
                        "max_output_tokens": 4096,
                        "input_modalities": ["text", "image"],
                        "reasoning": {
                            "default": "off",
                            "levels": {
                                "off": {"wire": {"thinking": {"type": "disabled"}}},
                                "high": {"wire": {"thinking": {"type": "enabled", "budget_tokens": 2048}}, "budget_tokens": 2048},
                            },
                        },
                    },
                    {
                        "id": "textonly",
                        "context_window": 32000,
                        "max_output_tokens": 2048,
                        "input_modalities": ["text"],
                        "reasoning": {"default": "off", "levels": {"off": {"wire": {"thinking": {"type": "disabled"}}}}},
                    },
                ],
            },
            {
                "id": "beta",
                "name": "Beta",
                "api": "openai_chat",
                "base_url": "https://beta.example.test/v1",
                "api_key_env": "BETA_API_KEY",
                "credential_sources": ["env", "secret_store"],
                "compat": {"supports_reasoning_effort": True},
                "models": [
                    {
                        "id": "fast",
                        "context_window": 32000,
                        "max_output_tokens": 2048,
                        "input_modalities": ["text", "image"],
                        "reasoning": {
                            "default": "off",
                            "levels": {"low": {"wire": {"reasoning_effort": "low"}}, "high": {"wire": {"reasoning_effort": "high"}}},
                        },
                    },
                    {"id": "plain"},
                ],
            },
        ],
    }


@pytest.fixture(autouse=True)
def _isolate_env(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    for name in ("ALPHA_API_KEY", "BETA_API_KEY", "CNKI_API_KEY", "SILICONFLOW_API_KEY", "DASHSCOPE_API_KEY", "OCR_API_KEY", "VIVID_LLM_MAX_CHARS", "VIVID_MODELS_CONFIG_FILE"):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setenv("DSH_HOME", str(tmp_path / "empty-dsh-home"))


@pytest.fixture
def env(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    settings = make_settings(tmp_path)
    catalog_path = tmp_path / "configs" / "models" / "catalog.json"
    catalog_path.parent.mkdir(parents=True, exist_ok=True)
    catalog_path.write_text(json.dumps(base_catalog(), ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    settings.models_config_path = catalog_path
    service = AgentService(settings, data_dir=tmp_path / "data", db_path=tmp_path / "data" / "agent.db")
    yield service, settings, catalog_path
    service.close()


def _cli_env(tmp_path: Path, catalog_path: Path) -> dict[str, str]:
    import os

    env = dict(os.environ)
    for name in ("ALPHA_API_KEY", "BETA_API_KEY", "CNKI_API_KEY", "SILICONFLOW_API_KEY", "DASHSCOPE_API_KEY", "OCR_API_KEY", "VIVID_AGENT_RUNNER", "VIVID_AGENT_DB"):
        env.pop(name, None)
    env["DSH_HOME"] = str(tmp_path / "empty-dsh-home")
    env["VIVID_DATA_DIR"] = str(tmp_path / "cli-data")
    env["VIVID_MODELS_CONFIG_FILE"] = str(catalog_path)
    env["PYTHONIOENCODING"] = "utf-8"
    env["PYTHONUTF8"] = "1"
    return env


def _run_agent_cli(args: list[str], env: dict[str, str]):
    import subprocess

    return subprocess.run(
        [sys.executable, "-m", "app.agent_cli", *args],
        cwd=str(Path(__file__).resolve().parents[1]),
        env=env,
        capture_output=True,
        text=True,
        encoding="utf-8",
        timeout=120,
    )


def _envelope(proc) -> dict[str, Any]:
    assert proc.stdout.strip(), proc.stderr[:800]
    return json.loads(proc.stdout)


class FakeGateway:
    def __init__(self, *, response: ChatResponse | None = None, exc: BaseException | None = None) -> None:
        self.calls: list[Any] = []
        self.response = response
        self.exc = exc

    def complete(self, request: Any) -> ChatResponse:
        self.calls.append(request)
        if self.exc is not None:
            raise self.exc
        assert self.response is not None
        return self.response


# --------------------------------------------------------------------------- CLI models
def test_cli_models_list_show_resolve_validate(tmp_path: Path, env) -> None:
    service, settings, catalog_path = env
    cli_env = _cli_env(tmp_path, catalog_path)

    listed = _run_agent_cli(["models", "list", "--provider", "beta"], cli_env)
    assert listed.returncode == 0, listed.stderr[:800]
    envelope = _envelope(listed)
    assert envelope["ok"] is True and envelope["command"] == "models.list"
    assert envelope["schema_version"] == "1"
    data = envelope["data"]
    assert data["ok"] is True and data["mode"] == "catalog" and data["revision"] == 3
    assert [p["id"] for p in data["providers"]] == ["beta"]
    assert data["validation"]["ok"] is True
    assert set(data["resolved"]) == {"summary", "calibration", "vision"}
    assert data["resolved"]["summary"]["model_ref"] == "alpha/deepseek"
    assert "sk-" not in listed.stdout

    by_role = _envelope(_run_agent_cli(["models", "list", "--role", "vision"], cli_env))
    assert [p["id"] for p in by_role["data"]["providers"]] == ["alpha"]

    shown = _run_agent_cli(["models", "show", "alpha/deepseek"], cli_env)
    assert shown.returncode == 0, shown.stderr[:800]
    show_data = _envelope(shown)["data"]
    assert show_data["model"]["model_ref"] == "alpha/deepseek" and show_data["model"]["profile"] == "declared"
    assert show_data["provider"]["id"] == "alpha"
    assert show_data["resolved_preview"]["model_ref"] == "alpha/deepseek"
    assert show_data["resolved_preview"]["budget"]["mode"] == "declared"
    unknown_show = _run_agent_cli(["models", "show", "alpha/nope"], cli_env)
    assert unknown_show.returncode == 3
    unknown_env = _envelope(unknown_show)
    assert unknown_env["ok"] is False and unknown_env["error"]["code"] == "unknown_model"
    bad_show = _run_agent_cli(["models", "show", "not-a-ref"], cli_env)
    assert bad_show.returncode == 2 and _envelope(bad_show)["error"]["code"] == "invalid_argument"

    resolved = _run_agent_cli(["models", "resolve", "--role", "summary", "--reasoning", "high", "--llm-max-chars", "0"], cli_env)
    assert resolved.returncode == 0, resolved.stderr[:800]
    res_env = _envelope(resolved)
    assert res_env["ok"] is True and res_env["command"] == "models.resolve"
    res_data = res_env["data"]
    assert res_data["resolved"] is True and res_data["model_ref"] == "alpha/deepseek"
    assert res_data["reasoning_level"] == "high" and res_data["reasoning"]["wire"] == {"thinking": {"type": "enabled", "budget_tokens": 2048}}
    assert res_data["budget"]["request_max_tokens"] == 6144 and res_data["budget"]["thinking_budget_tokens"] == 2048
    assert res_data["budget"]["llm_max_chars_setting"] == 0
    assert res_data["budget"]["effective_char_budget"] == res_data["budget"]["input_token_budget"]
    assert res_data["budget"]["map_note_cap_chars"] == 4096
    unsupported = _envelope(_run_agent_cli(["models", "resolve", "--role", "summary", "--reasoning", "low"], cli_env))
    assert unsupported["ok"] is True and unsupported["data"]["resolved"] is False
    assert unsupported["data"]["selection_errors"][0]["code"] == "reasoning_level_unsupported"

    validated = _run_agent_cli(["models", "validate", "--strict"], cli_env)
    assert validated.returncode == 0
    val_env = _envelope(validated)
    assert val_env["ok"] is True and val_env["command"] == "models.validate"
    assert val_env["data"]["validation"] == {"ok": True, "errors": [], "warnings": []}
    assert val_env["data"]["mode"] == "catalog" and val_env["data"]["revision"] == 3


def test_cli_models_validate_errors_exit_nonzero(tmp_path: Path, env) -> None:
    service, settings, catalog_path = env
    cli_env = _cli_env(tmp_path, catalog_path)
    broken = base_catalog()
    broken["providers"][0]["models"][0]["context_window"] = 10
    broken["future_field"] = True
    catalog_path.write_text(json.dumps(broken), encoding="utf-8")
    result = _run_agent_cli(["models", "validate"], cli_env)
    assert result.returncode == 4
    envelope = _envelope(result)
    assert envelope["ok"] is False and envelope["error"]["code"] == "model_config_invalid"
    validation = envelope["error"]["details"]["validation"]
    assert validation["ok"] is False
    assert any(i["code"] == "invalid_model_capabilities" for i in validation["errors"])
    strict = _run_agent_cli(["models", "validate", "--strict"], cli_env)
    assert strict.returncode == 4
    assert any(i["code"] == "unknown_field" for i in _envelope(strict)["error"]["details"]["validation"]["errors"])
    catalog_path.write_text("{broken", encoding="utf-8")
    parse = _run_agent_cli(["models", "validate"], cli_env)
    assert parse.returncode == 4
    assert any(i["code"] == "model_config_parse_error" for i in _envelope(parse)["error"]["details"]["validation"]["errors"])


def test_cli_models_select_clear_and_conflict(tmp_path: Path, env) -> None:
    service, settings, catalog_path = env
    cli_env = _cli_env(tmp_path, catalog_path)
    selected = _run_agent_cli(
        ["models", "select", "--role", "summary", "--model", "beta/fast", "--reasoning", "high", "--fallback", "alpha/deepseek:off", "--expected-revision", "3"],
        cli_env,
    )
    assert selected.returncode == 0, selected.stderr[:800]
    sel_env = _envelope(selected)
    assert sel_env["ok"] is True and sel_env["command"] == "models.select"
    data = sel_env["data"]
    assert data["revision"] == 4 and data["role"] == "summary"
    assert data["selected"]["model"] == "beta/fast" and data["selected"]["reasoning"] == "high"
    assert data["selected"]["fallbacks"] == [{"model": "alpha/deepseek", "reasoning": "off"}]
    assert data["resolved"]["model_ref"] == "beta/fast" and data["resolved"]["protocol"] == "openai_chat"
    assert data["resolved"]["reasoning"]["wire"] == {"reasoning_effort": "high"}
    assert data["resolved"]["budget"]["request_max_tokens"] == 2048
    on_disk = json.loads(catalog_path.read_text(encoding="utf-8"))
    assert on_disk["revision"] == 4 and on_disk["selected"]["summary"]["model"] == "beta/fast"

    stale = _run_agent_cli(["models", "select", "--role", "vision", "--model", "alpha/deepseek", "--expected-revision", "3"], cli_env)
    assert stale.returncode == 4
    stale_env = _envelope(stale)
    assert stale_env["ok"] is False and stale_env["error"]["code"] == "model_config_revision_conflict"
    assert stale_env["error"]["details"]["current_revision"] == 4

    invalid = _run_agent_cli(["models", "select", "--role", "vision", "--model", "alpha/textonly"], cli_env)
    assert invalid.returncode == 2
    invalid_env = _envelope(invalid)
    assert invalid_env["ok"] is False and invalid_env["error"]["code"] == "model_config_invalid"
    assert any(i["code"] == "capability_unsupported" for i in invalid_env["error"]["details"]["issues"])
    assert json.loads(catalog_path.read_text(encoding="utf-8"))["revision"] == 4

    cleared = _run_agent_cli(["models", "select", "--role", "summary", "--clear", "--expected-revision", "4"], cli_env)
    assert cleared.returncode == 0, cleared.stderr[:800]
    cleared_data = _envelope(cleared)["data"]
    assert cleared_data["selected"] is None and cleared_data["revision"] == 5
    missing = _run_agent_cli(["models", "select", "--role", "summary"], cli_env)
    assert missing.returncode == 2
    no_action = _run_agent_cli(["models"], cli_env)
    assert no_action.returncode == 2 and _envelope(no_action)["error"]["code"] == "usage_error"


# --------------------------------------------------------------------------- submit parameters / safety whitelist
def test_submit_request_accepts_model_fields_and_llm_max_chars_zero() -> None:
    parser = build_agent_parser()
    args = parser.parse_args(
        [
            "submit",
            "fake://ok",
            "--summary-model-ref",
            "beta/fast",
            "--calibration-model-ref",
            "alpha/deepseek",
            "--vision-model-ref",
            "alpha/deepseek",
            "--summary-reasoning",
            "high",
            "--calibration-reasoning",
            "off",
            "--vision-reasoning",
            "off",
            "--llm-max-chars",
            "0",
        ]
    )
    request = _request_from_args(args)
    assert request["summary_model_ref"] == "beta/fast"
    assert request["calibration_model_ref"] == "alpha/deepseek" and request["vision_model_ref"] == "alpha/deepseek"
    assert request["summary_reasoning"] == "high" and request["calibration_reasoning"] == "off" and request["vision_reasoning"] == "off"
    assert request["llm_max_chars"] == 0
    validated = validate_request(request)
    for key in ("summary_model_ref", "calibration_model_ref", "vision_model_ref", "summary_reasoning", "calibration_reasoning", "vision_reasoning", "llm_max_chars"):
        assert validated[key] == request[key]

    trimmed = validate_request({"source": "fake://ok", "summary_model_ref": "  beta/fast  ", "summary_reasoning": "max"})
    assert trimmed["summary_model_ref"] == "beta/fast" and trimmed["summary_reasoning"] == "max"

    legacy = validate_request({"source": "fake://ok", "llm_max_chars": 8000, "vision_reasoning": "high"})
    assert legacy == {"source": "fake://ok", "llm_max_chars": 8000, "vision_reasoning": "high"}

    for bad_ref in ("noslash", "Upper/model", "/model", "provider/", "a" * 65 + "/model"):
        with pytest.raises(AgentError) as exc_info:
            validate_request({"source": "fake://ok", "summary_model_ref": bad_ref})
        assert exc_info.value.code == "invalid_argument" and exc_info.value.exit_code == 2
    with pytest.raises(AgentError) as exc_info:
        validate_request({"source": "fake://ok", "summary_reasoning": "turbo"})
    assert exc_info.value.code == "invalid_argument"
    with pytest.raises(AgentError):
        validate_request({"source": "fake://ok", "llm_max_chars": -1})
    assert validate_request({"source": "fake://ok", "llm_max_chars": 0})["llm_max_chars"] == 0
    for secret_key in ("api_key", "summary_api_key", "vision_api_key", "models_config_path", "models_file", "summary_api_key_secret"):
        with pytest.raises(AgentError) as exc_info:
            validate_request({"source": "fake://ok", secret_key: "sk-nope"})
        assert exc_info.value.code == "invalid_argument"
        assert "sk-nope" not in json.dumps(exc_info.value.to_dict())
    assert MODEL_REASONING_LEVELS == ("off", "low", "medium", "high", "xhigh", "max")


def test_agent_service_submit_applies_model_overrides(env, tmp_path: Path) -> None:
    service, settings, catalog_path = env
    import app.agent.service as svc

    original_spawn = svc.spawn_worker
    svc.spawn_worker = lambda **kwargs: 0  # type: ignore[assignment]
    try:
        submitted = service.submit(
            {
                "source": "fake://ok",
                "summary_model_ref": "alpha/textonly",
                "summary_reasoning": "high",
                "llm_max_chars": 0,
                "calibration_model_ref": "beta/fast",
                "vision_reasoning": "off",
            }
        )
        job_id = submitted["job"]["job_id"]
        job = service.get_job(job_id)["job"]
        assert job_id
        import sqlite3

        with sqlite3.connect(service.db_path) as conn:
            row = conn.execute("select request_json from jobs where job_id = ?", (job_id,)).fetchone()
        request = json.loads(row[0])
        assert request["summary_model_ref"] == "alpha/textonly"
        assert request["summary_reasoning"] == "high"
        assert request["llm_max_chars"] == 0
        assert request["calibration_model_ref"] == "beta/fast"
    finally:
        svc.spawn_worker = original_spawn


# --------------------------------------------------------------------------- diagnostics through real gateway (injected fake)
def _chat_response(**overrides) -> ChatResponse:
    values = dict(text=" OK ", protocol="anthropic_messages", model_ref="alpha/deepseek", streamed=False, usage={"input_tokens": 5, "output_tokens": 1}, http_status=200, elapsed_ms=7)
    values.update(overrides)
    return ChatResponse(**values)


def test_models_test_through_gateway_summary_and_vision_request_shape(env, monkeypatch) -> None:
    service, settings, catalog_path = env
    monkeypatch.setenv("ALPHA_API_KEY", "sk-alpha-secret-for-diagnostics")
    gateway = FakeGateway(response=_chat_response())
    result = models_test_payload(settings, "summary", reasoning="high", gateway=gateway)
    assert result["ok"] is True
    assert result["purpose"] == "summary" and result["probe"] == "text"
    assert result["model_ref"] == "alpha/deepseek" and result["protocol"] == "anthropic_messages"
    assert result["reasoning"] == "high" and result["latency_ms"] == 7
    assert result["text_preview"] == "OK" and result["usage"] == {"input_tokens": 5, "output_tokens": 1}
    assert "sk-alpha" not in json.dumps(result)
    request = gateway.calls[0]
    assert request.purpose == "diagnostic"
    assert request.max_tokens == 6144
    assert request.timeout_seconds == 20.0
    assert len(request.messages) == 1 and request.messages[0].role == "user"
    assert request.messages[0].text == "Reply with OK only." and request.messages[0].images == []
    assert request.model.model_ref == "alpha/deepseek" and request.model.credential.configured is True
    assert request.model.credential.value == "sk-alpha-secret-for-diagnostics"

    vision_gateway = FakeGateway(response=_chat_response(text=" OK", model_ref="alpha/deepseek"))
    vision = models_test_payload(settings, "vision", timeout_seconds=7.5, gateway=vision_gateway)
    assert vision["ok"] is True and vision["probe"] == "image" and vision["purpose"] == "vision" and vision["role"] == "vision_ocr"
    assert vision["reasoning"] == "off"
    v_request = vision_gateway.calls[0]
    assert v_request.max_tokens == 2048
    assert v_request.timeout_seconds == 7.5
    assert len(v_request.messages[0].images) == 1
    image = v_request.messages[0].images[0]
    assert image.media_type == "image/png" and len(image.data_base64) > 20
    assert v_request.messages[0].text == "Reply with OK."


def test_models_test_explicit_model_override_and_explicit_key(env, monkeypatch) -> None:
    service, settings, catalog_path = env
    secret = "sk-ephemeral-diagnostic-only"
    gateway = FakeGateway(response=_chat_response(protocol="openai_chat", model_ref="beta/fast"))
    result = models_test_payload(settings, "summary", model_ref="beta/fast", reasoning="low", api_key=secret, gateway=gateway)
    assert result["ok"] is True
    assert result["model_ref"] == "beta/fast" and result["protocol"] == "openai_chat" and result["reasoning"] == "low"
    request = gateway.calls[0]
    assert request.model.model_ref == "beta/fast"
    assert request.model.credential.source == "explicit" and request.model.credential.value == secret
    assert request.max_tokens == 2048 and request.model.reasoning_wire == {"reasoning_effort": "low"}
    assert secret not in json.dumps(result)
    store_file = settings.repo_root / "configs" / "secrets" / "provider_keys.json"
    assert not store_file.exists()


def test_models_test_failure_modes_do_not_spawn_network(env, monkeypatch) -> None:
    service, settings, catalog_path = env
    gateway = FakeGateway(response=_chat_response())
    result = models_test_payload(settings, "summary", model_ref="beta/fast", reasoning="off", gateway=gateway)
    assert result["ok"] is False and result["error"]["code"] == "configuration_error"
    assert result["error"]["retryable"] is False
    assert "BETA_API_KEY" in result["error"]["message"]
    assert gateway.calls == []
    monkeypatch.setenv("ALPHA_API_KEY", "sk-alpha")
    result = models_test_payload(settings, "vision", model_ref="alpha/textonly", gateway=gateway)
    assert result["ok"] is False and result["error"]["code"] == "capability_unsupported"
    assert gateway.calls == []
    result = models_test_payload(settings, "summary", model_ref="alpha/deepseek", reasoning="low", gateway=gateway)
    assert result["ok"] is False and result["error"]["code"] == "reasoning_level_unsupported"
    assert gateway.calls == []
    catalog_path.unlink()
    result = models_test_payload(settings, "summary", gateway=gateway)
    assert result["ok"] is False and result["error"]["code"] == "no_model_selected"
    assert gateway.calls == []

    for kwargs in ({"purpose": "transcribe"}, {"purpose": "summary", "timeout_seconds": 0}, {"purpose": "summary", "timeout_seconds": 121}, {"purpose": "vision", "model_ref": "bad"}, {"purpose": "summary", "reasoning": "turbo"}):
        with pytest.raises(AgentError) as exc_info:
            models_test_payload(settings, kwargs.pop("purpose"), **kwargs)
        assert exc_info.value.code == "invalid_argument"


def test_models_test_provider_failure_is_sanitized_and_classified(env, monkeypatch) -> None:
    service, settings, catalog_path = env
    monkeypatch.setenv("ALPHA_API_KEY", "sk-alpha-provider-secret")
    failure = ProviderFailure(
        "HTTP 401 error: invalid api key sk-leaky-token Bearer abcdef",
        code="http_error",
        retryable=False,
        http_status=401,
        protocol="anthropic_messages",
        provider_id="alpha",
        model_ref="alpha/deepseek",
        secrets=("sk-alpha-provider-secret", "sk-leaky-token"),
    )
    gateway = FakeGateway(exc=failure)
    result = models_test_payload(settings, "summary", gateway=gateway)
    assert result["ok"] is False
    error = result["error"]
    assert error["code"] == "http_error" and error["retryable"] is False and error["http_status"] == 401
    assert error["protocol"] == "anthropic_messages"
    assert "sk-leaky-token" not in error["message"] and "sk-alpha-provider-secret" not in error["message"]
    assert "***" in error["message"]
    assert result["model_ref"] == "alpha/deepseek" and result["protocol"] == "anthropic_messages"
    assert len(gateway.calls) == 1

    gateway = FakeGateway(exc=RuntimeError("boom sk-secret-xyz"))
    result = models_test_payload(settings, "summary", gateway=gateway)
    assert result["ok"] is False and result["error"]["code"] == "provider_error"
    assert "sk-secret-xyz" not in json.dumps(result)


def test_models_test_concurrency_lock_returns_diagnostic_busy(env) -> None:
    service, settings, catalog_path = env
    assert agent_service_module._DIAGNOSTIC_LOCK.acquire(blocking=False)
    try:
        result = models_test_payload(settings, "summary", gateway=FakeGateway(response=_chat_response()))
    finally:
        agent_service_module._DIAGNOSTIC_LOCK.release()
    assert result["ok"] is False and result["error"]["code"] == "diagnostic_busy"
    assert result["error"]["retryable"] is True
    assert agent_service_module._DIAGNOSTIC_LOCK.acquire(blocking=False)
    agent_service_module._DIAGNOSTIC_LOCK.release()


# --------------------------------------------------------------------------- MCP model tools
def test_mcp_tool_definitions_schemas_and_annotations() -> None:
    by_name = {tool["name"]: tool for tool in TOOLS}
    assert len(TOOLS) == 17
    listed = by_name["vivid_models_list"]
    assert listed["inputSchema"]["required"] == []
    assert set(listed["inputSchema"]["properties"]) == {"provider", "role"}
    assert listed["inputSchema"]["properties"]["role"]["enum"] == ["summary", "calibration", "vision"]
    assert listed["annotations"]["readOnlyHint"] is True and listed["annotations"]["openWorldHint"] is False
    resolve = by_name["vivid_models_resolve"]
    assert resolve["inputSchema"]["required"] == ["role"]
    assert resolve["inputSchema"]["properties"]["llm_max_chars"] == {"type": "integer", "minimum": 0}
    assert resolve["inputSchema"]["properties"]["reasoning"]["enum"] == ["off", "low", "medium", "high", "xhigh", "max"]
    assert resolve["annotations"]["readOnlyHint"] is True and resolve["annotations"]["openWorldHint"] is False
    test_tool = by_name["vivid_models_test"]
    assert test_tool["inputSchema"]["required"] == ["role"]
    assert test_tool["inputSchema"]["properties"]["role"]["enum"] == ["summary", "vision"]
    assert test_tool["inputSchema"]["properties"]["timeout_seconds"] == {"type": "number", "minimum": 1, "maximum": 120}
    assert test_tool["annotations"]["readOnlyHint"] is False and test_tool["annotations"]["destructiveHint"] is False
    assert test_tool["annotations"]["idempotentHint"] is True and test_tool["annotations"]["openWorldHint"] is True
    submit = by_name["vivid_submit"]["inputSchema"]["properties"]
    assert submit["llm_max_chars"] == {"type": "integer", "minimum": 0}
    for key in ("summary_model_ref", "calibration_model_ref", "vision_model_ref"):
        assert submit[key]["type"] == "string" and submit[key]["maxLength"] == 200
        assert submit[key]["pattern"] == "^[a-z0-9][a-z0-9_-]{0,63}/.+$"
    for key in ("summary_reasoning", "calibration_reasoning", "vision_reasoning"):
        assert submit[key]["enum"] == ["off", "low", "medium", "high", "xhigh", "max"]


def test_mcp_models_tools_roundtrip_within_schema_and_service(env, monkeypatch) -> None:
    service, settings, catalog_path = env
    server = McpServer(service)

    def call(name: str, arguments: dict[str, Any]):
        response = server.handle({"jsonrpc": "2.0", "id": 1, "method": "tools/call", "params": {"name": name, "arguments": arguments}})
        assert "result" in response, response
        result = response["result"]
        assert result["isError"] is False
        envelope = result["structuredContent"]
        assert envelope["ok"] is True and envelope["command"] == f"mcp.{name}"
        assert json.loads(result["content"][0]["text"]) == envelope
        return envelope["data"]

    listed = call("vivid_models_list", {"provider": "beta"})
    assert [p["id"] for p in listed["providers"]] == ["beta"]
    assert listed["mode"] == "catalog" and listed["revision"] == 3
    assert set(listed["resolved"]) == {"summary", "calibration", "vision"}
    listed_role = call("vivid_models_list", {"role": "vision"})
    assert [p["id"] for p in listed_role["providers"]] == ["alpha"]

    resolved = call("vivid_models_resolve", {"role": "summary", "reasoning": "high", "llm_max_chars": 0})
    assert resolved["resolved"] is True and resolved["model_ref"] == "alpha/deepseek"
    assert resolved["reasoning_level"] == "high" and resolved["reasoning"]["wire"] == {"thinking": {"type": "enabled", "budget_tokens": 2048}}
    assert resolved["budget"]["request_max_tokens"] == 6144
    assert resolved["budget"]["effective_char_budget"] == resolved["budget"]["input_token_budget"]
    assert "sk-" not in json.dumps(resolved)
    vision_resolved = call("vivid_models_resolve", {"role": "vision"})
    assert vision_resolved["role"] == "vision_ocr" and vision_resolved["reasoning_level"] == "off"
    assert vision_resolved["budget"]["visible_output_tokens"] == 2048
    calibration = call("vivid_models_resolve", {"role": "calibration"})
    assert calibration["model_ref"] == "alpha/deepseek"

    captured: dict[str, Any] = {}
    real_test = agent_service_module.models_test_payload

    def fake_test(settings_arg, purpose, **kwargs):
        captured.clear()
        captured.update({"purpose": purpose, **kwargs})
        return {"ok": True, "purpose": purpose, "model_ref": "alpha/deepseek", "protocol": "anthropic_messages", "reasoning": kwargs.get("reasoning") or "high", "latency_ms": 3, "text_preview": "OK", "usage": None, "probe": "text" if purpose == "summary" else "image"}

    monkeypatch.setattr(agent_service_module, "models_test_payload", fake_test)
    tested = call("vivid_models_test", {"role": "summary", "reasoning": "high", "timeout_seconds": 9})
    assert tested["ok"] is True and tested["text_preview"] == "OK"
    assert captured["purpose"] == "summary" and captured["reasoning"] == "high" and captured["timeout_seconds"] == 9
    assert captured["model_ref"] is None
    tested_vision = call("vivid_models_test", {"role": "vision", "model_ref": "alpha/deepseek"})
    assert tested_vision["probe"] == "image" and captured["model_ref"] == "alpha/deepseek" and captured["purpose"] == "vision"
    monkeypatch.setattr(agent_service_module, "models_test_payload", real_test)


def test_mcp_argument_schema_rejects_invalid_and_secret_fields(env) -> None:
    service, settings, catalog_path = env
    server = McpServer(service)

    def rpc(arguments):
        return server.handle({"jsonrpc": "2.0", "id": 7, "method": "tools/call", "params": {"name": "vivid_models_resolve", "arguments": arguments}})

    assert "result" in rpc({"role": "summary"})
    for bad in ({"role": "translator"}, {"role": "summary", "reasoning": "turbo"}, {"role": "summary", "llm_max_chars": -1}, {"role": "summary", "llm_max_chars": True}, {"role": "summary", "api_key": "sk-x"}, {"role": "summary", "llm_max_chars": 1.5}, {}):
        response = rpc(bad)
        assert response["error"]["code"] == -32602, bad
        assert response["error"]["data"]["code"] == "invalid_argument"
        assert "sk-x" not in json.dumps(response)
    test_rpc = server.handle({"jsonrpc": "2.0", "id": 8, "method": "tools/call", "params": {"name": "vivid_models_test", "arguments": {"role": "calibration"}}})
    assert test_rpc["error"]["code"] == -32602
    timeout_rpc = server.handle({"jsonrpc": "2.0", "id": 9, "method": "tools/call", "params": {"name": "vivid_models_test", "arguments": {"role": "summary", "timeout_seconds": 0}}})
    assert timeout_rpc["error"]["code"] == -32602
    assert validate_arguments(TOOL_SCHEMAS["vivid_submit"], {"source": "x", "api_key": "sk-nope"})
    assert validate_arguments(TOOL_SCHEMAS["vivid_submit"], {"source": "x", "summary_model_ref": "alpha/deepseek", "llm_max_chars": 0}) == []
    assert validate_arguments(TOOL_SCHEMAS["vivid_submit"], {"source": "x", "llm_max_chars": -1})


# --------------------------------------------------------------------------- doctor summary
def test_doctor_has_secret_free_models_summary_and_keeps_secrets_present(env, monkeypatch) -> None:
    service, settings, catalog_path = env
    monkeypatch.setenv("ALPHA_API_KEY", "sk-doctor-secret-must-not-leak")
    payload = service.doctor(include_queue=False)
    assert payload["backends"]["models"] is not None
    models = payload["backends"]["models"]
    assert set(models) == {"catalog", "selected", "resolved", "providers"}
    catalog = models["catalog"]
    assert catalog["exists"] is True and catalog["validation_ok"] is True
    assert catalog["revision"] == 3 and catalog["error_count"] == 0 and catalog["warning_count"] == 0
    assert catalog["path"].endswith("catalog.json")
    assert models["selected"] == {"summary": "alpha/deepseek@high", "calibration": "alpha/deepseek@high(inherited)", "vision": "alpha/deepseek@off"}
    summary = models["resolved"]["summary"]
    assert set(summary) >= {"mode", "protocol", "model_ref", "budget", "warnings"}
    assert summary["mode"] == "declared" and summary["protocol"] == "anthropic_messages"
    assert summary["model_ref"] == "alpha/deepseek" and summary["budget"]["request_max_tokens"] == 6144
    assert models["resolved"]["vision"]["budget"]["visible_output_tokens"] == 2048
    providers = {p["id"]: p for p in models["providers"]}
    assert providers["alpha"]["api"] == "anthropic_messages" and providers["alpha"]["models"] == ["deepseek", "textonly"]
    assert providers["alpha"]["credential"] == {"configured": True, "source": "env"}
    assert providers["beta"]["credential"] == {"configured": False, "source": None}
    assert "sk-doctor-secret-must-not-leak" not in json.dumps(payload)
    assert set(payload["secrets_present"]) == {"SILICONFLOW_API_KEY", "DASHSCOPE_API_KEY", "VIVID_VISION_API_KEY", "VIVID_BILI_COOKIE", "BILI_SESSDATA"}
    assert isinstance(payload["backends"]["summary"]["providers_configured"], bool)


def test_doctor_models_summary_legacy_and_error_modes(tmp_path: Path, monkeypatch) -> None:
    settings = make_settings(tmp_path)
    settings.models_config_path = tmp_path / "configs" / "models" / "missing.json"
    summary = models_doctor_summary(settings)
    assert summary["catalog"]["exists"] is False and summary["catalog"]["validation_ok"] is True
    assert summary["catalog"]["revision"] == 0 and summary["selected"] == {"summary": None, "calibration": None, "vision": None}
    assert summary["providers"] == []
    catalog_path = tmp_path / "broken.json"
    catalog_path.write_text("{broken", encoding="utf-8")
    settings.models_config_path = catalog_path
    summary = models_doctor_summary(settings)
    assert summary["catalog"]["exists"] is True and summary["catalog"]["validation_ok"] is False
    assert summary["catalog"]["error_count"] >= 1


# --------------------------------------------------------------------------- control_cli bridge/extensions
def _write_vision_store(settings: Settings, **overrides) -> None:
    item = {
        "id": "cfg-cnki",
        "name": "CNKI deepseek OCR",
        "api_base": "https://alpha.example.test",
        "api_path": "/v1/messages",
        "model": "deepseek",
        "timeout": 90,
        "prompt": "只返回字幕",
        "api_key_env": "ALPHA_API_KEY",
        "protocol": "anthropic_messages",
        "reasoning": "off",
    }
    item.update(overrides)
    settings.vision_api_configs_path.parent.mkdir(parents=True, exist_ok=True)
    settings.vision_api_configs_path.write_text(json.dumps({"items": [item], "selected_id": "other"}), encoding="utf-8")
    settings.vision_prompts_path.write_text(json.dumps([{"id": "default", "name": "默认", "content": "只返回字幕"}]), encoding="utf-8")


def test_control_cli_vision_select_bridges_to_catalog(env, capsys) -> None:
    service, settings, catalog_path = env
    _write_vision_store(settings)
    from app.control_cli import _handle_vision_action, build_parser as build_control_parser

    args = build_control_parser().parse_args(["vision-select-config", "--id", "cfg-cnki"])
    code = _handle_vision_action(args, settings)
    assert code == 0
    payload = json.loads(capsys.readouterr().out)
    assert payload["ok"] is True and payload["selected_id"] == "cfg-cnki"
    assert payload["catalog_bridge"] == "updated" and payload["model_ref"] == "alpha/deepseek"
    assert payload["catalog_revision"] == 4
    on_disk = json.loads(catalog_path.read_text(encoding="utf-8"))
    assert on_disk["revision"] == 4 and on_disk["selected"]["vision"]["model"] == "alpha/deepseek"
    assert "sk-" not in json.dumps(payload)

    _write_vision_store(settings, api_base="https://legacy.example.test", model="legacy-vl")
    args = build_control_parser().parse_args(["vision-select-config", "--id", "cfg-cnki"])
    assert _handle_vision_action(args, settings) == 0
    payload = json.loads(capsys.readouterr().out)
    assert payload["ok"] is True and payload["catalog_bridge"] == "unmatched"
    assert json.loads(catalog_path.read_text(encoding="utf-8"))["revision"] == 4
    catalog_path.unlink()
    args = build_control_parser().parse_args(["vision-select-config", "--id", "cfg-cnki"])
    assert _handle_vision_action(args, settings) == 0
    payload = json.loads(capsys.readouterr().out)
    assert payload == {"ok": True, "selected_id": "cfg-cnki", "catalog_bridge": "not_configured"}


def test_control_cli_vision_upsert_accepts_protocol_and_reasoning(env, capsys) -> None:
    service, settings, catalog_path = env
    _write_vision_store(settings)
    from app.control_cli import _handle_vision_action, build_parser as build_control_parser
    from app.subsystems.vision.store import load_vision_store

    args = build_control_parser().parse_args(
        ["vision-upsert-config", "--id", "cfg-cnki", "--name", "CNKI deepseek OCR", "--api-base", "https://alpha.example.test", "--api-path", "/v1/messages", "--model", "deepseek", "--protocol", "anthropic_messages", "--reasoning", "off"]
    )
    assert _handle_vision_action(args, settings) == 0
    payload = json.loads(capsys.readouterr().out)
    assert payload["ok"] is True and payload["protocol"] == "anthropic_messages" and payload["reasoning"] == "off"
    store = load_vision_store(settings.vision_api_configs_path, settings.vision_prompts_path)
    saved = next(item for item in store.api_configs if item.id == "cfg-cnki")
    assert saved.protocol == "anthropic_messages" and saved.reasoning == "off"
    assert payload.get("catalog_bridge") in {"updated", "unmatched"}
    args = build_control_parser().parse_args(
        ["vision-upsert-config", "--id", "cfg-cnki", "--name", "CNKI deepseek OCR", "--api-base", "https://alpha.example.test", "--api-path", "/v1/messages", "--model", "deepseek"]
    )
    assert _handle_vision_action(args, settings) == 0
    payload = json.loads(capsys.readouterr().out)
    assert "protocol" not in payload and "reasoning" not in payload
    store = load_vision_store(settings.vision_api_configs_path, settings.vision_prompts_path)
    saved = next(item for item in store.api_configs if item.id == "cfg-cnki")
    assert saved.protocol == "anthropic_messages" and saved.reasoning == "off"
