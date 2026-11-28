import requests

from app.adapters.llm import LlmAdapter, fallback_summary
from app.exceptions import VividError
from app.subsystems.summary.models import SummaryProviderConfig
from app.utils.json_utils import extract_json_block
from app.utils.text import clean_transcript


def test_fallback_summary_provider():
    result = fallback_summary("hello world")
    assert result.provider == "rule-based fallback"


def test_clean_transcript_collapses_spaces_between_chinese_asr_tokens():
    assert clean_transcript("你 真 的 need 黄 毛 思 维") == "你真的 need 黄毛思维"


def test_fallback_summary_limits_title_from_unpunctuated_transcript():
    result = fallback_summary("很长的转录" * 100)
    assert len(result.title) == 80


def test_extract_json_block_raises_vividerror_on_invalid_json():
    try:
        extract_json_block("not-json")
    except VividError as exc:
        assert "valid JSON" in str(exc)
    else:
        raise AssertionError("invalid JSON should raise VividError")


def test_llm_adapter_falls_back_when_provider_returns_invalid_json(monkeypatch):
    class DummyResponse:
        def raise_for_status(self):
            return None

        def json(self):
            return {"choices": [{"message": {"content": "```json\n{bad json}\n```"}}]}

    monkeypatch.setattr(requests, "post", lambda *args, **kwargs: DummyResponse())

    adapter = LlmAdapter(
        providers=[
            SummaryProviderConfig(
                provider_id="provider-a",
                provider_name="Provider A",
                base_url="https://example.com/sf",
                model="model-a",
                api_key="sk-demo",
            )
        ],
        llm_max_chars=2000,
        summary_system_prompt="system-demo",
        summary_user_prompt="请总结以下内容：\n{transcript}",
    )

    result = adapter.summarize("第一句。第二句。第三句。")

    assert result.provider == "rule-based fallback"
    assert result.title
    assert result.overview
    assert result.core_points
    assert result.controversies
    assert result.action_suggestions
    assert result.playful_comment
    assert result.one_line == result.title


def test_llm_adapter_uses_custom_summary_prompt(monkeypatch):
    captured = {}

    class DummyResponse:
        def raise_for_status(self):
            return None

        def json(self):
            return {
                "choices": [
                    {
                        "message": {
                            "content": (
                                '{"title":"一句话标题",'
                                '"overview":"内容概览",'
                                '"core_points":["观点1","观点2","观点3"],'
                                '"controversies":["争议1"],'
                                '"action_suggestions":["建议1","建议2","建议3"],'
                                '"playful_comment":"俏皮点评"}'
                            )
                        }
                    }
                ]
            }

    def fake_post(*args, **kwargs):
        captured["messages"] = kwargs["json"]["messages"]
        return DummyResponse()

    monkeypatch.setattr(requests, "post", fake_post)

    adapter = LlmAdapter(
        providers=[
            SummaryProviderConfig(
                provider_id="provider-a",
                provider_name="Provider A",
                base_url="https://example.com/sf",
                model="model-a",
                api_key="sk-demo",
            )
        ],
        llm_max_chars=2000,
        summary_system_prompt="custom-system",
        summary_user_prompt="请用中文总结：\n{transcript}",
    )

    result = adapter.summarize("这里是逐字稿。")

    assert result.provider == "Provider A model-a"
    assert captured["messages"][0]["content"] == "custom-system"
    assert captured["messages"][1]["content"] == "请用中文总结：\n这里是逐字稿。"
    assert result.title == "一句话标题"
    assert result.overview == "内容概览"
    assert result.core_points == ["观点1", "观点2", "观点3"]
    assert result.controversies == ["争议1"]
    assert result.action_suggestions == ["建议1", "建议2", "建议3"]
    assert result.playful_comment == "俏皮点评"


def test_llm_adapter_reads_streaming_summary_response(monkeypatch):
    captured = {}

    class DummyResponse:
        status_code = 200
        text = ""
        closed = False

        def raise_for_status(self):
            return None

        def iter_lines(self, decode_unicode=False):
            del decode_unicode
            yield 'data: {"choices":[{"delta":{"content":"{\\"title\\":\\"一句话标题\\",\\"overview\\":\\"内容概览\\","}}]}'
            yield 'data: {"choices":[{"delta":{"content":"\\"core_points\\":[\\"观点1\\",\\"观点2\\",\\"观点3\\"],"}}]}'
            yield 'data: {"choices":[{"delta":{"content":"\\"controversies\\":[\\"争议1\\"],"}}]}'
            yield 'data: {"choices":[{"delta":{"content":"\\"action_suggestions\\":[\\"建议1\\",\\"建议2\\",\\"建议3\\"],"}}]}'
            yield 'data: {"choices":[{"delta":{"content":"\\"playful_comment\\":\\"俏皮点评\\"}"}}]}'
            yield "data: [DONE]"

        def close(self):
            self.closed = True

    response = DummyResponse()

    def fake_post(url, **kwargs):
        captured["url"] = url
        captured["kwargs"] = kwargs
        return response

    monkeypatch.setattr(requests, "post", fake_post)

    adapter = LlmAdapter(
        providers=[
            SummaryProviderConfig(
                provider_id="provider-a",
                provider_name="Provider A",
                base_url="http://127.0.0.1:8080",
                model="model-a",
                api_key="sk-demo",
            )
        ],
        llm_max_chars=2000,
        summary_system_prompt="custom-system",
        summary_user_prompt="请用中文总结：\n{transcript}",
    )

    result = adapter.summarize("这里是逐字稿。")

    assert result.provider == "Provider A model-a"
    assert result.title == "一句话标题"
    assert captured["url"] == "http://127.0.0.1:8080/v1/chat/completions"
    assert captured["kwargs"]["stream"] is True
    assert captured["kwargs"]["json"]["stream"] is True
    assert response.closed is True


def test_llm_adapter_request_text_reads_streaming_response(monkeypatch):
    captured = {}

    class DummyResponse:
        status_code = 200
        text = ""

        def raise_for_status(self):
            return None

        def iter_lines(self, decode_unicode=False):
            del decode_unicode
            yield b'data: {"choices":[{"delta":{"content":"Hello"}}]}'
            yield b'data: {"choices":[{"delta":{"content":" world"}}]}'
            yield b"data: [DONE]"

    def fake_post(url, **kwargs):
        captured["url"] = url
        captured["kwargs"] = kwargs
        return DummyResponse()

    monkeypatch.setattr(requests, "post", fake_post)

    adapter = LlmAdapter(
        providers=[
            SummaryProviderConfig(
                provider_id="provider-a",
                provider_name="Provider A",
                base_url="http://127.0.0.1:8080",
                model="model-a",
                api_key="sk-demo",
            )
        ],
        llm_max_chars=2000,
        summary_system_prompt="",
        summary_user_prompt="",
    )

    result = adapter.request_text(system_prompt="system", user_prompt_template="{transcript}", transcript="正文")

    assert result == "Hello world"
    assert captured["kwargs"]["stream"] is True
    assert captured["kwargs"]["json"]["stream"] is True


def test_llm_adapter_expands_root_summary_base_url(monkeypatch):
    captured = {}

    class DummyResponse:
        status_code = 200
        text = ""

        def raise_for_status(self):
            return None

        def json(self):
            return {
                "choices": [
                    {
                        "message": {
                            "content": (
                                '{"title":"一句话标题",'
                                '"overview":"内容概览",'
                                '"core_points":["观点1","观点2","观点3"],'
                                '"controversies":["争议1"],'
                                '"action_suggestions":["建议1","建议2","建议3"],'
                                '"playful_comment":"俏皮点评"}'
                            )
                        }
                    }
                ]
            }

    def fake_post(url, **kwargs):
        captured["url"] = url
        return DummyResponse()

    monkeypatch.setattr(requests, "post", fake_post)

    adapter = LlmAdapter(
        providers=[
            SummaryProviderConfig(
                provider_id="provider-a",
                provider_name="Provider A",
                base_url="http://127.0.0.1:8080",
                model="model-a",
                api_key="sk-demo",
            )
        ],
        llm_max_chars=2000,
        summary_system_prompt="custom-system",
        summary_user_prompt="请用中文总结：\n{transcript}",
    )

    result = adapter.summarize("这里是逐字稿。")

    assert result.provider == "Provider A model-a"
    assert captured["url"] == "http://127.0.0.1:8080/v1/chat/completions"


def test_llm_adapter_allows_provider_without_api_key(monkeypatch):
    captured = {}

    class DummyResponse:
        status_code = 200
        text = ""

        def raise_for_status(self):
            return None

        def json(self):
            return {
                "choices": [
                    {
                        "message": {
                            "content": (
                                '{"title":"一句话标题",'
                                '"overview":"内容概览",'
                                '"core_points":["观点1","观点2","观点3"],'
                                '"controversies":["争议1"],'
                                '"action_suggestions":["建议1","建议2","建议3"],'
                                '"playful_comment":"俏皮点评"}'
                            )
                        }
                    }
                ]
            }

    def fake_post(url, **kwargs):
        captured["headers"] = kwargs["headers"]
        return DummyResponse()

    monkeypatch.setattr(requests, "post", fake_post)

    adapter = LlmAdapter(
        providers=[
            SummaryProviderConfig(
                provider_id="provider-a",
                provider_name="Provider A",
                base_url="http://127.0.0.1:8080",
                model="model-a",
                api_key="",
            )
        ],
        llm_max_chars=2000,
        summary_system_prompt="custom-system",
        summary_user_prompt="请用中文总结：\n{transcript}",
    )

    result = adapter.summarize("这里是逐字稿。")

    assert result.provider == "Provider A model-a"
    assert "Authorization" not in captured["headers"]


def test_llm_adapter_request_text_reports_non_json_response(monkeypatch):
    class DummyResponse:
        status_code = 200
        text = "<html>not the chat API</html>"

        def raise_for_status(self):
            return None

        def json(self):
            raise ValueError("not json")

    monkeypatch.setattr(requests, "post", lambda *args, **kwargs: DummyResponse())

    adapter = LlmAdapter(
        providers=[
            SummaryProviderConfig(
                provider_id="provider-a",
                provider_name="Provider A",
                base_url="http://127.0.0.1:8080",
                model="model-a",
                api_key="sk-demo",
            )
        ],
        llm_max_chars=2000,
        summary_system_prompt="",
        summary_user_prompt="",
    )

    try:
        adapter.request_text(system_prompt="system", user_prompt_template="{transcript}", transcript="正文")
    except VividError as exc:
        assert "non-JSON response" in str(exc)
        assert "not the chat API" in str(exc)
    else:
        raise AssertionError("non-JSON response should raise VividError")


def test_llm_adapter_uses_second_openai_compatible_provider_after_first_failure(monkeypatch):
    calls = []

    class DummyResponse:
        def raise_for_status(self):
            return None

        def json(self):
            return {
                "choices": [
                    {
                        "message": {
                            "content": (
                                '{"title":"一句话标题",'
                                '"overview":"内容概览",'
                                '"core_points":["观点1","观点2","观点3"],'
                                '"controversies":["争议1"],'
                                '"action_suggestions":["建议1","建议2","建议3"],'
                                '"playful_comment":"俏皮点评"}'
                            )
                        }
                    }
                ]
            }

    def fake_post(url, **kwargs):
        calls.append((url, kwargs["headers"]["Authorization"]))
        if len(calls) == 1:
            raise requests.RequestException("provider-a failed")
        return DummyResponse()

    monkeypatch.setattr(requests, "post", fake_post)

    adapter = LlmAdapter(
        providers=[
            SummaryProviderConfig(
                provider_id="provider-a",
                provider_name="Provider A",
                base_url="https://example.com/a",
                model="model-a",
                api_key="sk-a",
            ),
            SummaryProviderConfig(
                provider_id="provider-b",
                provider_name="Provider B",
                base_url="https://example.com/b",
                model="model-b",
                api_key="sk-b",
            ),
        ],
        llm_max_chars=2000,
        summary_system_prompt="custom-system",
        summary_user_prompt="请用中文总结：\n{transcript}",
    )

    result = adapter.summarize("这里是逐字稿。")

    assert calls == [
        ("https://example.com/a", "Bearer sk-a"),
        ("https://example.com/b", "Bearer sk-b"),
    ]
    assert result.provider == "Provider B model-b"
