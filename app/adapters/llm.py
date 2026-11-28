from __future__ import annotations

import requests

from ..exceptions import VividError
from ..models.calibration import CalibrationResult
from ..models.summary import SummaryResult
from ..subsystems.summary.models import SummaryProviderConfig
from ..utils.json_utils import extract_json_block
from ..utils.logging_utils import log_event, log_exception
from ..utils.openai_compat import chat_completions_url, chat_response_content
from ..utils.text import sentence_split, trim_for_llm, trim_text


class LlmAdapter:
    def __init__(
        self,
        *,
        providers: list[SummaryProviderConfig],
        llm_max_chars: int,
        summary_system_prompt: str,
        summary_user_prompt: str,
    ) -> None:
        self.providers = providers
        self.llm_max_chars = llm_max_chars
        self.summary_system_prompt = summary_system_prompt
        self.summary_user_prompt = summary_user_prompt

    def summarize(self, transcript: str) -> SummaryResult:
        clipped = trim_for_llm(transcript, self.llm_max_chars)
        failures: list[str] = []
        for provider in self.providers:
            try:
                return self._request_summary(
                    api_key=provider.api_key,
                    base_url=provider.base_url,
                    model=provider.model,
                    transcript=clipped,
                    provider_label=f"{provider.provider_name} {provider.model}",
                    provider_id=provider.provider_id,
                )
            except Exception as exc:
                failures.append(f"{provider.provider_name} {provider.model}: {exc}")
                log_exception(
                    "summary_provider_failed",
                    exc,
                    provider=provider.provider_id,
                    model=provider.model,
                    base_url=provider.base_url,
                )
        if failures:
            log_event("summary_fallback_used", failures=failures, fallback="rule_based")
        return fallback_summary(transcript)

    def _request_summary(
        self,
        *,
        api_key: str,
        base_url: str,
        model: str,
        transcript: str,
        provider_label: str,
        provider_id: str,
    ) -> SummaryResult:
        system_prompt = self.summary_system_prompt
        user_prompt = self._render_summary_user_prompt(transcript)
        response = requests.post(
            chat_completions_url(base_url),
            headers=_chat_headers(api_key),
            json={
                "model": model,
                "messages": [
                    {"role": "system", "content": system_prompt},
                    {"role": "user", "content": user_prompt},
                ],
                "temperature": 0.2,
                "stream": True,
            },
            timeout=60,
            stream=True,
        )
        try:
            response.raise_for_status()
            content = _chat_response_content(response, provider_label)
        finally:
            _close_response(response)
        parsed = extract_json_block(content)
        title = str(parsed.get("title") or parsed.get("one_line") or "").strip()
        overview = str(parsed.get("overview") or parsed.get("detailed_summary") or parsed.get("detailed") or "").strip()
        core_points = [str(item).strip() for item in parsed.get("core_points", parsed.get("key_points", [])) if str(item).strip()]
        controversies = [str(item).strip() for item in parsed.get("controversies", []) if str(item).strip()]
        action_suggestions = [str(item).strip() for item in parsed.get("action_suggestions", []) if str(item).strip()]
        playful_comment = str(parsed.get("playful_comment") or "").strip()
        if not title:
            raise VividError(f"{provider_label} returned no title.")
        if not overview:
            raise VividError(f"{provider_label} returned no overview.")
        if not core_points:
            raise VividError(f"{provider_label} returned no core points.")
        if not controversies:
            raise VividError(f"{provider_label} returned no controversies.")
        if not action_suggestions:
            raise VividError(f"{provider_label} returned no action suggestions.")
        if not playful_comment:
            raise VividError(f"{provider_label} returned no playful comment.")
        log_event(
            "summary_provider_succeeded",
            provider=provider_label,
            provider_id=provider_id,
            key_points=len(core_points),
        )
        return SummaryResult(
            title=title,
            overview=overview,
            core_points=core_points[:5],
            controversies=controversies[:3],
            action_suggestions=action_suggestions[:5],
            playful_comment=playful_comment,
            provider=provider_label,
        )

    def _render_summary_user_prompt(self, transcript: str) -> str:
        return _render_prompt_template(self.summary_user_prompt, transcript)

    def request_text(
        self,
        *,
        system_prompt: str,
        user_prompt_template: str,
        transcript: str,
    ) -> str:
        """Call LLM with given prompts, return raw text response. Falls back across providers."""
        clipped = trim_for_llm(transcript, self.llm_max_chars)
        user_prompt = _render_prompt_template(user_prompt_template, clipped)
        failures: list[str] = []
        for provider in self.providers:
            try:
                response = requests.post(
                    chat_completions_url(provider.base_url),
                    headers=_chat_headers(provider.api_key),
                    json={
                        "model": provider.model,
                        "messages": [
                            {"role": "system", "content": system_prompt},
                            {"role": "user", "content": user_prompt},
                        ],
                        "temperature": 0.4,
                        "stream": True,
                    },
                    timeout=360,
                    stream=True,
                )
                try:
                    response.raise_for_status()
                    return _chat_response_content(response, f"{provider.provider_name} {provider.model}")
                finally:
                    _close_response(response)
            except Exception as exc:
                failures.append(f"{provider.provider_name} {provider.model}: {exc}")
                log_exception(
                    "llm_request_text_failed",
                    exc,
                    provider=provider.provider_id,
                    model=provider.model,
                    base_url=provider.base_url,
                )
        raise VividError("all providers failed for request_text: " + "; ".join(failures))


def _chat_headers(api_key: str | None) -> dict[str, str]:
    headers = {"Content-Type": "application/json"}
    if api_key:
        headers["Authorization"] = f"Bearer {api_key}"
    return headers


def _chat_response_content(response: requests.Response, provider_label: str) -> str:
    try:
        return chat_response_content(response)
    except ValueError as exc:
        detail = str(exc)
        if detail == "non-JSON response":
            detail = f"non-JSON response: {_response_snippet(response)}"
        raise VividError(f"{provider_label} returned {detail}") from exc


def _response_snippet(response: requests.Response) -> str:
    status = getattr(response, "status_code", None)
    prefix = f"HTTP {status}: " if status is not None else ""
    text = str(getattr(response, "text", "") or "").strip()
    return prefix + (text[:300] if text else "empty response")


def _close_response(response: requests.Response) -> None:
    close = getattr(response, "close", None)
    if callable(close):
        close()


def fallback_summary(transcript: str) -> SummaryResult:
    sentences = sentence_split(transcript)
    paragraphs = [part.strip() for part in transcript.split("\n\n") if part.strip()]
    title_source = sentences[0] if sentences else transcript.strip()
    title = trim_text(title_source, 80) or "未能生成标题。"
    overview = " ".join(sentences[:4]).strip() if sentences else (paragraphs[0] if paragraphs else transcript[:300].strip())
    core_points: list[str] = []
    for item in sentences[:8]:
        candidate = item.lstrip("- ").strip()
        if candidate and candidate not in core_points:
            core_points.append(candidate)
        if len(core_points) >= 5:
            break
    if not core_points:
        core_points = [title]
    controversies = [
        "逐字稿里没有特别明确的争议点，建议优先核查关键结论的证据来源。",
    ]
    action_suggestions = [
        "把视频提到的人名、机构名、论文名或政策名列出来，优先查一手来源。",
        "补读该主题的综述、教材章节或官方说明，确认基础概念是否准确。",
        "对关键数字、因果关系和结论做交叉验证，避免只依赖单一视频说法。",
    ]
    playful_comment = "这更像一张速读卡片，先拿来开路，别急着当终局答案。"
    return SummaryResult(
        title=title,
        overview=overview,
        core_points=core_points[:5],
        controversies=controversies,
        action_suggestions=action_suggestions,
        playful_comment=playful_comment,
        provider="rule-based fallback",
    )


def _render_prompt_template(template: str, transcript: str) -> str:
    tpl = template.strip()
    if "{transcript}" in tpl:
        return tpl.replace("{transcript}", transcript)
    return f"{tpl}\n\nTranscript:\n{transcript}"


def fallback_calibration(transcript: str) -> CalibrationResult:
    text = transcript.strip()
    return CalibrationResult(
        cn_text=text,
        en_text=f"[Calibration unavailable — raw transcript]\n\n{text}",
        provider="rule-based fallback",
    )
