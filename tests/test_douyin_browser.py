from __future__ import annotations

from pathlib import Path

import pytest

from app.exceptions import VividError
from app.services.douyin_browser import (
    DouyinVideoInfo,
    _named_browser,
    find_browser_executable,
    parse_detail_payload,
    resolve_aweme_id,
)


def _detail_payload(**overrides):
    payload = {
        "aweme_id": "7685405371994253425",
        "desc": "假性自卑往往需要戳破虚假自信 #人格分析",
        "author": {"nickname": "人机教父"},
        "video": {
            "duration": 1_233_700,
            "play_addr": {"url_list": ["https://v11.example/play.mp4", "https://v26.example/play.mp4"]},
            "play_addr_h264": {"url_list": ["https://v11.example/play.mp4"]},
            "download_addr": {"url_list": ["https://v11.example/watermarked.mp4"]},
            "bit_rate": [
                {"bit_rate": 100, "play_addr": {"url_list": ["https://cdn.example/low.mp4"]}},
                {"bit_rate": 900, "play_addr": {"url_list": ["https://cdn.example/high.mp4"]}},
            ],
        },
    }
    payload.update(overrides)
    return payload


def test_parse_detail_payload_extracts_title_and_media_urls():
    info = parse_detail_payload(_detail_payload(), "7685405371994253425")

    assert info.title == "假性自卑往往需要戳破虚假自信 #人格分析"
    assert info.author == "人机教父"
    assert info.duration_seconds == pytest.approx(1233.7)
    assert info.play_urls[0] == "https://v11.example/play.mp4"
    assert info.play_urls.count("https://v11.example/play.mp4") == 1
    # The highest bit-rate gear is kept as an alternate, low gears are dropped.
    assert "https://cdn.example/high.mp4" in info.play_urls
    assert "https://cdn.example/low.mp4" not in info.play_urls
    assert info.fallback_urls == ["https://v11.example/watermarked.mp4"]
    # The watermarked download URL is tried last, after every playable URL.
    assert info.media_urls[-1] == "https://v11.example/watermarked.mp4"


def test_parse_detail_payload_requires_a_playable_url():
    payload = _detail_payload()
    payload["video"] = {"duration": 1, "play_addr": {"url_list": []}, "download_addr": {}}

    with pytest.raises(VividError, match="playable URL"):
        parse_detail_payload(payload, "1")


def test_parse_detail_payload_falls_back_to_aweme_id_title():
    payload = _detail_payload(desc="")

    info = parse_detail_payload(payload, "42")

    assert info.title == "douyin-42"


def test_parse_detail_payload_rejects_non_dict_payload():
    with pytest.raises(VividError):
        parse_detail_payload(None, "1")  # type: ignore[arg-type]


def test_resolve_aweme_id_handles_share_text_and_variants():
    share_text = (
        "3.82 G@I.VY 12/28 :3pm vsr:/ 假性自卑 # 人格分析 "
        "https://v.douyin.com/Sb1ZPVVd7J8/ 复制此链接，打开Dou音搜索，直接观看视频！"
    )
    assert resolve_aweme_id("https://www.douyin.com/video/7685405371994253425") == "7685405371994253425"
    assert resolve_aweme_id("https://www.iesdouyin.com/share/video/7685405371994253425/") == "7685405371994253425"
    assert resolve_aweme_id("https://www.douyin.com/discover?modal_id=7685405371994253425") == "7685405371994253425"
    assert resolve_aweme_id("7685405371994253425") == "7685405371994253425"
    # A short link needs a network round trip, so only the failure mode is asserted here.
    with pytest.raises(VividError):
        resolve_aweme_id("这不是链接")


def test_douyin_video_info_payload_is_json_ready():
    info = DouyinVideoInfo(
        aweme_id="1",
        title="标题",
        play_urls=["https://a/1.mp4"],
        fallback_urls=["https://a/2.mp4"],
        duration_ms=1000,
    )

    payload = info.to_payload()

    assert payload["aweme_id"] == "1"
    assert payload["media_urls"] == ["https://a/1.mp4", "https://a/2.mp4"]
    assert payload["duration_ms"] == 1000


def test_find_browser_executable_honours_off_and_explicit_path(monkeypatch, tmp_path):
    monkeypatch.setenv("VIVID_DOUYIN_BROWSER", "off")
    assert find_browser_executable() is None

    fake = tmp_path / "custom-chrome.exe"
    fake.write_text("", encoding="utf-8")
    assert find_browser_executable(str(fake)) == str(fake)

    monkeypatch.setenv("VIVID_DOUYIN_BROWSER", "auto")
    found = find_browser_executable()
    assert found is None or Path(found).is_file()


def test_named_browser_accepts_chrome_and_edge_aliases(monkeypatch, tmp_path):
    chrome = tmp_path / "chrome.exe"
    chrome.write_text("", encoding="utf-8")
    edge = tmp_path / "msedge.exe"
    edge.write_text("", encoding="utf-8")
    monkeypatch.setattr(
        "app.services.douyin_browser._WINDOWS_BROWSER_CANDIDATES",
        (str(chrome), str(chrome), str(edge), str(edge)),
    )

    assert _named_browser("chrome") == str(chrome)
    assert _named_browser("chrome.exe") == str(chrome)
    assert _named_browser("edge") == str(edge)
    assert _named_browser("msedge.exe") == str(edge)
    assert _named_browser("firefox") is None
