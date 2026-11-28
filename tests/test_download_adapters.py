import importlib.util
import json
from pathlib import Path
import subprocess

from app.adapters.bilibili import BilibiliAdapter
from app.adapters.douyin import DouyinAdapter
from app.adapters.ytdlp import YtDlpAdapter, _extra_args_to_options
from app.exceptions import VividError


def _load_bilibili_helper():
    helper_path = Path(__file__).resolve().parents[1] / "tools" / "bilibili" / "bili23_agent_cli.py"
    spec = importlib.util.spec_from_file_location("bili23_agent_cli", helper_path)
    module = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(module)
    return module


def test_bilibili_adapter_calls_helper_for_media_without_helper_cli_flags(tmp_path, monkeypatch):
    captured = {}
    target = tmp_path / "media" / "bilibili" / "video.mp4"
    helper = tmp_path / "bili.py"
    helper.write_text("# helper", encoding="utf-8")
    monkeypatch.setattr("app.adapters.bilibili.shutil.which", lambda name: "C:/ffmpeg/bin/ffmpeg.exe")
    monkeypatch.setenv("VIVID_BILI_COOKIE", "SESSDATA=stale-cookie; buvid3=stale")
    monkeypatch.setenv("BILI_SESSDATA", "stale-cookie")

    def fake_run(command, cwd=None, retries=1, env=None):
        captured["command"] = command
        captured["cwd"] = cwd
        captured["env"] = env
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text("ok", encoding="utf-8")

    monkeypatch.setattr("app.adapters.bilibili.run_command", fake_run)

    adapter = BilibiliAdapter(helper)
    result = adapter.download_media(
        "https://www.bilibili.com/video/BV1x",
        tmp_path,
        "ffmpeg",
        bili_cookie="SESSDATA=fresh-cookie; buvid3=abc",
        sessdata="legacy-cookie",
    )

    assert result == target
    assert "python" in Path(captured["command"][0]).name.lower()
    assert Path(captured["command"][1]) == helper
    assert "--content" in captured["command"]
    assert "video_audio" in captured["command"]
    assert "--ffmpeg" in captured["command"]
    assert "--sessdata" not in captured["command"]
    assert captured["env"] is not None
    assert captured["env"]["VIVID_BILI_COOKIE"] == "SESSDATA=fresh-cookie; buvid3=abc"
    assert captured["env"]["BILI_SESSDATA"] == "legacy-cookie"
    assert "BILI_COOKIE" not in captured["env"]
    assert "BILI_COOKIE_HEADER" not in captured["env"]


def test_bilibili_adapter_reads_title_from_probe_episodes_without_helper_cli_flags(tmp_path, monkeypatch):
    helper = tmp_path / "bili.py"
    helper.write_text("# helper", encoding="utf-8")
    captured = {}
    monkeypatch.setenv("VIVID_BILI_COOKIE", "SESSDATA=stale-cookie; buvid3=stale")
    monkeypatch.setenv("BILI_SESSDATA", "stale-cookie")

    class DummyResult:
        returncode = 0
        stdout = (
            '{'
            '"source_type":"video",'
            '"normalized_url":"https://www.bilibili.com/video/BV1x",'
            '"episode_count":2,'
            '"default_episode":2,'
            '"episodes":['
            '{"index":1,"title":"第一P","cid":1,"ep_id":0,"duration_sec":10},'
            '{"index":2,"title":"第二P","cid":2,"ep_id":0,"duration_sec":20}'
            ']'
            '}'
        )
        stderr = ""

    def fake_run(command, *args, **kwargs):
        captured["command"] = command
        captured["env"] = kwargs.get("env")
        captured["encoding"] = kwargs.get("encoding")
        captured["errors"] = kwargs.get("errors")
        return DummyResult()

    monkeypatch.setattr("app.adapters.bilibili.subprocess.run", fake_run)

    adapter = BilibiliAdapter(helper)
    result = adapter.get_video_title(
        "https://www.bilibili.com/video/BV1x",
        bili_cookie="SESSDATA=fresh-cookie; buvid3=abc",
        sessdata="legacy-cookie",
    )

    assert result == "第二P"
    assert "--sessdata" not in captured["command"]
    assert captured["env"] is not None
    assert captured["env"]["VIVID_BILI_COOKIE"] == "SESSDATA=fresh-cookie; buvid3=abc"
    assert captured["env"]["BILI_SESSDATA"] == "legacy-cookie"
    assert captured["encoding"] == "utf-8"
    assert captured["errors"] == "replace"


def test_bilibili_adapter_exports_preferred_official_subtitle(tmp_path, monkeypatch):
    helper = tmp_path / "bili.py"
    helper.write_text("# helper", encoding="utf-8")
    captured = {}

    def fake_run(command, cwd=None, retries=1, env=None):
        captured["command"] = command
        captured["env"] = env
        outdir = tmp_path / "artifacts" / "bilibili-subtitle"
        outdir.mkdir(parents=True, exist_ok=True)
        (outdir / "demo_ai-zh.txt").write_text("AI 字幕", encoding="utf-8")
        (outdir / "demo_zh-CN.txt").write_text("人工字幕\n", encoding="utf-8")

    monkeypatch.setattr("app.adapters.bilibili.run_command", fake_run)

    result = BilibiliAdapter(helper).export_subtitles(
        "https://www.bilibili.com/video/BV1x",
        tmp_path,
        bili_cookie="SESSDATA=fresh-cookie",
    )

    assert result == "人工字幕"
    assert "--content" in captured["command"]
    assert captured["command"][captured["command"].index("--content") + 1] == "none"
    assert captured["command"][captured["command"].index("--subtitle-format") + 1] == "txt"
    assert captured["env"]["VIVID_BILI_COOKIE"] == "SESSDATA=fresh-cookie"


def test_bilibili_helper_prefers_full_cookie_and_fills_missing_fields(monkeypatch):
    helper = _load_bilibili_helper()
    monkeypatch.setattr(helper.time, "time", lambda: 1700000000.0)
    monkeypatch.setattr(helper, "_fetch_spi_buvids", lambda _session: {"buvid3": "from-spi3", "buvid4": "from-spi4"})

    cookies = helper._build_cookie_values(
        (
            "SESSDATA=full-cookie; buvid3=stale-buvid3; buvid4=stale-buvid4; "
            "_uuid=stale-uuid; b_lsid=stale-lsid; b_nut=1; buvid_fp=stale-fp; foo=bar"
        ),
        "legacy-sessdata",
        helper.requests.Session(),
    )

    assert cookies["SESSDATA"] == "full-cookie"
    assert cookies["buvid3"] == "from-spi3"
    assert cookies["buvid4"] == "from-spi4"
    assert cookies["foo"] == "bar"
    assert cookies["_uuid"].endswith("00000infoc")
    assert cookies["b_lsid"].endswith("_6553F100")
    assert cookies["b_nut"] == "1700000000"
    assert cookies["CURRENT_FNVAL"] == "4048"
    assert cookies["CURRENT_QUALITY"] == "0"
    assert cookies["buvid_fp"]
    assert cookies["_uuid"] != "stale-uuid"
    assert cookies["b_lsid"] != "stale-lsid"
    assert cookies["buvid_fp"] != "stale-fp"


def test_bilibili_helper_uses_sessdata_when_full_cookie_missing(monkeypatch):
    helper = _load_bilibili_helper()
    monkeypatch.setattr(helper.time, "time", lambda: 1700000000.0)
    monkeypatch.setattr(
        helper,
        "_fetch_spi_buvids",
        lambda _session: {"buvid3": "spi-buvid3", "buvid4": "spi-buvid4"},
    )

    cookies = helper._build_cookie_values("", "legacy-sessdata", helper.requests.Session())

    assert cookies["SESSDATA"] == "legacy-sessdata"
    assert cookies["_uuid"].endswith("00000infoc")
    assert cookies["b_lsid"].endswith("_6553F100")
    assert cookies["b_nut"] == "1700000000"
    assert cookies["buvid3"] == "spi-buvid3"
    assert cookies["buvid4"] == "spi-buvid4"


def test_bilibili_helper_generates_anonymous_fingerprint_without_auth(monkeypatch):
    helper = _load_bilibili_helper()
    monkeypatch.setattr(helper.time, "time", lambda: 1700000000.0)
    monkeypatch.setattr(
        helper,
        "_fetch_spi_buvids",
        lambda _session: {"buvid3": "spi-buvid3", "buvid4": "spi-buvid4"},
    )

    cookies = helper._build_cookie_values("", "", helper.requests.Session())

    assert "SESSDATA" not in cookies
    assert cookies["_uuid"].endswith("00000infoc")
    assert cookies["b_lsid"].endswith("_6553F100")
    assert cookies["b_nut"] == "1700000000"
    assert cookies["CURRENT_FNVAL"] == "4048"
    assert cookies["CURRENT_QUALITY"] == "0"
    assert cookies["buvid3"] == "spi-buvid3"
    assert cookies["buvid4"] == "spi-buvid4"
    assert cookies["buvid_fp"]


def test_bilibili_helper_uses_bili23_user_agent():
    helper = _load_bilibili_helper()

    assert helper.UA == (
        "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 "
        "(KHTML, like Gecko) Chrome/147.0.0.0 Safari/537.36 Edg/147.0.0.0"
    )


def test_bilibili_helper_generates_uuid_and_lsid_like_bili23(monkeypatch):
    helper = _load_bilibili_helper()
    monkeypatch.setattr(helper.random, "choice", lambda seq: seq[0])
    monkeypatch.setattr(helper.random, "randint", lambda _start, _end: 10)

    assert helper._generate_uuid_cookie(1700000000).startswith(
        "11111111-1111-1111-1111-111111111111"
    )
    assert helper._generate_b_lsid(1700000000) == "AAAAAAAA_6553F100"


def test_bilibili_helper_uses_full_bili23_exclimbwuzhi_payload(monkeypatch):
    helper = _load_bilibili_helper()
    monkeypatch.setattr(helper.time, "time", lambda: 1700000000.0)

    payload = json.loads(helper._exclimbwuzhi_payload(helper.UA, "uuid-value"))
    inner = json.loads(payload["payload"])
    fingerprint = inner["3c43"]

    assert inner["df35"] == "uuid-value"
    assert '"ab_version"' in inner["54ef"]
    assert fingerprint["80c9"]
    assert fingerprint["a3c1"]
    assert fingerprint["a658"]
    assert fingerprint["6bc5"] == (
        "Google Inc. (NVIDIA)~ANGLE (NVIDIA, NVIDIA GeForce RTX 4060 Laptop GPU "
        "(0x000028E0) Direct3D11 vs_5_0 ps_5_0, D3D11)"
    )


def test_bilibili_helper_generates_exact_bili23_buvid_fp():
    helper = _load_bilibili_helper()

    assert helper._generate_buvid_fp(helper.UA, 31) == "7fe1916b46b7235c95fda0c2387f3114"


def test_bilibili_helper_fetches_spi_after_base_login_cookie_is_set(monkeypatch):
    helper = _load_bilibili_helper()
    monkeypatch.setattr(helper.time, "time", lambda: 1700000000.0)

    def fake_fetch_spi(session):
        assert session.cookies.get("SESSDATA") == "full-cookie"
        assert session.cookies.get("bili_jct") == "csrf-token"
        return {"buvid3": "spi-buvid3", "buvid4": "spi-buvid4"}

    monkeypatch.setattr(helper, "_fetch_spi_buvids", fake_fetch_spi)
    monkeypatch.setattr(helper, "_fetch_bili_ticket", lambda _session, _csrf: {})
    monkeypatch.setattr(helper, "_activate_buvid", lambda _session, _values: None)

    client = helper.C("SESSDATA=full-cookie; bili_jct=csrf-token", "")

    assert client.s.cookies.get("buvid3") == "spi-buvid3"
    assert client.s.cookies.get("buvid4") == "spi-buvid4"


def test_bilibili_helper_fetches_ticket_and_activates_buvid(monkeypatch):
    helper = _load_bilibili_helper()
    monkeypatch.setattr(helper.time, "time", lambda: 1700000000.0)
    monkeypatch.setattr(
        helper,
        "_fetch_spi_buvids",
        lambda _session: {"buvid3": "spi-buvid3", "buvid4": "spi-buvid4"},
    )
    def fake_fetch_ticket(session, csrf):
        assert csrf == "csrf-token"
        assert session.cookies.get("SESSDATA") == "full-cookie"
        assert session.cookies.get("bili_jct") == "csrf-token"
        assert session.cookies.get("buvid3") == "spi-buvid3"
        return {"bili_ticket": "ticket-value", "bili_ticket_expires": "1700259200"}

    monkeypatch.setattr(helper, "_fetch_bili_ticket", fake_fetch_ticket, raising=False)
    activated = {}

    def fake_activate(_session, values):
        activated.update(values)

    monkeypatch.setattr(helper, "_activate_buvid", fake_activate, raising=False)

    client = helper.C("SESSDATA=full-cookie; bili_jct=csrf-token", "")

    assert client.s.cookies.get("bili_ticket") == "ticket-value"
    assert client.s.cookies.get("bili_ticket_expires") == "1700259200"
    assert activated["SESSDATA"] == "full-cookie"
    assert activated["buvid3"] == "spi-buvid3"
    assert activated["buvid4"] == "spi-buvid4"
    assert activated["buvid_fp"]


def test_bilibili_helper_retries_signed_request_without_wbi_on_http_412():
    helper = _load_bilibili_helper()
    client = object.__new__(helper.C)
    client.k = ("img", "sub")
    calls = []

    class DummyResponse:
        def __init__(self, payload):
            self.payload = payload

        def json(self):
            return self.payload

    def fake_request(_method, _url, params=None, headers=None):
        calls.append(dict(params or {}))
        if "w_rid" in (params or {}):
            response = helper.requests.Response()
            response.status_code = 412
            response.url = "https://api.bilibili.com/x/player/wbi/playurl"
            raise helper.requests.HTTPError(response=response)
        return DummyResponse({"code": 0, "data": {"dash": {}}})

    client.r = fake_request
    client.sign = lambda params: {**params, "wts": 1, "w_rid": "signed"}

    result = client.j(
        "https://api.bilibili.com/x/player/wbi/playurl",
        {"bvid": "BV1x", "cid": 1},
        sig=True,
        path=["data"],
    )

    assert result == {"dash": {}}
    assert "w_rid" in calls[0]
    assert calls[1] == {"bvid": "BV1x", "cid": 1}


def test_bilibili_helper_retries_http_412_without_environment_proxy():
    helper = _load_bilibili_helper()
    client = object.__new__(helper.C)
    calls = []

    class DummyResponse:
        def __init__(self, status_code):
            self.status_code = status_code

        def raise_for_status(self):
            if self.status_code >= 400:
                response = helper.requests.Response()
                response.status_code = self.status_code
                raise helper.requests.HTTPError(response=response)

    class DummySession:
        trust_env = True

        def request(self, method, url, **kwargs):
            calls.append((method, url, self.trust_env))
            return DummyResponse(412 if self.trust_env else 200)

    client.s = DummySession()

    response = client.r("GET", "https://api.bilibili.com/x/web-interface/view")

    assert response.status_code == 200
    assert calls == [
        ("GET", "https://api.bilibili.com/x/web-interface/view", True),
        ("GET", "https://api.bilibili.com/x/web-interface/view", False),
    ]
    assert client.s.trust_env is False


def test_bilibili_helper_falls_back_to_legacy_playurl_on_http_412():
    helper = _load_bilibili_helper()
    calls = []

    class FakeClient:
        def j(self, url, p=None, h=None, sig=False, path=None):
            calls.append((url, sig))
            if "/wbi/playurl" in url:
                response = helper.requests.Response()
                response.status_code = 412
                response.url = url
                raise helper.requests.HTTPError(response=response)
            return {"dash": {"video": [], "audio": []}}

    result = helper.play(
        FakeClient(),
        {
            "type": "video",
            "bvid": "BV1x",
            "cid": 1,
            "ref": "https://www.bilibili.com/video/BV1x",
        },
        80,
    )

    assert result == {"dash": {"video": [], "audio": []}}
    assert calls == [
        ("https://api.bilibili.com/x/player/wbi/playurl", True),
        ("https://api.bilibili.com/x/player/playurl", False),
    ]


def test_bilibili_helper_sign_falls_back_when_anonymous_nav_is_unavailable():
    helper = _load_bilibili_helper()
    client = object.__new__(helper.C)
    client.k = None

    class DummyResponse:
        def json(self):
            return {"code": -101, "message": "账号未登录"}

    client.r = lambda *_args, **_kwargs: DummyResponse()

    assert client.sign({"bvid": "BV1x"}) == {"bvid": "BV1x"}


def test_bilibili_helper_uses_unsigned_metadata_before_playurl():
    helper = _load_bilibili_helper()
    calls = []

    class FakeClient:
        def expand(self, url):
            return url

        def j(self, url, p=None, h=None, sig=False, path=None):
            calls.append((url, p, sig, path))
            return {
                "title": "Demo",
                "bvid": "BV1x",
                "aid": 1,
                "pic": "",
                "pages": [{"cid": 2, "duration": 3, "part": "Demo"}],
            }

    result = helper.parse_ctx(FakeClient(), "https://www.bilibili.com/video/BV1x")

    assert result["eps"][0]["cid"] == 2
    assert calls == [
        (
            "https://api.bilibili.com/x/web-interface/view",
            {"bvid": "BV1x"},
            False,
            ["data"],
        )
    ]


def test_bilibili_helper_parses_bangumi_media_md_url():
    helper = _load_bilibili_helper()
    calls = []

    class FakeClient:
        def expand(self, url):
            return url

        def j(self, url, p=None, h=None, sig=False, path=None):
            calls.append((url, p, path))
            if url.endswith("/pgc/review/user"):
                return {"result": {"media": {"season_id": 456}}}
            if url.endswith("/pgc/view/web/season"):
                return {
                    "title": "Season Title",
                    "episodes": [
                        {
                            "id": 11,
                            "aid": 22,
                            "bvid": "BV1x",
                            "cid": 33,
                            "duration": 120000,
                            "title": "1",
                            "long_title": "Episode One",
                            "share_url": "https://www.bilibili.com/bangumi/play/ep11",
                        }
                    ],
                }
            raise AssertionError(f"unexpected url: {url}")

    result = helper.parse_ctx(FakeClient(), "https://www.bilibili.com/bangumi/media/md123")

    assert result["stype"] == "bangumi"
    assert result["eps"][0]["title"] == "E01-Episode One"
    assert calls[0] == (
        "https://api.bilibili.com/pgc/review/user",
        {"media_id": 123},
        None,
    )
    assert calls[1] == (
        "https://api.bilibili.com/pgc/view/web/season",
        {"season_id": 456},
        ["result"],
    )


def test_bilibili_helper_skips_invalid_cdn_text_response(tmp_path):
    helper = _load_bilibili_helper()
    calls = []

    class DummyResponse:
        def __init__(self, content, headers):
            self._content = content
            self.headers = headers

        def __enter__(self):
            return self

        def __exit__(self, exc_type, exc, tb):
            return False

        def iter_content(self, _chunk_size):
            yield self._content

    class FakeClient:
        def r(self, method, url, **kwargs):
            calls.append((method, url))
            if method == "GET" and "bad" in url:
                return DummyResponse(b"error", {"Content-Type": "text/plain", "Content-Length": "512"})
            if method == "GET" and "good" in url:
                return DummyResponse(b"video-bytes", {"Content-Type": "video/mp4"})
            raise AssertionError(f"unexpected request: {method} {url}")

    out = tmp_path / "video.m4s"

    helper.dl(FakeClient(), ["https://cdn.example/bad", "https://cdn.example/good"], out, "https://ref", "video")

    assert out.read_bytes() == b"video-bytes"
    assert ("GET", "https://cdn.example/bad") in calls


def test_bilibili_helper_falls_back_to_head_unknown_urls_when_validated_mirror_fails(tmp_path):
    helper = _load_bilibili_helper()
    calls = []

    class DummyResponse:
        def __init__(self, content, headers):
            self._content = content
            self.headers = headers

        def __enter__(self):
            return self

        def __exit__(self, exc_type, exc, tb):
            return False

        def iter_content(self, _chunk_size):
            yield self._content

    class FakeClient:
        def r(self, method, url, **kwargs):
            calls.append((method, url))
            if method == "GET" and "unknown" in url:
                return DummyResponse(b"fallback-bytes", {"Content-Type": "video/mp4"})
            if method == "GET" and "valid" in url:
                raise RuntimeError("validated mirror failed")
            raise AssertionError(f"unexpected request: {method} {url}")

    out = tmp_path / "video.m4s"

    helper.dl(FakeClient(), ["https://cdn.example/unknown", "https://cdn.example/valid"], out, "https://ref", "video")

    assert out.read_bytes() == b"fallback-bytes"
    assert ("GET", "https://cdn.example/unknown") in calls
    assert ("GET", "https://cdn.example/valid") not in calls


def test_bilibili_helper_uses_range_probe_when_head_is_unavailable():
    helper = _load_bilibili_helper()
    calls = []

    class DummyResponse:
        headers = {
            "Content-Type": "video/mp4",
            "Content-Range": "bytes 0-0/20480",
            "Content-Length": "1",
        }

        def __enter__(self):
            return self

        def __exit__(self, exc_type, exc, tb):
            return False

    class FakeClient:
        def r(self, method, url, **kwargs):
            calls.append((method, kwargs.get("headers", {})))
            if method == "HEAD":
                raise RuntimeError("HEAD unavailable")
            return DummyResponse()

    valid, unknown = helper._classify_candidate_urls(
        FakeClient(),
        ["https://cdn.example/video"],
        "https://www.bilibili.com/video/BV1x",
    )

    assert valid == ["https://cdn.example/video"]
    assert unknown == []
    assert calls[1][1]["Range"] == "bytes=0-0"


def test_bilibili_helper_resolves_cookie_from_new_flag_and_env(monkeypatch):
    helper = _load_bilibili_helper()
    monkeypatch.setenv("VIVID_BILI_COOKIE", "SESSDATA=env-cookie")
    monkeypatch.setenv("BILI_SESSDATA", "env-sessdata")

    args = helper.build().parse_args(
        [
            "probe",
            "--url",
            "https://www.bilibili.com/video/BV1x",
            "--bili-cookie",
            "SESSDATA=cli-cookie; bili_jct=token",
        ]
    )

    cookie, sessdata = helper._resolve_cookie_inputs(args)

    assert cookie == "SESSDATA=cli-cookie; bili_jct=token"
    assert sessdata == "env-sessdata"


def _disable_browser_detail(monkeypatch):
    """Make the browser detail path unavailable so helper/yt-dlp paths are exercised."""

    def _fail(*args, **kwargs):
        raise VividError("browser detail disabled in tests")

    monkeypatch.setattr("app.adapters.douyin.fetch_video_info", _fail)


def test_douyin_adapter_calls_helper(tmp_path, monkeypatch):
    target = tmp_path / "media" / "douyin" / "123.mp4"
    helper = tmp_path / "douyin.js"
    helper.write_text("// helper", encoding="utf-8")
    _disable_browser_detail(monkeypatch)
    monkeypatch.setattr("app.adapters.douyin.shutil.which", lambda name: "C:/Program Files/nodejs/node.exe")
    captured = {}

    def fake_run(command, cwd=None, retries=1):
        captured["command"] = command
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text("ok", encoding="utf-8")

    monkeypatch.setattr("app.adapters.douyin.run_command", fake_run)

    adapter = DouyinAdapter(helper)
    result = adapter.download_media("https://v.douyin.com/abc/", tmp_path)

    assert result == target
    assert captured["command"][0] == "node"
    assert Path(captured["command"][1]) == helper
    assert captured["command"][2] == "download"


def test_douyin_adapter_normalizes_pasted_share_text(tmp_path, monkeypatch):
    target = tmp_path / "media" / "douyin" / "123.mp4"
    helper = tmp_path / "douyin.js"
    helper.write_text("// helper", encoding="utf-8")
    _disable_browser_detail(monkeypatch)
    monkeypatch.setattr("app.adapters.douyin.shutil.which", lambda name: "node")
    captured = {}

    def fake_run(command, cwd=None, retries=1):
        captured["command"] = command
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text("ok", encoding="utf-8")

    monkeypatch.setattr("app.adapters.douyin.run_command", fake_run)

    source = "分享文案 https://v.douyin.com/abc/ 复制此链接，打开Dou音搜索"
    result = DouyinAdapter(helper).download_media(source, tmp_path)

    assert result == target
    assert captured["command"][3] == "https://v.douyin.com/abc/"


def test_douyin_adapter_falls_back_to_ytdlp(tmp_path, monkeypatch):
    from app.services.douyin_cookie_store import DouyinBrowserSession

    helper = tmp_path / "douyin.js"
    helper.write_text("// helper", encoding="utf-8")
    _disable_browser_detail(monkeypatch)
    monkeypatch.setattr("app.adapters.douyin.shutil.which", lambda name: "node")

    def fail_helper(*args, **kwargs):
        raise VividError("old parser failed")

    target = tmp_path / "media" / "douyin" / "fallback.mp4"
    monkeypatch.setattr("app.adapters.douyin.run_command", fail_helper)
    monkeypatch.setattr("app.adapters.douyin.load_douyin_cookies", lambda: {})
    monkeypatch.setattr(
        "app.adapters.douyin.create_anonymous_douyin_session",
        lambda source: DouyinBrowserSession(
            cookies={"ttwid": "fresh", "odin_tt": "anonymous"},
            user_agent="browser-agent",
        ),
    )

    class FakeYtDlp:
        def download_media(self, source, workdir, **kwargs):
            assert source == "https://v.douyin.com/abc/"
            assert kwargs["subdir"] == "douyin"
            assert "ttwid=fresh" in kwargs["cookie"]
            assert kwargs["http_headers"]["User-Agent"] == "browser-agent"
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_text("ok", encoding="utf-8")
            return target

    monkeypatch.setattr("app.adapters.douyin.YtDlpAdapter", FakeYtDlp)

    assert DouyinAdapter(helper).download_media(
        "文案 [https://v.douyin.com/abc/](https://v.douyin.com/abc/) 复制",
        tmp_path,
    ) == target


def test_douyin_browser_profile_fallback_requires_explicit_override():
    from app.adapters.douyin import _browser_override

    assert _browser_override(None) is None
    assert _browser_override("") is None
    assert _browser_override(" Firefox ") == "firefox"


def test_douyin_cookie_store_roundtrip(tmp_path, monkeypatch):
    from app.services.douyin_cookie_store import cookie_header, load_douyin_cookies, save_douyin_cookies

    path = tmp_path / "douyin_cookie.json"
    monkeypatch.setenv("VIVID_DOUYIN_COOKIE_FILE", str(path))
    save_douyin_cookies(
        {
            "ttwid": "tt",
            "odin_tt": "odin",
            "passport_csrf_token": "csrf",
            "msToken": "ms",
        }
    )
    assert load_douyin_cookies()["msToken"] == "ms"
    assert "ttwid=tt" in (cookie_header() or "")


def test_douyin_title_fetch_requires_node(tmp_path, monkeypatch):
    helper = tmp_path / "douyin.js"
    helper.write_text("// helper", encoding="utf-8")
    monkeypatch.setattr("app.adapters.douyin.shutil.which", lambda name: None)

    adapter = DouyinAdapter(helper)

    try:
        adapter._title_from_helper("https://v.douyin.com/abc/")
    except VividError as exc:
        assert "node" in str(exc).lower()
        assert "title fetch" in str(exc).lower()
    else:
        raise AssertionError("missing node should raise a dedicated title fetch error")


def test_douyin_title_fetch_surfaces_helper_failure(tmp_path, monkeypatch):
    helper = tmp_path / "douyin.js"
    helper.write_text("// helper", encoding="utf-8")
    monkeypatch.setattr("app.adapters.douyin.shutil.which", lambda name: "C:/Program Files/nodejs/node.exe")

    class DummyResult:
        returncode = 1
        stdout = ""
        stderr = "node helper boom"

    monkeypatch.setattr("app.adapters.douyin.subprocess.run", lambda *args, **kwargs: DummyResult())

    adapter = DouyinAdapter(helper)

    try:
        adapter._title_from_helper("https://v.douyin.com/abc/")
    except VividError as exc:
        assert "title fetch failed" in str(exc).lower()
        assert "node helper boom" in str(exc)
    else:
        raise AssertionError("non-zero title fetch should raise a detailed error")


def test_douyin_title_fetch_handles_missing_stderr(tmp_path, monkeypatch):
    helper = tmp_path / "douyin.js"
    helper.write_text("// helper", encoding="utf-8")
    monkeypatch.setattr("app.adapters.douyin.shutil.which", lambda name: "node")

    class DummyResult:
        returncode = 1
        stdout = None
        stderr = None

    monkeypatch.setattr("app.adapters.douyin.subprocess.run", lambda *args, **kwargs: DummyResult())

    try:
        DouyinAdapter(helper)._title_from_helper("https://v.douyin.com/abc/")
    except VividError as exc:
        assert "helper returned a non-zero exit code" in str(exc)
    else:
        raise AssertionError("missing helper output should still produce a VividError")


def test_douyin_title_fetch_times_out_quickly(tmp_path, monkeypatch):
    helper = tmp_path / "douyin.js"
    helper.write_text("// helper", encoding="utf-8")
    monkeypatch.setattr("app.adapters.douyin.shutil.which", lambda name: "C:/Program Files/nodejs/node.exe")

    def fake_run(*args, **kwargs):
        raise subprocess.TimeoutExpired(cmd=kwargs.get("args", "node"), timeout=kwargs.get("timeout", 0))

    monkeypatch.setattr("app.adapters.douyin.subprocess.run", fake_run)

    adapter = DouyinAdapter(helper)

    try:
        adapter._title_from_helper("https://v.douyin.com/abc/")
    except VividError as exc:
        assert "timed out after 8 seconds" in str(exc).lower()
    else:
        raise AssertionError("title fetch timeout should raise a dedicated timeout error")


def test_douyin_adapter_prefers_browser_detail(tmp_path, monkeypatch):
    from app.services.douyin_browser import DouyinVideoInfo

    info = DouyinVideoInfo(
        aweme_id="7685405371994253425",
        title="假性自卑往往需要戳破虚假自信",
        play_urls=["https://cdn.example/play.mp4"],
        duration_ms=1_233_700,
    )
    monkeypatch.setattr("app.adapters.douyin.fetch_video_info", lambda source: info)
    monkeypatch.setattr("app.adapters.douyin.shutil.which", lambda name: None)
    monkeypatch.setattr(
        "app.adapters.douyin.run_command",
        lambda *args, **kwargs: (_ for _ in ()).throw(AssertionError("helper must not run")),
    )

    def fake_download(video_info, destination, timeout=60.0):
        assert video_info is info
        destination.parent.mkdir(parents=True, exist_ok=True)
        destination.write_text("mp4", encoding="utf-8")
        return destination

    monkeypatch.setattr("app.adapters.douyin.download_media_file", fake_download)

    result = DouyinAdapter(tmp_path / "douyin.js").download_media(
        "3.82 G@I.VY 复制此链接 https://v.douyin.com/Sb1ZPVVd7J8/ 打开抖音",
        tmp_path,
    )

    assert result == tmp_path / "media" / "douyin" / "7685405371994253425.mp4"
    assert result.read_text(encoding="utf-8") == "mp4"


def test_douyin_adapter_uses_browser_title_first(tmp_path, monkeypatch):
    from app.services.douyin_browser import DouyinVideoInfo

    info = DouyinVideoInfo(aweme_id="123", title="浏览器标题", play_urls=["https://cdn/p.mp4"])
    monkeypatch.setattr("app.adapters.douyin.fetch_video_info", lambda source: info)
    monkeypatch.setattr(
        "app.adapters.douyin.shutil.which",
        lambda name: (_ for _ in ()).throw(AssertionError("node must not be used")),
    )

    assert DouyinAdapter(tmp_path / "douyin.js").get_video_title("https://v.douyin.com/abc/") == "浏览器标题"


def test_douyin_adapter_falls_back_to_helper_when_browser_fails(tmp_path, monkeypatch):
    target = tmp_path / "media" / "douyin" / "123.mp4"
    helper = tmp_path / "douyin.js"
    helper.write_text("// helper", encoding="utf-8")
    _disable_browser_detail(monkeypatch)
    monkeypatch.setattr("app.adapters.douyin.shutil.which", lambda name: "node")

    def fake_run(command, cwd=None, retries=1):
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text("ok", encoding="utf-8")

    monkeypatch.setattr("app.adapters.douyin.run_command", fake_run)

    assert DouyinAdapter(helper).download_media("https://v.douyin.com/abc/", tmp_path) == target


def test_douyin_adapter_reports_every_failed_path(tmp_path, monkeypatch):
    helper = tmp_path / "douyin.js"
    helper.write_text("// helper", encoding="utf-8")
    _disable_browser_detail(monkeypatch)
    monkeypatch.setattr("app.adapters.douyin.shutil.which", lambda name: "node")
    monkeypatch.setattr(
        "app.adapters.douyin.run_command",
        lambda *args, **kwargs: (_ for _ in ()).throw(VividError("helper parser broke")),
    )
    monkeypatch.setattr("app.adapters.douyin.load_douyin_cookies", lambda: {})
    monkeypatch.setattr(
        "app.adapters.douyin.create_anonymous_douyin_session",
        lambda source: (_ for _ in ()).throw(VividError("no anonymous session")),
    )

    try:
        DouyinAdapter(helper).download_media("https://v.douyin.com/abc/", tmp_path)
    except VividError as exc:
        message = str(exc)
        assert "browser" in message
        assert "helper parser broke" in message
        assert "no anonymous session" in message
    else:
        raise AssertionError("exhausted fallbacks should raise a combined VividError")


def test_ytdlp_extra_headers_are_converted():
    options = _extra_args_to_options(
        ["--add-header", "Referer: https://www.bilibili.com/", "--add-header", "Cookie: SESSDATA=abc"],
    )
    assert options["http_headers"]["Referer"] == "https://www.bilibili.com/"
    assert options["http_headers"]["Cookie"] == "SESSDATA=abc"


def test_ytdlp_adapter_uses_python_library(tmp_path, monkeypatch):
    captured = {}
    outdir = tmp_path / "media" / "generic"
    outdir.mkdir(parents=True, exist_ok=True)
    target = outdir / "demo.mp4"
    target.write_text("ok", encoding="utf-8")

    class FakeYoutubeDL:
        def __init__(self, options):
            captured["options"] = options

        def __enter__(self):
            return self

        def __exit__(self, exc_type, exc, tb):
            return False

        def download(self, sources):
            captured["sources"] = sources

    monkeypatch.setattr("app.adapters.ytdlp.YoutubeDL", FakeYoutubeDL)

    result = YtDlpAdapter().download_media("https://example.com/video", tmp_path)

    assert result == target
    assert captured["sources"] == ["https://example.com/video"]
    assert captured["options"]["format"] == "best"
