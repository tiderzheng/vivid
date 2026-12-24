from __future__ import annotations

import os

import pytest

from app.utils.proxy_env import normalize_no_proxy, normalize_no_proxy_environment


@pytest.mark.parametrize(
    ("raw", "expected"),
    [
        ("localhost,127.0.0.1,::1,[::1]", "localhost,127.0.0.1,::1"),
        ("[::1]", "::1"),
        ("[2001:db8::1]", "2001:db8::1"),
        ("[::1],localhost,[2001:db8::1],localhost", "::1,localhost,2001:db8::1"),
        ("[::1],[::1],::1,[2001:db8::1]", "::1,2001:db8::1"),
        (
            "[::FFFF:127.0.0.1],::ffff:127.0.0.1,*.internal",
            "::FFFF:127.0.0.1,*.internal",
        ),
        (
            "[2001:0db8:0000:0000:0000:0000:0000:0001]",
            "2001:0db8:0000:0000:0000:0000:0000:0001",
        ),
        ("  localhost ,  [::1] ,, [2001:db8::1] , localhost ", "localhost,::1,2001:db8::1"),
    ],
)
def test_normalize_no_proxy_unwraps_bracketed_ipv6_and_dedupes(raw, expected):
    assert normalize_no_proxy(raw) == expected
    # Idempotent: a second pass is a no-op.
    assert normalize_no_proxy(expected) == expected


@pytest.mark.parametrize(
    "value",
    [
        "",
        None,
        "   ",
        "localhost",
        "localhost,127.0.0.1,*.local,*.internal:8080",
        "::1,2001:db8::1,::",
        "localhost,127.0.0.1,::1",
        # Not bare bracketed IPv6 literals: left untouched.
        "[::1]:8080",
        "[fe80::1%eth0]",
        "[localhost]",
        "[gggg::1]",
        "http://[::1]",
        "[]",
        "[::1",
        "::1]",
    ],
)
def test_normalize_no_proxy_leaves_empty_normal_and_other_values_unchanged(value):
    expected = "" if value is None or not value.strip() else value
    assert normalize_no_proxy(value) == expected


def test_normalize_no_proxy_environment_only_rewrites_existing_no_proxy_keys():
    environ = {
        "NO_PROXY": "localhost,127.0.0.1,::1,[::1]",
        "HTTP_PROXY": "http://127.0.0.1:18080",
        "HTTPS_PROXY": "http://127.0.0.1:18080",
        "ALL_PROXY": "socks5://127.0.0.1:11080",
        "UNRELATED": "[::1]",
    }

    changed = normalize_no_proxy_environment(environ)

    assert changed == {"NO_PROXY": "localhost,127.0.0.1,::1"}
    assert environ == {
        "NO_PROXY": "localhost,127.0.0.1,::1",
        "HTTP_PROXY": "http://127.0.0.1:18080",
        "HTTPS_PROXY": "http://127.0.0.1:18080",
        "ALL_PROXY": "socks5://127.0.0.1:11080",
        "UNRELATED": "[::1]",
    }


def test_normalize_no_proxy_environment_handles_lowercase_and_both_variants():
    lowercase_only = {
        "no_proxy": "localhost,[::1],127.0.0.1,[::1]",
        "https_proxy": "http://127.0.0.1:18080",
    }
    assert normalize_no_proxy_environment(lowercase_only) == {"no_proxy": "localhost,::1,127.0.0.1"}
    assert lowercase_only["https_proxy"] == "http://127.0.0.1:18080"

    both = {
        "NO_PROXY": "localhost,[::1]",
        "no_proxy": "[2001:db8::1],[2001:db8::1]",
        "HTTPS_PROXY": "http://127.0.0.1:18080",
    }
    assert normalize_no_proxy_environment(both) == {
        "NO_PROXY": "localhost,::1",
        "no_proxy": "2001:db8::1",
    }
    assert both["HTTPS_PROXY"] == "http://127.0.0.1:18080"


def test_normalize_no_proxy_environment_noop_cases_do_not_add_or_remove_keys():
    normal = {
        "NO_PROXY": "localhost,127.0.0.1,::1,*.internal",
        "no_proxy": "localhost,127.0.0.1,::1,*.internal",
        "HTTPS_PROXY": "http://127.0.0.1:18080",
    }
    snapshot = dict(normal)
    assert normalize_no_proxy_environment(normal) == {}
    assert normal == snapshot

    empty = {"NO_PROXY": "", "no_proxy": "localhost"}
    assert normalize_no_proxy_environment(empty) == {}
    assert empty == {"NO_PROXY": "", "no_proxy": "localhost"}

    missing: dict[str, str] = {"HTTPS_PROXY": "http://127.0.0.1:18080"}
    assert normalize_no_proxy_environment(missing) == {}
    assert missing == {"HTTPS_PROXY": "http://127.0.0.1:18080"}


def test_normalize_no_proxy_environment_updates_process_environ_in_place(monkeypatch):
    bad = "localhost,127.0.0.1,::1,[::1]"
    monkeypatch.setenv("NO_PROXY", bad)
    monkeypatch.setenv("no_proxy", bad)
    monkeypatch.setenv("HTTPS_PROXY", "http://127.0.0.1:18080")

    changed = normalize_no_proxy_environment()

    assert "NO_PROXY" in changed
    assert set(changed) <= {"NO_PROXY", "no_proxy"}
    assert all(value == "localhost,127.0.0.1,::1" for value in changed.values())
    assert os.environ["NO_PROXY"] == "localhost,127.0.0.1,::1"
    assert os.environ.get("no_proxy") == "localhost,127.0.0.1,::1"
    assert os.environ["HTTPS_PROXY"] == "http://127.0.0.1:18080"
    # Already normalised: second call is a no-op.
    assert normalize_no_proxy_environment() == {}
