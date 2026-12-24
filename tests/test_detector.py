from app.pipeline.detector import detect_platform


def test_detect_bilibili():
    assert detect_platform("https://www.bilibili.com/video/BV1xx") == "bilibili"


def test_detect_local(tmp_path):
    sample = tmp_path / "demo.mp4"
    sample.write_text("x", encoding="utf-8")
    assert detect_platform(str(sample)) == "local"


# --------------------------------------------------------------------------- t43: missing local paths
import pytest


@pytest.mark.parametrize(
    "source",
    [
        r"D:\\no_such_dir\\no_such_media_file.mp4",
        "D:/no_such_dir/no_such_media_file.mp4",
        "d:\\missing.mkv",
        r"\\server\share\missing.mp4",
        "relative/missing.webm",
        r"relative\\missing.avi",
        "./missing.mov",
        "missing_clip.MP4",
        "subdir/missing_audio.MP3",
        "missing_audio.wav",
        "missing_clip.flv",
    ],
)
def test_detect_missing_local_path_shapes_as_local(source):
    assert detect_platform(source) == "local"


@pytest.mark.parametrize(
    "source, expected",
    [
        ("https://www.bilibili.com/video/BV1xx", "bilibili"),
        ("https://b23.tv/av123", "bilibili"),
        ("https://v.douyin.com/abc/", "douyin"),
        ("https://youtu.be/abcdef", "youtube"),
        ("https://example.com/watch?v=abc", "generic"),
        ("https://cdn.example.com/media/missing.mp4", "generic"),
        ("http://127.0.0.1:8000/video.mp4", "generic"),
        ("BV1xxnotapath", "generic"),
        ("fake://ok", "generic"),
        ("plain-token-without-separators", "generic"),
    ],
)
def test_detect_urls_and_bare_tokens_are_not_local(source, expected):
    assert detect_platform(source) == expected


def test_forced_platform_still_wins_for_missing_local_path(tmp_path):
    missing = tmp_path / "missing.mp4"
    assert detect_platform(str(missing), "local") == "local"
    assert detect_platform(str(missing), "bilibili") == "bilibili"
