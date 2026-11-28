from __future__ import annotations

from app.utils.article_formatting import format_calibrated_article


def test_format_calibrated_article_splits_long_chinese_paragraph():
    text = (
        "这是第一部分的完整句子，说明背景和核心问题。"
        "这是第二部分的完整句子，继续展开视频里提到的事实和观点。"
        "这是第三部分的完整句子，用来补充重要细节和上下文。"
        "这是第四部分的完整句子，说明相关人物的态度和判断。"
        "这是第五部分的完整句子，进一步解释为什么这个问题值得关注。"
        "这是第六部分的完整句子，总结前面内容并进入下一层分析。"
        "这是第七部分的完整句子，提供新的观察角度。"
        "这是第八部分的完整句子，强调读者应该如何理解这段内容。"
        "这是第九部分的完整句子，补充风险和限制。"
        "这是第十部分的完整句子，收束整段文章。"
    )

    formatted = format_calibrated_article(text, language="zh")

    paragraphs = formatted.split("\n\n")
    assert len(paragraphs) >= 2
    assert all(paragraph.strip() for paragraph in paragraphs)
    assert "".join(paragraphs) == text


def test_format_calibrated_article_preserves_headings_and_lists():
    text = (
        "一、背景\n"
        "这是背景段落第一句。\n"
        "这是背景段落第二句。\n"
        "- 要点一\n"
        "- 要点二\n"
        "二、分析\n"
        "这是分析段落。"
    )

    formatted = format_calibrated_article(text, language="zh")

    assert "一、背景\n\n这是背景段落第一句。这是背景段落第二句。" in formatted
    assert "\n\n- 要点一\n\n- 要点二\n\n" in formatted
    assert formatted.endswith("二、分析\n\n这是分析段落。")


def test_format_calibrated_article_splits_long_english_paragraph():
    sentence = (
        "This paragraph explains the calibrated transcript in a clearer editorial voice, "
        "while preserving the original facts and keeping the reader oriented."
    )
    text = " ".join([sentence] * 7)

    formatted = format_calibrated_article(text, language="en")

    paragraphs = formatted.split("\n\n")
    assert len(paragraphs) >= 2
    assert all(paragraph.strip().endswith(".") for paragraph in paragraphs)
