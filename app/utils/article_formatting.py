from __future__ import annotations

import re


_HEADING_RE = re.compile(r"^(#{1,6}\s+|[一二三四五六七八九十]+[、.．]\s*|第[一二三四五六七八九十\d]+[章节部分][：:、.]?\s*).+")
_LIST_RE = re.compile(r"^(\s*[-*+]\s+|\s*\d+[.)、]\s+).+")
_CN_SENTENCE_RE = re.compile(r"(?<=[。！？；])(?=[^”’])|(?<=[。！？；][”’])")
_EN_SENTENCE_RE = re.compile(r"(?<=[.!?;])\s+")


def format_calibrated_article(text: str, *, language: str = "zh") -> str:
    normalized = _normalize_article_text(text)
    if not normalized:
        return ""
    paragraphs = _split_initial_paragraphs(normalized)
    formatted: list[str] = []
    for paragraph in paragraphs:
        for item in _split_structured_paragraph(paragraph, language=language):
            item = item.strip()
            if item:
                formatted.append(item)
    return "\n\n".join(formatted).strip()


def _normalize_article_text(text: str) -> str:
    value = (text or "").replace("\r\n", "\n").replace("\r", "\n")
    value = value.replace("\u3000", " ")
    value = re.sub(r"[ \t]+\n", "\n", value)
    value = re.sub(r"\n[ \t]+", "\n", value)
    value = re.sub(r"\n{3,}", "\n\n", value)
    return value.strip()


def _split_initial_paragraphs(text: str) -> list[str]:
    blocks = [block.strip() for block in re.split(r"\n\s*\n", text) if block.strip()]
    if len(blocks) > 1:
        return blocks
    lines = [line.strip() for line in text.splitlines() if line.strip()]
    if len(lines) > 1:
        return _merge_wrapped_lines(lines)
    return [text]


def _merge_wrapped_lines(lines: list[str]) -> list[str]:
    paragraphs: list[str] = []
    current: list[str] = []
    for line in lines:
        if _is_standalone_boundary(line):
            if current:
                paragraphs.append(_join_wrapped_lines(current))
                current = []
            paragraphs.append(line)
            continue
        current.append(line)
    if current:
        paragraphs.append(_join_wrapped_lines(current))
    return paragraphs


def _split_structured_paragraph(paragraph: str, *, language: str) -> list[str]:
    if _is_standalone_boundary(paragraph):
        return [paragraph]
    if language.lower().startswith("en"):
        return _split_long_english_paragraph(paragraph)
    return _split_long_chinese_paragraph(paragraph)


def _split_long_chinese_paragraph(paragraph: str) -> list[str]:
    sentences = [item.strip() for item in _CN_SENTENCE_RE.split(paragraph) if item.strip()]
    if len(paragraph) <= 220 and len(sentences) <= 5:
        return [paragraph]
    return _pack_sentences(sentences, target_chars=180, max_sentences=4)


def _split_long_english_paragraph(paragraph: str) -> list[str]:
    sentences = [item.strip() for item in _EN_SENTENCE_RE.split(paragraph) if item.strip()]
    if len(paragraph) <= 520 and len(sentences) <= 5:
        return [paragraph]
    return _pack_sentences(sentences, target_chars=360, max_sentences=4)


def _pack_sentences(sentences: list[str], *, target_chars: int, max_sentences: int) -> list[str]:
    if len(sentences) <= 1:
        return sentences
    paragraphs: list[str] = []
    current = ""
    sentence_count = 0
    for sentence in sentences:
        separator = "" if _is_cjk_join(current, sentence) else " "
        candidate = f"{current}{separator}{sentence}".strip() if current else sentence
        if current and (len(candidate) > target_chars or sentence_count >= max_sentences):
            paragraphs.append(current)
            current = sentence
            sentence_count = 1
        else:
            current = candidate
            sentence_count += 1
    if current:
        paragraphs.append(current)
    return paragraphs or sentences


def _is_standalone_boundary(line: str) -> bool:
    return bool(_HEADING_RE.match(line) or _LIST_RE.match(line))


def _join_wrapped_lines(lines: list[str]) -> str:
    current = ""
    for line in lines:
        line = line.strip()
        if not line:
            continue
        separator = "" if _is_cjk_join(current, line) else " "
        current = f"{current}{separator}{line}".strip() if current else line
    return current


def _is_cjk_join(left: str, right: str) -> bool:
    if not left or not right:
        return True
    return bool(re.search(r"[\u4e00-\u9fff]$", left) or re.match(r"^[\u4e00-\u9fff]", right))
