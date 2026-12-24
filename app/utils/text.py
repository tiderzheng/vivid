from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path

from ..constants import VIDEO_EXTS

_BOUNDARY_PUNCTUATION = re.compile(r"[。！？!?.;；…]+")
_MIN_BOUNDARY_FRACTION = 0.5


@dataclass(slots=True)
class TextChunk:
    """A bounded slice of the original text; ``text == original[start:end]``."""

    index: int
    start: int
    end: int
    text: str
    total_chars: int


def trim_text(value: str, max_chars: int) -> str:
    if len(value) <= max_chars:
        return value
    return value[:max_chars].rstrip()


def trim_for_llm(text: str, max_chars: int) -> str:
    """Legacy single-pass clip. New long-form code must not use this without marking truncation."""
    text = text.strip()
    if len(text) <= max_chars:
        return text
    return text[:max_chars].rstrip() + "\n\n[TRUNCATED]"


def split_text_for_llm(text: str, max_chars: int) -> list[TextChunk]:
    """Split ``text`` into bounded, **non-overlapping** chunks that together cover every character.

    Contract (CONTRACT.md §5.2 #1): the transcript is cut at paragraph/sentence boundaries into
    non-overlapping, gap-free chunks of at most ``max_chars`` characters; every character belongs
    to exactly one chunk. ``TextChunk.text == text[start:end]`` for every chunk, and adjacent
    chunks satisfy ``next.start == previous.end`` (no duplicated and no skipped characters).

    - Each chunk is ``<= max_chars`` characters of the original text (no synthetic markers inside).
    - Boundaries prefer paragraph / line / sentence / whitespace breaks when one exists in the
      second half of the window, otherwise a hard cut is used so coverage never depends on
      punctuation being present.
    - Boundary context is preserved by choosing natural break points, never by duplicating text
      across chunks (adjacent chunks carry zero overlap).
    """
    max_chars = int(max_chars)
    if max_chars < 1:
        raise ValueError("max_chars must be >= 1")
    total = len(text)
    if total == 0:
        return []
    if total <= max_chars:
        return [TextChunk(index=0, start=0, end=total, text=text, total_chars=total)]

    chunks: list[TextChunk] = []
    start = 0
    index = 0
    while start < total:
        hard_end = min(start + max_chars, total)
        end = total if hard_end >= total else _find_chunk_boundary(text, start, hard_end)
        if end <= start:
            end = hard_end
        chunks.append(TextChunk(index=index, start=start, end=end, text=text[start:end], total_chars=total))
        if end >= total:
            break
        start = end
        index += 1
    return chunks


def _find_chunk_boundary(text: str, start: int, hard_end: int) -> int:
    window = text[start:hard_end]
    if len(window) <= 1:
        return hard_end
    min_cut = start + max(1, int(len(window) * _MIN_BOUNDARY_FRACTION))

    for separator, include in (("\n\n", 2), ("\n", 1)):
        position = window.rfind(separator)
        if position >= 0:
            cut = start + position + include
            if min_cut <= cut <= hard_end:
                return cut

    last_punct: int | None = None
    for match in _BOUNDARY_PUNCTUATION.finditer(window):
        if start + match.end() >= min_cut:
            last_punct = start + match.end()
    if last_punct is not None and min_cut <= last_punct <= hard_end:
        return last_punct

    stripped = window.rstrip()
    if len(stripped) < len(window):
        whitespace_cut = start + len(stripped)
        if min_cut <= whitespace_cut <= hard_end:
            return whitespace_cut
    for position in range(len(window) - 1, -1, -1):
        if window[position].isspace():
            cut = start + position + 1
            if min_cut <= cut <= hard_end:
                return cut
    return hard_end


def clean_transcript(text: str) -> str:
    text = text.replace("\r\n", "\n").replace("\r", "\n")
    # Some Chinese ASR models return one Han character per token and join every
    # token with a space.  Keep normal word boundaries, but collapse spaces that
    # only separate adjacent Han characters so transcripts and fallback titles
    # remain readable.
    text = re.sub(r"(?<=[\u3400-\u9fff])\s+(?=[\u3400-\u9fff])", "", text)
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()


def sentence_split(text: str) -> list[str]:
    raw_parts = re.split(r"(?<=[。！？!?\.])\s+|\n+", text)
    return [part.strip() for part in raw_parts if part.strip()]


def is_video_file(path: Path) -> bool:
    return path.suffix.lower() in VIDEO_EXTS
