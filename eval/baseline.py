"""The original prototype's text splitter, kept so the new one has something to beat.

A port of LangChain 0.0.100's RecursiveCharacterTextSplitter with the prototype's
settings: 800 characters, no overlap, and separators thrown away.
"""

from __future__ import annotations

SEPARATORS = ["\n\n", "\n", ".", "!", "?", ",", " ", ""]
CHUNK = 800


def split_text(text: str, separators: list[str] = SEPARATORS) -> list[str]:
    separator = next((s for s in separators if s == "" or s in text), separators[-1])
    pieces = text.split(separator) if separator else list(text)
    chunks: list[str] = []
    small: list[str] = []
    for piece in pieces:
        if len(piece) < CHUNK:
            small.append(piece)
            continue
        if small:
            chunks += _merge(small, separator)
            small = []
        chunks += split_text(piece, separators)
    if small:
        chunks += _merge(small, separator)
    return chunks


def _merge(pieces: list[str], separator: str) -> list[str]:
    chunks: list[str] = []
    current: list[str] = []
    total = 0
    for piece in pieces:
        if current and total + len(piece) >= CHUNK:
            if text := separator.join(current).strip():
                chunks.append(text)
            while total > 0:  # LangChain leaves trailing empty pieces behind; so do we
                total -= len(current.pop(0))
        current.append(piece)
        total += len(piece)
    if text := separator.join(current).strip():
        chunks.append(text)
    return chunks


def split_with_offsets(text: str) -> list[tuple[int, int]]:
    """Where each chunk sits in `text`."""
    spans, cursor = [], 0
    for chunk in split_text(text):
        start = text.find(chunk, cursor)
        start = start if start >= 0 else text.find(chunk)
        spans.append((start, start + len(chunk)))
        cursor = max(cursor, start + 1)
    return spans
