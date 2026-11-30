"""Sentence-aware chunking so each generated chunk stays inside F5-TTS's 30 s window."""

from __future__ import annotations

import re

_SENTENCE_SPLIT = re.compile(r"(?<=[.!?])[\"')\]]*\s+")
_CLAUSE_SPLIT = re.compile(r"(?<=[,;:])\s+")


def _nbytes(s: str) -> int:
    return len(s.encode("utf-8"))


def split_sentences(text: str) -> list[str]:
    return [s.strip() for s in _SENTENCE_SPLIT.split(text.strip()) if s and s.strip()]


def _split_long(sentence: str, max_bytes: int) -> list[str]:
    if _nbytes(sentence) <= max_bytes:
        return [sentence]
    pieces: list[str] = []
    for clause in _CLAUSE_SPLIT.split(sentence):
        if _nbytes(clause) <= max_bytes:
            pieces.append(clause)
            continue
        cur = ""
        for word in clause.split():
            cand = f"{cur} {word}".strip()
            if cur and _nbytes(cand) > max_bytes:
                pieces.append(cur)
                cur = word
            else:
                cur = cand
        if cur:
            pieces.append(cur)
    # re-pack clauses greedily
    out: list[str] = []
    for p in pieces:
        if out and _nbytes(out[-1] + " " + p) <= max_bytes:
            out[-1] = out[-1] + " " + p
        else:
            out.append(p)
    return out


def chunk_text(text: str, max_bytes: int = 200) -> list[str]:
    """Pack sentences into chunks of at most ``max_bytes`` UTF-8 bytes.

    Long sentences are split at clause punctuation, then at word boundaries.
    A very short trailing chunk is merged into its predecessor when it fits
    within 125 % of the budget (very short generations are unstable).
    """
    max_bytes = max(20, int(max_bytes))
    chunks: list[str] = []
    cur = ""
    for sentence in split_sentences(text):
        for piece in _split_long(sentence, max_bytes):
            if not cur:
                cur = piece
            elif _nbytes(cur + " " + piece) <= max_bytes:
                cur = cur + " " + piece
            else:
                chunks.append(cur)
                cur = piece
    if cur:
        chunks.append(cur)
    if len(chunks) >= 2 and _nbytes(chunks[-1]) < 0.25 * max_bytes and \
            _nbytes(chunks[-2] + " " + chunks[-1]) <= 1.25 * max_bytes:
        tail = chunks.pop()  # pop first: `chunks[-2] = ... + chunks.pop()` would assign to the wrong index
        chunks[-1] = chunks[-1] + " " + tail
    return chunks
