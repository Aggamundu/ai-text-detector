"""Transcript normalization.

YouTube captions come in two flavours: manual tracks (punctuated, capitalised)
and auto-generated ASR tracks (lowercase, almost no punctuation). If training
data mixes them unevenly, the model learns "punctuation = human" or
"clean text = AI" instead of authorship. So every text - human or AI, at
training AND at prediction time - is reduced to the same plain form:

    "[Music] So, today we're gonna talk about... WHY Rome fell!"
    -> "so today we're gonna talk about why rome fell"

The Chrome extension must apply exactly the same steps before sending text to
the model (see normalize_transcript's rules below - keep a TypeScript port in sync).
"""
from __future__ import annotations

import html
import re
import unicodedata

_MUSIC_NOTES = re.compile(r"[♩-♯]+")                 # ♩ ♪ ♫ ♬ ...
_BRACKET_TAGS = re.compile(r"\[[^\]]*\]")                      # [Music] [Applause] [Intro]
_SOUND_PARENS = re.compile(
    r"\((?:[^)]*\b(?:music|applause|laugh\w*|cheer\w*|inaudible|silence|sigh\w*|"
    r"pause|beat|clears throat|chuckl\w*|upbeat|intro|outro)\b[^)]*)\)", re.IGNORECASE)
_TIMESTAMPS = re.compile(r"\b\d{1,2}:\d{2}(?::\d{2})?\b")       # 1:23 or 01:02:03
_SPEAKER_CHANGE = re.compile(r">>+")                           # YouTube's speaker-change marker
_NOT_WORD = re.compile(r"[^\w\s']")                            # punctuation (keep apostrophes)
_STRAY_APOSTROPHE = re.compile(r"(?<!\w)'|'(?!\w)")             # quotes, not contractions
_SPACES = re.compile(r"\s+")


def normalize_transcript(text: str) -> str:
    """Lowercase, strip caption tags/timestamps/punctuation, collapse spaces.
    Idempotent: normalizing twice gives the same result."""
    t = html.unescape(str(text))
    t = unicodedata.normalize("NFKC", t).replace("’", "'").replace("‘", "'")
    t = _MUSIC_NOTES.sub(" ", t)
    t = _BRACKET_TAGS.sub(" ", t)
    t = _SOUND_PARENS.sub(" ", t)
    t = _TIMESTAMPS.sub(" ", t)
    t = _SPEAKER_CHANGE.sub(" ", t)
    t = t.lower()
    t = _NOT_WORD.sub(" ", t)
    t = _STRAY_APOSTROPHE.sub(" ", t)
    return _SPACES.sub(" ", t).strip()


_SENTENCE_END = re.compile(r"[.!?][\"'”)\]]*$")


def chunk_words(text: str, size: int = 350, min_words: int = 150,
                max_chunks: int | None = None, slack: float = 0.2) -> tuple[list[tuple[int, str]], int]:
    """Split a long transcript into roughly equal chunks of about `size` words.

    - Chunks are balanced (a 1,000-word text with size 350 gives 3 x ~333,
      not 350 + 350 + 300) and never shorter than `min_words` when avoidable.
    - If the text has punctuation (manual captions), each cut moves to the
      nearest sentence end within +/- `slack` of the ideal position.
    - With `max_chunks`, evenly spaced chunks are kept, so a 2-hour podcast
      doesn't outweigh 20 short videos.

    Returns ([(chunk_index, chunk_text), ...], total_chunks_before_sampling).
    """
    words = str(text).split()
    total = len(words)
    if total == 0:
        return [], 0
    n = max(1, round(total / size))
    if n > 1 and total / n < min_words:
        n = max(1, total // min_words)
    target = total / n

    cuts = [0]
    for k in range(1, n):
        ideal = round(k * target)
        lo, hi = max(cuts[-1] + 1, round(ideal - slack * target)), min(total - 1, round(ideal + slack * target))
        ends = [i + 1 for i in range(lo - 1, hi) if _SENTENCE_END.search(words[i])]
        cut = min(ends, key=lambda c: abs(c - ideal)) if ends else ideal
        cuts.append(max(cut, cuts[-1] + 1))
    cuts.append(total)
    chunks = [(i, " ".join(words[a:b])) for i, (a, b) in enumerate(zip(cuts, cuts[1:])) if b > a]

    if max_chunks and len(chunks) > max_chunks:
        if max_chunks == 1:
            keep = [0]
        else:
            keep = sorted({round(j * (len(chunks) - 1) / (max_chunks - 1)) for j in range(max_chunks)})
        chunks = [chunks[i] for i in keep]
    return chunks, n


def chunk_position(index, n_chunks) -> str:
    """'full' for an unchunked text, else 'start' / 'middle' / 'end'."""
    try:
        index, n_chunks = int(index), int(n_chunks)
    except (TypeError, ValueError):
        return "full"
    if n_chunks <= 1:
        return "full"
    return "start" if index == 0 else "end" if index == n_chunks - 1 else "middle"


NORMALIZERS = {None: lambda t: t, "none": lambda t: t, "transcript": normalize_transcript}


def get_normalizer(name: str | None):
    if name not in NORMALIZERS:
        raise ValueError(f"Unknown normalize mode {name!r}; choose from {[k for k in NORMALIZERS if k]}")
    return NORMALIZERS[name]
