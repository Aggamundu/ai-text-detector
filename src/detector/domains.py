"""Assign each YouTube video its `domain` and `format` for the mirror prompts.

  domain  the video's YouTube category (Education, Gaming, ...) from the YouTube
          Data API, or "unknown" when the video has since been deleted.
  format  a format the TITLE states outright (tutorial, review, lecture, ...),
          or None. Categories describe topic more than format and are often
          picked carelessly, so an explicit title wins for the format; when the
          title says nothing, the category's typical formats are used instead.

The valid values live in ONE place, mirrors.py (CATEGORY_STYLES and
FORMAT_PHRASES); this module may only assign those (checked at import time).

Pure functions only, so they can be unit-tested.
"""
from __future__ import annotations

import re

from .mirrors import CATEGORY_STYLES, FORMATS, UNKNOWN_DOMAIN

# Checked in order; first match wins ("Lecture 3: how to ..." -> lecture).
TITLE_RULES: list[tuple[str, re.Pattern]] = [
    ("lecture", re.compile(r"\b(?:lecture|keynote|seminar|webinar|tedx?|commencement|sermon|symposium)\b", re.I)),
    ("listicle", re.compile(r"\btop\s*\d+\b|\b\d+\s+(?:things|ways|reasons|tips|facts|mistakes|signs|"
                            r"secrets|habits|best|worst|most)\b", re.I)),
    ("review", re.compile(r"\b(?:review|unboxing|hands[- ]on|first impressions?|worth it)\b", re.I)),
    ("tutorial", re.compile(r"\b(?:how to|tutorial|step[- ]by[- ]step|for beginners|lesson|introduction|"
                            r"intro to|guide|diy|walkthrough|course)\b", re.I)),
    # Storytelling with a narrator: documentaries, history, true crime, mysteries.
    ("narration", re.compile(r"\b(?:the story of|documentary|history of|true crime|rise and fall|"
                             r"what happened to|the mystery of|the truth about|untold story)\b", re.I)),
    # People talking off the cuff: vlogs, podcasts, streams, let's plays, Q&As.
    ("unscripted", re.compile(r"\b(?:vlogs?|podcast|livestream|live ?stream|streams?|let'?s play|gameplay|"
                              r"playthrough|q ?& ?a|storytime|story time|reacts?|reaction|rant|"
                              r"day in (?:the|my) life|get ready with me|grwm)\b", re.I)),
    ("news", re.compile(r"\b(?:news|breaking|headlines|press briefing)\b", re.I)),
]

_unknown = {f for f, _ in TITLE_RULES} - set(FORMATS)
if _unknown:   # fail loudly instead of silently getting no format instruction
    raise RuntimeError(f"domains.py assigns formats {sorted(_unknown)} that have no phrase in "
                       f"mirrors.FORMAT_PHRASES {list(FORMATS)}")

_CATEGORIES = {c.lower(): c for c in CATEGORY_STYLES}


def domain_for(yt_category) -> str:
    """Canonical YouTube category name, or 'unknown'."""
    if not isinstance(yt_category, str):
        return UNKNOWN_DOMAIN
    return _CATEGORIES.get(yt_category.strip().lower(), UNKNOWN_DOMAIN)


def format_from_title(title) -> str | None:
    if not isinstance(title, str):
        return None
    for fmt, pattern in TITLE_RULES:
        if pattern.search(title):
            return fmt
    return None
