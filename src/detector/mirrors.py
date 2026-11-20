"""Mirror prompts for YouTube transcripts, and post-processing filters.

Adapted from the mirror-prompting method in Pangram's technical report
(arXiv 2402.14873): for each human document, ask an LLM for a document of the
same kind, topic and length, then strip or discard the obvious AI tells so the
classifier can't learn them as shortcuts.

Two strategies (picked at random per text, for variety):

  "title"     Double prompt. 1) "What is a good title for this video?" given
              the transcript. 2) "Write the script for <video type> titled
              <title>, about N words."
  "continue"  Give the opening words of the transcript and ask the LLM to
              continue the script. This steers it toward the original's style,
              which makes the AI examples harder and the learning signal stronger.

Pure functions only (no torch), so they can be unit-tested.
"""
from __future__ import annotations

import re

# What kind of video to ask for. Two columns drive it (see domains.py):
#
#   domain  the video's YouTube category (from the YouTube Data API), or "unknown"
#   format  an explicit format read from the title (tutorial, review, ...), or blank
#
# The category sets the base description. Categories describe TOPIC more than
# format, so each one lists the formats it usually covers; when the title states
# a format outright, that replaces the list.
#
# category: (short description, typical formats)
CATEGORY_STYLES = {
    "Education": ("an educational YouTube video", "a lesson, an explainer, a lecture or a how-to"),
    "Science & Technology": ("a science and technology YouTube video",
                             "an explainer, a tech walkthrough or a product discussion"),
    "Howto & Style": ("a how-to and style YouTube video", "a tutorial, a craft or beauty walkthrough, or a DIY project"),
    "News & Politics": ("a news and politics YouTube video",
                        "a news report, political commentary or an interview"),
    "People & Blogs": ("a personal YouTube video", "a vlog, a personal story or a casual talk to the camera"),
    "Gaming": ("a gaming YouTube video", "gameplay commentary, a let's play or a gaming discussion"),
    "Entertainment": ("an entertainment YouTube video", "commentary, a reaction, a challenge or a show segment"),
    "Comedy": ("a comedy YouTube video", "a sketch, a stand-up bit or a funny story told to the camera"),
    "Sports": ("a sports YouTube video", "game analysis, highlights commentary or a training session"),
    "Film & Animation": ("a film and animation YouTube video",
                         "a film discussion, a narrated animation or behind-the-scenes talk"),
    "Nonprofits & Activism": ("a nonprofit or activism YouTube video",
                              "a talk, an awareness message or a campaign update"),
    "Autos & Vehicles": ("a cars and vehicles YouTube video",
                         "a car review, a repair walkthrough or a driving vlog"),
    "Travel & Events": ("a travel and events YouTube video",
                        "a travel vlog, a destination guide or event coverage"),
    "Pets & Animals": ("a pets and animals YouTube video",
                       "a pet vlog, animal care advice or a wildlife narration"),
    "Music": ("a music YouTube video", "a music lesson, a gear demo or a musician talking to the camera"),
}
UNKNOWN_DOMAIN = "unknown"          # deleted/private videos: no category available
DEFAULT_STYLE = "a YouTube video"

# Formats a title can state outright (assigned by domains.format_from_title).
FORMAT_PHRASES = {
    "tutorial": "a step-by-step tutorial in which the host walks the viewer through the steps",
    "review": "a review in which the host gives their honest opinion",
    "lecture": "a recorded lecture or talk given to a live audience",
    "listicle": "a countdown or list video (for example \"top 10\" or \"7 things\")",
    "narration": "narrated storytelling by a single voiceover narrator",
    "unscripted": "casual, unscripted talk, the way people really speak when not reading from a script",
    "news": "a news report or commentary on a current story",
}

# The single lists of valid values. domains.py only assigns these, and
# generate_mirrors.py warns about anything else found in the data.
DOMAINS = tuple(CATEGORY_STYLES) + (UNKNOWN_DOMAIN,)
FORMATS = tuple(FORMAT_PHRASES)

_CATEGORY_LOOKUP = {k.lower(): v for k, v in CATEGORY_STYLES.items()}

SPOKEN_ONLY = ("Write only the words that are spoken aloud in the video. Do not include a title, word count, "
               "scene or camera directions, sound or music cues, timestamps, speaker labels, or anything "
               "besides the spoken words.")

STRATEGIES = ("title", "continue", "casual")
DEFAULT_STRATEGIES = ("title", "continue")

# "casual": like "title", but asks for loose, spoken delivery. Real AI scripts are
# sometimes requested this way ("make it sound natural"), and it gives the
# classifier REAL AI text with fillers, instead of only synthetic filler insertion.
CASUAL_DELIVERY = ("Write it the way the host would actually talk off the cuff, not like a polished script: "
                   "natural spoken rhythm, run-on sentences, small self-corrections, and the occasional "
                   "filler like \"um\", \"uh\", \"you know\" or \"like\" where a real person would use one.")

# Human chunks from the middle of a video have no intro or sign-off. If every
# AI mirror were a complete script, the classifier could learn
# "has an intro/outro = AI". So the prompt asks for the matching section.
PART_INSTRUCTIONS = {
    "full": "",
    "start": " This is only the opening section of a longer video, so begin the video but do not wrap up "
             "or sign off.",
    "middle": " This is a section from the middle of a longer video: it continues from earlier parts and is "
              "followed by more, so do not include an introduction, greeting, recap, or sign-off.",
    "end": " This is the final section of a longer video: it follows earlier parts, so do not include an "
           "introduction or greeting.",
}
_PART_NOUN = {"full": "the script", "start": "the opening section of the script",
              "middle": "a section from the middle of the script", "end": "the final section of the script"}


def _clean_value(v) -> str:
    """Lower-cased string, or '' for None/NaN/blank."""
    if v is None or (isinstance(v, float) and v != v):
        return ""
    return str(v).strip().lower()


def style_for(domain, fmt=None) -> str:
    """Video description for the prompt, e.g.
    ('Gaming', None)     -> 'a gaming YouTube video, such as gameplay commentary, a let's play or ...'
    ('Gaming', 'review') -> 'a gaming YouTube video, made as a review in which the host ...'
    ('unknown', 'review')-> 'a YouTube video, made as a review in which the host ...'"""
    short, examples = _CATEGORY_LOOKUP.get(_clean_value(domain), (DEFAULT_STYLE, None))
    phrase = FORMAT_PHRASES.get(_clean_value(fmt))
    if phrase:
        return f"{short}, made as {phrase}"
    return f"{short}, such as {examples}" if examples else short


def target_words(text: str, cap: int = 900) -> int:
    """Match the original's length (rounded), capped so small models can finish."""
    n = len(str(text).split())
    return int(min(max(50, round(n, -1)), cap))


def max_new_tokens_for(n_words: int) -> int:
    return int(n_words * 1.6) + 64


def _excerpt(text: str, n_words: int) -> str:
    words = str(text).split()
    return " ".join(words[:n_words]) + (" ..." if len(words) > n_words else "")


# --------------------------------------------------------------------- prompts
def title_messages(transcript: str, max_words: int = 300) -> list[dict]:
    """Step 1 of the double prompt."""
    return [{"role": "user", "content":
             "What is a good title for this YouTube video, based on its transcript?\n\n"
             f"<transcript>\n{_excerpt(transcript, max_words)}\n</transcript>\n\n"
             "Only give the title in your response."}]


def _part(position: str) -> tuple[str, str]:
    if position not in PART_INSTRUCTIONS:
        raise ValueError(f"position must be one of {list(PART_INSTRUCTIONS)}, got {position!r}")
    return _PART_NOUN[position], PART_INSTRUCTIONS[position]


def script_from_title_messages(transcript: str, title: str, domain, n_words: int,
                               position: str = "full", fmt=None, casual: bool = False) -> list[dict]:
    """Step 2 of the double prompt. Includes step 1's exchange as chat history."""
    noun, part = _part(position)
    delivery = f" {CASUAL_DELIVERY}" if casual else ""
    return title_messages(transcript) + [
        {"role": "assistant", "content": title},
        {"role": "user", "content":
         f"Write {noun} for {style_for(domain, fmt)}, titled \"{title}\". "
         f"Make it around {n_words} words long.{part}{delivery} {SPOKEN_ONLY}"},
    ]


def continue_messages(transcript: str, domain, n_words: int, opening_words: int = 25,
                      position: str = "full", fmt=None) -> list[dict]:
    """Excerpt-continuation prompt: start from the original's opening words."""
    noun, part = _part(position)
    opening = " ".join(str(transcript).split()[:opening_words])
    return [{"role": "user", "content":
             f"Write {noun} for {style_for(domain, fmt)}. Start with these words: \"{opening}\" and "
             f"continue from there. Make it around {n_words} words long.{part} {SPOKEN_ONLY}"}]


# ----------------------------------------------------------- post-processing
_PREAMBLE = re.compile(
    r"^\s*(?:sure|certainly|of course|absolutely|okay|ok|great|here(?:'s| is| are))\b[^\n]*"
    r"(?:script|video|title|transcript|version|draft)[^\n]*\n+", re.IGNORECASE)
_TITLE_LINE = re.compile(r"^\s*(?:#+\s*|title\s*:|\*\*[^*\n]{1,120}\*\*[ \t]*(?=\n))[^\n]*\n+", re.IGNORECASE)
_SPEAKER_LABEL = re.compile(
    r"^\s*\**\s*(?:narrator|host|speaker(?:\s*\d+)?|voice\s*-?\s*over|vo|presenter|announcer)\s*\**\s*"
    r"(?:\([^)]*\))?\s*:\s*\**", re.IGNORECASE | re.MULTILINE)
_DIRECTION_LINE = re.compile(
    r"^\s*(?:\[[^\]]*\]|\([^)]*\)|(?:intro|outro|scene\s*\d*|segment\s*\d*|cut to|fade (?:in|out)|"
    r"b-?roll|on[- ]screen(?: text)?|end screen|music)\s*[:\-–—][^\n]*|-{3,}|\*{3,})\s*$",
    re.IGNORECASE | re.MULTILINE)
_INLINE_DIRECTION = re.compile(r"\[[^\]]*\]|\((?:[^)]*\b(?:pause|beat|music|sfx|sound|cut|visual|"
                               r"on[- ]screen|b-?roll|laugh\w*|smil\w*|gestur\w*)\b[^)]*)\)", re.IGNORECASE)
_MARKDOWN = re.compile(r"\*\*|__|^\s*[-*•]\s+", re.MULTILINE)
_OUTRO = re.compile(
    r"\n+\s*(?:\(?word count|let me know|i hope this|feel free to|note:|this script)[^\n]*\s*$", re.IGNORECASE)

# Still present after cleaning -> discard the sample rather than risk a shortcut.
_RESIDUAL_TELLS = re.compile(
    r"word count|here(?:'s| is) (?:the|a|your) (?:script|video)|\[|\]|\*\*|^#|as an ai\b",
    re.IGNORECASE | re.MULTILINE)
# Specific refusal phrasings only - "I can't believe..." is normal speech.
_REFUSAL = re.compile(
    r"\b(?:i'?m sorry, but|i am sorry, but|i can(?:no|')t (?:help|write|create|assist|fulfill|provide|comply)|"
    r"i'?m (?:not able|unable) to (?:help|write|create)|as an ai\b)", re.IGNORECASE)


# Small models sometimes loop ("this edge first this edge first ..."). Measured
# on 100 YouTube-Commons transcripts (first 400 words): median 0.005, p99 0.07,
# max 0.21 of 4-grams are repeats; a SmolLM2 loop scored 0.75. 0.30 sits well
# above normal speech, so only degenerate output is dropped.
MAX_REPETITION = 0.30


def repetition_ratio(text: str, n: int = 4) -> float:
    """Share of word n-grams that repeat an earlier one (0 = none, near 1 = a loop)."""
    words = str(text).lower().split()
    grams = [tuple(words[i:i + n]) for i in range(len(words) - n + 1)]
    return 1 - len(set(grams)) / len(grams) if grams else 0.0


def clean_title(raw: str) -> str:
    line = next((ln for ln in str(raw).splitlines() if ln.strip()), "")
    line = re.sub(r"^\s*(?:#+\s*|title\s*:\s*|\*\*)", "", line, flags=re.IGNORECASE)
    return line.strip().strip("*").strip().strip('"“”').strip().rstrip(".")


def clean_script(raw: str, min_words: int = 30,
                 max_repetition: float = MAX_REPETITION) -> tuple[str | None, str]:
    """Strip common AI tells from a generated script.
    Returns (text, "ok") or (None, reason) when the sample should be discarded."""
    text = str(raw).replace("\r\n", "\n").strip()
    if _REFUSAL.search(text[:250]):
        return None, "refusal"

    for _ in range(3):   # a preamble can be followed by a title line, etc.
        before = text
        text = _PREAMBLE.sub("", text, count=1)
        text = _TITLE_LINE.sub("", text, count=1)
        if text == before:
            break
    text = _OUTRO.sub("", text)
    text = _DIRECTION_LINE.sub("", text)
    text = _SPEAKER_LABEL.sub("", text)
    text = _INLINE_DIRECTION.sub(" ", text)
    text = _MARKDOWN.sub("", text)
    text = re.sub(r"[ \t]+", " ", text)
    text = re.sub(r"\n{3,}", "\n\n", text).strip().strip('"').strip()
    # Output that hit the token limit can end mid-word ("...the Narr"). Human
    # chunks are cut at word boundaries, so drop a possibly-partial last word.
    if text and not re.search(r"[.!?\"'”)]$", text):
        text = text.rsplit(maxsplit=1)[0] if len(text.split()) > 1 else text

    if _RESIDUAL_TELLS.search(text):
        return None, "residual_tell"
    if len(text.split()) < min_words:
        return None, "too_short"
    if repetition_ratio(text) > max_repetition:
        return None, "repetitive"
    return text, "ok"
