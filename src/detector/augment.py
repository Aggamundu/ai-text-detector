"""Training-data augmentation that removes surface shortcuts.

Spoken human transcripts have fillers ("um", "uh", "you know") and caption-style
digits ("25"); AI mirrors are clean written text with number words ("twenty
five"). A model can separate the two on those cues alone, then miss an AI script
that someone read aloud with a few stumbles. So, on TRAINING rows only:

  * some AI rows get fillers and small disfluencies inserted,
  * some AI rows get number words turned into digits,
  * some human rows get their fillers removed,

so neither class owns either cue. Val/test are never touched.
"""
from __future__ import annotations

import random
import re

import pandas as pd

FILLERS = ["um"] * 30 + ["uh"] * 30 + ["you know"] * 10 + ["like"] * 8 + ["i mean"] * 6 + \
          ["so"] * 6 + ["right"] * 5 + ["okay so"] * 5
STRIP_RE = re.compile(r"\b(?:u+m+|u+h+|e+rm+|uhm+)\b[,.]?\s*|\byou know,?\s+", re.I)

UNITS = {w: i for i, w in enumerate(
    "zero one two three four five six seven eight nine ten eleven twelve thirteen fourteen fifteen "
    "sixteen seventeen eighteen nineteen".split())}
TENS = {w: 10 * i for i, w in enumerate("_ _ twenty thirty forty fifty sixty seventy eighty ninety".split()) if w != "_"}
SCALES = {"hundred": 100, "thousand": 1_000, "million": 1_000_000, "billion": 1_000_000_000}
_WORD = re.compile(r"^([\"'(\[]*)([A-Za-z]+(?:-[A-Za-z]+)?)([^A-Za-z]*)$")


def insert_fillers(text: str, rate: float, rng: random.Random) -> str:
    """Insert a filler before roughly `rate` of the words, and repeat a word now and then."""
    out = []
    for i, w in enumerate(text.split()):
        if i and rng.random() < rate:
            out.append(rng.choice(FILLERS))
        if i and rng.random() < rate / 4:      # "the the", "i i": a common speech stumble
            out.append(w.strip(".,!?;:").lower())
        out.append(w)
    return " ".join(out)


def strip_fillers(text: str) -> str:
    return re.sub(r"\s+", " ", STRIP_RE.sub("", text)).strip()


def _number_value(words: list[str]) -> int | None:
    total, current, seen = 0, 0, False
    for w in words:
        if w in UNITS:
            current += UNITS[w]
        elif w in TENS:
            current += TENS[w]
        elif w == "hundred":
            current = max(current, 1) * 100
        elif w in SCALES:
            total += max(current, 1) * SCALES[w]
            current = 0
        else:
            return None
        seen = True
    return total + current if seen else None


def numbers_to_digits(text: str) -> str:
    """'twenty five people' -> '25 people', 'two hundred and ten' -> '210'.
    Like captions, lone small numbers ('one of the', 'two things') stay words."""
    tokens = text.split()
    out, i = [], 0
    while i < len(tokens):
        m = _WORD.match(tokens[i])
        parts = m.group(2).lower().split("-") if m else []
        if not parts or not all(p in UNITS or p in TENS or p in SCALES for p in parts):
            out.append(tokens[i])
            i += 1
            continue
        # grow the run: number words, hyphenated tens, "and" / "a" between them
        j, words, lead, trail = i, [], m.group(1), m.group(3)
        while j < len(tokens):
            mj = _WORD.match(tokens[j])
            if not mj:
                break
            w = mj.group(2).lower()
            ps = w.split("-")
            if all(p in UNITS or p in TENS or p in SCALES for p in ps):
                words += ps
                trail = mj.group(3)
                j += 1
                if trail.strip():          # punctuation ends the number
                    break
            elif w == "and" and words and j + 1 < len(tokens) and _WORD.match(tokens[j + 1]) and \
                    _WORD.match(tokens[j + 1]).group(2).lower().split("-")[0] in {**UNITS, **TENS}:
                j += 1
            else:
                break
        value = _number_value(words)
        if value is None or (len(words) == 1 and value < 10):
            out.extend(tokens[i:j])
        else:
            out.append(f"{lead}{value}{trail}")
        i = j
    return " ".join(out)


def augment_training_rows(df: pd.DataFrame, seed: int = 0, ai_filler_frac: float = 0.25,
                          ai_digit_frac: float = 0.5, human_strip_frac: float = 0.25,
                          split_col: str = "split") -> pd.DataFrame:
    """Return a copy with augmented TRAIN rows and an `augment` column describing what was done."""
    rng = random.Random(seed)
    df = df.copy()
    df["augment"] = ""
    is_train = df[split_col].fillna("train").astype(str).str.lower().isin(["train", ""]) \
        if split_col in df.columns else pd.Series(True, index=df.index)
    has_filler = df["text"].astype(str).str.contains(STRIP_RE)

    for idx in df.index[is_train & (df["label"] == 1)]:
        text, tags = str(df.at[idx, "text"]), []
        if rng.random() < ai_digit_frac:
            new = numbers_to_digits(text)
            if new != text:
                text, tags = new, tags + ["digits"]
        if rng.random() < ai_filler_frac:
            text = insert_fillers(text, rng.uniform(1 / 60, 1 / 15), rng)
            tags.append("fillers")
        df.at[idx, "text"], df.at[idx, "augment"] = text, "+".join(tags)

    for idx in df.index[is_train & (df["label"] == 0) & has_filler]:
        if rng.random() < human_strip_frac:
            df.at[idx, "text"] = strip_fillers(str(df.at[idx, "text"]))
            df.at[idx, "augment"] = "strip_fillers"
    return df
