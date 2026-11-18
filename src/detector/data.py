"""Loading, cleaning and leakage-safe splitting of labeled text."""
from __future__ import annotations

import logging
from dataclasses import dataclass, field

import pandas as pd
from sklearn.model_selection import GroupShuffleSplit, train_test_split

from .config import DataConfig
from .text import get_normalizer

log = logging.getLogger(__name__)


def word_count(s: pd.Series) -> pd.Series:
    return s.str.split().str.len().fillna(0).astype(int)


def load_csv(cfg: DataConfig, path: str | None = None) -> pd.DataFrame:
    """Read a CSV and normalise it to columns `text`, `label` and (if present)
    `group`. Extra columns such as `generator` or `domain` are kept."""
    df = pd.read_csv(path or cfg.path)
    rename = {cfg.text_col: "text", cfg.label_col: "label"}
    if cfg.group_col and cfg.group_col in df.columns:
        rename[cfg.group_col] = "group"
    elif cfg.group_col:
        log.warning("Group column %r not found - falling back to a random split.", cfg.group_col)
    if cfg.split_col and cfg.split_col in df.columns:
        rename[cfg.split_col] = "split"
    df = df.rename(columns=rename)

    missing = {"text", "label"} - set(df.columns)
    if missing:
        raise ValueError(f"CSV is missing column(s) {missing}. Columns found: {list(df.columns)}")

    if cfg.normalize:
        # Before clean(), so dedupe and min_words see what the model will see.
        norm = get_normalizer(cfg.normalize)
        df["text"] = df["text"].map(lambda t: norm(t) if isinstance(t, str) else t)
    return clean(df, cfg.min_words)


def clean(df: pd.DataFrame, min_words: int) -> pd.DataFrame:
    n0 = len(df)
    df = df.dropna(subset=["text", "label"]).copy()
    df["text"] = df["text"].astype(str).str.strip()
    df["label"] = df["label"].astype(int)
    bad = ~df["label"].isin([0, 1])
    if bad.any():
        raise ValueError(f"Labels must be 0 (human) or 1 (AI); found {sorted(df.loc[bad, 'label'].unique())}")

    # Exact duplicates are the most common source of train/test leakage.
    df = df.drop_duplicates(subset="text")
    df = df[word_count(df["text"]) >= min_words]

    if "group" in df.columns:
        # Rows without a group get their own singleton group.
        groups = df["group"].astype(object)
        missing = groups.isna()
        groups[missing] = [f"_row{i}" for i in df.index[missing]]
        df["group"] = groups.astype(str)

    log.info("Loaded %d rows -> %d after cleaning (dedupe, min_words=%d)", n0, len(df), min_words)
    return df.reset_index(drop=True)


def pop_holdout(df: pd.DataFrame, col: str | None, values: list) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Remove rows whose `col` is in `values`; they become an 'unseen generator'
    test set that training never sees."""
    if not col or not values:
        return df, df.iloc[0:0]
    if col not in df.columns:
        raise ValueError(f"holdout_col {col!r} not in data columns {list(df.columns)}")
    mask = df[col].astype(str).isin([str(v) for v in values])
    return df[~mask].reset_index(drop=True), df[mask].reset_index(drop=True)


SPLITS = ("train", "val", "test")
_SPLIT_ALIASES = {"": "train", "nan": "train", "none": "train",
                  "validation": "val", "valid": "val", "dev": "val"}


def assign_splits(df: pd.DataFrame, val_size: float, test_size: float, seed: int) -> pd.Series:
    """Randomly assign each row to train/val/test and return the labels.
    With a `group` column, every group lands in exactly one split (so a human
    text and its AI mirror stay together). Sizes are fractions of groups.

    Use this ONCE (scripts/make_splits.py) and save the result. Re-running it
    after adding data reshuffles everything, because the new groups change
    the random permutation."""
    labels = pd.Series("train", index=df.index, dtype=object)
    holdout = val_size + test_size
    if "group" in df.columns:
        gss = GroupShuffleSplit(n_splits=1, test_size=holdout, random_state=seed)
        _, rest_idx = next(gss.split(df, groups=df["group"]))
        rest = df.iloc[rest_idx]
        gss2 = GroupShuffleSplit(n_splits=1, test_size=test_size / holdout, random_state=seed)
        va_idx, te_idx = next(gss2.split(rest, groups=rest["group"]))
        labels.loc[rest.index[va_idx]] = "val"
        labels.loc[rest.index[te_idx]] = "test"
    else:
        log.warning("No group column: random split. Test scores will likely be optimistic.")
        _, rest = train_test_split(df.index, test_size=holdout, stratify=df["label"], random_state=seed)
        va, te = train_test_split(rest, test_size=test_size / holdout,
                                  stratify=df.loc[rest, "label"], random_state=seed)
        labels.loc[va] = "val"
        labels.loc[te] = "test"
    return labels


def normalize_split_column(s: pd.Series) -> pd.Series:
    """Clean a `split` column. Blank/missing means 'train', which is what
    mined hard negatives and their mirrors should be."""
    s = s.astype(object).where(s.notna(), "").astype(str).str.strip().str.lower().replace(_SPLIT_ALIASES)
    bad = ~s.isin(SPLITS)
    if bad.any():
        raise ValueError(f"split column must be train/val/test (or blank); found {sorted(s[bad].unique())}")
    return s


def check_group_splits(df: pd.DataFrame, splits: pd.Series) -> None:
    """A group in two splits means a human text and its mirror (or two
    near-duplicates) are on both sides of the train/test line."""
    if "group" not in df.columns:
        return
    per_group = splits.groupby(df["group"]).nunique()
    conflicts = per_group[per_group > 1]
    if len(conflicts):
        examples = ", ".join(map(str, conflicts.index[:5]))
        raise ValueError(f"{len(conflicts)} group(s) appear in more than one split (e.g. {examples}). "
                         "Each group must belong to exactly one split.")


@dataclass
class Exclusions:
    """What new data (a mining pool, a fresh fetch) must not reuse.

    texts / video_ids: anything already in the dataset, any split.
    eval_groups: groups (channels) in val or test. New data from those
    channels would put the same speaker on both sides of the train/test line,
    so it is dropped entirely - not just the exact videos already used.
    groups: every group in the dataset, any split (for fetching brand-new
    channels only, which can then go to any split)."""
    texts: set = field(default_factory=set)
    video_ids: set = field(default_factory=set)
    eval_groups: set = field(default_factory=set)
    groups: set = field(default_factory=set)


def load_exclusions(paths) -> Exclusions:
    ex = Exclusions()
    for path in paths:
        d = pd.read_csv(path)
        if "text" in d.columns:
            ex.texts.update(d["text"].astype(str).str.strip())
        if "video_id" in d.columns:
            ex.video_ids.update(d["video_id"].dropna().astype(str))
        if "group" in d.columns:
            ex.groups.update(d["group"].dropna().astype(str))
        if "group" in d.columns and "split" in d.columns:
            split = normalize_split_column(d["split"])
            ex.eval_groups.update(d.loc[split.isin(["val", "test"]), "group"].dropna().astype(str))
    return ex


def drop_excluded(df: pd.DataFrame, ex: Exclusions, group_col: str = "group") -> tuple[pd.DataFrame, dict]:
    """Remove rows that reuse dataset text, a dataset video, or a val/test
    group. Returns the kept rows and how many were dropped for each reason."""
    keep = pd.Series(True, index=df.index)
    dropped = {}
    checks = [("text", "text", ex.texts), ("video_id", "video_id", ex.video_ids),
              ("eval_group", group_col, ex.eval_groups)]
    for reason, col, values in checks:
        if col in df.columns and values:
            hit = keep & df[col].astype(str).str.strip().isin(values)
            dropped[reason] = int(hit.sum())
            keep &= ~hit
    return df[keep], dropped


def split_data(df: pd.DataFrame, val_size: float, test_size: float, seed: int):
    """Return (train, val, test).

    If the data has a `split` column (written by scripts/make_splits.py), it
    is used as-is, so val and test stay identical across hard-mining rounds
    and new rows (blank split) go to train. Otherwise splits are assigned
    randomly - fine for a one-off run, but not stable when data is added."""
    if "split" in df.columns:
        splits = normalize_split_column(df["split"])
        if not ((splits == "val").any() and (splits == "test").any()):
            raise ValueError("The split column has no val or test rows. Run scripts/make_splits.py on "
                             "your round-0 dataset first, then merge new data into that file.")
        log.info("Using fixed splits from the 'split' column.")
    else:
        log.warning("No 'split' column: assigning splits randomly for this run only. "
                    "Run scripts/make_splits.py to freeze them before hard-mining rounds.")
        splits = assign_splits(df, val_size, test_size, seed)

    check_group_splits(df, splits)
    parts = tuple(df[splits == name].reset_index(drop=True) for name in SPLITS)
    for name, p in zip(SPLITS, parts):
        if p["label"].nunique() < 2:
            log.warning("%s split has only one class - add more data or more groups.", name)
    return parts


def describe(name: str, df: pd.DataFrame) -> str:
    if len(df) == 0:
        return f"{name:>7}: empty"
    groups = f", {df['group'].nunique()} groups" if "group" in df.columns else ""
    return (f"{name:>7}: {len(df):7d} rows, {df['label'].mean():6.1%} AI{groups}, "
            f"median {int(word_count(df['text']).median())} words")


def to_hf_dataset(df: pd.DataFrame, tokenizer, max_len: int):
    """Tokenize into a Hugging Face Dataset (truncating to max_len tokens)."""
    from datasets import Dataset

    ds = Dataset.from_dict({"text": df["text"].tolist(), "labels": df["label"].astype(int).tolist()})
    return ds.map(lambda b: tokenizer(b["text"], truncation=True, max_length=max_len),
                  batched=True, remove_columns=["text"])
