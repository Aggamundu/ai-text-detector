import pandas as pd
import pytest

from detector.config import DataConfig
from detector.data import (assign_splits, clean, drop_excluded, load_csv, load_exclusions, pop_holdout,
                           split_data)


def test_exclusions_block_reused_videos_and_eval_channels(tmp_path):
    dataset = pd.DataFrame([
        {"text": "chunk a1", "label": 0, "group": "chanA", "video_id": "vA1", "split": "train"},
        {"text": "chunk b1", "label": 0, "group": "chanB", "video_id": "vB1", "split": "test"},
        {"text": "chunk c1", "label": 0, "group": "chanC", "video_id": "vC1", "split": "val"},
    ])
    path = tmp_path / "dataset.csv"
    dataset.to_csv(path, index=False)
    ex = load_exclusions([path])
    assert ex.eval_groups == {"chanB", "chanC"}
    assert ex.groups == {"chanA", "chanB", "chanC"}   # for --new-channels-only

    pool = pd.DataFrame([
        {"text": "chunk a1", "group": "chanA", "video_id": "vA1"},       # exact text already used
        {"text": "other cut of a1", "group": "chanA", "video_id": "vA1"},  # same video, different chunk
        {"text": "new video, test channel", "group": "chanB", "video_id": "vB9"},
        {"text": "new video, train channel", "group": "chanA", "video_id": "vA2"},
        {"text": "brand new channel", "group": "chanD", "video_id": "vD1"},
    ])
    kept, dropped = drop_excluded(pool, ex)
    assert list(kept["video_id"]) == ["vA2", "vD1"]   # train channels and new channels are fine
    assert dropped == {"text": 1, "video_id": 1, "eval_group": 1}


def make_df(n_groups=50):
    rows = []
    for g in range(n_groups):
        rows.append({"text": f"human text number {g} " + "word " * 10, "label": 0, "group": f"g{g}",
                     "generator": "human"})
        rows.append({"text": f"ai text number {g} " + "token " * 10, "label": 1, "group": f"g{g}",
                     "generator": "gen-a" if g % 2 else "gen-b"})
    return pd.DataFrame(rows)


def test_clean_dedupes_and_filters_short():
    df = pd.DataFrame({"text": ["a b c d e", "a b c d e", "too short", None],
                       "label": [0, 0, 1, 1]})
    out = clean(df, min_words=5)
    assert len(out) == 1


def test_clean_rejects_bad_labels():
    df = pd.DataFrame({"text": ["one two three"], "label": [2]})
    with pytest.raises(ValueError):
        clean(df, min_words=1)


def test_clean_fills_missing_groups():
    df = pd.DataFrame({"text": ["x y z", "p q r"], "label": [0, 1], "group": ["a", None]})
    out = clean(df, min_words=1)
    assert out["group"].notna().all()
    assert out["group"].nunique() == 2


def test_group_split_has_no_leakage():
    df = clean(make_df(), min_words=1)
    tr, va, te = split_data(df, 0.1, 0.1, seed=0)
    assert len(tr) + len(va) + len(te) == len(df)
    gtr, gva, gte = set(tr["group"]), set(va["group"]), set(te["group"])
    assert not (gtr & gva) and not (gtr & gte) and not (gva & gte)


def test_random_split_without_groups():
    df = clean(make_df().drop(columns="group"), min_words=1)
    tr, va, te = split_data(df, 0.1, 0.1, seed=0)
    assert len(tr) + len(va) + len(te) == len(df)
    assert set(tr["text"]).isdisjoint(te["text"])


def test_pop_holdout():
    df = clean(make_df(), min_words=1)
    rest, held = pop_holdout(df, "generator", ["gen-a"])
    assert (held["generator"] == "gen-a").all()
    assert "gen-a" not in set(rest["generator"])
    assert len(rest) + len(held) == len(df)


def _pairs(prefix, n, split=None):
    rows = []
    for g in range(n):
        for label in (0, 1):
            row = {"text": f"{prefix} {g} label {label}", "label": label, "group": f"{prefix}{g}"}
            if split is not None:
                row["split"] = split
            rows.append(row)
    return pd.DataFrame(rows)


def test_fixed_splits_survive_new_data():
    """The bug this guards against: re-splitting after adding hard negatives
    reshuffled val/test. With a frozen split column, they stay identical."""
    base = clean(_pairs("g", 200), min_words=1)
    base["split"] = assign_splits(base, 0.1, 0.1, seed=42)
    _, val0, test0 = split_data(base, 0.1, 0.1, seed=42)

    mined = _pairs("hn", 50, split="train")
    round1 = clean(pd.concat([base, mined], ignore_index=True), min_words=1)
    train1, val1, test1 = split_data(round1, 0.1, 0.1, seed=42)

    assert set(val1["text"]) == set(val0["text"])
    assert set(test1["text"]) == set(test0["text"])
    assert set(mined["text"]) <= set(train1["text"])


def test_blank_split_means_train():
    df = clean(_pairs("g", 30), min_words=1)
    df["split"] = assign_splits(df, 0.2, 0.2, seed=0)
    df.loc[df.index[:2], "split"] = None
    df = pd.concat([df, _pairs("new", 3)], ignore_index=True)   # new rows: no split value
    df = clean(df, min_words=1)
    train, _, _ = split_data(df, 0.2, 0.2, seed=0)
    assert {"new 0 label 0", "new 2 label 1"} <= set(train["text"])


def test_group_in_two_splits_is_rejected():
    df = clean(_pairs("g", 10), min_words=1)
    df["split"] = ["train"] * 10 + ["val"] * 5 + ["test"] * 5
    df.loc[0, "split"], df.loc[1, "split"] = "train", "test"   # group g0 straddles train/test
    with pytest.raises(ValueError, match="more than one split"):
        split_data(df, 0.1, 0.1, seed=0)


def test_split_column_without_val_test_is_rejected():
    df = clean(_pairs("g", 10, split="train"), min_words=1)
    with pytest.raises(ValueError, match="no val or test"):
        split_data(df, 0.1, 0.1, seed=0)


def test_bad_split_value_rejected():
    df = clean(_pairs("g", 5, split="holdout"), min_words=1)
    with pytest.raises(ValueError, match="train/val/test"):
        split_data(df, 0.1, 0.1, seed=0)


def test_load_csv_renames_columns(tmp_path):
    p = tmp_path / "d.csv"
    pd.DataFrame({"body": ["one two three"], "is_ai": [1], "pair": ["x"]}).to_csv(p, index=False)
    df = load_csv(DataConfig(path=str(p), text_col="body", label_col="is_ai", group_col="pair", min_words=1))
    assert {"text", "label", "group"} <= set(df.columns)
