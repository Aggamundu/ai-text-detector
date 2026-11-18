"""Merge new data into your master dataset (deduplicated).

    python scripts/merge_data.py --inputs data/processed/dataset.csv data/mirrors/round1.csv \
        --out data/processed/dataset_round1.csv

Put the master dataset (the one with the frozen `split` column from
make_splits.py) FIRST: on duplicate texts the first copy wins, so existing
val/test rows keep their split. Rows without a split become train.
"""
import argparse
from pathlib import Path

import pandas as pd

from detector.data import SPLITS, check_group_splits, normalize_split_column


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--inputs", nargs="+", required=True, help="master dataset first, then new data")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    frames = []
    for p in args.inputs:
        d = pd.read_csv(p)
        missing = {"text", "label"} - set(d.columns)
        if missing:
            raise SystemExit(f"{p} is missing column(s) {missing}")
        frames.append(d)
        print(f"{p}: {len(d)} rows, {d['label'].mean():.1%} AI")

    if "split" not in frames[0].columns:
        print(f"\nWARNING: {args.inputs[0]} has no 'split' column. Run scripts/make_splits.py on your "
              "round-0 dataset first and pass it as the first input, or val/test won't be frozen.\n")

    df = pd.concat(frames, ignore_index=True)
    df["text"] = df["text"].astype(str).str.strip()
    before = len(df)
    df = df.drop_duplicates(subset="text", keep="first")
    print(f"Merged {before} rows -> {len(df)} after dedupe, {df['label'].mean():.1%} AI")

    if "split" in df.columns:
        df["split"] = normalize_split_column(df["split"])
        check_group_splits(df, df["split"])   # fails if a group straddles splits
        counts = df["split"].value_counts()
        print("split:", ", ".join(f"{s} {counts.get(s, 0)}" for s in SPLITS))
    if "generator" in df.columns:
        print(df["generator"].fillna("?").value_counts().to_string())

    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(args.out, index=False)
    print(f"Wrote {args.out}")


if __name__ == "__main__":
    main()
