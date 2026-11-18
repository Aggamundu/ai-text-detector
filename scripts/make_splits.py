"""Freeze the train/val/test split ONCE, before the first training run.

Adds a `split` column to your round-0 dataset. train.py then uses that
column instead of re-splitting, so validation and test stay identical across
hard-mining rounds, and anything you add later (blank split) goes to train.

    python scripts/make_splits.py --data data/processed/dataset.csv
    python scripts/make_splits.py --data dataset.csv --out dataset_split.csv --val-size 0.1 --test-size 0.1

Groups stay together: a human text and its mirror always land in the same split.
"""
import argparse
import logging

import pandas as pd

from detector.config import DataConfig
from detector.data import SPLITS, assign_splits, describe, load_csv

logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", required=True, help="round-0 dataset CSV")
    ap.add_argument("--out", help="output CSV (default: overwrite --data)")
    ap.add_argument("--val-size", type=float, default=0.1, help="fraction of groups")
    ap.add_argument("--test-size", type=float, default=0.1, help="fraction of groups")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--min-words", type=int, default=50,
                    help="drop shorter texts first, so split sizes reflect usable data")
    ap.add_argument("--force", action="store_true", help="replace an existing split column")
    args = ap.parse_args()

    raw = pd.read_csv(args.data, nrows=0)
    if "split" in raw.columns and not args.force:
        raise SystemExit(f"{args.data} already has a 'split' column. Re-splitting would change your "
                         "val/test sets and make rounds incomparable. Use --force if you really mean it.")

    df = load_csv(DataConfig(path=args.data, split_col=None, min_words=args.min_words))
    if "split" in df.columns:
        df = df.drop(columns="split")
    df["split"] = assign_splits(df, args.val_size, args.test_size, args.seed)

    for name in SPLITS:
        print(describe(name, df[df["split"] == name]))

    out = args.out or args.data
    df.to_csv(out, index=False)
    print(f"\nWrote {out}. Keep this file as your master dataset: merge new data INTO it, "
          "and never run make_splits on it again.")


if __name__ == "__main__":
    main()
