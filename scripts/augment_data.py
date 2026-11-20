"""Augment the TRAINING rows of a dataset to remove filler/digit shortcuts.

    python scripts/augment_data.py --data data/processed/dataset_round2.csv \
        --out data/processed/dataset_round2_aug.csv

See src/detector/augment.py for what is changed. Val and test rows are left
exactly as they are, so scores stay comparable with un-augmented runs.
"""
import argparse

import pandas as pd

from detector.augment import augment_training_rows


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--ai-filler-frac", type=float, default=0.25)
    ap.add_argument("--ai-digit-frac", type=float, default=0.5)
    ap.add_argument("--human-strip-frac", type=float, default=0.25)
    args = ap.parse_args()

    df = pd.read_csv(args.data)
    out = augment_training_rows(df, args.seed, args.ai_filler_frac, args.ai_digit_frac, args.human_strip_frac)
    out.to_csv(args.out, index=False)
    tags = out["augment"].replace("", "(none)")
    print(f"Wrote {args.out}: {len(out)} rows")
    print(pd.crosstab(tags, out["label"].map({0: "human", 1: "AI"})).to_string())


if __name__ == "__main__":
    main()
