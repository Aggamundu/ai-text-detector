"""Hard-negative mining: find HUMAN texts the current model wrongly flags as AI.

These false positives are the most valuable training examples you can add.
Feed the output to generate_mirrors.py, merge, and retrain.

    python scripts/mine_hard_negatives.py --model runs/default/model \
        --pool data/raw/human_pool.csv --exclude data/processed/dataset.csv \
        --out data/hard_negatives/round1.csv --max 2000

The pool must contain only human-written text (e.g. pre-2022 sources), chunked
the same way as the dataset (chunk_transcripts.py). --exclude should be the
WHOLE master dataset (train, val and test). Pool rows are dropped when they
  * repeat a dataset text exactly,
  * come from a video already in the dataset (another chunk of it), or
  * come from a channel (group) in val or test - otherwise the same speaker
    would end up on both sides of the train/test line.
Output rows are marked split=train and keep the pool's `group` (channel), so
merge_data.py's group check also catches anything that slips through.
"""
import argparse
import hashlib
from pathlib import Path

import pandas as pd

from detector.data import drop_excluded, load_exclusions, word_count
from detector.inference import Detector


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", required=True)
    ap.add_argument("--pool", required=True, help="CSV of known-human texts")
    ap.add_argument("--text-col", default="text")
    ap.add_argument("--exclude", nargs="+", required=True,
                    help="CSVs whose texts must never be mined: your whole dataset (all splits)")
    ap.add_argument("--min-words", type=int, default=50)
    ap.add_argument("--threshold", type=float,
                    help="flag texts scoring >= this (default: the model's saved threshold)")
    ap.add_argument("--max", type=int, default=2000, help="keep at most this many (highest scores first)")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    pool = pd.read_csv(args.pool).rename(columns={args.text_col: "text"})
    pool["text"] = pool["text"].astype(str).str.strip()
    pool = pool.drop_duplicates(subset="text")
    pool = pool[word_count(pool["text"]) >= args.min_words]

    if "group" not in pool.columns:
        if "channel_id" in pool.columns:
            pool["group"] = pool["channel_id"]
        else:
            print("WARNING: pool has no group/channel_id column, so val/test channels can't be excluded. "
                  "Build the pool with fetch_youtube_commons.py + chunk_transcripts.py.")
    pool, dropped = drop_excluded(pool, load_exclusions(args.exclude))
    pool = pool.reset_index(drop=True)
    print(f"Excluded from pool: {dropped}")
    print(f"Scoring {len(pool)} human texts...")

    det = Detector(args.model)
    threshold = args.threshold if args.threshold is not None else det.threshold
    pool["score"] = det.score_many(pool["text"].tolist(), progress=True)

    hard = pool[pool["score"] >= threshold].sort_values("score", ascending=False).head(args.max).copy()
    print(f"False-positive rate on pool: {(pool['score'] >= threshold).mean():.2%} "
          f"-> keeping {len(hard)} hard negatives")

    hard["label"] = 0
    hard["generator"] = "human"
    hard["source"] = "hard_negative"
    hard["split"] = "train"   # mined data is training material only, never val/test
    # Keep the real channel as the group (its AI mirrors will share it). Only
    # texts with no group at all get a per-text hash.
    if "group" not in hard.columns:
        hard["group"] = None
    no_group = hard["group"].isna()
    hard.loc[no_group, "group"] = ["hn_" + hashlib.sha1(t.encode("utf-8")).hexdigest()[:12]
                                   for t in hard.loc[no_group, "text"]]

    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    hard.to_csv(args.out, index=False)
    print(f"Wrote {args.out}")


if __name__ == "__main__":
    main()
