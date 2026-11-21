"""Pick human sections to mirror for the second unseen-generator AI TEST set.

Sources are the round-3 mining-pool sections that were NOT selected for training, minus every
channel in the 30k human test set (calib + final), at most one section per video. They only
seed the prompts: the AI outputs are test data and must never be merged into training.

    python scripts/make_unseen_sources.py --plan gpt-4o-mini=600 claude-haiku-4-5=600 ...

Writes data/mirrors/unseen2_src_<model>.csv, one disjoint slice per model.
"""
import argparse
from pathlib import Path

import pandas as pd

ap = argparse.ArgumentParser()
ap.add_argument("--plan", nargs="+", required=True, help="model=count pairs")
ap.add_argument("--seed", type=int, default=7)
args = ap.parse_args()

pool = pd.read_csv(r"data\raw\round3_mining_pool.csv")
selected = set(pd.read_csv(r"data\hard_negatives\round3_selected.csv", usecols=["group"]).group.astype(str))
test = set(pd.concat([pd.read_csv(f, usecols=["group"]) for f in
                      (r"data\eval\calib_humans.csv", r"data\eval\final_test_humans.csv")]).group.astype(str))
free = pool[~pool.group.astype(str).isin(selected | test) & pool.label.eq(0)]
free = free.sample(frac=1, random_state=args.seed).drop_duplicates("video_id")
plan = [(m, int(n)) for m, n in (p.split("=") for p in args.plan)]
need = sum(n for _, n in plan)
if need > len(free):
    raise SystemExit(f"need {need} sources, only {len(free)} available")
free = free.assign(split="test")
start = 0
for model, n in plan:
    part = free.iloc[start:start + n]
    start += n
    out = Path(rf"data\mirrors\unseen2_src_{model}.csv")
    part.to_csv(out, index=False)
    print(f"{model}: {len(part)} sources -> {out}")
print(f"{len(free)} usable sources, {need} assigned")
