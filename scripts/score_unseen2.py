"""Score the unseen2 AI test set (data/mirrors/unseen2_<model>.csv, AI rows only) with a model and report
the share caught at its threshold, per generator, per prompt strategy and overall.

    python scripts/score_unseen2.py --model runs/round3/model
    python scripts/score_unseen2.py --model runs/round4/model --only gpt-6.2-astra gemini-4-neon claude-fable-5-2

Scores are cached in <model>/../unseen2_scores.csv.
"""
import argparse
import glob
import json
from pathlib import Path

import pandas as pd

ap = argparse.ArgumentParser()
ap.add_argument("--model", required=True)
ap.add_argument("--only", nargs="*", help="generators to include in the report (default: all)")
args = ap.parse_args()

model = Path(args.model)
cache = model.parent / "unseen2_scores.csv"
if cache.exists():
    d = pd.read_csv(cache)
else:
    files = [f for f in glob.glob(r"data\mirrors\unseen2_*.csv") if "_src_" not in f]
    d = pd.concat([pd.read_csv(f) for f in files], ignore_index=True)
    d = d[d.label == 1].reset_index(drop=True)
    from detector.inference import Detector
    d["score"] = Detector(model).score_many(d.text.astype(str).tolist(), progress=True)
    d.drop(columns="text").to_csv(cache, index=False)

thr = json.load(open(model / "detector.json"))["threshold"]
if args.only:
    d = d[d.generator.isin(args.only)]
d["caught"] = d.score >= thr
print(f"model {model} | threshold {thr} | {len(d)} AI sections")
by = d.groupby("generator").agg(n=("caught", "size"), caught=("caught", "mean"), median=("score", "median"))
print(by.sort_values("caught").to_string(formatters={"caught": "{:.1%}".format, "median": "{:.4f}".format}))
print("by prompt strategy:", d.groupby("prompt_strategy").caught.mean().map("{:.1%}".format).to_dict())
print("by section position:", d.groupby("mirror_position").caught.mean().map("{:.1%}".format).to_dict())
print(f"ALL: {d.caught.mean():.1%} caught ({int(d.caught.sum())}/{len(d)})")
