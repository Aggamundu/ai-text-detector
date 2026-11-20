"""Set a model's decision threshold on a large HUMAN-only calibration set.

    python scripts/calibrate_threshold.py --model runs/round3/model \
        --data data/eval/calib_humans.csv --target-fpr 0.0001 --level video --write

The threshold saved at training time is set on the validation split (~2k humans),
which is fine for a ~1% target but far too small for 0.01%. This picks the lowest
threshold at which at most `target-fpr` of the calibration humans are flagged:

  --level chunk   each ~350-word chunk is one decision
  --level video   a video's score is the mean of its chunk scores (what the extension reports)

Scores are cached next to the model (calib_scores.csv) so re-running with another
target is instant. --write stores the result in detector.json and keeps the old
value as `val_threshold`. Never point --data at the final test set.
"""
import argparse
import json
import math
from pathlib import Path

import numpy as np
import pandas as pd


def threshold_for(scores: np.ndarray, target_fpr: float) -> tuple[float, int]:
    """Lowest threshold that flags at most floor(target * n) of `scores`. Returns (threshold, allowed flags)."""
    s = np.sort(np.asarray(scores, dtype=float))[::-1]
    allowed = int(math.floor(target_fpr * len(s)))
    if allowed >= len(s):
        return 0.0, allowed
    return float(np.nextafter(s[allowed], 1.0)), allowed      # just above the first score we must NOT flag


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", required=True)
    ap.add_argument("--data", required=True, help="human-only calibration CSV (text, video_id)")
    ap.add_argument("--target-fpr", type=float, required=True, help="e.g. 0.0001 for 0.01%%")
    ap.add_argument("--level", choices=["chunk", "video"], default="video")
    ap.add_argument("--write", action="store_true", help="save the threshold into detector.json")
    args = ap.parse_args()

    model_dir = Path(args.model)
    cache = model_dir / f"calib_scores_{Path(args.data).stem}.csv"
    if cache.exists():
        d = pd.read_csv(cache)
    else:
        from detector.inference import Detector
        d = pd.read_csv(args.data)
        d["score"] = Detector(model_dir).score_many(d["text"].astype(str).tolist(), progress=True)
        d[["video_id", "group", "pool", "score"]].to_csv(cache, index=False)
    if "label" in d.columns and (d["label"] != 0).any():
        raise SystemExit("calibration data must be human-only")

    scores = d.groupby("video_id")["score"].mean().values if args.level == "video" else d["score"].values
    thr, allowed = threshold_for(scores, args.target_fpr)
    n = len(scores)
    flagged = int((scores >= thr).sum())
    print(f"{args.level}-level: {n} humans | target FPR {args.target_fpr:.4%} -> at most {allowed} flagged")
    print(f"threshold {thr:.6f} | flags {flagged}/{n} = {flagged / n:.4%} on calibration")
    if allowed == 0:
        print(f"note: n={n} is too small to place a {args.target_fpr:.4%} cutoff exactly; this flags no calibration human")

    meta_path = model_dir / "detector.json"
    meta = json.loads(meta_path.read_text())
    print(f"(validation threshold was {meta.get('val_threshold', meta['threshold']):.6f})")
    if args.write:
        meta.setdefault("val_threshold", meta["threshold"])
        meta.update(threshold=thr, target_fpr=args.target_fpr,
                    calibration={"data": str(args.data), "level": args.level, "n": n, "flagged": flagged})
        meta_path.write_text(json.dumps(meta, indent=2))
        print(f"wrote threshold to {meta_path}")


if __name__ == "__main__":
    main()
