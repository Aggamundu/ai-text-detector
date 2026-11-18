"""Evaluate a trained detector on any labeled CSV (e.g. a new generator or domain).

    python scripts/evaluate.py --model runs/default/model --data data/eval/new_model.csv
    python scripts/evaluate.py --model runs/default/model --data eval.csv --by generator --by domain --out scores.csv
"""
import argparse
import json

from detector.config import DataConfig
from detector.data import load_csv
from detector.inference import Detector
from detector.metrics import binary_report, breakdown, format_report


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", required=True, help="path to a trained model dir (…/model)")
    ap.add_argument("--data", required=True)
    ap.add_argument("--text-col", default="text")
    ap.add_argument("--label-col", default="label")
    ap.add_argument("--min-words", type=int, default=50)
    ap.add_argument("--threshold", type=float, help="override the threshold saved with the model")
    ap.add_argument("--by", action="append", default=[], help="column to break results down by (repeatable)")
    ap.add_argument("--out", help="write per-document scores to this CSV")
    args = ap.parse_args()

    df = load_csv(DataConfig(path=args.data, text_col=args.text_col, label_col=args.label_col,
                             group_col=None, min_words=args.min_words))
    det = Detector(args.model)
    threshold = args.threshold if args.threshold is not None else det.threshold

    df["score"] = det.score_many(df["text"].tolist(), progress=True)
    rep = binary_report(df["label"], df["score"], threshold)
    print("\nOVERALL", format_report(rep))
    print(json.dumps(rep, indent=2))

    for col in args.by:
        if col not in df.columns:
            print(f"(no column {col!r} in data)")
            continue
        print(f"\nBy {col}:\n{breakdown(df, col, threshold).to_string(index=False)}")

    if args.out:
        df.to_csv(args.out, index=False)
        print(f"\nWrote scores to {args.out}")


if __name__ == "__main__":
    main()
