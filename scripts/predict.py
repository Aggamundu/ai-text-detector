"""Score text with a trained detector.

    python scripts/predict.py --model runs/default/model --text "Some text to check..."
    python scripts/predict.py --model runs/default/model --file essay.txt
    python scripts/predict.py --model runs/default/model --csv docs.csv --out scored.csv
"""
import argparse

import pandas as pd

from detector.inference import Detector

MIN_WORDS = 50


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", required=True)
    src = ap.add_mutually_exclusive_group(required=True)
    src.add_argument("--text")
    src.add_argument("--file")
    src.add_argument("--csv", help="CSV with a text column")
    ap.add_argument("--text-col", default="text")
    ap.add_argument("--out", help="output CSV (with --csv)")
    args = ap.parse_args()

    det = Detector(args.model)

    if args.csv:
        df = pd.read_csv(args.csv)
        df["p_ai"] = det.score_many(df[args.text_col].astype(str).tolist(), progress=True)
        df["is_ai"] = df["p_ai"] >= det.threshold
        min_words = det.meta.get("min_words", MIN_WORDS)
        df["too_short"] = df[args.text_col].astype(str).map(lambda t: len(det.normalize(t).split())) < min_words
        out = args.out or args.csv.replace(".csv", "_scored.csv")
        df.to_csv(out, index=False)
        print(f"Scored {len(df)} rows -> {out}  ({df['is_ai'].mean():.1%} flagged as AI)")
        return

    text = args.text if args.text is not None else open(args.file, encoding="utf-8").read()
    r = det.score(text)
    if r["n_words"] < det.meta.get("min_words", MIN_WORDS):
        print(f"Warning: only {r['n_words']} words - scores on short text are unreliable.")
    verdict = "LIKELY AI" if r["is_ai"] else "likely human"
    print(f"P(AI) = {r['p_ai']:.3f}   threshold = {r['threshold']:.3f}   -> {verdict}")
    if len(r["windows"]) > 1:
        print("per-window P(AI):", ", ".join(f"{w:.2f}" for w in r["windows"]))


if __name__ == "__main__":
    main()
