"""Round 4: choose mined human sections for training, from data/hard_negatives/round4_scored.csv
(every sampled section of the broad pool, scored by round 3).

Ranking, most valuable first. The extension averages a video's section scores, so a false
positive there is a whole video that reads as AI; those videos come first:
  1. sections of videos whose AVERAGE score >= the hard threshold (round-3 1%-FPR validation
     threshold), by video average, then section score;
  2. other sections that score >= the threshold on their own, by score;
  3. everything else, by score.
At most 2 sections per video.

  - --hard: how many ranked sections become human training rows (default 10,000),
    written to data/hard_negatives/round4_hard_humans.csv.
  - --plan model=count: the top-ranked of those also get an AI mirror; each model gets
    data/hard_negatives/round4_for_<model>.csv (seeds shuffled across models).
  - --general: extra random human sections, not among the above (default 0),
    written to data/hard_negatives/round4_general_humans.csv.

    python scripts/select_round4.py --hard 10000 --plan gpt-6.2-astra=2000 gemini-4-neon=1000 claude-fable-5-2=1200
"""
import argparse
import json
import os

import pandas as pd


def rank(s: pd.DataFrame, thr: float, per_video: int = 2) -> pd.DataFrame:
    s = s.copy()
    s["video_mean"] = s.groupby("video_id")["score"].transform("mean")
    s["tier"] = 3
    s.loc[s["score"] >= thr, "tier"] = 2
    s.loc[s["video_mean"] >= thr, "tier"] = 1
    s["key"] = s["score"].where(s["tier"] > 1, s["video_mean"])
    ranked = s.sort_values(["tier", "key", "score"], ascending=[True, False, False], kind="mergesort")
    ranked = ranked[ranked.groupby("video_id").cumcount() < per_video]
    ranked["source"] = ranked["tier"].map({1: "hard_video", 2: "hard_section", 3: "mined_top"})
    return ranked.drop(columns="key")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--hard", type=int, default=10_000, help="ranked sections kept as human training rows")
    ap.add_argument("--plan", nargs="*", default=[], help="model=count pairs (mirror seeds per model)")
    ap.add_argument("--general", type=int, default=0)
    ap.add_argument("--seed", type=int, default=4)
    args = ap.parse_args()

    meta = json.load(open(r"runs\round3\model\detector.json"))
    thr = meta.get("val_threshold", meta["threshold"])
    s = pd.read_csv(r"data\hard_negatives\round4_scored.csv")
    # never train on the human test set: drop its videos and its channels. The raw _3 downloads count
    # too, so this can run before they are built in (build_test_humans.ps1 then drops any test channel
    # that ends up in round4_hard_humans.csv, which covers test_narrated_3 if it finishes later).
    parts = [pd.read_csv(r"data\eval\test_humans_30k.csv", usecols=["video_id", "group"])]
    for name in ("test_general_3", "test_scripted_3", "test_narrated_3"):
        path = rf"data\raw\{name}.csv"
        if os.path.exists(path):
            parts.append(pd.read_csv(path, usecols=["video_id", "group"]))
    test = pd.concat(parts)
    in_test = s["video_id"].isin(set(test["video_id"])) | s["group"].astype(str).isin(set(test["group"].astype(str)))
    print(f"dropped {int(in_test.sum())} sections from human-test videos/channels")
    s = s[~in_test].reset_index(drop=True)
    plan = [(m, int(n)) for m, n in (p.split("=") for p in args.plan)]
    n_mirror = sum(n for _, n in plan)
    if n_mirror > args.hard:
        raise SystemExit(f"--plan asks for {n_mirror} mirrors but --hard is only {args.hard}")

    ranked = rank(s, thr)
    hard = ranked.head(args.hard).copy()
    videos = s.groupby("video_id")["score"].mean()
    print(f"pool {len(s)} sections, {len(videos)} videos | hard threshold {thr:.4f} (round-3 val) | "
          f"sections >= thr {int((s.score >= thr).sum())} | videos with average >= thr {int((videos >= thr).sum())} | "
          f"videos with average >= {meta['threshold']} (flagged) {int((videos >= meta['threshold']).sum())}")
    print(f"kept {len(hard)}: {hard['source'].value_counts().to_dict()} | lowest score kept {hard['score'].min():.2e}")
    hard.to_csv(r"data\hard_negatives\round4_hard_humans.csv", index=False)

    seeds = hard.head(n_mirror).sample(frac=1, random_state=args.seed).reset_index(drop=True)
    start = 0
    for model, n in plan:
        part = seeds.iloc[start:start + n]
        start += n
        part.to_csv(rf"data\hard_negatives\round4_for_{model}.csv", index=False)
        print(f"  {model}: {len(part)} mirror seeds {part['source'].value_counts().to_dict()}")
    seeds.to_csv(r"data\hard_negatives\round4_selected.csv", index=False)

    if args.general:
        rest = s[~s.index.isin(hard.index)].sample(frac=1, random_state=args.seed)
        rest = rest[rest.groupby("video_id").cumcount() < 2].head(args.general)
        rest.assign(source="mined_general").to_csv(r"data\hard_negatives\round4_general_humans.csv", index=False)
        print(f"general humans: {len(rest)}")


if __name__ == "__main__":
    main()
