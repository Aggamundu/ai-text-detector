"""Split full-video transcripts into ~350-word chunks, one row per chunk.

Why: a 10-minute video is ~1,500 words, but the model reads ~400 words per
window and mirrors can't be generated at full-video length cheaply. Chunks of
one video keep the video's `group`, so they always land in the same split
(no leakage between near-identical parts of the same video).

    python scripts/chunk_transcripts.py --input data/raw/transcripts.csv --out data/processed/dataset.csv

Input: one row per video with `text` and either `group` or `video_id`
(anything else - label, domain, split... - is copied to every chunk).
Output adds: chunk_index, n_chunks (before sampling), video_words.

Run this BEFORE make_splits.py and generate_mirrors.py. The mirror prompts use
chunk_index/n_chunks to ask for an opening, middle or closing section, so AI
chunks don't all have intros and sign-offs while human middle chunks don't.
"""
import argparse
import hashlib
from pathlib import Path

import pandas as pd

from detector.text import chunk_words


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--input", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--text-col", default="text")
    ap.add_argument("--size", type=int, default=350, help="target words per chunk (~450 tokens)")
    ap.add_argument("--min-words", type=int, default=150, help="avoid chunks shorter than this")
    ap.add_argument("--max-chunks", type=int, default=6,
                    help="keep at most this many evenly spaced chunks per video (0 = all)")
    args = ap.parse_args()

    df = pd.read_csv(args.input).rename(columns={args.text_col: "text"})
    if "group" not in df.columns:
        if "video_id" in df.columns:
            df["group"] = df["video_id"].astype(str)
        else:
            df["group"] = ["v_" + hashlib.sha1(str(t).encode("utf-8")).hexdigest()[:12] for t in df["text"]]
            print("No group/video_id column: using a hash of each transcript as its group.")

    rows, skipped = [], 0
    for rec in df.to_dict("records"):
        chunks, n = chunk_words(rec["text"], args.size, args.min_words, args.max_chunks or None)
        if not chunks:
            skipped += 1
            continue
        video_words = len(str(rec["text"]).split())
        for idx, chunk in chunks:
            rows.append({**rec, "text": chunk, "chunk_index": idx, "n_chunks": n, "video_words": video_words})

    out = pd.DataFrame(rows)
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    out.to_csv(args.out, index=False)

    words = out["text"].str.split().str.len()
    print(f"{len(df)} videos -> {len(out)} chunks (skipped {skipped} empty)")
    print(f"chunk words: median {int(words.median())}, min {words.min()}, max {words.max()}")
    per = out.groupby("video_id" if "video_id" in out.columns else "group").size()
    print(f"chunks per video: median {int(per.median())}, max {per.max()}")
    print(f"Wrote {args.out}")


if __name__ == "__main__":
    main()
