"""Build the HUMAN half of the dataset from PleIAs/YouTube-Commons.

Keeps only videos that are
  * spoken in English AND transcribed in English (drops machine translations),
  * uploaded before --before (default 2022-06-01, i.e. pre-ChatGPT),
  * at least --min-words long after cleaning,
and caps each channel at --per-channel videos so no single creator dominates.

Files are visited in a random (seeded) order and the script stops as soon as it
has --target rows, so it only downloads as much as it needs. Each parquet file
is ~50k rows; the cheap metadata columns are read first and the large `text`
column is only fetched for files that contain at least one match.

    python scripts/fetch_youtube_commons.py
    python scripts/fetch_youtube_commons.py --target 5000 --per-channel 10 --out data/human.csv

Fetching MORE data later (e.g. a hard-negative mining pool)? Pass the datasets
you already have with --exclude. That skips every video already used and every
channel in their val/test splits, so nothing new can leak a test speaker into
training:

    python scripts/fetch_youtube_commons.py --exclude data/processed/dataset.csv \
        --target 5000 --out data/raw/human_pool.csv

Need data that can go to ANY split (e.g. to grow val/test)? Add
--new-channels-only: every channel in the --exclude datasets is skipped, not
just their val/test channels.

Scripted / polished speech (narration, news, audiobooks, lectures read from
notes) has few "um"/"uh" fillers. --max-filler-rate keeps only videos with at
most that many fillers per 1,000 words (0 = none at all):

    python scripts/fetch_youtube_commons.py --exclude data/processed/dataset.csv \
        --new-channels-only --max-filler-rate 0.5 --out data/raw/scripted_pool.csv

Output columns: text, label (=0), group (=channel_id), generator (="human"),
                video_id, title, channel, date, word_count, filler_rate
"""
import argparse
import html
import random
import re
from collections import Counter
from pathlib import Path

import pandas as pd
import pyarrow.compute as pc
import pyarrow.parquet as pq
from huggingface_hub import HfFileSystem

from detector.data import load_exclusions

REPO = "datasets/PleIAs/YouTube-Commons"
META_COLS = ["video_id", "title", "channel", "channel_id", "date",
             "original_language", "transcription_language"]

TAG_RE = re.compile(r"\[[^\]]{0,40}\]")   # [Music], [Applause], [Musik] ...
WS_RE = re.compile(r"\s+")
FILLER_RE = re.compile(r"\b(?:u+m+|u+h+|e+rm+|uhm+)\b", re.I)   # um, umm, uh, uhh, erm, uhm


ISO_RE = re.compile(r"^(\d{4})-(\d{2})-(\d{2})")
SLASH_RE = re.compile(r"^(\d{1,2})/(\d{1,2})/(\d{4})$")


def latest_date(s) -> str | None:
    """The date as YYYY-MM-DD, or None if unreadable. Most rows are ISO, but some
    are 'MM/DD/YYYY' or 'DD/MM/YYYY' (ambiguous); for those the LATER of the two
    readings is returned, so a cutoff check is never fooled by the format.
    (The parquet's string filter lets every slash date through: '11/11/2022' < '2022-06-01'.)"""
    s = str(s or "").strip()
    if m := ISO_RE.match(s):
        return "-".join(m.groups())
    if m := SLASH_RE.match(s):
        a, b, y = int(m[1]), int(m[2]), m[3]
        readings = [f"{y}-{mo:02d}-{d:02d}" for mo, d in ((a, b), (b, a)) if 1 <= mo <= 12 and 1 <= d <= 31]
        return max(readings) if readings else None
    return None


def filler_rate(text: str) -> float:
    """Fillers ("um", "uh", ...) per 1,000 words."""
    words = len(text.split())
    return 1000 * len(FILLER_RE.findall(text)) / max(words, 1)


def clean(text: str) -> str:
    text = html.unescape(text or "").replace("\xa0", " ")   # &nbsp; &amp; &#39; ...
    return WS_RE.sub(" ", TAG_RE.sub(" ", text)).strip()


def matching_rows(pf, before):
    """Indices of rows passing the language + date filter (metadata only)."""
    meta = pf.read(columns=["date", "original_language", "transcription_language"])
    mask = pc.and_(
        pc.and_(pc.equal(meta["original_language"], "en"),
                pc.equal(meta["transcription_language"], "en")),
        pc.less(meta["date"], before),
    )
    mask = pc.fill_null(mask, False)
    return pc.indices_nonzero(mask)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--target", type=int, default=3000, help="how many transcripts to collect")
    ap.add_argument("--per-channel", type=int, default=15, help="max videos per channel")
    ap.add_argument("--before", default="2022-06-01", help="keep videos uploaded before this date (YYYY-MM-DD)")
    ap.add_argument("--min-words", type=int, default=50)
    ap.add_argument("--max-words", type=int, default=5000, help="drop very long transcripts (lectures, streams)")
    ap.add_argument("--max-files", type=int, default=60, help="give up after scanning this many parquet files")
    ap.add_argument("--max-per-file", type=int,
                    help="take at most this many videos from one parquet file (spreads the sample out)")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--exclude", nargs="+", default=[],
                    help="existing dataset CSVs: skip their videos and every channel in their val/test splits")
    ap.add_argument("--new-channels-only", action="store_true",
                    help="skip EVERY channel in the --exclude datasets, so the output can go to any split")
    ap.add_argument("--max-filler-rate", type=float,
                    help="keep only videos with at most this many um/uh per 1,000 words (scripted speech)")
    ap.add_argument("--title-regex", help="keep only videos whose title matches (case-insensitive)")
    ap.add_argument("--out", default="data/human.csv")
    args = ap.parse_args()
    title_re = re.compile(args.title_regex, re.I) if args.title_regex else None

    ex = load_exclusions(args.exclude)
    blocked = ex.groups if args.new_channels_only else ex.eval_groups
    if args.exclude:
        kind = "existing" if args.new_channels_only else "val/test"
        print(f"Excluding {len(ex.video_ids)} used videos and {len(blocked)} {kind} channels.")

    fs = HfFileSystem()
    files = sorted(fs.glob(f"{REPO}/**/*.parquet"))
    random.Random(args.seed).shuffle(files)
    print(f"{len(files)} parquet files available; scanning up to {args.max_files}.")

    per_channel = Counter()
    seen_ids, rows = set(ex.video_ids), []
    skipped = Counter()

    for n, path in enumerate(files[: args.max_files], 1):
        with fs.open(path) as fh:
            pf = pq.ParquetFile(fh)
            idx = matching_rows(pf, args.before)
            if len(idx) == 0:
                print(f"[{n}] {path.rsplit('/', 1)[-1]}: 0 matches")
                continue
            table = pf.read(columns=META_COLS + ["text"]).take(idx)

        df = table.to_pandas()
        df = df.sample(frac=1, random_state=args.seed + n)       # don't always take the same videos per channel
        added = 0
        for r in df.itertuples(index=False):
            if r.video_id in ex.video_ids:
                skipped["already_used"] += 1
                continue
            if r.channel_id in blocked:
                skipped["excluded_channel"] += 1
                continue
            if r.video_id in seen_ids or per_channel[r.channel_id] >= args.per_channel:
                continue
            date = latest_date(r.date)
            if date is None or date >= args.before:
                skipped["date"] += 1
                continue
            if title_re and not title_re.search(r.title if isinstance(r.title, str) else ""):
                continue
            text = clean(r.text)
            wc = len(text.split())
            if not (args.min_words <= wc <= args.max_words):
                continue
            fr = filler_rate(text)
            if args.max_filler_rate is not None and fr > args.max_filler_rate:
                skipped["fillers"] += 1
                continue
            seen_ids.add(r.video_id)
            per_channel[r.channel_id] += 1
            rows.append({"text": text, "label": 0, "group": r.channel_id, "generator": "human",
                         "video_id": r.video_id, "title": r.title, "channel": r.channel,
                         "date": date, "word_count": wc, "filler_rate": round(fr, 2)})
            added += 1
            if len(rows) >= args.target or (args.max_per_file and added >= args.max_per_file):
                break

        print(f"[{n}] {path.rsplit('/', 1)[-1]}: {len(idx)} matches, kept {added} "
              f"-> {len(rows)}/{args.target} rows, {len(per_channel)} channels")
        if len(rows) >= args.target:
            break

    if not rows:
        raise SystemExit("No rows matched - check the filters.")

    out = pd.DataFrame(rows).drop_duplicates(subset="text")
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    out.to_csv(args.out, index=False)

    print(f"\nWrote {len(out)} rows to {args.out}")
    print(f"  channels:   {out['group'].nunique()}")
    print(f"  dates:      {out['date'].min()} .. {out['date'].max()}")
    print(f"  word count: median {int(out['word_count'].median())}, "
          f"min {out['word_count'].min()}, max {out['word_count'].max()}")
    if skipped:
        print(f"  skipped:    {skipped['already_used']} already-used videos, "
              f"{skipped['excluded_channel']} from excluded channels, {skipped['fillers']} too many fillers, "
              f"{skipped['date']} after the cutoff or with an unreadable date")
    if len(out) < args.target:
        print(f"  NOTE: only reached {len(out)}/{args.target}; raise --max-files or --per-channel.")


if __name__ == "__main__":
    main()
