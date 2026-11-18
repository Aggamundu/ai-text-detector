"""Add `yt_category`, `domain` and `format` columns to a CSV of YouTube videos.

`yt_category` / `domain` are the video's official YouTube category (Gaming,
Education, ...); `domain` is normalized to the names the mirror prompts know.
`format` is a format the title states outright (tutorial, review, ...), else
blank. See src/detector/domains.py.

Uses the YouTube Data API v3 `videos.list` endpoint: 50 videos per request,
1 quota unit each (free quota is 10,000 units/day, so 3,000 videos = 60 units).

Needs an API key in the YOUTUBE_API_KEY environment variable (never commit it):

    $env:YOUTUBE_API_KEY = "your-key"          # PowerShell, current session only
    python scripts/add_youtube_categories.py --data data/human.csv --out data/human_with_domain.csv

Videos that were deleted or made private since the dataset was built get
domain = "unknown" (their prompt then relies on the title format, if any).
"""
import argparse
import json
import os
import sys
import urllib.error
import urllib.parse
import urllib.request

import pandas as pd

from detector.domains import domain_for, format_from_title
from detector.generators import load_dotenv

API ="https://www.googleapis.com/youtube/v3"


def api_get(endpoint, params, key):
    url = f"{API}/{endpoint}?" + urllib.parse.urlencode({**params, "key": key})
    try:
        with urllib.request.urlopen(url, timeout=30) as r:
            return json.load(r)
    except urllib.error.HTTPError as e:
        body = e.read().decode("utf-8", "replace")
        try:
            err = json.loads(body)["error"]
            msg = f"{err.get('code')} {err.get('message')}"
        except Exception:
            msg = body[:300]
        raise RuntimeError(f"YouTube API error on /{endpoint}: {msg}") from None


def category_names(key, region="US"):
    """categoryId -> name, e.g. '20' -> 'Gaming'."""
    data = api_get("videoCategories", {"part": "snippet", "regionCode": region}, key)
    return {c["id"]: c["snippet"]["title"] for c in data.get("items", [])}


def video_categories(video_ids, key):
    """video_id -> categoryId, 50 ids per request."""
    out = {}
    for i in range(0, len(video_ids), 50):
        batch = video_ids[i:i + 50]
        data = api_get("videos", {"part": "snippet", "id": ",".join(batch), "maxResults": 50}, key)
        for item in data.get("items", []):
            out[item["id"]] = item["snippet"].get("categoryId")
        print(f"  looked up {min(i + 50, len(video_ids))}/{len(video_ids)}")
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", required=True, help="input CSV with a video_id column")
    ap.add_argument("--out", required=True, help="output CSV (input + category_id, yt_category, domain)")
    ap.add_argument("--id-col", default="video_id")
    ap.add_argument("--title-col", default="title")
    args = ap.parse_args()

    load_dotenv()   # a YOUTUBE_API_KEY=... line in the git-ignored .env works too
    key = os.environ.get("YOUTUBE_API_KEY")
    if not key:
        sys.exit("YOUTUBE_API_KEY is not set. Create a key for 'YouTube Data API v3' in Google Cloud "
                 "Console, then add a line  YOUTUBE_API_KEY=your-key  to .env  (or run "
                 "$env:YOUTUBE_API_KEY = \"your-key\" in this terminal)")

    df = pd.read_csv(args.data)
    ids = df[args.id_col].dropna().astype(str).unique().tolist()
    print(f"{len(df)} rows, {len(ids)} unique video ids")

    names = category_names(key)
    cats = video_categories(ids, key)

    df["category_id"] = df[args.id_col].astype(str).map(cats)
    df["yt_category"] = df["category_id"].map(names).fillna("unknown")
    titles = df[args.title_col] if args.title_col in df.columns else [None] * len(df)
    df["domain"] = [domain_for(c) for c in df["yt_category"]]
    df["format"] = [format_from_title(t) for t in titles]
    df.to_csv(args.out, index=False)

    print(f"\nWrote {len(df)} rows to {args.out}")
    print("\nDomains (YouTube category):\n" + df["domain"].value_counts().to_string())
    print("\nFormats from titles:\n" + df["format"].fillna("(none)").value_counts().to_string())


if __name__ == "__main__":
    try:
        main()
    except RuntimeError as e:
        sys.exit(str(e))
