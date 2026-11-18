"""Peek at the YouTube-Commons dataset without downloading it.

Reads only ONE parquet file's footer (the schema) plus a few rows, so it
finishes in seconds and uses almost no bandwidth.

    python scripts/inspect_youtube_commons.py
    python scripts/inspect_youtube_commons.py --rows 5 --file-index 3
"""
import argparse

import pandas as pd
import pyarrow.parquet as pq
from huggingface_hub import HfFileSystem

REPO = "datasets/PleIAs/YouTube-Commons"


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--rows", type=int, default=3, help="sample rows to print")
    ap.add_argument("--file-index", type=int, default=0, help="which parquet file to inspect")
    args = ap.parse_args()

    fs = HfFileSystem()
    files = sorted(fs.glob(f"{REPO}/**/*.parquet"))
    if not files:
        raise SystemExit(f"No parquet files found under {REPO}")

    print(f"Found {len(files)} parquet files. First few:")
    for f in files[:5]:
        print("   ", f)

    path = files[args.file_index]
    print(f"\nInspecting: {path}")

    with fs.open(path) as fh:
        pf = pq.ParquetFile(fh)
        print(f"Rows in this file: {pf.metadata.num_rows:,}  (row groups: {pf.num_row_groups})")

        print("\n=== SCHEMA (column: type) ===")
        for field in pf.schema_arrow:
            print(f"  {field.name}: {field.type}")

        sample = pf.read_row_group(0).slice(0, args.rows).to_pandas()

    print(f"\n=== FIRST {args.rows} ROWS (long values truncated) ===")
    with pd.option_context("display.max_colwidth", 80, "display.width", 200):
        for i, row in sample.iterrows():
            print(f"\n--- row {i} ---")
            for col, val in row.items():
                print(f"  {col:24s} {str(val)[:80]!r}")


if __name__ == "__main__":
    main()
