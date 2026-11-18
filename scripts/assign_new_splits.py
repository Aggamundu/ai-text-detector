"""Give NEW data a train/val/test split without touching the frozen master splits.

make_splits.py runs once on round 0. To grow val/test later, fetch data from
brand-new channels (fetch_youtube_commons.py --new-channels-only), chunk it,
and run this on it:

    python scripts/assign_new_splits.py --data data/processed/general_chunks.csv \
        --master data/processed/dataset.csv --val 0.25 --test 0.25

  * A group (channel) already in the master keeps the master's split.
  * A new group gets a split from a hash of its name, so the result doesn't
    depend on what else is in the file and re-running gives the same answer.
Every chunk of a channel therefore lands in one split.
"""
import argparse
import hashlib

import pandas as pd

from detector.data import SPLITS, normalize_split_column


def hash_unit(group: str, salt: str) -> float:
    """Stable pseudo-random number in [0, 1) for a group."""
    h = hashlib.sha1(f"{salt}:{group}".encode("utf-8")).hexdigest()
    return int(h[:12], 16) / 16 ** 12


def split_for(group: str, val: float, test: float, salt: str) -> str:
    u = hash_unit(group, salt)
    return "val" if u < val else "test" if u < val + test else "train"


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", required=True, help="new data CSV with a group column")
    ap.add_argument("--master", nargs="+", required=True, help="dataset(s) with frozen splits")
    ap.add_argument("--val", type=float, required=True, help="fraction of NEW groups for val")
    ap.add_argument("--test", type=float, required=True, help="fraction of NEW groups for test")
    ap.add_argument("--salt", default="round1")
    ap.add_argument("--out", help="default: overwrite --data")
    args = ap.parse_args()
    if not 0 <= args.val + args.test <= 1:
        raise SystemExit("--val + --test must be between 0 and 1")

    df = pd.read_csv(args.data)
    if "group" not in df.columns:
        raise SystemExit(f"{args.data} has no group column")

    known = {}
    for p in args.master:
        m = pd.read_csv(p, usecols=lambda c: c in ("group", "split"))
        if "split" in m.columns:
            m["split"] = normalize_split_column(m["split"])
            known.update(dict(zip(m["group"].astype(str), m["split"])))

    groups = df["group"].astype(str)
    df["split"] = [known.get(g) or split_for(g, args.val, args.test, args.salt) for g in groups]
    n_known = int(groups.isin(known.keys()).sum())

    out = args.out or args.data
    df.to_csv(out, index=False)
    print(f"Wrote {out}: {len(df)} rows, {groups.nunique()} groups "
          f"({n_known} rows from groups already in the master kept their split)")
    for s in SPLITS:
        part = df[df["split"] == s]
        print(f"  {s:5}: {len(part):5} rows, {part['group'].nunique():4} groups")


if __name__ == "__main__":
    main()
