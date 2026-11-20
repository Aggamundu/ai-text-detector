"""Filler-rate filter (fetch_youtube_commons.py) and new-data split assignment (assign_new_splits.py)."""
import sys
from collections import Counter
from pathlib import Path

import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
pytest.importorskip("huggingface_hub")   # fetch script imports it at module level

from assign_new_splits import split_for  # noqa: E402
from fetch_youtube_commons import filler_rate, latest_date  # noqa: E402


def test_latest_date_handles_slash_formats_conservatively():
    assert latest_date("2021-03-04") == "2021-03-04"
    assert latest_date("2021-03-04T10:00:00") == "2021-03-04"
    assert latest_date("08/12/2022") == "2022-12-08"     # 12 Aug or 8 Dec -> assume the later
    assert latest_date("11/11/2022") == "2022-11-11"     # past the cutoff, though '11/..' < '2022-..' as text
    assert latest_date("25/01/2020") == "2020-01-25"     # only day-first is valid
    assert latest_date("garbage") is None and latest_date(None) is None


def test_filler_rate_counts_um_uh_variants_per_thousand_words():
    text = "so um we went uh there and umm it was uhh fine erm " + "word " * 987   # 13 + 987 = 1,000 words
    assert filler_rate(text) == pytest.approx(5.0, abs=0.01)
    assert filler_rate("the summer umbrella was huge and humble") == 0   # no false hits inside words


def test_new_group_split_is_stable_and_roughly_proportional():
    assert split_for("chanX", 0.25, 0.25, "round1") == split_for("chanX", 0.25, 0.25, "round1")
    counts = Counter(split_for(f"chan{i}", 0.25, 0.25, "round1") for i in range(4000))
    assert abs(counts["val"] / 4000 - 0.25) < 0.03
    assert abs(counts["test"] / 4000 - 0.25) < 0.03


def test_assign_new_splits_keeps_master_split_for_known_groups(tmp_path, monkeypatch):
    import assign_new_splits

    master = tmp_path / "master.csv"
    pd.DataFrame({"text": ["a"], "label": [0], "group": ["known"], "split": ["test"]}).to_csv(master, index=False)
    new = tmp_path / "new.csv"
    pd.DataFrame({"text": ["b", "c", "d"], "label": 0, "group": ["known", "fresh", "fresh"]}).to_csv(new, index=False)
    monkeypatch.setattr(sys, "argv", ["x", "--data", str(new), "--master", str(master), "--val", "0.5", "--test", "0.5"])
    assign_new_splits.main()
    out = pd.read_csv(new)
    assert out.loc[0, "split"] == "test"
    assert out.loc[1, "split"] == out.loc[2, "split"] in ("val", "test")   # one channel, one split
