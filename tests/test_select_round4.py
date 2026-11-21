import importlib.util
from pathlib import Path

import pandas as pd

spec = importlib.util.spec_from_file_location("select_round4", Path(__file__).parents[1] / "scripts" / "select_round4.py")
sel = importlib.util.module_from_spec(spec)
spec.loader.exec_module(sel)


def test_videos_with_high_average_come_first():
    s = pd.DataFrame({
        "video_id": ["spike"] * 3 + ["steady"] * 3 + ["top"] * 3 + ["low"] * 3,
        "score":    [0.015, 0.0001, 0.0001,  0.02, 0.03, 0.01,  0.5, 0.4, 0.3,  0.001, 0.002, 0.003],
    })
    r = sel.rank(s, thr=0.0068)
    # spike's second slot is filled from the plain-score tier, after "low"
    assert r["video_id"].tolist() == ["top", "top", "steady", "steady", "spike", "low", "low", "spike"]
    assert r["source"].tolist() == ["hard_video"] * 4 + ["hard_section"] + ["mined_top"] * 3
    assert r.groupby("video_id").size().max() == 2
    # within a video, its highest-scoring sections are kept
    assert sorted(r[r.video_id == "steady"].score) == [0.02, 0.03]
