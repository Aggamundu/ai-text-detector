import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from calibrate_threshold import threshold_for  # noqa: E402


def test_threshold_flags_at_most_target():
    scores = np.linspace(0, 1, 10_000)
    thr, allowed = threshold_for(scores, 0.001)          # 10 allowed
    assert allowed == 10 and (scores >= thr).sum() == 10


def test_threshold_zero_allowed_flags_nothing():
    scores = np.array([0.1, 0.9, 0.5])
    thr, allowed = threshold_for(scores, 0.0001)
    assert allowed == 0 and (scores >= thr).sum() == 0 and thr > 0.9
