import numpy as np
import pandas as pd

from detector.metrics import binary_report, breakdown, probs_from_logits, threshold_at_fpr, tpr_at_fpr


def test_probs_from_logits():
    p = probs_from_logits([[0.0, 0.0], [0.0, 100.0], [100.0, 0.0]])
    assert np.allclose(p, [0.5, 1.0, 0.0])


def test_perfect_separation():
    y = [0] * 100 + [1] * 100
    s = list(np.linspace(0, 0.4, 100)) + list(np.linspace(0.6, 1, 100))
    tpr, thr = tpr_at_fpr(y, s, 0.01)
    assert tpr == 1.0
    assert 0.4 < thr <= 0.6


def test_threshold_respects_target_fpr():
    rng = np.random.default_rng(0)
    y = np.array([0] * 2000 + [1] * 2000)
    s = np.concatenate([rng.normal(0.3, 0.15, 2000), rng.normal(0.7, 0.15, 2000)])
    thr = threshold_at_fpr(y, s, 0.01)
    assert (s[y == 0] >= thr).mean() <= 0.01


def test_threshold_never_infinite():
    # If nothing can be flagged within the FPR budget, the threshold is clamped to 1.0.
    thr = threshold_at_fpr([0, 1], [0.9, 0.1], 0.01)
    assert thr == 1.0


def test_binary_report_single_class():
    rep = binary_report([1, 1, 1, 1], [0.9, 0.8, 0.2, 0.95], threshold=0.5)
    assert rep["tpr"] == 0.75
    assert "fpr" not in rep and "auroc" not in rep


def test_breakdown():
    df = pd.DataFrame({"label": [0, 1, 1, 0], "score": [0.1, 0.9, 0.3, 0.6],
                       "generator": ["human", "a", "b", "human"]})
    out = breakdown(df, "generator", 0.5).set_index("generator")
    assert out.loc["a", "tpr"] == 1.0
    assert out.loc["b", "tpr"] == 0.0
    assert out.loc["human", "fpr"] == 0.5
