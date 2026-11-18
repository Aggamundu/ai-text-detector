"""Metrics that matter for detectors: AUROC and detection rate at a fixed,
low false-positive rate (falsely accusing a human is the costly error)."""
from __future__ import annotations

import logging

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score, roc_curve

log = logging.getLogger(__name__)


def probs_from_logits(logits) -> np.ndarray:
    """Softmax over 2 classes -> P(AI)."""
    logits = np.asarray(logits, dtype=np.float64)
    logits = logits - logits.max(axis=1, keepdims=True)
    e = np.exp(logits)
    return e[:, 1] / e.sum(axis=1)


def tpr_at_fpr(y, scores, target_fpr: float) -> tuple[float, float]:
    """Highest TPR achievable with FPR <= target. Returns (tpr, threshold)."""
    y, scores = np.asarray(y), np.asarray(scores)
    fpr, tpr, thr = roc_curve(y, scores)
    i = np.where(fpr <= target_fpr)[0][-1]
    # roc_curve's first threshold is +inf ("flag nothing"); clamp to a usable value.
    return float(tpr[i]), float(min(thr[i], 1.0))


def threshold_at_fpr(y, scores, target_fpr: float) -> float:
    y = np.asarray(y)
    n_human = int((y == 0).sum())
    if n_human * target_fpr < 10:
        log.warning(
            "Only %d human examples to set a %.1f%% FPR threshold - it will be noisy. "
            "Aim for at least %d human validation texts.",
            n_human, 100 * target_fpr, int(np.ceil(10 / target_fpr)))
    return tpr_at_fpr(y, scores, target_fpr)[1]


def binary_report(y, scores, threshold: float) -> dict:
    """Metrics at a fixed threshold. Works for single-class subsets too
    (e.g. a set with only one generator's AI text reports just TPR)."""
    y = np.asarray(y).astype(int)
    s = np.asarray(scores, dtype=float)
    pred = s >= threshold
    rep: dict = {"n": int(len(y)), "n_ai": int(y.sum()), "n_human": int((y == 0).sum()),
                 "threshold": float(threshold)}
    if rep["n_ai"]:
        rep["tpr"] = float(pred[y == 1].mean())        # share of AI text caught
    if rep["n_human"]:
        rep["fpr"] = float(pred[y == 0].mean())        # share of humans falsely flagged
    if rep["n_ai"] and rep["n_human"]:
        rep["auroc"] = float(roc_auc_score(y, s))
        rep["precision"] = float((pred & (y == 1)).sum() / pred.sum()) if pred.any() else None
    return rep


def breakdown(df: pd.DataFrame, col: str, threshold: float, max_rows: int = 30) -> pd.DataFrame:
    """Per-value report for a column (e.g. generator or domain). Needs `label` and `score`."""
    rows = []
    for value, g in df.groupby(col):
        rep = binary_report(g["label"], g["score"], threshold)
        rows.append({col: value, **{k: rep.get(k) for k in ("n", "n_ai", "n_human", "tpr", "fpr", "auroc")}})
    out = pd.DataFrame(rows).sort_values("n", ascending=False)
    return out.head(max_rows)


def hf_compute_metrics(target_fpr: float):
    """compute_metrics callback for the Hugging Face Trainer."""

    def fn(eval_pred):
        logits, labels = eval_pred
        p = probs_from_logits(logits)
        out = {"accuracy_at_0.5": float(((p >= 0.5) == labels).mean())}
        if len(np.unique(labels)) == 2:
            out["auroc"] = float(roc_auc_score(labels, p))
            out[f"tpr_at_{target_fpr:g}_fpr"] = tpr_at_fpr(labels, p, target_fpr)[0]
        return out

    return fn


def format_report(rep: dict) -> str:
    def pct(v):
        return "n/a" if v is None else f"{v:.2%}"

    parts = [f"n={rep['n']} (AI {rep['n_ai']}, human {rep['n_human']})"]
    if "tpr" in rep:
        parts.append(f"AI caught (TPR) {pct(rep['tpr'])}")
    if "fpr" in rep:
        parts.append(f"humans flagged (FPR) {pct(rep['fpr'])}")
    if "auroc" in rep:
        parts.append(f"AUROC {rep['auroc']:.4f}")
    return " | ".join(parts)
