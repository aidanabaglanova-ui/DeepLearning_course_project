"""APCER, BPCER and ACER, threshold selection and confidence intervals.

Spoof is the positive class, so APCER is the false-negative rate (attacks
accepted as real) and BPCER is the false-positive rate (real faces rejected),
as in ISO/IEC 30107-3. ACER, their average, is a common FAS benchmark metric.
"""

from __future__ import annotations

import math

import numpy as np
from numpy.typing import ArrayLike
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)


def metrics_at(labels: ArrayLike, scores: ArrayLike, threshold: float) -> dict[str, float | int]:
    """Classification metrics when images with ``score >= threshold`` are rejected as spoof."""
    y = np.asarray(labels, dtype=int)
    s = np.asarray(scores, dtype=float)
    pred = (s >= threshold).astype(int)
    tn, fp, fn, tp = confusion_matrix(y, pred, labels=[0, 1]).ravel()
    apcer = fn / (tp + fn) if tp + fn else float("nan")
    bpcer = fp / (tn + fp) if tn + fp else float("nan")
    return {
        "accuracy": float(accuracy_score(y, pred)),
        "precision": float(precision_score(y, pred, zero_division=0)),
        "recall": float(recall_score(y, pred, zero_division=0)),
        "f1": float(f1_score(y, pred, zero_division=0)),
        "roc_auc": float(roc_auc_score(y, s)) if len(np.unique(y)) == 2 else float("nan"),
        "apcer": float(apcer),
        "bpcer": float(bpcer),
        "acer": float((apcer + bpcer) / 2),
        "threshold": float(threshold),
        "n": int(len(y)),
        "tn": int(tn),
        "fp": int(fp),
        "fn": int(fn),
        "tp": int(tp),
    }


def choose_threshold(labels: ArrayLike, scores: ArrayLike) -> float:
    """Threshold that maximises Youden's J = TPR - FPR.

    Because APCER = 1 - TPR and BPCER = FPR, this is also the threshold with
    the lowest ACER among the ROC operating points.
    """
    fpr, tpr, thresholds = roc_curve(np.asarray(labels, dtype=int), np.asarray(scores, dtype=float))
    best = int(np.argmax(tpr - fpr))
    threshold = thresholds[best]
    if not np.isfinite(threshold):
        threshold = 1.0
    return float(np.clip(threshold, 0.0, 1.0))


def wilson_interval(successes: int, total: int, z: float = 1.96) -> tuple[float, float]:
    """Wilson score confidence interval for a binomial proportion (95 % by default)."""
    if total <= 0:
        raise ValueError("total must be positive")
    if not 0 <= successes <= total:
        raise ValueError("successes must be between 0 and total")
    p = successes / total
    denom = 1 + z**2 / total
    centre = (p + z**2 / (2 * total)) / denom
    half = z * math.sqrt(p * (1 - p) / total + z**2 / (4 * total**2)) / denom
    return max(0.0, centre - half), min(1.0, centre + half)
