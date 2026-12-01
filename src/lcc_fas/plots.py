"""Figures for training curves, per-model evaluation and model comparison."""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from sklearn.metrics import confusion_matrix, roc_auc_score, roc_curve  # noqa: E402


def plot_model(run_dir: str | Path, out_file: str | Path | None = None) -> Path:
    """Loss/accuracy/validation curves, test ROC, confusion matrix and score histogram."""
    run_dir = Path(run_dir)
    history = pd.read_csv(run_dir / "history.csv")
    preds = pd.read_csv(run_dir / "test_predictions.csv")
    metrics = json.loads((run_dir / "test_metrics.json").read_text())
    y, s, t = preds["label"].to_numpy(), preds["spoof_probability"].to_numpy(), metrics["threshold"]

    fig, axes = plt.subplots(2, 3, figsize=(17, 9))
    ax = axes[0, 0]
    ax.plot(history.epoch, history.train_loss, label="train")
    ax.plot(history.epoch, history.val_loss, label="val")
    ax.set(title="Loss", xlabel="Epoch")
    ax.legend()
    ax = axes[0, 1]
    ax.plot(history.epoch, history.train_accuracy, label="train @0.5")
    ax.plot(history.epoch, history.val_accuracy, label="val @ selected threshold")
    ax.set(title="Accuracy", xlabel="Epoch", ylim=(0, 1))
    ax.legend()
    ax = axes[0, 2]
    ax.plot(history.epoch, history.val_auc, label="val AUC")
    ax.plot(history.epoch, history.val_acer, label="val ACER")
    ax.set(title="Validation metrics", xlabel="Epoch")
    ax.legend()
    ax = axes[1, 0]
    fpr, tpr, _ = roc_curve(y, s)
    ax.plot(fpr, tpr, label=f"AUC={metrics['roc_auc']:.3f}")
    ax.plot([0, 1], [0, 1], "--", alpha=0.5)
    ax.set(title="Test ROC", xlabel="FPR (BPCER)", ylabel="TPR (1 - APCER)")
    ax.legend()
    ax = axes[1, 1]
    cm = confusion_matrix(y, (s >= t).astype(int), labels=[0, 1])
    ax.imshow(cm, cmap="Blues")
    for (i, j), value in np.ndenumerate(cm):
        ax.text(j, i, str(value), ha="center", va="center", fontsize=14)
    ax.set(
        title="Test confusion matrix",
        xlabel="Predicted",
        ylabel="Actual",
        xticks=[0, 1],
        yticks=[0, 1],
        xticklabels=["Real", "Spoof"],
        yticklabels=["Real", "Spoof"],
    )
    ax = axes[1, 2]
    ax.hist(s[y == 0], bins=30, alpha=0.65, label="real")
    ax.hist(s[y == 1], bins=30, alpha=0.65, label="spoof")
    ax.axvline(t, linestyle="--", color="black", label=f"t={t:.3f}")
    ax.set(title="Test spoof scores", xlabel="P(spoof)")
    ax.legend()
    fig.suptitle(f"{run_dir.name} — LCC-FASD", fontsize=15)
    fig.tight_layout()
    out_file = Path(out_file or run_dir / "training_and_evaluation.png")
    fig.savefig(out_file, dpi=150)
    plt.close(fig)
    return out_file


def plot_comparison(summary: pd.DataFrame, out_dir: str | Path) -> list[Path]:
    """Bar chart of APCER/BPCER/ACER (in %) for all models in ``summary``."""
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    fig, ax = plt.subplots(figsize=(9, 5))
    (summary.set_index("model")[["apcer", "bpcer", "acer"]] * 100).plot.bar(ax=ax)
    ax.set(title="LCC-FASD test error rates (lower is better)", ylabel="%", xlabel="")
    ax.tick_params(axis="x", rotation=20)
    fig.tight_layout()
    bars = out_dir / "error_rates.png"
    fig.savefig(bars, dpi=160)
    plt.close(fig)
    return [bars]


def plot_roc_curves(run_dirs: list[Path], out_file: str | Path) -> Path:
    """Overlay test ROC curves of several runs."""
    fig, ax = plt.subplots(figsize=(7, 6))
    for run_dir in run_dirs:
        df = pd.read_csv(run_dir / "test_predictions.csv")
        fpr, tpr, _ = roc_curve(df.label, df.spoof_probability)
        auc = roc_auc_score(df.label, df.spoof_probability)
        ax.plot(fpr, tpr, label=f"{run_dir.name} (AUC={auc:.3f})")
    ax.plot([0, 1], [0, 1], "k--", alpha=0.4)
    ax.set(xlabel="FPR", ylabel="TPR", title="Test ROC curves — all models")
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(out_file, dpi=160)
    plt.close(fig)
    return Path(out_file)
