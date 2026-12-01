"""Training loop, inference and per-model evaluation."""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import roc_auc_score
from torch import nn
from torch.utils.data import DataLoader
from tqdm.auto import tqdm

from . import REAL, SPOOF
from .config import Config
from .data import Sample
from .losses import make_loss
from .metrics import choose_threshold, metrics_at
from .models import build_model, count_parameters
from .utils import save_json, seed_everything


@torch.no_grad()
def predict(
    model: nn.Module,
    loader: DataLoader,
    device: torch.device,
    criterion: nn.Module | None = None,
) -> tuple[np.ndarray, np.ndarray, float | None]:
    """Return labels, spoof probabilities and (optionally) the mean loss."""
    model.eval()
    labels: list[float] = []
    scores: list[float] = []
    loss_sum, n = 0.0, 0
    for x, y in loader:
        x = x.to(device, non_blocking=True)
        y = y.to(device, non_blocking=True)
        with torch.autocast(device_type=device.type, enabled=device.type == "cuda"):
            logits = model(x).reshape(-1)
            loss = criterion(logits, y) if criterion is not None else None
        if loss is not None:
            loss_sum += float(loss.item()) * len(y)
        n += len(y)
        labels.extend(y.cpu().numpy())
        scores.extend(logits.float().sigmoid().cpu().numpy())
    mean_loss = loss_sum / n if criterion is not None and n else None
    return np.asarray(labels, dtype=int), np.asarray(scores, dtype=float), mean_loss


def positive_class_weight(train_rows: list[Sample]) -> float:
    """``n_real / n_spoof`` on the training split, used to weight spoof samples."""
    n_real = sum(label == REAL for _, label in train_rows)
    n_spoof = sum(label == SPOOF for _, label in train_rows)
    if n_real == 0 or n_spoof == 0:
        raise ValueError("Training split must contain both classes")
    return n_real / n_spoof


def train_one(
    name: str,
    cfg: Config,
    splits: dict[str, list[Sample]],
    loaders: dict[str, DataLoader],
    device: torch.device,
    force: bool = False,
) -> dict[str, Any]:
    """Train one architecture, select the checkpoint and threshold, and evaluate on test.

    Artefacts written to ``<results_dir>/<name>/``: ``best.pt``, ``latest.pt``,
    ``history.csv``, ``threshold.json``, ``test_metrics.json``,
    ``test_predictions.csv`` and ``run_config.json``. Finished runs are skipped
    and interrupted runs resume from ``latest.pt`` unless ``force`` is set.
    """
    out = Path(cfg.results_dir) / name
    out.mkdir(parents=True, exist_ok=True)
    done, run_config = out / "test_metrics.json", out / "run_config.json"
    latest, best_file = out / "latest.pt", out / "best.pt"
    config_id = cfg.config_id()

    if run_config.exists() and not force:
        old = json.loads(run_config.read_text())
        if old.get("config_id") != config_id:
            raise RuntimeError(
                f"Configuration changed for {name}. Use another results_dir or pass --force."
            )
    if done.exists() and not force:
        print(f"SKIP {name}: results already in {out}")
        return json.loads(done.read_text())
    save_json(run_config, {"config_id": config_id, "config": cfg.to_dict(), "model": name})

    seed_everything(cfg.seed, cfg.deterministic)
    model = build_model(name, pretrained=cfg.pretrained).to(device)
    criterion = make_loss(cfg.loss, positive_class_weight(splits["train"]), cfg.focal_gamma, device)
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=cfg.learning_rate, weight_decay=cfg.weight_decay
    )
    scaler = torch.amp.GradScaler("cuda", enabled=device.type == "cuda")

    start, best_auc, bad, history = 0, -float("inf"), 0, []
    if latest.exists() and not force:
        state = torch.load(latest, map_location=device, weights_only=False)
        model.load_state_dict(state["model"])
        optimizer.load_state_dict(state["optimizer"])
        scaler.load_state_dict(state["scaler"])
        start, best_auc, bad, history = (
            state["epoch"] + 1,
            state["best_auc"],
            state["bad"],
            state["history"],
        )
        print(f"RESUME {name} from epoch {start + 1}")

    for epoch in range(start, cfg.epochs):
        model.train()
        running, n, correct = 0.0, 0, 0
        tic = time.perf_counter()
        for x, y in tqdm(loaders["train"], desc=f"{name} {epoch + 1}/{cfg.epochs}", leave=False):
            x = x.to(device, non_blocking=True)
            y = y.to(device, non_blocking=True)
            optimizer.zero_grad(set_to_none=True)
            with torch.autocast(device_type=device.type, enabled=device.type == "cuda"):
                logits = model(x).reshape(-1)
                loss = criterion(logits, y)
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
            running += loss.item() * len(y)
            n += len(y)
            correct += int(((logits.detach().sigmoid() >= 0.5) == y.bool()).sum().item())

        vy, vp, val_loss = predict(model, loaders["val"], device, criterion)
        val_auc = float(roc_auc_score(vy, vp))
        val_threshold = choose_threshold(vy, vp)
        vm = metrics_at(vy, vp, val_threshold)
        entry = {
            "epoch": epoch + 1,
            "train_loss": running / n,
            "train_accuracy": correct / n,
            "val_loss": val_loss,
            "val_accuracy": vm["accuracy"],
            "val_auc": val_auc,
            "val_acer": vm["acer"],
            "val_threshold": val_threshold,
            "epoch_seconds": time.perf_counter() - tic,
        }
        history.append(entry)
        if val_auc > best_auc + 1e-6:
            best_auc, bad = val_auc, 0
            torch.save({"model": model.state_dict(), "epoch": epoch, "val_auc": val_auc}, best_file)
        else:
            bad += 1
        torch.save(
            {
                "model": model.state_dict(),
                "optimizer": optimizer.state_dict(),
                "scaler": scaler.state_dict(),
                "epoch": epoch,
                "best_auc": best_auc,
                "bad": bad,
                "history": history,
            },
            latest,
        )
        pd.DataFrame(history).to_csv(out / "history.csv", index=False)
        print(
            f" {name} {epoch + 1:2d}: train loss {entry['train_loss']:.4f} "
            f"val loss {val_loss:.4f} val AUC {val_auc:.4f} val ACER {vm['acer']:.4f}"
        )
        if bad >= cfg.patience:
            print("Early stopping")
            break

    if not best_file.exists():
        raise RuntimeError("No best checkpoint was written; training did not run")
    return evaluate_checkpoint(name, cfg, splits, loaders, device, criterion)


def evaluate_checkpoint(
    name: str,
    cfg: Config,
    splits: dict[str, list[Sample]],
    loaders: dict[str, DataLoader],
    device: torch.device,
    criterion: nn.Module | None = None,
) -> dict[str, Any]:
    """Load ``best.pt``, choose the threshold on validation and evaluate on test."""
    out = Path(cfg.results_dir) / name
    model = build_model(name, pretrained=False).to(device)
    state = torch.load(out / "best.pt", map_location=device, weights_only=False)
    model.load_state_dict(state["model"])

    vy, vp, _ = predict(model, loaders["val"], device, criterion)
    threshold = choose_threshold(vy, vp)
    ty, tp, _ = predict(model, loaders["test"], device, criterion)
    result = metrics_at(ty, tp, threshold)
    result.update(
        model=name, best_epoch=int(state["epoch"]) + 1, parameters=count_parameters(model)
    )
    pd.DataFrame(
        {
            "label": ty,
            "spoof_probability": tp,
            "predicted_label": (tp >= threshold).astype(int),
            "image_path": [str(p) for p, _ in splits["test"]],
        }
    ).to_csv(out / "test_predictions.csv", index=False)
    save_json(out / "test_metrics.json", result)
    save_json(
        out / "threshold.json",
        {"threshold": threshold, "selected_on": "development", "criterion": "minimum ACER"},
    )
    return result
