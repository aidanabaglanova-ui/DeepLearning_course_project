"""End-to-end smoke test: train, evaluate and summarise on synthetic data (CPU, seconds)."""

from pathlib import Path

import pandas as pd

from lcc_fas.cli import main


def test_train_and_compare_end_to_end(sample_root: Path, tmp_path: Path):
    runs, out = tmp_path / "runs", tmp_path / "results"
    args = [
        "--config", str(Path(__file__).resolve().parents[1] / "configs" / "smoke.yaml"),
        "--data-root", str(sample_root),
        "--results-dir", str(runs),
        "--out", str(out),
    ]  # fmt: skip
    main(["train", *args])

    run = runs / "custom_cnn"
    for name in ("best.pt", "history.csv", "test_metrics.json", "test_predictions.csv"):
        assert (run / name).exists(), name
    summary = pd.read_csv(out / "metrics.csv")
    assert list(summary.model) == ["custom_cnn"]
    assert 0 <= summary.acer.iloc[0] <= 1
    assert (out / "plots" / "roc_curves.png").exists()
    assert (out / "logs" / "custom_cnn_history.csv").exists()

    # Same seed and data must give the same test scores when re-evaluated.
    before = pd.read_csv(run / "test_predictions.csv").spoof_probability
    main(["evaluate", *args])
    after = pd.read_csv(run / "test_predictions.csv").spoof_probability
    pd.testing.assert_series_equal(before, after)
