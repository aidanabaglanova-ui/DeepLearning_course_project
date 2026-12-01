import math

import numpy as np
import pytest

from lcc_fas.metrics import choose_threshold, metrics_at, wilson_interval


def test_metrics_at_counts_and_rates():
    # 4 real (0) and 6 spoof (1) samples
    y = [0, 0, 0, 0, 1, 1, 1, 1, 1, 1]
    s = [0.1, 0.2, 0.7, 0.3, 0.9, 0.8, 0.4, 0.95, 0.6, 0.2]
    m = metrics_at(y, s, threshold=0.5)
    assert (m["tn"], m["fp"], m["fn"], m["tp"]) == (3, 1, 2, 4)
    assert m["apcer"] == pytest.approx(2 / 6)  # attacks accepted as real
    assert m["bpcer"] == pytest.approx(1 / 4)  # real faces rejected
    assert m["acer"] == pytest.approx((2 / 6 + 1 / 4) / 2)
    assert m["n"] == 10


def test_threshold_is_inclusive():
    m = metrics_at([0, 1], [0.5, 0.5], threshold=0.5)
    assert m["fp"] == 1 and m["tp"] == 1


def test_perfect_separation_gives_zero_error():
    y = [0, 0, 1, 1]
    s = [0.1, 0.2, 0.8, 0.9]
    t = choose_threshold(y, s)
    m = metrics_at(y, s, t)
    assert m["acer"] == 0
    assert m["roc_auc"] == 1


def test_choose_threshold_minimises_acer():
    rng = np.random.default_rng(0)
    y = np.r_[np.zeros(200), np.ones(800)].astype(int)
    s = np.r_[rng.beta(2, 5, 200), rng.beta(5, 2, 800)]
    best = metrics_at(y, s, choose_threshold(y, s))["acer"]
    for t in np.linspace(0.05, 0.95, 37):
        assert best <= metrics_at(y, s, t)["acer"] + 1e-12


def test_choose_threshold_is_within_unit_interval():
    assert 0 <= choose_threshold([0, 1, 0, 1], [0.0, 1.0, 0.0, 1.0]) <= 1


def test_wilson_interval_known_value():
    low, high = wilson_interval(28, 314)  # MobileNetV3-Large: 28 of 314 real test images rejected
    assert low == pytest.approx(0.0624, abs=1e-4)
    assert high == pytest.approx(0.1259, abs=1e-4)


def test_wilson_interval_edges_and_errors():
    low, high = wilson_interval(0, 10)
    assert low == 0 and 0 < high < 1
    assert not math.isnan(wilson_interval(10, 10)[0])
    with pytest.raises(ValueError):
        wilson_interval(5, 0)
    with pytest.raises(ValueError):
        wilson_interval(11, 10)
