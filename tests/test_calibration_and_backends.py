"""Tests for calibration math, temperature scaling, risk-coverage, bootstrap, and probes."""

from __future__ import annotations

import numpy as np
from scipy.special import softmax

from system1_decision.backends import TfidfCalibratedBackend
from system1_decision.calibration import (
    TemperatureScaler,
    compute_oos_auroc,
    expected_calibration_error,
    multiclass_brier_score,
    negative_log_likelihood,
    paired_bootstrap_diff,
    per_sample_decision_cost,
    risk_coverage_curve,
    tune_ev_threshold,
)
from system1_decision.contracts import ChoiceSpec, OptionSpec
from system1_decision.dataset import make_offline_test_dataset


def test_temperature_scaling_reduces_overconfident_nll_and_ece() -> None:
    rng = np.random.default_rng(7)
    n, k = 300, 4
    true_y = rng.integers(0, k, size=n)
    # Build artificially overconfident logits by multiplying clean signals by 8.0
    logits = rng.normal(0.0, 1.0, size=(n, k))
    logits[np.arange(n), true_y] += 1.6
    overconf_logits = logits * 6.0

    probs_before = softmax(overconf_logits, axis=1)
    nll_before = negative_log_likelihood(true_y, probs_before)
    ece_before, _ = expected_calibration_error(true_y, probs_before, n_bins=10)

    scaler = TemperatureScaler().fit(overconf_logits, true_y)
    probs_after = scaler.transform_proba(overconf_logits)
    nll_after = negative_log_likelihood(true_y, probs_after)
    ece_after, _ = expected_calibration_error(true_y, probs_after, n_bins=10)

    assert scaler.temperature > 1.0
    assert nll_after < nll_before
    assert ece_after < ece_before


def test_brier_oos_auroc_risk_coverage_and_bootstrap() -> None:
    y_true = np.array([0, 1, 2, -1], dtype=np.int64)
    is_oos = np.array([0, 0, 0, 1], dtype=np.int64)
    # In-scope high confidence correct, OOS near uniform
    probs = np.array(
        [
            [0.90, 0.05, 0.05],
            [0.05, 0.90, 0.05],
            [0.10, 0.10, 0.80],
            [0.34, 0.33, 0.33],
        ]
    )
    assert compute_oos_auroc(probs, is_oos) == 1.0

    rc = risk_coverage_curve(y_true, probs, is_oos=is_oos)
    assert rc["aurc"] < 0.20

    tau, cost = tune_ev_threshold(y_true, probs, is_oos=is_oos)
    assert 0.35 <= tau <= 0.85
    assert cost < 2.0

    c_a = per_sample_decision_cost(y_true, probs, is_oos=is_oos, threshold=tau)
    c_b = np.full(4, 2.0)  # always escalate baseline
    boot = paired_bootstrap_diff(c_a, c_b, n_boot=500, seed=42)
    assert boot["mean_diff"] < 0.0

    # Brier on pure in-scope slice
    brier = multiclass_brier_score(y_true[:3], probs[:3])
    assert 0.0 < brier < 0.15


def test_tfidf_calibrated_probe_end_to_end_offline() -> None:
    ds = make_offline_test_dataset(n_per_class=10, seed=42)
    keys = ["banking", "travel", "work"]
    spec = ChoiceSpec(
        name="route",
        options=[OptionSpec(key=k, description=k) for k in keys],
    )

    backend = TfidfCalibratedBackend().fit(ds["train"].texts, ds["train"].y_domain, keys)
    val_mask = ds["val"].is_oos == 0
    val_logits, _ = backend.predict_choice_logits(
        [t for t, m in zip(ds["val"].texts, val_mask) if m],
        spec,
    )
    scaler = TemperatureScaler().fit(val_logits, ds["val"].y_domain[val_mask])

    test_mask = ds["test"].is_oos == 0
    test_logits, latencies = backend.predict_choice_logits(
        [t for t, m in zip(ds["test"].texts, test_mask) if m],
        spec,
    )
    probs = scaler.transform_proba(test_logits)
    acc = float(np.mean(np.argmax(probs, axis=1) == ds["test"].y_domain[test_mask]))
    assert acc >= 0.90
    assert np.all(latencies >= 0.0)
