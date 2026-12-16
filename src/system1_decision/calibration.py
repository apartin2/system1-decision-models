"""Calibration metrics, temperature scaling, risk-coverage curves, and EV decision cost."""

from __future__ import annotations

from dataclasses import dataclass
import numpy as np
from scipy.optimize import minimize_scalar
from scipy.special import logsumexp, softmax
from sklearn.metrics import roc_auc_score


def normalize_probs(probs: np.ndarray, eps: float = 1e-12) -> np.ndarray:
    """Clip and renormalize row probabilities safely."""
    arr = np.asarray(probs, dtype=np.float64)
    arr = np.clip(arr, eps, None)
    row_sums = arr.sum(axis=1, keepdims=True)
    return arr / row_sums


def negative_log_likelihood(y_true: np.ndarray, probs: np.ndarray, eps: float = 1e-12) -> float:
    """Compute mean multiclass negative log-likelihood (cross-entropy)."""
    y_idx = np.asarray(y_true, dtype=np.int64)
    p = normalize_probs(probs, eps=eps)
    chosen = np.clip(p[np.arange(len(y_idx)), y_idx], eps, 1.0)
    return float(-np.mean(np.log(chosen)))


def multiclass_brier_score(y_true: np.ndarray, probs: np.ndarray) -> float:
    """Compute multiclass Brier score: mean over samples of sum_k (p_ik - y_ik)^2."""
    y_idx = np.asarray(y_true, dtype=np.int64)
    p = normalize_probs(probs)
    one_hot = np.zeros_like(p)
    one_hot[np.arange(len(y_idx)), y_idx] = 1.0
    return float(np.mean(np.sum((p - one_hot) ** 2, axis=1)))


def expected_calibration_error(
    y_true: np.ndarray,
    probs: np.ndarray,
    n_bins: int = 10,
) -> tuple[float, list[dict[str, float]]]:
    """Compute top-label 10-bin Expected Calibration Error (ECE) and reliability bin stats."""
    y_idx = np.asarray(y_true, dtype=np.int64)
    p = normalize_probs(probs)
    confidences = np.max(p, axis=1)
    predictions = np.argmax(p, axis=1)
    accuracies = (predictions == y_idx).astype(np.float64)

    bin_edges = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    bins_info: list[dict[str, float]] = []
    n = len(y_idx)

    for i in range(n_bins):
        lo, hi = float(bin_edges[i]), float(bin_edges[i + 1])
        if i == 0:
            mask = (confidences >= lo) & (confidences <= hi)
        else:
            mask = (confidences > lo) & (confidences <= hi)
        count = int(np.sum(mask))
        if count > 0:
            avg_conf = float(np.mean(confidences[mask]))
            avg_acc = float(np.mean(accuracies[mask]))
            ece += (count / n) * abs(avg_acc - avg_conf)
            bins_info.append(
                {
                    "bin_lo": lo,
                    "bin_hi": hi,
                    "count": float(count),
                    "avg_conf": avg_conf,
                    "avg_acc": avg_acc,
                }
            )
        else:
            bins_info.append(
                {
                    "bin_lo": lo,
                    "bin_hi": hi,
                    "count": 0.0,
                    "avg_conf": (lo + hi) / 2.0,
                    "avg_acc": np.nan,
                }
            )

    return float(ece), bins_info


@dataclass
class TemperatureScaler:
    """Single-parameter scalar temperature scaling on raw logits (p = softmax(logits / T))."""

    temperature: float = 1.0
    fit_nll_before: float | None = None
    fit_nll_after: float | None = None

    def fit(
        self,
        logits: np.ndarray,
        y_true: np.ndarray,
        bounds: tuple[float, float] = (0.01, 20.0),
    ) -> TemperatureScaler:
        z = np.asarray(logits, dtype=np.float64)
        y_idx = np.asarray(y_true, dtype=np.int64)
        self.fit_nll_before = negative_log_likelihood(y_idx, softmax(z, axis=1))

        def _nll(temp: float) -> float:
            scaled = z / temp
            lse = logsumexp(scaled, axis=1)
            target_logits = scaled[np.arange(len(y_idx)), y_idx]
            return float(np.mean(lse - target_logits))

        res = minimize_scalar(_nll, bounds=bounds, method="bounded")
        self.temperature = float(res.x)
        self.fit_nll_after = float(res.fun)
        return self

    def transform_proba(self, logits: np.ndarray) -> np.ndarray:
        z = np.asarray(logits, dtype=np.float64)
        return softmax(z / self.temperature, axis=1)


def compute_oos_auroc(probs: np.ndarray, is_oos: np.ndarray) -> float:
    """Compute AUROC for detecting out-of-scope queries via max predicted probability."""
    oos_flag = np.asarray(is_oos, dtype=np.int64)
    if len(np.unique(oos_flag)) < 2:
        return float("nan")
    max_conf = np.max(normalize_probs(probs), axis=1)
    # Higher (1 - max_conf) indicates higher likelihood of being out-of-scope
    return float(roc_auc_score(oos_flag, 1.0 - max_conf))


def risk_coverage_curve(
    y_true: np.ndarray,
    probs: np.ndarray,
    is_oos: np.ndarray | None = None,
    thresholds: np.ndarray | None = None,
) -> dict[str, object]:
    """
    Compute selective risk vs. coverage curve by sweeping confidence thresholds.

    An accepted sample (max_prob >= tau) counts as an error if it is either out-of-scope
    or its predicted argmax class disagrees with y_true.
    """
    y_idx = np.asarray(y_true, dtype=np.int64)
    p = normalize_probs(probs)
    max_conf = np.max(p, axis=1)
    preds = np.argmax(p, axis=1)
    if is_oos is None:
        oos_mask = np.zeros(len(y_idx), dtype=bool)
    else:
        oos_mask = np.asarray(is_oos, dtype=bool)

    correct = (~oos_mask) & (preds == y_idx)

    if thresholds is None:
        thresholds = np.linspace(0.0, 0.99, 100)

    coverages: list[float] = []
    risks: list[float] = []
    used_taus: list[float] = []

    for tau in thresholds:
        accepted = max_conf >= tau
        cov = float(np.mean(accepted))
        if cov <= 0.0:
            continue
        err_rate = float(1.0 - np.mean(correct[accepted]))
        coverages.append(cov)
        risks.append(err_rate)
        used_taus.append(float(tau))

    # Sort by ascending coverage for clean trapezoidal AURC integration
    order = np.argsort(coverages)
    cov_sorted = np.asarray(coverages, dtype=np.float64)[order]
    risk_sorted = np.asarray(risks, dtype=np.float64)[order]
    tau_sorted = np.asarray(used_taus, dtype=np.float64)[order]

    # Anchor at coverage=0 with risk equal to lowest-coverage point
    if len(cov_sorted) > 0 and cov_sorted[0] > 0.0:
        cov_integ = np.concatenate([[0.0], cov_sorted])
        risk_integ = np.concatenate([[risk_sorted[0]], risk_sorted])
    else:
        cov_integ = cov_sorted
        risk_integ = risk_sorted

    aurc = float(np.trapezoid(risk_integ, cov_integ)) if len(cov_integ) >= 2 else float("nan")
    return {
        "thresholds": tau_sorted.tolist(),
        "coverages": cov_sorted.tolist(),
        "risks": risk_sorted.tolist(),
        "aurc": aurc,
    }


def per_sample_decision_cost(
    y_true: np.ndarray,
    probs: np.ndarray,
    is_oos: np.ndarray | None,
    threshold: float,
    cost_auto_error: float = 15.0,
    cost_escalate: float = 2.0,
    cost_oos_auto_error: float = 20.0,
) -> np.ndarray:
    """
    Compute dollar/utility cost per routing query under an automation threshold.

    - Escalated (max_prob < threshold): pays `cost_escalate` regardless of label.
    - Auto-routed (max_prob >= threshold):
      * Correct in-scope prediction: $0
      * Wrong in-scope prediction: `cost_auto_error`
      * Out-of-scope query mistakenly auto-routed: `cost_oos_auto_error`
    """
    y_idx = np.asarray(y_true, dtype=np.int64)
    p = normalize_probs(probs)
    max_conf = np.max(p, axis=1)
    preds = np.argmax(p, axis=1)
    oos_mask = (
        np.zeros(len(y_idx), dtype=bool)
        if is_oos is None
        else np.asarray(is_oos, dtype=bool)
    )

    costs = np.full(len(y_idx), cost_escalate, dtype=np.float64)
    accepted = max_conf >= threshold
    in_scope_wrong = accepted & (~oos_mask) & (preds != y_idx)
    in_scope_right = accepted & (~oos_mask) & (preds == y_idx)
    oos_wrong = accepted & oos_mask

    costs[in_scope_right] = 0.0
    costs[in_scope_wrong] = cost_auto_error
    costs[oos_wrong] = cost_oos_auto_error
    return costs


def tune_ev_threshold(
    y_true: np.ndarray,
    probs: np.ndarray,
    is_oos: np.ndarray | None,
    cost_auto_error: float = 15.0,
    cost_escalate: float = 2.0,
    cost_oos_auto_error: float = 20.0,
) -> tuple[float, float]:
    """Select the confidence threshold on validation data minimizing mean decision cost."""
    grid = np.linspace(0.05, 0.99, 95)
    best_tau = 0.50
    best_cost = float("inf")
    for tau in grid:
        c = per_sample_decision_cost(
            y_true,
            probs,
            is_oos,
            float(tau),
            cost_auto_error=cost_auto_error,
            cost_escalate=cost_escalate,
            cost_oos_auto_error=cost_oos_auto_error,
        )
        mean_c = float(np.mean(c))
        if mean_c < best_cost:
            best_cost = mean_c
            best_tau = float(tau)
    return best_tau, best_cost


def paired_bootstrap_diff(
    values_a: np.ndarray,
    values_b: np.ndarray,
    n_boot: int = 2000,
    seed: int = 42,
) -> dict[str, float]:
    """
    Paired bootstrap comparison of (values_a - values_b).

    Negative mean difference on cost means A has lower cost than B.
    """
    a = np.asarray(values_a, dtype=np.float64)
    b = np.asarray(values_b, dtype=np.float64)
    if len(a) != len(b):
        raise ValueError("Paired bootstrap inputs must have identical lengths.")
    diff = a - b
    n = len(diff)
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, n, size=(n_boot, n))
    boot_means = diff[idx].mean(axis=1)
    ci_lo, ci_hi = np.percentile(boot_means, [2.5, 97.5])
    # Two-sided bootstrap p-value around null of 0
    p_le = float(np.mean(boot_means <= 0.0))
    p_ge = float(np.mean(boot_means >= 0.0))
    p_val = float(min(1.0, 2.0 * min(p_le, p_ge)))
    return {
        "mean_diff": float(np.mean(diff)),
        "ci_95_lo": float(ci_lo),
        "ci_95_hi": float(ci_hi),
        "p_value": p_val,
    }
