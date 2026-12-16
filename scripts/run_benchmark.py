"""Run the full CLINC150 CPU benchmark comparing Jev-style zero-shot & calibrated probes."""

from __future__ import annotations

import json
from pathlib import Path
import time
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.special import softmax
from sklearn.metrics import accuracy_score, f1_score

from system1_decision.backends import (
    FewShotCalibratedProbeBackend,
    HeadlessBiEncoderBackend,
    NLIZeroShotBackend,
    TfidfCalibratedBackend,
)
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
from system1_decision.contracts import (
    BoolSpec,
    ChoiceSpec,
    DecisionBatchRequest,
    ScoreSpec,
)
from system1_decision.dataset import (
    DOMAIN_ORDER,
    LABEL_PHRASINGS,
    build_domain_choice_spec,
    load_clinc150_domains,
    sample_few_shot_indices,
    stratified_subset,
)


ROOT = Path(__file__).resolve().parents[1]
RESULTS_DIR = ROOT / "results"
FIGURES_DIR = ROOT / "figures"

# Asymmetric routing business utility ($ per 1,000 queries)
COST_AUTO_ERROR = 15.0
COST_ESCALATE = 2.0
COST_OOS_AUTO_ERROR = 20.0


def _evaluate_logits(
    name: str,
    val_logits: np.ndarray,
    val_y: np.ndarray,
    val_oos: np.ndarray,
    test_logits: np.ndarray,
    test_y: np.ndarray,
    test_oos: np.ndarray,
    test_latencies_ms: np.ndarray,
    fit_scaler: bool = True,
) -> dict[str, Any]:
    val_in_mask = val_oos == 0
    test_in_mask = test_oos == 0

    if fit_scaler:
        scaler = TemperatureScaler().fit(val_logits[val_in_mask], val_y[val_in_mask])
        val_probs = scaler.transform_proba(val_logits)
        test_probs = scaler.transform_proba(test_logits)
        learned_temp = float(scaler.temperature)
    else:
        val_probs = softmax(val_logits, axis=1)
        test_probs = softmax(test_logits, axis=1)
        learned_temp = 1.0

    # Tune abstention / escalation threshold solely on validation set (in-scope + OOS)
    opt_tau, val_opt_cost = tune_ev_threshold(
        val_y,
        val_probs,
        val_oos,
        cost_auto_error=COST_AUTO_ERROR,
        cost_escalate=COST_ESCALATE,
        cost_oos_auto_error=COST_OOS_AUTO_ERROR,
    )

    test_in_probs = test_probs[test_in_mask]
    test_in_y = test_y[test_in_mask]
    preds_in = np.argmax(test_in_probs, axis=1)

    acc_in = float(accuracy_score(test_in_y, preds_in))
    f1_in = float(f1_score(test_in_y, preds_in, average="macro"))
    ece, reliability_bins = expected_calibration_error(test_in_y, test_in_probs, n_bins=10)
    brier = multiclass_brier_score(test_in_y, test_in_probs)
    nll = negative_log_likelihood(test_in_y, test_in_probs)
    oos_auroc = compute_oos_auroc(test_probs, test_oos)
    rc = risk_coverage_curve(test_y, test_probs, is_oos=test_oos)

    costs_opt = per_sample_decision_cost(
        test_y,
        test_probs,
        test_oos,
        threshold=opt_tau,
        cost_auto_error=COST_AUTO_ERROR,
        cost_escalate=COST_ESCALATE,
        cost_oos_auto_error=COST_OOS_AUTO_ERROR,
    )
    costs_naive_70 = per_sample_decision_cost(
        test_y,
        test_probs,
        test_oos,
        threshold=0.70,
        cost_auto_error=COST_AUTO_ERROR,
        cost_escalate=COST_ESCALATE,
        cost_oos_auto_error=COST_OOS_AUTO_ERROR,
    )
    accepted_rate = float(np.mean(np.max(test_probs, axis=1) >= opt_tau))

    return {
        "name": name,
        "temperature": learned_temp,
        "opt_threshold": float(opt_tau),
        "val_opt_cost_per_1k": float(val_opt_cost * 1000.0),
        "accuracy_in_scope": acc_in,
        "macro_f1_in_scope": f1_in,
        "ece_10bin": float(ece),
        "brier": float(brier),
        "nll": float(nll),
        "oos_auroc": float(oos_auroc),
        "aurc": float(rc["aurc"]),
        "ev_cost_per_1k_opt": float(np.mean(costs_opt) * 1000.0),
        "ev_cost_per_1k_tau70": float(np.mean(costs_naive_70) * 1000.0),
        "auto_route_coverage_at_opt": accepted_rate,
        "p50_latency_ms": float(np.percentile(test_latencies_ms, 50)),
        "p95_latency_ms": float(np.percentile(test_latencies_ms, 95)),
        "reliability_bins": reliability_bins,
        "rc_curve": rc,
        "_per_sample_costs_opt": costs_opt,
        "_test_probs": test_probs,
    }


def _plot_crossover(
    shots_list: list[int],
    probe_f1: list[float],
    probe_ece: list[float],
    tfidf_f1: list[float],
    tfidf_ece: list[float],
    biencoder_raw: dict[str, Any],
    biencoder_cal: dict[str, Any],
    nli_cal: dict[str, Any],
    out_path: Path,
) -> None:
    plt.rcParams.update({"font.size": 10, "axes.spines.top": False, "axes.spines.right": False})
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.5, 4.8), dpi=180)

    ax1.plot(shots_list, probe_f1, "o-", color="#1B365D", lw=2.2, label="Calibrated BGE Probe (few-shot)")
    ax1.plot(shots_list, tfidf_f1, "s--", color="#64748B", lw=1.8, label="TF-IDF + Logistic (few-shot)")
    ax1.axhline(biencoder_cal["macro_f1_in_scope"], color="#0D9488", ls=":", lw=2.0,
                label=f"Zero-Shot Bi-Encoder ({biencoder_cal['macro_f1_in_scope']:.3f})")
    ax1.axhline(nli_cal["macro_f1_in_scope"], color="#D97706", ls="-.", lw=2.0,
                label=f"Zero-Shot DeBERTa NLI ({nli_cal['macro_f1_in_scope']:.3f})")
    ax1.set_xscale("log", base=2)
    ax1.set_xticks(shots_list)
    ax1.set_xticklabels([str(s) for s in shots_list])
    ax1.set_xlabel("Labeled Examples per Domain (log2 scale)")
    ax1.set_ylabel("In-Scope Macro-F1")
    ax1.set_title("Few-Shot Crossover: Classification Accuracy", fontweight="bold")
    ax1.set_ylim(0.12, 1.02)
    ax1.grid(alpha=0.25)
    ax1.legend(loc="lower right", fontsize=8.5, frameon=True)

    ax2.plot(shots_list, probe_ece, "o-", color="#1B365D", lw=2.2, label="Calibrated BGE Probe (few-shot)")
    ax2.plot(shots_list, tfidf_ece, "s--", color="#64748B", lw=1.8, label="TF-IDF + Logistic (few-shot)")
    ax2.axhline(biencoder_raw["ece_10bin"], color="#DC2626", ls="--", lw=1.8,
                label=f"Zero-Shot Bi-Encoder Raw ({biencoder_raw['ece_10bin']:.3f})")
    ax2.axhline(biencoder_cal["ece_10bin"], color="#0D9488", ls=":", lw=2.0,
                label=f"Zero-Shot Bi-Encoder Temp-Scaled ({biencoder_cal['ece_10bin']:.3f})")
    ax2.axhline(nli_cal["ece_10bin"], color="#D97706", ls="-.", lw=2.0,
                label=f"Zero-Shot NLI Temp-Scaled ({nli_cal['ece_10bin']:.3f})")
    ax2.set_xscale("log", base=2)
    ax2.set_xticks(shots_list)
    ax2.set_xticklabels([str(s) for s in shots_list])
    ax2.set_xlabel("Labeled Examples per Domain (log2 scale)")
    ax2.set_ylabel("10-Bin Expected Calibration Error (lower is better)")
    ax2.set_title("Probability Calibration Across Shot Regimes", fontweight="bold")
    ax2.set_ylim(0.0, max(0.32, biencoder_raw["ece_10bin"] + 0.05))
    ax2.grid(alpha=0.25)
    ax2.legend(loc="upper right", fontsize=8.2, frameon=True)

    fig.suptitle("CLINC150 10-Domain Routing (N=600 Test Queries): Zero-Shot vs. Few-Shot Probes", fontsize=12, fontweight="bold", y=1.02)
    fig.tight_layout()
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)


def _plot_reliability_and_rc(
    models: list[tuple[str, str, dict[str, Any]]],
    out_path: Path,
) -> None:
    plt.rcParams.update({"font.size": 10, "axes.spines.top": False, "axes.spines.right": False})
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.5, 4.8), dpi=180)

    ax1.plot([0, 1], [0, 1], "k--", lw=1.2, alpha=0.6, label="Perfect Calibration")
    for label, color, m in models:
        bins = [b for b in m["reliability_bins"] if b["count"] >= 5]
        xs = [b["avg_conf"] for b in bins]
        ys = [b["avg_acc"] for b in bins]
        ax1.plot(xs, ys, "o-", color=color, lw=2.0, markersize=5,
                 label=f"{label} (ECE={m['ece_10bin']:.3f})")
    ax1.set_xlabel("Mean Predicted Confidence")
    ax1.set_ylabel("Observed Empirical Accuracy")
    ax1.set_title("Reliability Diagram (In-Scope Test Queries)", fontweight="bold")
    ax1.set_xlim(0.1, 1.02)
    ax1.set_ylim(0.1, 1.02)
    ax1.grid(alpha=0.25)
    ax1.legend(loc="upper left", fontsize=8.3, frameon=True)

    for label, color, m in models:
        rc = m["rc_curve"]
        ax2.plot(rc["coverages"], rc["risks"], color=color, lw=2.1,
                 label=f"{label} (AURC={m['aurc']:.3f})")
    ax2.set_xlabel("Auto-Route Coverage (Fraction Accepted)")
    ax2.set_ylabel("Selective Risk (In-Scope Error + Accepted OOS)")
    ax2.set_title("Risk-Coverage Abstention Curve (With 16.7% OOS)", fontweight="bold")
    ax2.set_xlim(0.2, 1.02)
    ax2.set_ylim(0.0, 0.70)
    ax2.grid(alpha=0.25)
    ax2.legend(loc="upper left", fontsize=8.3, frameon=True)

    fig.tight_layout()
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)


def _plot_ev_and_phrasing(
    ev_models: list[tuple[str, str, dict[str, Any]]],
    phrasing_results: dict[str, dict[str, dict[str, float]]],
    out_path: Path,
) -> None:
    plt.rcParams.update({"font.size": 10, "axes.spines.top": False, "axes.spines.right": False})
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.8, 4.8), dpi=180)

    names = [lbl for lbl, _, _ in ev_models]
    costs_opt = [m["ev_cost_per_1k_opt"] for _, _, m in ev_models]
    costs_naive = [m["ev_cost_per_1k_tau70"] for _, _, m in ev_models]
    x = np.arange(len(names))
    w = 0.36
    b1 = ax1.bar(x - w / 2, costs_naive, width=w, color="#94A3B8", label="Naive Threshold (p ≥ 0.70)")
    b2 = ax1.bar(x + w / 2, costs_opt, width=w, color="#1B365D", label="Val-Tuned EV Threshold")
    ax1.axhline(2000.0, color="#DC2626", ls="--", lw=1.4, label="Always Escalate ($2,000 / 1K)")
    ax1.set_xticks(x)
    ax1.set_xticklabels(names, rotation=18, ha="right", fontsize=8.5)
    ax1.set_ylabel("Routing Cost ($ per 1,000 Queries, lower is better)")
    ax1.set_title("Asymmetric Business Decision Cost ($15 Err / $20 OOS / $2 Esc)", fontweight="bold")
    ax1.set_ylim(0, max(max(costs_naive), 2200) * 1.12)
    ax1.grid(axis="y", alpha=0.25)
    ax1.legend(loc="upper right", fontsize=8.2, frameon=True)
    for bar in b2:
        h = bar.get_height()
        ax1.annotate(f"${h:,.0f}", xy=(bar.get_x() + bar.get_width() / 2, h),
                     xytext=(0, 3), textcoords="offset points", ha="center", va="bottom", fontsize=8)

    phrasings = list(LABEL_PHRASINGS.keys())
    px = np.arange(len(phrasings))
    pw = 0.34
    bi_f1 = [phrasing_results["biencoder"][p]["macro_f1"] for p in phrasings]
    nli_f1 = [phrasing_results["nli"][p]["macro_f1"] for p in phrasings]
    r1 = ax2.bar(px - pw / 2, bi_f1, width=pw, color="#0D9488", label="Zero-Shot Bi-Encoder")
    r2 = ax2.bar(px + pw / 2, nli_f1, width=pw, color="#D97706", label="Zero-Shot DeBERTa NLI")
    ax2.set_xticks(px)
    ax2.set_xticklabels([p.capitalize() for p in phrasings], fontsize=9.5)
    ax2.set_ylabel("In-Scope Macro-F1")
    ax2.set_title("Zero-Shot Sensitivity to Option Label Wording", fontweight="bold")
    ax2.set_ylim(0.0, 0.68)
    ax2.grid(axis="y", alpha=0.25)
    ax2.legend(loc="upper right", fontsize=8.5, frameon=True)
    for bar in list(r1) + list(r2):
        h = bar.get_height()
        ax2.annotate(f"{h:.3f}", xy=(bar.get_x() + bar.get_width() / 2, h),
                     xytext=(0, 3), textcoords="offset points", ha="center", va="bottom", fontsize=8)

    fig.tight_layout()
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)

    print("1. Loading real CLINC150 dataset...")
    splits = load_clinc150_domains(ROOT / "data")
    # Stratified deterministic evaluation slices (real queries: 10 domains + OOS)
    val_eval = stratified_subset(splits["val"], per_domain=25, oos_count=50, seed=42)
    test_eval = stratified_subset(splits["test"], per_domain=50, oos_count=100, seed=42)
    phrasing_eval = stratified_subset(splits["test"], per_domain=25, oos_count=0, seed=99)
    print(f"   val_eval={len(val_eval.texts)} (OOS={int(val_eval.is_oos.sum())}), "
          f"test_eval={len(test_eval.texts)} (OOS={int(test_eval.is_oos.sum())})")

    spec_desc = build_domain_choice_spec(phrasing="descriptive", abstain_threshold=0.70)

    # ------------------------------------------------------------------
    # Initialize Backends
    # ------------------------------------------------------------------
    print("2. Loading CPU Bi-Encoder (BAAI/bge-small-en-v1.5) & NLI Cross-Encoder...")
    biencoder = HeadlessBiEncoderBackend()
    nli = NLIZeroShotBackend()

    # Measure shared-context multi-branch latency on 50 sample contexts
    batch_decisions = [
        spec_desc,
        BoolSpec(
            name="is_financial_sensitive",
            hypothesis="This request involves banking, credit cards, payroll, taxes, or money transfers.",
            negative_hypothesis="This request is about dining, music, travel, weather, or general conversation.",
        ),
        ScoreSpec(
            name="account_urgency",
            anchors={
                1: "casual chitchat greeting joke or general trivia",
                2: "informational question about balances menus or schedules",
                3: "transactional request like booking updating lists or transfers",
                4: "urgent security or card failure such as fraud blocked account or declined card",
            },
        ),
    ]
    shared_latencies, encode_latencies = [], []
    for txt in test_eval.texts[:40]:
        res = biencoder.evaluate_batch(DecisionBatchRequest(context=txt, decisions=batch_decisions))
        shared_latencies.append(res.total_latency_ms)
        encode_latencies.append(res.context_encode_ms)

    # ------------------------------------------------------------------
    # Score Zero-Shot Backends (Raw vs. Temperature-Scaled)
    # ------------------------------------------------------------------
    print("3. Scoring Zero-Shot Bi-Encoder on val + test...")
    bi_val_logits, _ = biencoder.predict_choice_logits(val_eval.texts, spec_desc)
    bi_test_logits, bi_test_lat = biencoder.predict_choice_logits(test_eval.texts, spec_desc)
    m_bi_raw = _evaluate_logits(
        "Bi-Encoder Zero-Shot (Raw tau=0.05)",
        bi_val_logits, val_eval.y_domain, val_eval.is_oos,
        bi_test_logits, test_eval.y_domain, test_eval.is_oos,
        bi_test_lat, fit_scaler=False,
    )
    m_bi_cal = _evaluate_logits(
        "Bi-Encoder Zero-Shot (Temp-Scaled)",
        bi_val_logits, val_eval.y_domain, val_eval.is_oos,
        bi_test_logits, test_eval.y_domain, test_eval.is_oos,
        bi_test_lat, fit_scaler=True,
    )

    print("4. Scoring Zero-Shot DeBERTa NLI Cross-Encoder on val + test (CPU)...")
    t_nli0 = time.perf_counter()
    nli_val_logits, _ = nli.predict_choice_logits(val_eval.texts, spec_desc)
    nli_test_logits, nli_test_lat = nli.predict_choice_logits(test_eval.texts, spec_desc)
    print(f"   NLI finished in {time.perf_counter() - t_nli0:.1f}s "
          f"(p50={np.percentile(nli_test_lat, 50):.1f} ms)")
    m_nli_raw = _evaluate_logits(
        "DeBERTa NLI Zero-Shot (Raw)",
        nli_val_logits, val_eval.y_domain, val_eval.is_oos,
        nli_test_logits, test_eval.y_domain, test_eval.is_oos,
        nli_test_lat, fit_scaler=False,
    )
    m_nli_cal = _evaluate_logits(
        "DeBERTa NLI Zero-Shot (Temp-Scaled)",
        nli_val_logits, val_eval.y_domain, val_eval.is_oos,
        nli_test_logits, test_eval.y_domain, test_eval.is_oos,
        nli_test_lat, fit_scaler=True,
    )

    # ------------------------------------------------------------------
    # Few-Shot Crossover Sweep (4, 8, 16, 32, 64, 150 shots per domain)
    # ------------------------------------------------------------------
    print("5. Running Few-Shot Crossover Sweep (4..150 shots/domain)...")
    shots_grid = [4, 8, 16, 32, 64, 150]
    probe_by_k: dict[int, dict[str, Any]] = {}
    tfidf_by_k: dict[int, dict[str, Any]] = {}

    for k_shots in shots_grid:
        idx = sample_few_shot_indices(splits["train"], shots_per_domain=k_shots, seed=42)
        tr_texts = [splits["train"].texts[i] for i in idx]
        tr_y = splits["train"].y_domain[idx]

        probe = FewShotCalibratedProbeBackend(biencoder=biencoder, c_reg=2.0).fit(
            tr_texts, tr_y, DOMAIN_ORDER
        )
        p_val_logits, _ = probe.predict_choice_logits(val_eval.texts, spec_desc)
        p_test_logits, p_test_lat = probe.predict_choice_logits(test_eval.texts, spec_desc)
        probe_by_k[k_shots] = _evaluate_logits(
            f"Calibrated BGE Probe ({k_shots}-shot)",
            p_val_logits, val_eval.y_domain, val_eval.is_oos,
            p_test_logits, test_eval.y_domain, test_eval.is_oos,
            p_test_lat, fit_scaler=True,
        )

        tfidf = TfidfCalibratedBackend(c_reg=3.0).fit(tr_texts, tr_y, DOMAIN_ORDER)
        tf_val_logits, _ = tfidf.predict_choice_logits(val_eval.texts, spec_desc)
        tf_test_logits, tf_test_lat = tfidf.predict_choice_logits(test_eval.texts, spec_desc)
        tfidf_by_k[k_shots] = _evaluate_logits(
            f"TF-IDF + Logistic ({k_shots}-shot)",
            tf_val_logits, val_eval.y_domain, val_eval.is_oos,
            tf_test_logits, test_eval.y_domain, test_eval.is_oos,
            tf_test_lat, fit_scaler=True,
        )
        print(
            f"   k={k_shots:3d}: Probe F1={probe_by_k[k_shots]['macro_f1_in_scope']:.3f} "
            f"ECE={probe_by_k[k_shots]['ece_10bin']:.3f} | "
            f"TF-IDF F1={tfidf_by_k[k_shots]['macro_f1_in_scope']:.3f}"
        )

    # Full train supervised probe (all 15,000 official in-scope train records)
    print("6. Fitting Full-Train Calibrated BGE Probe (15,000 train records)...")
    full_probe = FewShotCalibratedProbeBackend(biencoder=biencoder, c_reg=2.0).fit(
        splits["train"].texts, splits["train"].y_domain, DOMAIN_ORDER
    )
    fp_val_logits, _ = full_probe.predict_choice_logits(val_eval.texts, spec_desc)
    fp_test_logits, fp_test_lat = full_probe.predict_choice_logits(test_eval.texts, spec_desc)
    m_full_probe = _evaluate_logits(
        "Calibrated BGE Probe (Full 15k)",
        fp_val_logits, val_eval.y_domain, val_eval.is_oos,
        fp_test_logits, test_eval.y_domain, test_eval.is_oos,
        fp_test_lat, fit_scaler=True,
    )

    # ------------------------------------------------------------------
    # Full Official Test Evaluation Sanity Check for Fast CPU Models
    # ------------------------------------------------------------------
    print("7. Running full official test set check (N=5,500) on fast models...")
    full_test = splits["test"]
    bi_full_logits, _ = biencoder.predict_choice_logits(full_test.texts, spec_desc)
    fp_full_logits, _ = full_probe.predict_choice_logits(full_test.texts, spec_desc)
    p16 = FewShotCalibratedProbeBackend(biencoder=biencoder, c_reg=2.0)
    idx16 = sample_few_shot_indices(splits["train"], shots_per_domain=16, seed=42)
    p16.fit([splits["train"].texts[i] for i in idx16], splits["train"].y_domain[idx16], DOMAIN_ORDER)
    p16_full_logits, _ = p16.predict_choice_logits(full_test.texts, spec_desc)

    full_in_mask = full_test.is_oos == 0
    full_sanity = {
        "n_total": len(full_test.texts),
        "n_in_scope": int(full_in_mask.sum()),
        "n_oos": int(full_test.is_oos.sum()),
        "biencoder_zeroshot_macro_f1": float(
            f1_score(full_test.y_domain[full_in_mask], np.argmax(bi_full_logits[full_in_mask], axis=1), average="macro")
        ),
        "probe_16shot_macro_f1": float(
            f1_score(full_test.y_domain[full_in_mask], np.argmax(p16_full_logits[full_in_mask], axis=1), average="macro")
        ),
        "probe_full_macro_f1": float(
            f1_score(full_test.y_domain[full_in_mask], np.argmax(fp_full_logits[full_in_mask], axis=1), average="macro")
        ),
    }

    # ------------------------------------------------------------------
    # Experiment 3: Label-Phrasing Sensitivity
    # ------------------------------------------------------------------
    print("8. Running Zero-Shot Label-Phrasing Sensitivity (terse/descriptive/rubric)...")
    phrasing_metrics: dict[str, dict[str, dict[str, float]]] = {"biencoder": {}, "nli": {}}
    for p_name in LABEL_PHRASINGS:
        spec_p = build_domain_choice_spec(phrasing=p_name)
        bi_p_logits, _ = biencoder.predict_choice_logits(phrasing_eval.texts, spec_p)
        nli_p_logits, _ = nli.predict_choice_logits(phrasing_eval.texts, spec_p)
        phrasing_metrics["biencoder"][p_name] = {
            "macro_f1": float(f1_score(phrasing_eval.y_domain, np.argmax(bi_p_logits, axis=1), average="macro")),
            "accuracy": float(accuracy_score(phrasing_eval.y_domain, np.argmax(bi_p_logits, axis=1))),
        }
        phrasing_metrics["nli"][p_name] = {
            "macro_f1": float(f1_score(phrasing_eval.y_domain, np.argmax(nli_p_logits, axis=1), average="macro")),
            "accuracy": float(accuracy_score(phrasing_eval.y_domain, np.argmax(nli_p_logits, axis=1))),
        }

    # ------------------------------------------------------------------
    # Paired Bootstrap EV Cost Comparisons (Test Set, N=600)
    # ------------------------------------------------------------------
    boot_probe16_vs_nli = paired_bootstrap_diff(
        probe_by_k[16]["_per_sample_costs_opt"] * 1000.0,
        m_nli_cal["_per_sample_costs_opt"] * 1000.0,
    )
    boot_nli_vs_bi = paired_bootstrap_diff(
        m_nli_cal["_per_sample_costs_opt"] * 1000.0,
        m_bi_cal["_per_sample_costs_opt"] * 1000.0,
    )
    boot_bical_vs_biraw = paired_bootstrap_diff(
        m_bi_cal["_per_sample_costs_opt"] * 1000.0,
        m_bi_raw["_per_sample_costs_opt"] * 1000.0,
    )
    boot_probe32_vs_nli = paired_bootstrap_diff(
        probe_by_k[32]["_per_sample_costs_opt"] * 1000.0,
        m_nli_cal["_per_sample_costs_opt"] * 1000.0,
    )

    # ------------------------------------------------------------------
    # Generate Charts
    # ------------------------------------------------------------------
    print("9. Generating publication charts in figures/...")
    _plot_crossover(
        shots_grid,
        [probe_by_k[k]["macro_f1_in_scope"] for k in shots_grid],
        [probe_by_k[k]["ece_10bin"] for k in shots_grid],
        [tfidf_by_k[k]["macro_f1_in_scope"] for k in shots_grid],
        [tfidf_by_k[k]["ece_10bin"] for k in shots_grid],
        m_bi_raw,
        m_bi_cal,
        m_nli_cal,
        FIGURES_DIR / "01_fewshot_crossover_curve.png",
    )
    _plot_reliability_and_rc(
        [
            ("Bi-Encoder Raw", "#DC2626", m_bi_raw),
            ("Bi-Encoder Temp-Scaled", "#0D9488", m_bi_cal),
            ("DeBERTa NLI Temp-Scaled", "#D97706", m_nli_cal),
            ("BGE Probe (16-shot)", "#2563EB", probe_by_k[16]),
            ("BGE Probe (32-shot)", "#1B365D", probe_by_k[32]),
        ],
        FIGURES_DIR / "02_reliability_and_risk_coverage.png",
    )
    _plot_ev_and_phrasing(
        [
            ("Bi-Encoder Raw", "#DC2626", m_bi_raw),
            ("Bi-Encoder Scaled", "#0D9488", m_bi_cal),
            ("DeBERTa NLI Scaled", "#D97706", m_nli_cal),
            ("TF-IDF (16-shot)", "#64748B", tfidf_by_k[16]),
            ("BGE Probe (16-shot)", "#2563EB", probe_by_k[16]),
            ("BGE Probe (32-shot)", "#1B365D", probe_by_k[32]),
            ("BGE Probe (Full 15k)", "#0F172A", m_full_probe),
        ],
        phrasing_metrics,
        FIGURES_DIR / "03_ev_cost_and_phrasing_sensitivity.png",
    )

    # Strip private numpy arrays before JSON serialization
    def _clean(d: dict[str, Any]) -> dict[str, Any]:
        return {k: v for k, v in d.items() if not k.startswith("_")}

    main_table = [
        _clean(m_bi_raw),
        _clean(m_bi_cal),
        _clean(m_nli_raw),
        _clean(m_nli_cal),
        _clean(tfidf_by_k[16]),
        _clean(probe_by_k[16]),
        _clean(probe_by_k[32]),
        _clean(m_full_probe),
    ]

    output = {
        "dataset": {
            "name": "CLINC150 (10 Business Domains + OOS)",
            "val_n": len(val_eval.texts),
            "val_oos_n": int(val_eval.is_oos.sum()),
            "test_n": len(test_eval.texts),
            "test_oos_n": int(test_eval.is_oos.sum()),
            "phrasing_eval_n": len(phrasing_eval.texts),
            "full_official_test_sanity": full_sanity,
        },
        "shared_context_3branch_latency_ms": {
            "total_p50": float(np.percentile(shared_latencies, 50)),
            "total_p95": float(np.percentile(shared_latencies, 95)),
            "context_encode_p50": float(np.percentile(encode_latencies, 50)),
            "n_samples": len(shared_latencies),
        },
        "main_models": main_table,
        "fewshot_sweep": {
            "shots": shots_grid,
            "bge_probe": {str(k): _clean(probe_by_k[k]) for k in shots_grid},
            "tfidf": {str(k): _clean(tfidf_by_k[k]) for k in shots_grid},
        },
        "phrasing_sensitivity": phrasing_metrics,
        "paired_bootstrap_ev_cost_per_1k": {
            "bge_probe_16shot_vs_nli_cal": boot_probe16_vs_nli,
            "bge_probe_32shot_vs_nli_cal": boot_probe32_vs_nli,
            "nli_cal_vs_biencoder_cal": boot_nli_vs_bi,
            "biencoder_cal_vs_raw": boot_bical_vs_biraw,
        },
    }

    json_path = RESULTS_DIR / "benchmark_results.json"
    with json_path.open("w", encoding="utf-8") as f:
        json.dump(output, f, indent=2)

    # Write markdown summary table
    lines = [
        "# CLINC150 Benchmark Summary",
        "",
        f"- **Val split:** {len(val_eval.texts)} queries ({int(val_eval.is_oos.sum())} OOS)",
        f"- **Test split:** {len(test_eval.texts)} queries ({int(test_eval.is_oos.sum())} OOS)",
        f"- **Full 5,500 test check (fast models):** Bi-Encoder F1={full_sanity['biencoder_zeroshot_macro_f1']:.3f}, "
        f"BGE 16-shot F1={full_sanity['probe_16shot_macro_f1']:.3f}, Full 15k F1={full_sanity['probe_full_macro_f1']:.3f}",
        "",
        "| Model | Macro-F1 | ECE (10-bin) | Brier | OOS AUROC | AURC | EV Cost $/1k (Opt) | p50 ms | p95 ms |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for m in main_table:
        lines.append(
            f"| {m['name']} | {m['macro_f1_in_scope']:.3f} | {m['ece_10bin']:.3f} | {m['brier']:.3f} | "
            f"{m['oos_auroc']:.3f} | {m['aurc']:.3f} | ${m['ev_cost_per_1k_opt']:,.0f} | "
            f"{m['p50_latency_ms']:.1f} | {m['p95_latency_ms']:.1f} |"
        )
    (RESULTS_DIR / "summary.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"Done! Saved results to {json_path}")


if __name__ == "__main__":
    main()
