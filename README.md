# System-1 Decision Models vs. Calibrated Probes (`CLINC150` CPU Benchmark)

Can a non-autoregressive "System One" typed decision layer (`Choice`, `Bool`, `Score` returning calibrated probability distributions + abstention flags) replace LLM JSON generation—and at how many labeled examples should you stop relying on zero-shot labels and bolt a calibrated linear probe onto frozen embeddings?

This repository implements a strict **Pydantic v2 typed decision API** with shared-context multi-branch evaluation and benchmarks **zero-shot bi-encoders**, **zero-shot NLI cross-encoders**, **lexical TF-IDF baselines**, and **temperature-scaled few-shot embedding probes** on real **CLINC150 (`clinc_oos`)** queries entirely on CPU.

---

## Architecture: Typed System-1 Decision Contracts

Instead of asking a generative LLM to emit fragile JSON tokens one by one, callers pass a single `context` and a list of typed decision primitives evaluated in parallel against one shared encoding (`src/system1_decision/contracts.py`, `src/system1_decision/backends.py`):

* **`ChoiceSpec`** — selects among 2–255 discrete `OptionSpec(key, description)` labels, returning full calibrated probabilities, Shannon entropy, and an `abstain` flag (`max_prob < abstain_threshold`).
* **`BoolSpec`** — evaluates boolean hypotheses with an explicit uncertainty abstention margin (`|P(true) - threshold| < abstain_margin`).
* **`ScoreSpec`** — returns calibrated probabilities over integer rubric anchors plus expected numerical score.

On 40 sampled contexts evaluating 3 simultaneous branches (`ChoiceSpec` + `BoolSpec` + `ScoreSpec`) via `HeadlessBiEncoderBackend` (`BAAI/bge-small-en-v1.5`), shared-context encoding took **6.74 ms p50** and total 3-branch evaluation took **7.15 ms p50 / 9.52 ms p95** on CPU.

---

## Real `CLINC150` Benchmark Results (CPU)

All models were evaluated on the exact same stratified slices of the official `clinc/oos-eval` dataset mapped into CLINC150's **10 business domains** (`banking`, `credit_cards`, `kitchen_and_dining`, `home`, `auto_and_commute`, `travel`, `utility`, `work`, `small_talk`, `meta`) plus **Out-of-Scope (`oos`)** queries:

* **Validation / Calibration Split:** `N = 300` (25 per domain + 50 OOS)
* **Test Split:** `N = 600` (50 per domain + 100 OOS = 16.7% OOS)
* **Business Utility Model (per 1,000 queries):** `$0` correct auto-route, `$15` wrong in-scope auto-route, `$20` OOS query mistakenly auto-routed, `$2` escalation (`always escalate = $2,000 / 1,000`). Thresholds tuned solely on validation.

| Model | In-Scope F1 | 10-Bin ECE | Brier | OOS AUROC | AURC | EV Cost / 1k (Opt τ) | p50 ms | p95 ms |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Bi-Encoder Zero-Shot (Raw, `τ=0.05`) | 0.556 | 0.131 | 0.581 | 0.706 | 0.270 | $1,832 | 5.7 | 7.2 |
| Bi-Encoder Zero-Shot (Temp-Scaled) | 0.556 | 0.059 | 0.558 | 0.698 | 0.275 | $1,895 | 5.7 | 7.2 |
| DeBERTa NLI Zero-Shot (Raw) | 0.188 | 0.161 | 0.870 | 0.553 | 0.595 | $2,008 | 214.3 | 260.6 |
| DeBERTa NLI Zero-Shot (Temp-Scaled) | 0.188 | 0.118 | 0.865 | 0.547 | 0.587 | $2,008 | 214.3 | 260.6 |
| TF-IDF + Logistic (16-shot/domain) | 0.596 | 0.053 | 0.558 | 0.624 | 0.291 | $1,922 | 1.2 | 2.1 |
| **Calibrated BGE Probe (16-shot/domain)** | **0.788** | **0.059** | **0.290** | **0.782** | **0.122** | **$1,620** | **7.6** | **11.9** |
| **Calibrated BGE Probe (32-shot/domain)** | **0.859** | **0.026** | **0.208** | **0.804** | **0.094** | **$1,417** | **6.9** | **8.8** |
| Calibrated BGE Probe (Full 15k train) | 0.954 | 0.019 | 0.070 | 0.895 | 0.047 | $1,052 | 6.0 | 7.4 |

Full-official-test sanity check (`N = 5,500`, 4,500 in-scope + 1,000 OOS) for fast CPU models confirmed the same separation: zero-shot bi-encoder **0.537 F1**, 16-shot calibrated BGE probe **0.790 F1**, full 15k calibrated probe **0.954 F1**.

### Key Empirical Findings

1. **The few-shot crossover happens almost immediately (`k = 4` to `8` shots):** Even **4 labeled examples per domain** (40 labels total) beats zero-shot BGE bi-encoder (`0.630` vs. `0.556` Macro-F1), while **8 shots** jumps to `0.780` and **32 shots** hits `0.859` with a 10-bin ECE of `0.026` at ~7 ms CPU latency.

![Few-Shot Crossover Curve](figures/01_fewshot_crossover_curve.png)

2. **Post-hoc temperature scaling fixes confidence without fixing ranking:** Temperature scaling cut zero-shot bi-encoder ECE by more than half (`0.131 -> 0.059`), aligning predicted probabilities with empirical accuracy—but cannot fix discrimination (`AURC` stays `~0.27` vs. `0.094` for 32-shot BGE probe). Calibration makes probabilities *honest*; supervision makes them *sharp*.

![Reliability and Risk-Coverage Curves](figures/02_reliability_and_risk_coverage.png)

3. **Zero-shot NLI phrasing sensitivity is massive (and asymmetric business thresholds matter):**
   * On `phrasing_eval` (`N = 250` in-scope), changing option descriptions from `"terse"` (`"banking and checking accounts"`) to multi-example `"descriptive"` prose dropped `cross-encoder/nli-deberta-v3-xsmall` Macro-F1 by **21.8 points** (`0.405 -> 0.187`), because multi-clause disjunctive examples look like un-entailed conjunctions to NLI models. Even the bi-encoder swung **10.7 points** (`0.551` terse vs. `0.444` rubric).
   * Applying a naive `p >= 0.70` auto-route rule to the 16-shot BGE probe costs **>$3,000 / 1k** (worse than escalating everything at `$2,000 / 1k`), whereas tuning the threshold on out-of-sample validation utility reduces cost to **`$1,620 / 1k`** (`-$388 / 1k` vs. NLI, 95% paired-bootstrap CI `[-$613, -$143]`, `p = 0.002`; 32-shot reaches **`$1,417 / 1k`**, `p < 0.001`).

![EV Cost and Phrasing Sensitivity](figures/03_ev_cost_and_phrasing_sensitivity.png)

---

## Reproducing Locally

```bash
# 1. Create environment and install package
uv venv .venv --python 3.12
uv pip install -e ".[dev]"

# 2. Run offline unit & FastAPI contract tests
DECISION_BACKEND=mock pytest -v

# 3. Run the full CLINC150 CPU benchmark and regenerate figures/ + results/
python scripts/run_benchmark.py

# 4. Serve the System-1 decision API locally
DECISION_BACKEND=biencoder uvicorn system1_decision.api:app --host 127.0.0.1 --port 8000
```

## Project Layout

* `src/system1_decision/contracts.py` — `ChoiceSpec`, `BoolSpec`, `ScoreSpec`, `DecisionBatchRequest`, `DecisionBatchResponse`
* `src/system1_decision/backends.py` — Shared-context `DecisionEngine`, `HeadlessBiEncoderBackend`, `NLIZeroShotBackend`, `FewShotCalibratedProbeBackend`, `TfidfCalibratedBackend`, `DeterministicMockBackend`
* `src/system1_decision/calibration.py` — 10-bin ECE, Brier, NLL, bounded `TemperatureScaler`, OOS AUROC, AURC risk-coverage, asymmetric EV cost, paired bootstrap CI
* `src/system1_decision/dataset.py` — CLINC150 domain loader, 3 label-phrasing variants (`terse`, `descriptive`, `rubric`), few-shot sampler
* `src/system1_decision/api.py` — FastAPI `/health` and `/v1/decide` service
* `scripts/run_benchmark.py` — Reproducible end-to-end benchmark and matplotlib chart generator
* `tests/` — Contract, API, calibration, and offline probe tests
