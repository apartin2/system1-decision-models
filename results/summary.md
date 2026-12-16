# CLINC150 Benchmark Summary

- **Val split:** 300 queries (50 OOS)
- **Test split:** 600 queries (100 OOS)
- **Full 5,500 test check (fast models):** Bi-Encoder F1=0.537, BGE 16-shot F1=0.790, Full 15k F1=0.954

| Model | Macro-F1 | ECE (10-bin) | Brier | OOS AUROC | AURC | EV Cost $/1k (Opt) | p50 ms | p95 ms |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Bi-Encoder Zero-Shot (Raw tau=0.05) | 0.556 | 0.131 | 0.581 | 0.706 | 0.270 | $1,832 | 5.7 | 7.2 |
| Bi-Encoder Zero-Shot (Temp-Scaled) | 0.556 | 0.059 | 0.558 | 0.698 | 0.275 | $1,895 | 5.7 | 7.2 |
| DeBERTa NLI Zero-Shot (Raw) | 0.188 | 0.161 | 0.870 | 0.553 | 0.595 | $2,008 | 214.3 | 260.6 |
| DeBERTa NLI Zero-Shot (Temp-Scaled) | 0.188 | 0.118 | 0.865 | 0.547 | 0.587 | $2,008 | 214.3 | 260.6 |
| TF-IDF + Logistic (16-shot) | 0.596 | 0.053 | 0.558 | 0.624 | 0.291 | $1,922 | 1.2 | 2.1 |
| Calibrated BGE Probe (16-shot) | 0.788 | 0.059 | 0.290 | 0.782 | 0.122 | $1,620 | 7.6 | 11.9 |
| Calibrated BGE Probe (32-shot) | 0.859 | 0.026 | 0.208 | 0.804 | 0.094 | $1,417 | 6.9 | 8.8 |
| Calibrated BGE Probe (Full 15k) | 0.954 | 0.019 | 0.070 | 0.895 | 0.047 | $1,052 | 6.0 | 7.4 |
