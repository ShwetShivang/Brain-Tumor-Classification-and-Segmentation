# Upload gate evaluation

Generated 2026-11-24T06:56:06+00:00 · checkpoint `results/robustness/finetune/cnn_robust_candidate.pth` (sha256 79f1c65234f2) · device cuda

Pipeline: stage 1 robustness screen (pass/block only) -> stage 2 unchanged classification. Accuracy without the gate is the classifier's own accuracy.

Frozen thresholds: `logit_drift_threshold` 13.19, `min_confidence_margin` 2.081, `noise_collapse_threshold` 0.6828 (joint target 5.0% of input-valid clean calibration scans flagged; 750 calibration scans). Signals chosen on a calibration-split development attack set (data/benchmarks/nickparvar_dev_calibration); held-out data was not used.

## Clean held-out scans

| Metric | Value |
|---|---|
| Samples | 718 |
| Accuracy without gate | 94.2% |
| Acceptance / rejection | 87.5% / 12.5% |
| Rejected as invalid input | 6.1% |
| Rejected as suspected | 6.4% |
| Accuracy among accepted | 97.5% |
| All scans: correct+accepted / wrong+accepted / abstained | 85.2% / 2.2% / 12.5% |

| Class | n | Recall (no gate) | Acceptance | Recall with gate (abstain = miss) |
|---|---|---|---|---|
| glioma | 185 | 78.9% | 78.4% | 70.3% |
| meningioma | 179 | 100.0% | 88.3% | 88.3% |
| notumor | 160 | 100.0% | 89.4% | 89.4% |
| pituitary | 194 | 98.5% | 93.8% | 93.3% |

## Adversarial fixtures (held-out sources)

| Attack | Family | n | Attack success (no gate) | Detection | Detection on successful | Residual misclass. among accepted | Flagged by drift / margin / noise |
|---|---|---|---|---|---|---|---|
| FGSM_linf2 | single-step white-box | 200 | 85.5% | 22.0% | 18.1% | 89.7% | 2.5% / 12.0% / 15.0% |
| FGSM_linf4 | single-step white-box | 200 | 87.0% | 24.5% | 21.8% | 90.1% | 1.5% / 12.0% / 17.0% |
| FGSM_linf8 | single-step white-box | 200 | 82.0% | 50.5% | 48.2% | 85.9% | 2.5% / 23.0% / 36.5% |
| PGD_linf2 | iterative white-box | 200 | 100.0% | 99.0% | 99.0% | 100.0% | 97.5% / 0.5% / 12.0% |
| PGD_linf4 | iterative white-box | 200 | 100.0% | 99.5% | 99.5% | 100.0% | 99.5% / 0.0% / 0.5% |
| PGD_linf8 | iterative white-box | 200 | 100.0% | 95.0% | 95.0% | 100.0% | 95.0% / 1.0% / 0.5% |
| Square_linf8 | black-box score-based | 100 | 24.0% | 41.0% | 70.8% | 11.9% | 1.0% / 16.0% / 32.0% |

## Common image changes (benign, held-out)

| Change | n | Accuracy (no gate) | Acceptance | Accuracy among accepted |
|---|---|---|---|---|
| gaussian_blur_sigma1 | 718 | 92.2% | 85.9% | 96.9% |
| jpeg_q50 | 718 | 94.4% | 88.2% | 97.3% |
| jpeg_q30 | 718 | 92.8% | 86.5% | 96.3% |

## Trade-off (held-out)

Each row's thresholds are calibrated on the calibration split for that target; the frozen operating point is marked.

| Calibration target | Clean rejection (incl. invalid) | Clean flagged | FGSM_linf2 | FGSM_linf4 | FGSM_linf8 | PGD_linf2 | PGD_linf4 | PGD_linf8 | Square_linf8 |
|---|---|---|---|---|---|---|---|---|---|
| 1.0% | 7.5% | 1.4% | 6.5% | 3.5% | 13.5% | 96.0% | 99.0% | 88.5% | 9.0% |
| 2.0% | 9.5% | 3.3% | 11.5% | 13.0% | 31.0% | 98.0% | 99.0% | 90.0% | 25.0% |
| 5.0% (frozen) | 12.5% | 6.4% | 22.0% | 24.5% | 50.5% | 99.0% | 99.5% | 95.0% | 41.0% |
| 10.0% | 16.9% | 10.7% | 40.0% | 37.0% | 67.5% | 99.5% | 100.0% | 96.0% | 55.0% |
| 15.0% | 20.2% | 14.1% | 49.5% | 47.0% | 73.0% | 100.0% | 100.0% | 96.0% | 59.0% |
| 20.0% | 24.1% | 18.0% | 56.0% | 55.0% | 79.5% | 100.0% | 100.0% | 97.5% | 65.0% |
| 30.0% | 34.3% | 28.1% | 72.5% | 69.5% | 87.0% | 100.0% | 100.0% | 99.5% | 71.0% |

## Latency

Gate mean 65.6 ms (p50 70.3, p95 80.5); classification only 11.8 ms; 718 scans on cuda.

## Coverage

| Family | Norm | Budget (/255) | Status |
|---|---|---|---|
| FGSM | Linf | 1 | Not evaluated |
| FGSM | Linf | 2 | Evaluated |
| FGSM | Linf | 4 | Evaluated |
| FGSM | Linf | 8 | Evaluated |
| FGSM | Linf | 16 | Not evaluated |
| FGSM | L2 | any | Not evaluated |
| PGD | Linf | 1 | Not evaluated |
| PGD | Linf | 2 | Evaluated |
| PGD | Linf | 4 | Evaluated |
| PGD | Linf | 8 | Evaluated |
| PGD | Linf | 16 | Not evaluated |
| PGD | L2 | any | Not evaluated |
| Square | Linf | 2 | Not evaluated |
| Square | Linf | 4 | Not evaluated |
| Square | Linf | 8 | Evaluated |
| Square | Linf | 16 | Not evaluated |
| Square | L2 | any | Not evaluated |
| Gate-adaptive (attacker optimizes against the screen) | Linf | any | Not evaluated |
| Gate-adaptive (attacker optimizes against the screen) | L2 | any | Not evaluated |

Checks: {"input_validation": true, "robustness_signals": ["logit_squeeze_drift", "confidence_margin", "noise_margin_collapse"], "cnn_vit_agreement": "Not evaluated (no ViT checkpoint)"}
