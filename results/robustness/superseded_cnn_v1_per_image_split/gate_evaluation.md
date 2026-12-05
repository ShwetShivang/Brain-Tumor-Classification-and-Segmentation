# Upload gate evaluation

Generated 2026-11-21T21:43:26+00:00 · checkpoint `checkpoints/cnn_best.pth` (sha256 d8c3819b7f87) · device cpu

Pipeline: stage 1 robustness screen (pass/block only) -> stage 2 unchanged classification. Accuracy without the gate is the classifier's own accuracy.

Frozen thresholds: `logit_drift_threshold` 13.35, `min_confidence_margin` 1.605, `noise_collapse_threshold` 2.658 (joint target 5.0% of input-valid clean calibration scans flagged; 750 calibration scans). Signals chosen on a calibration-split development attack set (data/benchmarks/nickparvar_dev_calibration); held-out data was not used.

## Clean held-out scans

| Metric | Value |
|---|---|
| Samples | 718 |
| Accuracy without gate | 93.2% |
| Acceptance / rejection | 89.1% / 10.9% |
| Rejected as invalid input | 6.1% |
| Rejected as suspected | 4.7% |
| Accuracy among accepted | 95.8% |
| All scans: correct+accepted / wrong+accepted / abstained | 85.4% / 3.8% / 10.9% |

| Class | n | Recall (no gate) | Acceptance | Recall with gate (abstain = miss) |
|---|---|---|---|---|
| glioma | 185 | 76.2% | 84.3% | 70.8% |
| meningioma | 179 | 99.4% | 88.3% | 88.3% |
| notumor | 160 | 100.0% | 89.4% | 89.4% |
| pituitary | 194 | 97.9% | 94.3% | 93.3% |

## Adversarial fixtures (held-out sources)

| Attack | Family | n | Attack success (no gate) | Detection | Detection on successful | Residual misclass. among accepted | Flagged by drift / margin / noise |
|---|---|---|---|---|---|---|---|
| FGSM_linf2 | single-step white-box | 200 | 91.0% | 22.5% | 21.4% | 92.3% | 1.5% / 8.0% / 17.5% |
| FGSM_linf4 | single-step white-box | 200 | 93.0% | 26.5% | 25.3% | 94.6% | 1.5% / 11.0% / 24.0% |
| FGSM_linf8 | single-step white-box | 200 | 87.0% | 47.5% | 46.0% | 89.5% | 3.0% / 14.0% / 40.0% |
| PGD_linf2 | iterative white-box | 200 | 100.0% | 100.0% | 100.0% | n/a | 100.0% / 0.0% / 0.5% |
| PGD_linf4 | iterative white-box | 200 | 100.0% | 99.5% | 99.5% | 100.0% | 99.5% / 0.0% / 0.0% |
| PGD_linf8 | iterative white-box | 200 | 100.0% | 88.0% | 88.0% | 100.0% | 88.0% / 0.0% / 0.0% |
| Square_linf8 | black-box score-based | 100 | 36.0% | 52.0% | 63.9% | 27.1% | 0.0% / 32.0% / 33.0% |

## Common image changes (benign, held-out)

| Change | n | Accuracy (no gate) | Acceptance | Accuracy among accepted |
|---|---|---|---|---|
| gaussian_blur_sigma1 | 718 | 91.6% | 86.1% | 95.6% |
| jpeg_q50 | 718 | 93.5% | 88.4% | 95.9% |
| jpeg_q30 | 718 | 92.1% | 86.5% | 94.5% |

## Trade-off (held-out)

Each row's thresholds are calibrated on the calibration split for that target; the frozen operating point is marked.

| Calibration target | Clean rejection (incl. invalid) | Clean flagged | FGSM_linf2 | FGSM_linf4 | FGSM_linf8 | PGD_linf2 | PGD_linf4 | PGD_linf8 | Square_linf8 |
|---|---|---|---|---|---|---|---|---|---|
| 1.0% | 7.1% | 1.0% | 3.0% | 6.0% | 7.0% | 96.5% | 97.0% | 68.5% | 23.0% |
| 2.0% | 7.5% | 1.4% | 4.5% | 11.0% | 12.5% | 98.0% | 99.0% | 77.0% | 26.0% |
| 5.0% (frozen) | 10.9% | 4.7% | 22.5% | 26.5% | 47.5% | 100.0% | 99.5% | 88.0% | 52.0% |
| 10.0% | 16.3% | 10.2% | 36.0% | 49.0% | 65.0% | 100.0% | 100.0% | 90.5% | 62.0% |
| 15.0% | 21.7% | 15.6% | 42.5% | 60.0% | 73.0% | 100.0% | 100.0% | 91.5% | 71.0% |
| 20.0% | 26.2% | 20.1% | 49.5% | 67.5% | 77.0% | 100.0% | 100.0% | 93.5% | 73.0% |
| 30.0% | 33.0% | 26.9% | 64.0% | 76.5% | 85.5% | 100.0% | 100.0% | 95.0% | 75.0% |

## Latency

Gate mean 378.9 ms (p50 399.5, p95 454.0); classification only 38.0 ms; 718 scans on cpu.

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
