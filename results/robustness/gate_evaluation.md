# Upload gate evaluation

Generated 2026-11-24T14:58:35+00:00 · checkpoint `checkpoints/cnn_best.pth` (sha256 672e58da5fd7) · device cuda

Pipeline: stage 1 robustness screen (pass/block only) -> stage 2 unchanged classification. Accuracy without the gate is the classifier's own accuracy.

Frozen thresholds: `logit_drift_threshold` 1.552, `min_confidence_margin` 1.099, `noise_collapse_threshold` 0.4009 (joint target 5.0% of input-valid clean calibration scans flagged; 750 calibration scans). Signals chosen on a calibration-split development attack set (data/benchmarks/nickparvar_dev_calibration); held-out data was not used.

## Clean held-out scans

| Metric | Value |
|---|---|
| Samples | 718 |
| Accuracy without gate | 96.1% |
| Acceptance / rejection | 89.4% / 10.6% |
| Rejected as invalid input | 6.1% |
| Rejected as suspected | 4.5% |
| Accuracy among accepted | 97.5% |
| All scans: correct+accepted / wrong+accepted / abstained | 87.2% / 2.2% / 10.6% |

| Class | n | Recall (no gate) | Acceptance | Recall with gate (abstain = miss) |
|---|---|---|---|---|
| glioma | 185 | 85.4% | 89.2% | 80.5% |
| meningioma | 179 | 99.4% | 81.0% | 81.0% |
| notumor | 160 | 100.0% | 88.8% | 88.8% |
| pituitary | 194 | 100.0% | 97.9% | 97.9% |

## Adversarial fixtures (held-out sources)

| Attack | Family | n | Attack success (no gate) | Detection | Detection on successful | Residual misclass. among accepted | Flagged by drift / margin / noise |
|---|---|---|---|---|---|---|---|
| FGSM_linf2 | single-step white-box | 200 | 20.0% | 26.5% | 37.5% | 17.0% | 0.5% / 26.5% / 5.5% |
| FGSM_linf4 | single-step white-box | 200 | 22.0% | 26.5% | 38.6% | 18.4% | 0.5% / 26.5% / 8.5% |
| FGSM_linf8 | single-step white-box | 200 | 27.5% | 38.5% | 61.8% | 17.1% | 1.5% / 36.5% / 9.5% |
| PGD_linf2 | iterative white-box | 200 | 96.5% | 95.5% | 97.4% | 55.6% | 94.0% / 11.5% / 28.5% |
| PGD_linf4 | iterative white-box | 200 | 100.0% | 97.5% | 97.5% | 100.0% | 97.0% / 6.5% / 8.5% |
| PGD_linf8 | iterative white-box | 200 | 100.0% | 83.5% | 83.5% | 100.0% | 81.5% / 8.5% / 4.0% |
| Square_linf8 | black-box score-based | 100 | 40.0% | 68.0% | 92.5% | 9.4% | 0.0% / 68.0% / 21.0% |

## Common image changes (benign, held-out)

| Change | n | Accuracy (no gate) | Acceptance | Accuracy among accepted |
|---|---|---|---|---|
| gaussian_blur_sigma1 | 718 | 96.0% | 87.3% | 98.1% |
| jpeg_q50 | 718 | 95.5% | 88.9% | 97.8% |
| jpeg_q30 | 718 | 95.3% | 89.0% | 97.8% |

## Trade-off (held-out)

Each row's thresholds are calibrated on the calibration split for that target; the frozen operating point is marked.

| Calibration target | Clean rejection (incl. invalid) | Clean flagged | FGSM_linf2 | FGSM_linf4 | FGSM_linf8 | PGD_linf2 | PGD_linf4 | PGD_linf8 | Square_linf8 |
|---|---|---|---|---|---|---|---|---|---|
| 1.0% | 7.7% | 1.5% | 5.5% | 5.5% | 11.0% | 86.0% | 81.0% | 54.5% | 58.0% |
| 2.0% | 8.2% | 2.1% | 6.5% | 10.0% | 16.0% | 90.0% | 89.0% | 67.0% | 59.0% |
| 5.0% (frozen) | 10.6% | 4.5% | 26.5% | 26.5% | 38.5% | 95.5% | 97.5% | 83.5% | 68.0% |
| 10.0% | 14.8% | 8.6% | 70.5% | 77.0% | 76.5% | 99.5% | 99.5% | 96.5% | 74.0% |
| 15.0% | 21.2% | 15.0% | 88.0% | 91.5% | 91.0% | 100.0% | 99.5% | 99.5% | 87.0% |
| 20.0% | 25.9% | 19.8% | 91.5% | 93.0% | 92.5% | 100.0% | 100.0% | 100.0% | 90.0% |
| 30.0% | 35.1% | 29.0% | 95.5% | 94.0% | 95.0% | 100.0% | 100.0% | 100.0% | 92.0% |

## Latency

Gate mean 101.4 ms (p50 109.2, p95 123.6); classification only 17.7 ms; 718 scans on cuda.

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
