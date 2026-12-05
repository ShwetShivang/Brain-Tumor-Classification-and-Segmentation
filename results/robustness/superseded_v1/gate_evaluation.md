# Upload gate evaluation

Generated 2026-11-21T17:33:52+00:00 · checkpoint `checkpoints/cnn_best.pth` (sha256 d8c3819b7f87) · device cpu

Frozen squeeze-L1 threshold **2** (target clean rejection 5.0% on 750 calibration scans).

## Clean held-out scans

| Metric | Value |
|---|---|
| Samples | 718 |
| Accuracy without gate | 93.2% |
| Acceptance / rejection | 93.9% / 6.1% |
| Rejected as invalid input | 6.1% |
| Rejected as suspected | 0.0% |
| Accuracy among accepted | 94.1% |
| All scans: correct+accepted / wrong+accepted / abstained | 88.3% / 5.6% / 6.1% |

| Class | n | Recall (no gate) | Acceptance | Recall with gate (abstain = miss) |
|---|---|---|---|---|
| glioma | 185 | 76.2% | 95.1% | 76.2% |
| meningioma | 179 | 99.4% | 90.5% | 89.9% |
| notumor | 160 | 100.0% | 89.4% | 89.4% |
| pituitary | 194 | 97.9% | 99.5% | 97.4% |

## Adversarial fixtures (held-out sources)

| Attack | Family | n | Attack success (no gate) | Detection | Detection on successful | Residual misclass. among accepted |
|---|---|---|---|---|---|---|
| FGSM_linf2 | single-step white-box | 200 | 91.0% | 0.0% | 0.0% | 91.0% |
| FGSM_linf4 | single-step white-box | 200 | 93.0% | 0.0% | 0.0% | 93.0% |
| FGSM_linf8 | single-step white-box | 200 | 87.0% | 0.5% | 0.0% | 87.4% |
| PGD_linf2 | iterative white-box | 200 | 100.0% | 1.0% | 1.0% | 100.0% |
| PGD_linf4 | iterative white-box | 200 | 100.0% | 1.0% | 1.0% | 100.0% |
| PGD_linf8 | iterative white-box | 200 | 100.0% | 0.0% | 0.0% | 100.0% |
| Square_linf8 | black-box score-based | 100 | 36.0% | 1.0% | 0.0% | 36.4% |

## Common image changes (benign, held-out)

| Change | n | Accuracy (no gate) | Acceptance | Accuracy among accepted |
|---|---|---|---|---|
| gaussian_blur_sigma1 | 718 | 91.6% | 94.0% | 92.6% |
| jpeg_q50 | 718 | 93.5% | 94.0% | 94.4% |
| jpeg_q30 | 718 | 92.1% | 93.7% | 92.9% |

## Trade-off (held-out, descriptive)

| Threshold | Clean rejection | FGSM_linf2 | FGSM_linf4 | FGSM_linf8 | PGD_linf2 | PGD_linf4 | PGD_linf8 | Square_linf8 |
|---|---|---|---|---|---|---|---|---|
| 0.0001 | 34.5% | 75.0% | 72.0% | 86.0% | 48.0% | 22.5% | 19.5% | 80.0% |
| 0.00024 | 30.4% | 71.0% | 67.5% | 83.0% | 47.0% | 21.0% | 19.5% | 78.0% |
| 0.000574 | 27.7% | 67.0% | 65.0% | 80.0% | 44.5% | 20.5% | 18.5% | 77.0% |
| 0.001377 | 24.5% | 63.5% | 58.5% | 77.0% | 41.5% | 20.0% | 18.0% | 74.0% |
| 0.0033 | 23.0% | 61.0% | 54.0% | 74.0% | 40.0% | 19.0% | 17.5% | 73.0% |
| 0.007911 | 20.8% | 54.5% | 50.0% | 69.0% | 39.5% | 18.0% | 16.5% | 71.0% |
| 0.01896 | 18.1% | 49.5% | 41.5% | 64.5% | 38.0% | 17.0% | 16.5% | 66.0% |
| 0.04545 | 16.4% | 46.0% | 39.0% | 61.0% | 36.5% | 15.5% | 16.0% | 58.0% |
| 0.1089 | 14.3% | 43.0% | 37.5% | 53.0% | 34.0% | 15.0% | 16.0% | 53.0% |
| 0.2611 | 12.5% | 38.0% | 33.0% | 46.5% | 33.0% | 14.0% | 16.0% | 46.0% |
| 0.3 | 12.5% | 37.5% | 32.5% | 44.5% | 31.5% | 14.0% | 15.5% | 45.0% |
| 0.6258 | 10.7% | 32.5% | 27.0% | 38.0% | 29.0% | 12.5% | 14.5% | 36.0% |
| 1.5 | 8.2% | 21.0% | 12.0% | 20.5% | 22.5% | 11.5% | 11.5% | 11.0% |
| 2 | 6.1% | 0.0% | 0.0% | 0.5% | 1.0% | 1.0% | 0.0% | 1.0% |

## Latency

Gate mean 110.2 ms (p50 113.6, p95 162.7); classification only 31.3 ms; 718 scans on cpu.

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
| Gate-adaptive (e.g. BPDA/EOT through squeezers) | Linf | any | Not evaluated |
| Gate-adaptive (e.g. BPDA/EOT through squeezers) | L2 | any | Not evaluated |

Checks: {"input_validation": true, "feature_squeezing": ["squeeze_bit_depth", "squeeze_median_3x3", "squeeze_jpeg_q80"], "cnn_vit_agreement": "Not evaluated (no ViT checkpoint)", "randomized_smoothing": "Not evaluated"}
