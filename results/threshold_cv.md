# Noise-type thresholds: 5-fold cross-validation on BSD400 (8-bit PNG)

Each fold fits the thresholds on 320 images and tests on the other 80 (9 noise conditions each, plus the clean image). Noise floor fixed at 4.

| fold | purity threshold | impulse share threshold | slope threshold | accuracy, noisy | clean → none |
|---|---|---|---|---|---|
| 1 | 0.604 | 0.0377 | 0.406 | 94.4% | 93.8% |
| 2 | 0.619 | 0.0377 | 0.375 | 94.9% | 88.8% |
| 3 | 0.604 | 0.0377 | 0.397 | 95.1% | 91.2% |
| 4 | 0.604 | 0.0377 | 0.355 | 94.9% | 87.5% |
| 5 | 0.559 | 0.0201 | 0.349 | 99.3% | 86.2% |
| **mean ± std** | 0.598 ± 0.023 | 0.0342 ± 0.0079 | 0.377 ± 0.025 | **95.7% ± 2.0%** | 89.5% ± 3.0% |

Thresholds used by the pipeline: purity 0.544, impulse share 0.015, slope 0.327.
