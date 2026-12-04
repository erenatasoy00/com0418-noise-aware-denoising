# Periodic (sinusoidal) noise: detection and notch filtering

Detection: strongest isolated Fourier peak (prominence above the local 15x15 median of the log spectrum, frequencies above 0.04 cycles/pixel) > 2.5 and amplitude of the matching sinusoid > 14.5 grey levels; thresholds set on Set12 + every 4th BSD400 image. Amplitudes [0.1, 0.2, 0.3] (unseen 0.15) on the [0, 1] scale, random frequency and orientation, 8-bit inputs.

## Detection

| dataset | periodic detected (3 levels) | unseen level | other noisy images detected as periodic | clean images detected as periodic | other types still detected correctly |
|---|---|---|---|---|---|
| bsd68 | 100.0% | 100.0% | 0 of 612 | 0 of 68 | 99.8% |
| kodak24 | 100.0% | 100.0% | 0 of 216 | 0 of 24 | 100.0% |

## Mean PSNR on periodic noise (dB)

| dataset | amplitude | noisy | median | adaptive_median | gaussian | wiener | nlm | dncnn_sigma | dncnn_blind | notch |
|---|---|---|---|---|---|---|---|---|---|---|
| bsd68 | 0.1 | 23.21 | 22.98 | 23.14 | 23.86 | 23.42 | 23.25 | 22.90 | 23.22 | **35.53** |
| bsd68 | 0.2 | 17.31 | 17.92 | 17.57 | 19.62 | 17.43 | 17.34 | 17.26 | 17.33 | **29.31** |
| bsd68 | 0.3 | 14.01 | 15.03 | 14.44 | 17.41 | 14.13 | 14.05 | 14.02 | 14.04 | **25.33** |
| bsd68 | 0.15 | 19.73 | 20.21 | 19.93 | 21.65 | 19.88 | 19.76 | 19.60 | 19.75 | **31.67** |
| kodak24 | 0.1 | 23.16 | 23.42 | 23.22 | 24.48 | 23.40 | 23.21 | 22.98 | 23.18 | **36.23** |
| kodak24 | 0.2 | 17.27 | 18.01 | 17.58 | 19.77 | 17.33 | 17.28 | 17.25 | 17.28 | **29.00** |
| kodak24 | 0.3 | 13.97 | 14.93 | 14.36 | 17.34 | 14.09 | 14.02 | 13.98 | 14.00 | **24.94** |
| kodak24 | 0.15 | 19.69 | 20.56 | 19.99 | 22.47 | 19.85 | 19.73 | 19.65 | 19.70 | **30.81** |
