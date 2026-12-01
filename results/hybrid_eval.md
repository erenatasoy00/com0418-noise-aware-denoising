# Hybrid pipeline: automatic noise detection + best method

Thresholds (validation: Set12 + every 4th BSD400 image): salt & pepper if purity > 0.544 (tolerance 0.12) and impulse share > 0.015; no visible noise if noise floor < 4.0; speckle if brightness slope > 0.327, otherwise Gaussian.

Methods: sp → adaptive_median, gaussian → dncnn_sigma, speckle → dncnn_blind (median when JPEG has smeared the impulses). Test inputs are 8-bit images.

## Noise-type detection accuracy

Clean = original image without added noise (correct answer: no visible noise). Unseen levels: σ=35, 15%, 0.07.

| dataset | input | clean | Gaussian | salt & pepper | speckle | 9 levels | unseen levels |
|---|---|---|---|---|---|---|---|
| bsd68 | PNG | 92.6% | 99.5% | 100.0% | 100.0% | 99.8% | 100.0% |
| bsd68 | JPEG 90 | 88.2% | 99.5% | 100.0% | 100.0% | 99.8% | 100.0% |
| bsd68 | JPEG 75 | 95.6% | 99.5% | 100.0% | 90.7% | 96.7% | 100.0% |
| kodak24 | PNG | 95.8% | 100.0% | 100.0% | 100.0% | 100.0% | 100.0% |
| kodak24 | JPEG 90 | 95.8% | 100.0% | 0.0% | 100.0% | 66.7% | 66.7% |
| kodak24 | JPEG 75 | 100.0% | 90.3% | 0.0% | 69.4% | 53.2% | 66.7% |

### Confusion matrix: bsd68, PNG (rows: true, columns: detected)

| true \ detected | none | gaussian | sp | speckle |
|---|---|---|---|---|
| none | 63 | 1 | 0 | 4 |
| gaussian | 0 | 271 | 0 | 1 |
| sp | 0 | 0 | 272 | 0 |
| speckle | 0 | 0 | 0 | 272 |

### Confusion matrix: kodak24, PNG (rows: true, columns: detected)

| true \ detected | none | gaussian | sp | speckle |
|---|---|---|---|---|
| none | 23 | 0 | 0 | 1 |
| gaussian | 0 | 96 | 0 | 0 |
| sp | 0 | 0 | 96 | 0 |
| speckle | 0 | 0 | 0 | 96 |

## Denoising quality: mean PSNR / SSIM over the 9 noise conditions

| | bsd68 | kodak24 |
|---|---|---|
| noisy input | 18.54 dB / 0.395 | 18.59 dB / 0.344 |
| best single fixed method (adaptive median) | 25.53 dB / 0.654 | 25.35 dB / 0.623 |
| **hybrid, automatic detection** | 29.11 dB / 0.844 | 29.59 dB / 0.848 |
| hybrid, true noise type given (oracle) | 29.11 dB / 0.844 | 29.59 dB / 0.848 |
| gain over best single method (target ≥ +1 dB) | +3.57 dB | +4.24 dB |
| loss against oracle (target ≤ 0.3 dB) | 0.00 dB | 0.00 dB |

## PSNR per condition (dB): automatic hybrid / oracle / adaptive median

| dataset | condition | detected correctly | method used (most often) | auto | oracle | adaptive median |
|---|---|---|---|---|---|---|
| bsd68 | gaussian 15 | 99% | dncnn_sigma | 31.55 | 31.55 | 26.10 |
| bsd68 | gaussian 25 | 100% | dncnn_sigma | 28.80 | 28.80 | 22.70 |
| bsd68 | gaussian 50 | 100% | dncnn_sigma | 25.01 | 25.01 | 17.70 |
| bsd68 | sp 0.05 | 100% | adaptive_median | 32.84 | 32.84 | 32.84 |
| bsd68 | sp 0.1 | 100% | adaptive_median | 32.23 | 32.23 | 32.23 |
| bsd68 | sp 0.2 | 100% | adaptive_median | 30.67 | 30.67 | 30.67 |
| bsd68 | speckle 0.02 | 100% | dncnn_blind | 29.68 | 29.68 | 25.39 |
| bsd68 | speckle 0.05 | 100% | dncnn_blind | 26.68 | 26.68 | 22.33 |
| bsd68 | speckle 0.1 | 100% | dncnn_blind | 24.52 | 24.52 | 19.85 |
| bsd68 | gaussian 35 (unseen) | 100% | dncnn_sigma | 23.30 | 23.30 | 20.28 |
| bsd68 | sp 0.15 (unseen) | 100% | adaptive_median | 31.50 | 31.50 | 31.50 |
| bsd68 | speckle 0.07 (unseen) | 100% | dncnn_blind | 25.61 | 25.61 | 21.15 |
| kodak24 | gaussian 15 | 100% | dncnn_sigma | 32.63 | 32.63 | 26.29 |
| kodak24 | gaussian 25 | 100% | dncnn_sigma | 29.92 | 29.92 | 22.84 |
| kodak24 | gaussian 50 | 100% | dncnn_sigma | 25.90 | 25.90 | 17.75 |
| kodak24 | sp 0.05 | 100% | adaptive_median | 31.62 | 31.62 | 31.62 |
| kodak24 | sp 0.1 | 100% | adaptive_median | 31.23 | 31.23 | 31.23 |
| kodak24 | sp 0.2 | 100% | adaptive_median | 30.14 | 30.14 | 30.14 |
| kodak24 | speckle 0.02 | 100% | dncnn_blind | 31.00 | 31.00 | 25.62 |
| kodak24 | speckle 0.05 | 100% | dncnn_blind | 28.03 | 28.03 | 22.58 |
| kodak24 | speckle 0.1 | 100% | dncnn_blind | 25.83 | 25.83 | 20.08 |
| kodak24 | gaussian 35 (unseen) | 100% | dncnn_sigma | 23.63 | 23.63 | 20.39 |
| kodak24 | sp 0.15 (unseen) | 100% | adaptive_median | 30.71 | 30.71 | 30.71 |
| kodak24 | speckle 0.07 (unseen) | 100% | dncnn_blind | 26.95 | 26.95 | 21.38 |

## Runtime per image: detection + method (ms, cpu)

| dataset | method | images | mean ms |
|---|---|---|---|
| bsd68 | dncnn_sigma | 271 | 440 |
| bsd68 | adaptive_median | 272 | 33 |
| bsd68 | dncnn_blind | 273 | 511 |
| kodak24 | dncnn_sigma | 96 | 4480 |
| kodak24 | adaptive_median | 96 | 258 |
| kodak24 | dncnn_blind | 96 | 5375 |
