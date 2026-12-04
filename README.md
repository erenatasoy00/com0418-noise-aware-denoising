# Noise-Type-Aware Image Denoising

COM0418 Image Processing term project (2026–2027 Fall). Classical filters and DnCNN
are compared on Gaussian, salt-and-pepper and speckle noise, and a noise-type
classifier selects the best method automatically.

## Dashboard

Upload a noisy photo or a short video: the noise type (Gaussian, salt & pepper, speckle or periodic) is
detected, the best method for that type is applied
and the cleaned photo can be downloaded. The *Test: photo + noise* tab adds known noise to a clean photo and
shows PSNR / SSIM and a ranking of all methods. The example videos are real camera footage:
the test clips *stefan* (tennis) and *foreman* from the [Xiph.org video test media](https://media.xiph.org/video/derf/)
(`assets/videos/`). The *Test: video + noise* tab adds known noise to a chosen part of a clean video and shows
whether exactly that part is found (frames labelled correctly, PSNR before and after); the noisy video can be
downloaded and tried in the Video tab. Coarse
grain that compression has spread over several pixels (e.g. a grain effect added in a phone video editor) is found
from the noise that changes between aligned frames and is cleaned with non-local means over neighbouring frames. The interface can be switched between English and Turkish (top right).

- **Colab:** run steps 1–4 of the notebook, then step 14 (*Dashboard*). It opens in the notebook
  and prints a public `*.gradio.live` link that works from any browser while the runtime is on.
- **Laptop:** `python -m src.app` and open http://127.0.0.1:7860.

## Run on Google Colab (recommended)

[![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/erenatasoy00/com0418-noise-aware-denoising/blob/main/notebooks/colab_run.ipynb)

Open the notebook with the badge above, choose `Runtime → Change runtime type → T4 GPU` and
`Runtime → Run all`. Code comes from this repository, data is downloaded to `/content` and
results are saved to `MyDrive/COM0418/results` on Google Drive.

## Run on a laptop

```bash
uv venv --python 3.12 .venv          # or: python3.12 -m venv .venv
uv pip install --python .venv/bin/python -r requirements.txt   # exact versions: requirements-lock.txt
.venv/bin/python -m src.download --all   # all datasets (Set12, BSD68, BSD400, Kodak24) and weights
```

Data and weights are not in git; `src.download` fetches them:

| folder | content | source |
|---|---|---|
| `data/clean/set12` | 12 grayscale images (validation) | `cszn/DnCNN` → `testsets/Set12` |
| `data/clean/bsd68` | 68 grayscale images (test) | `cszn/DnCNN` → `testsets/BSD68` |
| `data/clean/bsd400` | 400 grayscale images (training / CV) | `cszn/DnCNN` → `Train400` |
| `data/clean/kodak24` | 24 color images (color test) | r0k.us Kodak suite |
| `pretrained/` | `dncnn_15/25/50.pth`, `dncnn_gray_blind.pth` | `cszn/KAIR` release v1.0 |

Paths can be changed with `DATA_DIR`, `RESULTS_DIR` and `PRETRAINED_DIR` (see `src/config.py`).
DnCNN uses the GPU when available; set `DENOISE_DEVICE=cpu` to measure CPU runtimes.

## Pipeline

| step | command | output |
|---|---|---|
| 1. noise generation (SO1) | `python -m src.noise --dataset set12` | `data/noisy/set12/`, `results/figures/noise_grid.png` |
| 2. benchmark (SO2, SO3) | `python -m src.benchmark --dataset set12` | `results/set12_raw.csv`, `results/set12_summary.md` |
| 3. figures | `python -m src.plots --dataset set12` | `results/figures/set12_*.png` |
| 4. DnCNN sanity check | `python -m src.dncnn` | `results/dncnn_sanity_check.md` |
| 5. noise classifier (SO4) | `python -m src.noise_analysis` | `results/noise_classifier.md` |
| 5b. parameter tuning (SO2) | `python -m src.tuning` | `results/tuning_set12.md` |
| 6. hybrid pipeline: detection + best method (SO4) | `python -m src.hybrid` | `results/hybrid_eval.md`, `results/hybrid_eval_raw.csv` |
| 6b. periodic noise extension | `python -m src.periodic` | `results/periodic_eval.md` |
| 7. dashboard (SO5) | `python -m src.app` (`--share` on Colab) | web app |

Use `--dataset bsd68` for the test set. `--skip bm3d` makes the benchmark much faster.
Step 6 needs Kodak24 (`python -m src.download --all` gets every dataset; without it the Kodak24 part is skipped); `python -m src.hybrid --fit` prints the
validation numbers behind its thresholds (needs BSD400).

## Code layout

| file | content |
|---|---|
| `src/config.py` | data / results / weights paths (overridable with environment variables) |
| `src/download.py` | downloads datasets and pretrained weights |
| `src/noise.py` | 3 noise types × 3 levels, fixed seed per (image, type, level) |
| `src/filters.py` | mean, Gaussian, median, adaptive median (Numba), bilateral, Wiener, wavelet (VisuShrink, db8), NLM, BM3D; defaults tuned on Set12 |
| `src/dncnn.py` | DnCNN network + pretrained KAIR weights (σ-specific and blind) |
| `src/metrics.py` | PSNR, SSIM, runtime |
| `src/benchmark.py` | runs every method on every noisy image, writes CSV + Markdown tables |
| `src/noise_analysis.py` | noise-type classifier (impulse purity + brightness slope) and noise-level estimator |
| `src/hybrid.py` | hybrid pipeline for real uploads: 8-bit / JPEG / colour input, "no visible noise" check, method choice, evaluation |
| `src/app.py` | Gradio dashboard: Photo, Video and Test tabs, English / Turkish |
| `src/periodic.py` | periodic (sinusoidal) noise: Fourier peak detection and notch filter |
| `src/video.py` | video extension: per-frame detection on the brightness channel, 5-frame majority vote, side-by-side output; `--add TYPE LEVEL` adds known test noise to a part of a clean video |
| `src/tuning.py` | grid search of the classical parameters on Set12 |
| `src/report_figures.py` | extra figures for the final report |
| `src/plots.py` | figures for the report and slides |
| `assets/videos/` | two real test clips (Xiph.org `stefan` and `foreman`, 300 frames each, H.264) used as video examples |

## Current results

Synthetic noise, noise level estimated blindly, classical parameters tuned on Set12
(`results/tuning_set12.md`); mean PSNR over all 9 noise conditions.

| | Set12 (validation) | BSD68 (test) |
|---|---|---|
| Best single fixed method | 25.86 dB (median) | 25.51 dB (adaptive median) |
| Oracle hybrid: adaptive median / DnCNN-σ / blind DnCNN | **29.91 dB (+4.04)** | **29.11 dB (+3.60)** |
| Oracle hybrid with the proposal's NLM for speckle | 29.56 dB (+3.69) | 28.58 dB (+3.07) |

**Real hybrid pipeline** (automatic detection, the dashboard's code; 8-bit inputs; `results/hybrid_eval.md`):

| | BSD68 (grey) | Kodak24 (colour) |
|---|---|---|
| Adaptive median (best single method on BSD68; baseline on Kodak24, where the 11 methods were not benchmarked) | 25.53 dB | 25.35 dB |
| Hybrid, automatic detection | **29.11 dB (+3.57)** | **29.59 dB (+4.24)** |
| Loss against the oracle (target ≤ 0.3 dB) | < 0.001 dB (0.00 rounded) | 0.00 dB |
| Noise-type detection, 9 levels / unseen levels | 99.8% / 100% | 100% / 100% |
| Clean image recognised as "no visible noise" | 92.6% | 95.8% |

- Methods: salt & pepper → adaptive median, Gaussian → σ-specific DnCNN, speckle → blind DnCNN
  (best on Set12; blind DnCNN replaces NLM because it is 1.7 dB better on Set12 speckle).
- Known limits: heavy JPEG (quality 75) hides weak speckle; on **colour JPEG** salt & pepper is not
  recognised (chroma subsampling smears the coloured impulses). Grey JPEG works.
- DnCNN reproduces the published BSD68 results within 0.01 dB (`results/dncnn_sanity_check.md`).
- Noise-type classifier: 99.8% accuracy on BSD68, 100% on unseen levels (`results/noise_classifier.md`).
- Full tables: `results/set12_summary.md`, `results/bsd68_summary.md`; figures: `results/figures/`.
- Periodic (sinusoidal) noise, added as an extension: detected in 100% of the BSD68 and Kodak24 test images with
  no false alarms; the notch filter raises the mean PSNR from 18.2 to 30.1 dB on BSD68 (`results/periodic_eval.md`).
- Thresholds checked with 5-fold cross-validation on BSD400: 95.7% ± 2.0% accuracy on the noisy images (above the
  90% target), 89.5% ± 3.0% of the clean images recognised (`results/threshold_cv.md`).
- CPU time for a 512 × 512 grey image (Apple M4; measured for the three-noise pipeline before the periodic
  check was added, so the Fourier check and notch filter are not included): detection 11 ms, adaptive median 39 ms, DnCNN 0.8–1.0 s,
  BM3D 2.1 s (`results/runtime_cpu_512.md`). The runtime columns of the benchmark summaries were
  measured while other jobs shared the CPU.
- Report figures: `python -m src.report_figures` (pipeline, hybrid results, quality vs. runtime).

## Conventions

- Images are float in [0, 1]; Gaussian σ is given on the 0–255 scale.
- Noise is clipped to [0, 1] as in the proposal; `add_noise(..., clip=False)` reproduces the
  published (unclipped) DnCNN/BM3D setting.
- Methods receive a **blindly estimated** noise level (`estimate_sigma`), never the true one.
- Set12 is used for tuning and threshold selection; BSD68 is reported as the test set.
