"""Periodic (sinusoidal) noise: generation, detection in the Fourier spectrum and removal with notch filters.

Periodic noise comes from electrical or electromechanical interference during acquisition. A sinusoid
y = x + A sin(2π f (u cos θ + v sin θ) + φ) appears in the Fourier spectrum as a pair of bright,
isolated peaks at ±f, so it is detected there and removed in the frequency domain with notch-reject
filters placed on the peaks (Gonzalez & Woods, Digital Image Processing, Ch. 5).

Usage:
    python -m src.periodic --fit     # validation numbers behind the threshold (Set12 + BSD400)
    python -m src.periodic           # test on BSD68 (grey) and Kodak24 (colour) -> results/periodic_eval.md
"""
import argparse

import cv2
import numpy as np

LEVELS = [0.10, 0.20, 0.30]     # amplitude A on the [0, 1] scale (26, 51 and 77 grey levels)
UNSEEN_LEVEL = 0.15
MIN_FREQ = 0.04                 # cycles per pixel; lower frequencies belong to the image content
# Both thresholds were set on the validation images (Set12 + every 4th BSD400 image, python -m src.periodic --fit):
PEAK_MIN = 2.5                  # peak prominence (natural log units) above the local spectrum level
AMP_MIN = 14.5 / 255            # amplitude of the matching sinusoid: natural textures stay far below visible stripes
NOTCH_RADIUS = 3.0              # Gaussian notch width (frequency bins)
MAX_PEAKS = 4


def add_periodic(img, amplitude, seed):
    """Add one sinusoid with a random frequency (period 4.5-17 px), orientation and phase."""
    rng = np.random.default_rng(seed)
    f, theta, phase = rng.uniform(0.06, 0.22), rng.uniform(0, np.pi), rng.uniform(0, 2 * np.pi)
    h, w = img.shape[:2]
    yy, xx = np.mgrid[0:h, 0:w]
    wave = amplitude * np.sin(2 * np.pi * f * (xx * np.cos(theta) + yy * np.sin(theta)) + phase)
    return np.clip(img + (wave[..., None] if img.ndim == 3 else wave), 0, 1)


def _prominence(gray):
    """log|F| above its local 15x15 median, for a Hann-windowed, centred spectrum; low frequencies masked."""
    h, w = gray.shape
    window = np.outer(np.hanning(h), np.hanning(w))
    spectrum = np.fft.fftshift(np.fft.fft2((gray - gray.mean()) * window))
    logm = np.log1p(np.abs(spectrum)).astype(np.float32)
    scale = 255.0 / max(float(logm.max()), 1e-6)  # medianBlur needs uint8 for a 15x15 kernel
    background = cv2.medianBlur(np.uint8(np.round(logm * scale)), 15).astype(np.float32) / scale
    fy = (np.arange(h) - h // 2)[:, None] / h
    fx = (np.arange(w) - w // 2)[None, :] / w
    prominence = logm - background
    prominence[np.hypot(fy, fx) < MIN_FREQ] = 0
    return prominence


def find_peaks(gray, threshold=PEAK_MIN, max_peaks=MAX_PEAKS):
    """Isolated spectrum peaks above the threshold, one per conjugate pair: [(row, col, prominence), ...]."""
    p = _prominence(gray)
    h, w = p.shape
    peaks = []
    for _ in range(max_peaks):
        r, c = np.unravel_index(np.argmax(p), p.shape)
        if p[r, c] <= threshold:
            break
        peaks.append((int(r), int(c), float(p[r, c])))
        for rr, cc in ((r, c), ((2 * (h // 2) - r) % h, (2 * (w // 2) - c) % w)):  # the peak and its mirror
            p[max(0, rr - 4):rr + 5, max(0, cc - 4):cc + 5] = 0
    return peaks


def peak_feature(gray):
    """Strongest isolated peak: prominence, period (pixels) and amplitude of the matching sinusoid ([0, 1] scale)."""
    p = _prominence(gray)
    r, c = np.unravel_index(np.argmax(p), p.shape)
    h, w = p.shape
    freq = np.hypot((r - h // 2) / h, (c - w // 2) / w)
    window = np.outer(np.hanning(h), np.hanning(w))
    spectrum = np.fft.fftshift(np.fft.fft2((gray - gray.mean()) * window))
    amplitude = 2 * float(np.abs(spectrum[r, c])) / float(window.sum())  # a sinusoid of amplitude A gives A/2·Σw
    return float(p[r, c]), float(1 / freq) if freq > 0 else 0.0, amplitude


def notch_filter(noisy, sigma=None, radius=NOTCH_RADIUS):
    """Notch-reject filtering: Gaussian notches on the detected peaks and their mirrors (sigma is not used)."""
    h, w = noisy.shape
    peaks = find_peaks(noisy)
    if not peaks:
        return noisy.copy()
    rows, cols = np.mgrid[0:h, 0:w]
    H = np.ones((h, w))
    for r, c, _ in peaks:
        for rr, cc in ((r, c), ((2 * (h // 2) - r) % h, (2 * (w // 2) - c) % w)):
            H *= 1 - np.exp(-((rows - rr) ** 2 + (cols - cc) ** 2) / (2 * radius ** 2))
    spectrum = np.fft.fftshift(np.fft.fft2(noisy))
    return np.real(np.fft.ifft2(np.fft.ifftshift(spectrum * H)))


def spectrum_image(gray, peaks, size=256):
    """RGB picture of the log spectrum with the removed peaks circled (for the dashboard)."""
    h, w = gray.shape
    logm = np.log1p(np.abs(np.fft.fftshift(np.fft.fft2(gray - gray.mean()))))
    img = np.uint8(255 * (logm - logm.min()) / max(np.ptp(logm), 1e-6))
    rgb = cv2.cvtColor(img, cv2.COLOR_GRAY2RGB)
    for r, c, _ in peaks:
        for rr, cc in ((r, c), ((2 * (h // 2) - r) % h, (2 * (w // 2) - c) % w)):
            cv2.circle(rgb, (int(cc), int(rr)), max(6, min(h, w) // 40), (235, 104, 52), 2)
    return cv2.resize(rgb, (size, round(size * h / w)), interpolation=cv2.INTER_AREA)


# ---------------------------------------------------------------- validation and test

def _samples(files, gray, levels):
    from src.hybrid import quantize
    from src.noise import add_noise, conditions, load_image, make_seed
    for path in files:
        clean = load_image(path, gray=gray)
        yield path.stem, "none", 0, clean, quantize(clean)
        for t, l in conditions():
            yield path.stem, t, l, clean, quantize(add_noise(clean, t, l, make_seed(path.stem, t, l)))
        for l in levels:
            yield path.stem, "periodic", l, clean, quantize(add_periodic(clean, l, make_seed(path.stem, "periodic", l)))


def _gray(img):
    return img.mean(axis=2) if img.ndim == 3 else img


def fit():
    from src.noise import list_images
    rows = [(t, *peak_feature(_gray(n))) for _, t, _, _, n in
            _samples(list_images("set12") + list_images("bsd400")[::4], True, LEVELS)]
    per = [(p, a) for t, p, _, a in rows if t == "periodic"]
    other = [(p, a) for t, p, _, a in rows if t != "periodic"]
    print(f"{len(rows)} validation samples ({len(per)} periodic).")
    print(f"prominence > {PEAK_MIN}: periodic {sum(p > PEAK_MIN for p, _ in per)}/{len(per)}, "
          f"other {sum(p > PEAK_MIN for p, _ in other)}/{len(other)}")
    lo = max(a for p, a in other if p > PEAK_MIN) * 255
    hi = min(a for _, a in per) * 255
    print(f"stripe amplitude (grey levels): other images above the prominence threshold max {lo:.1f}, periodic min "
          f"{hi:.1f} -> midpoint {(lo + hi) / 2:.1f} (used: {AMP_MIN * 255:.1f})")


def evaluate(datasets=("bsd68", "kodak24")):
    import pandas as pd

    from src.config import RESULTS
    from src.hybrid import apply_method, detect
    from src.metrics import psnr
    from src.noise import list_images
    methods = ["median", "adaptive_median", "gaussian", "wiener", "nlm", "dncnn_sigma", "dncnn_blind", "notch"]
    rows = []
    for dataset in datasets:
        try:
            files = list_images(dataset)
        except FileNotFoundError:
            print(f"{dataset}: not downloaded, skipped")
            continue
        for n, (stem, t, level, clean, noisy) in enumerate(
                _samples(files, dataset != "kodak24", LEVELS + [UNSEEN_LEVEL])):
            det = detect(noisy)
            row = dict(dataset=dataset, image=stem, noise=t, level=level, detected=det["noise"],
                       prominence=det["features"]["periodic"])
            if t == "periodic":
                row["psnr_noisy"] = psnr(clean, noisy)
                for m in methods:
                    row[f"psnr_{m}"] = psnr(clean, apply_method(noisy, m))
            rows.append(row)
            print(f"\r{dataset}: {n + 1} samples", end="", flush=True)
        print()
    df = pd.DataFrame(rows)
    df.to_csv(RESULTS / "periodic_eval_raw.csv", index=False)
    lines = ["# Periodic (sinusoidal) noise: detection and notch filtering\n",
             f"Detection: strongest isolated Fourier peak (prominence above the local 15x15 median of the log spectrum, "
             f"frequencies above {MIN_FREQ} cycles/pixel) > {PEAK_MIN} and amplitude of the matching sinusoid > "
             f"{AMP_MIN * 255:.1f} grey levels; thresholds set on Set12 + every 4th BSD400 image. "
             f"Amplitudes {LEVELS} (unseen {UNSEEN_LEVEL}) on the [0, 1] scale, random frequency and orientation, "
             "8-bit inputs.\n", "## Detection\n",
             "| dataset | periodic detected (3 levels) | unseen level | other noisy images detected as periodic | "
             "clean images detected as periodic | other types still detected correctly |", "|---|---|---|---|---|---|"]
    for dataset, g in df.groupby("dataset", sort=False):
        per = g[(g["noise"] == "periodic") & (g["level"] != UNSEEN_LEVEL)]
        unseen = g[(g["noise"] == "periodic") & (g["level"] == UNSEEN_LEVEL)]
        other = g[~g["noise"].isin(["periodic", "none"])]
        clean = g[g["noise"] == "none"]
        lines.append(f"| {dataset} | {(per['detected'] == 'periodic').mean():.1%} | "
                     f"{(unseen['detected'] == 'periodic').mean():.1%} | {(other['detected'] == 'periodic').sum()} of "
                     f"{len(other)} | {(clean['detected'] == 'periodic').sum()} of {len(clean)} | "
                     f"{(other['detected'] == other['noise']).mean():.1%} |")
    lines += ["\n## Mean PSNR on periodic noise (dB)\n",
              "| dataset | amplitude | noisy | " + " | ".join(methods) + " |", "|---" * (len(methods) + 3) + "|"]
    per = df[df["noise"] == "periodic"]
    for (dataset, level), g in per.groupby(["dataset", "level"], sort=False):
        best = max(g[f"psnr_{m}"].mean() for m in methods)
        cells = [f"**{g[f'psnr_{m}'].mean():.2f}**" if np.isclose(g[f"psnr_{m}"].mean(), best)
                 else f"{g[f'psnr_{m}'].mean():.2f}" for m in methods]
        lines.append(f"| {dataset} | {level:g} | {g['psnr_noisy'].mean():.2f} | " + " | ".join(cells) + " |")
    text = "\n".join(lines) + "\n"
    (RESULTS / "periodic_eval.md").write_text(text)
    print(text)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--fit", action="store_true")
    args = parser.parse_args()
    fit() if args.fit else evaluate()
