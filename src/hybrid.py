"""Noise-type-aware hybrid pipeline (SO4, SO5): detect the noise, pick the method, denoise.

Detection rules, applied in this order (thresholds are set on validation images only,
Set12 + every 4th BSD400 image; BSD68 and Kodak24 are kept for testing):
  1. salt & pepper: among pixels that differ strongly (> 0.3) from their 3x3 median, more than
     54.4% are (almost) black or white, and these impulses cover more than 1.5% of the image.
     "Almost" (within 0.12) keeps impulses that JPEG compression has smeared.
  2. periodic (sinusoidal): an isolated Fourier peak (prominence > 2.5) whose sinusoid is visible
     (amplitude > 14.5 grey levels); see src/periodic.py.
  3. no visible noise: the noise std in the flattest 10% of 8x8 blocks is below 4 (0-255 scale).
  4. speckle if the noise grows with brightness (slope > 0.327), otherwise Gaussian.
Colour images: every feature is measured per channel and the median of the 3 channels is used;
every method also runs per channel.

Method per noise type = the best one on Set12 (results/set12_summary.md):
  salt & pepper -> adaptive median (plain median if JPEG has smeared the impulses)
  Gaussian      -> DnCNN, sigma-specific model nearest to the estimated sigma
  speckle       -> blind DnCNN
  periodic      -> notch-reject filter in the frequency domain

Usage:
    python -m src.hybrid           # evaluate on BSD68 (grey) and Kodak24 (colour) -> results/hybrid_eval.md
    python -m src.hybrid --fit     # show the validation numbers behind the thresholds (needs BSD400)
"""
import argparse
import time

import cv2
import numpy as np
import pandas as pd
import pywt
from skimage.restoration import estimate_sigma

from src.config import RESULTS
from src.dncnn import DEEP_METHODS, DEVICE
from src.filters import METHODS
from src.metrics import psnr, ssim
from src.noise import add_noise, conditions, list_images, load_image, make_seed
from src.noise_analysis import UNSEEN_LEVELS, _brightness_bins, extract_features
from src.periodic import AMP_MIN, PEAK_MIN, notch_filter, peak_feature

ALL_METHODS = METHODS | DEEP_METHODS | {"notch": notch_filter}

SP_PURITY = 0.544       # Set12 midpoint, same rule as src/noise_analysis.py
SP_TOLERANCE = 0.12     # "almost" black / white
SP_MIN_SHARE = 0.015    # impulses must cover more than 1.5% of the image (validation midpoint)
NOISE_FLOOR = 4.0       # 0-255 scale; a quieter image counts as clean
SPECKLE_SLOPE = 0.327   # Set12 midpoint, same rule as src/noise_analysis.py
SP_DENSITY_GAIN = 1.30  # impulse share -> noise density (salt on a white pixel is invisible)

BEST_METHOD = {"sp": "adaptive_median", "gaussian": "dncnn_sigma", "speckle": "dncnn_blind", "periodic": "notch"}
FAST_METHODS = {"mean", "gaussian", "median", "adaptive_median"}
# Bigger images are shrunk before the slow methods (DnCNN on a laptop CPU: ~5 s per megapixel).
MAX_PIXELS = 4_000_000 if DEVICE.type == "cuda" else 1_000_000


def to_float(img):
    """Any image array -> float in [0, 1]; drops alpha, turns a grey image saved as RGB into 2-D."""
    img = np.asarray(img)
    if img.dtype == bool:
        img = img.astype(np.float64)
    elif img.dtype.kind in "ui":
        img = img / np.iinfo(img.dtype).max
    img = np.clip(img.astype(np.float64), 0, 1)
    if img.ndim == 3:
        img = img[..., :3] if img.shape[2] >= 3 else img[..., 0]
    if img.ndim == 3 and np.abs(img - img[..., :1]).max() <= 2 / 255:
        img = img.mean(axis=2)
    return img


def quantize(img):
    """Round to 8 bits, as in a saved PNG."""
    return np.round(np.clip(img, 0, 1) * 255) / 255


def _channels(img):
    return [img] if img.ndim == 2 else [img[..., c] for c in range(img.shape[2])]


def _noise_floor(channel, block=8):
    """Noise std (0-255) in the flattest 10% of 8x8 blocks of the finest Haar HH sub-band."""
    ll, (_, _, hh) = pywt.dwt2(channel, "db1")
    h, w = hh.shape[0] // block * block, hh.shape[1] // block * block

    def blocks(a):
        return a[:h, :w].reshape(h // block, block, w // block, block).swapaxes(1, 2).reshape(-1, block * block)

    std = np.median(np.abs(blocks(hh)), axis=1) / 0.6745 * 255
    mean = blocks(ll / 2).mean(axis=1)
    mid = (mean > 0.15) & (mean < 0.92)  # skip dark blocks (weak speckle) and clipped ones
    return float(np.percentile(std[mid] if mid.sum() > 20 else std, 10))


def _channel_features(channel):
    base = extract_features(channel)
    img = channel.astype(np.float32)
    strong = np.abs(img - cv2.medianBlur(img, 3)) > 0.3
    impulses = strong & ((channel <= SP_TOLERANCE) | (channel >= 1 - SP_TOLERANCE))
    return dict(purity=impulses.sum() / max(strong.sum(), 1), impulses=impulses.mean(),
                exact_purity=base["purity"], slope=base["slope"], floor=_noise_floor(channel))


def features(img):
    if min(img.shape[:2]) < 32:
        raise ValueError("Image is too small (at least 32 x 32 pixels).")
    per_channel = [_channel_features(c) for c in _channels(img)]
    f = {k: float(np.median([f[k] for f in per_channel])) for k in per_channel[0]}
    gray = img.mean(axis=2) if img.ndim == 3 else img  # periodic interference is the same in every channel
    f["periodic"], f["period"], f["stripe_amp"] = peak_feature(gray)
    return f


def classify(f):
    if f["purity"] > SP_PURITY and f["impulses"] > SP_MIN_SHARE:
        return "sp"
    if f["periodic"] > PEAK_MIN and f["stripe_amp"] > AMP_MIN:
        return "periodic"
    if f["floor"] < NOISE_FLOOR:
        return "none"
    return "speckle" if f["slope"] > SPECKLE_SLOPE else "gaussian"


def estimate_noise_level(img, noise, f):
    """gaussian: sigma (0-255) | sp: density | speckle: variance of n | periodic: stripe amplitude ([0, 1]) |
    none: noise floor (0-255)."""
    if noise == "sp":
        return f["impulses"] * SP_DENSITY_GAIN
    if noise == "periodic":
        return f["stripe_amp"]
    if noise == "none":
        return f["floor"]
    if noise == "gaussian":
        return float(np.mean([estimate_sigma(c) for c in _channels(img)]) * 255)
    bins = [b for b in map(_brightness_bins, _channels(img)) if len(b)]  # as noise_analysis.estimate_level
    return float(np.median(np.concatenate([(b[:, 1] / b[:, 0]) ** 2 for b in bins]))) if bins else float("nan")


def detect(img):
    f = features(img)
    noise = classify(f)
    return dict(noise=noise, level=estimate_noise_level(img, noise, f), features=f)


def choose_method(detection):
    """Best method for the detected noise type; None when there is no visible noise."""
    noise = detection["noise"]
    if noise == "none":
        return None
    if noise == "sp" and detection["features"]["exact_purity"] <= SP_PURITY:
        return "median"  # JPEG-smeared impulses are no longer local min / max, adaptive median misses them
    return BEST_METHOD[noise]


def apply_method(img, name):
    """Run one method channel by channel; sigma is estimated per channel, as in the benchmark."""
    out = [np.clip(ALL_METHODS[name](c, estimate_sigma(c)), 0, 1) for c in _channels(img)]
    return out[0] if img.ndim == 2 else np.dstack(out)


def shrink(img, max_pixels=MAX_PIXELS):
    h, w = img.shape[:2]
    if h * w <= max_pixels:
        return img
    scale = (max_pixels / (h * w)) ** 0.5
    return cv2.resize(img, (round(w * scale), round(h * scale)), interpolation=cv2.INTER_AREA)


def run(img, method="auto"):
    """Whole pipeline on a float image in [0, 1] (grey or RGB). This is what the dashboard calls."""
    start = time.perf_counter()
    detection = detect(img)  # always on the full-size image
    chosen = choose_method(detection) if method == "auto" else method
    work = img if chosen is None or chosen in FAST_METHODS else shrink(img)
    out = work.copy() if chosen is None else apply_method(work, chosen)
    return dict(detection, method=chosen, input=work, output=out, resized=work.shape != img.shape,
                seconds=time.perf_counter() - start)


# ---------------------------------------------------------------- validation and test

def fit():
    """Validation numbers behind the thresholds (Set12 + every 4th BSD400 image, 8-bit PNG)."""
    rows = []
    for path in list_images("set12") + list_images("bsd400")[::4]:
        clean = load_image(path)
        rows.append(dict(noise="none", level=0, **features(quantize(clean))))
        for noise_type, level in conditions():
            noisy = quantize(add_noise(clean, noise_type, level, make_seed(path.stem, noise_type, level)))
            rows.append(dict(noise=noise_type, level=level, **features(noisy)))
    df = pd.DataFrame(rows)
    is_sp = df["noise"] == "sp"
    print(f"{df['noise'].eq('none').sum()} validation images, {len(df)} samples")
    many = df[df["impulses"] > SP_MIN_SHARE]
    print(f"purity  (impulses > {SP_MIN_SHARE}): other max {many.loc[~is_sp, 'purity'].max():.3f}, "
          f"salt & pepper min {many.loc[is_sp, 'purity'].min():.3f}")
    pure = df[df["purity"] > SP_PURITY]
    lo, hi = pure.loc[~is_sp, "impulses"].max(), pure.loc[is_sp, "impulses"].min()
    print(f"impulse share (purity > {SP_PURITY}): other max {lo:.4f}, salt & pepper min {hi:.4f} "
          f"-> midpoint {(lo + hi) / 2:.4f}")
    clean, noisy = df[df["noise"] == "none"], df[df["noise"].isin(["gaussian", "speckle"])]
    print(f"noise floor: clean 90/95/99% = {clean['floor'].quantile([.9, .95, .99]).round(2).tolist()}, "
          f"noisy 1% = {noisy['floor'].quantile(.01):.2f}; with {NOISE_FLOOR}: "
          f"{(clean['floor'] >= NOISE_FLOOR).mean():.1%} clean flagged, {(noisy['floor'] < NOISE_FLOOR).mean():.1%} noisy missed")
    sp = df[is_sp]
    print(f"density gain (least squares, level ~ impulse share): {(sp['level'] * sp['impulses']).sum() / (sp['impulses'] ** 2).sum():.3f}")


def cross_validate(k=5):
    """5-fold CV on the 400 BSD400 training images: fit the midpoint thresholds on 4 folds, test on the 5th."""
    files = list_images("bsd400")
    rows = []
    for n, path in enumerate(files):
        clean = load_image(path)
        rows.append(dict(fold=n % k, noise="none", **features(quantize(clean))))
        for noise_type, level in conditions():
            noisy = quantize(add_noise(clean, noise_type, level, make_seed(path.stem, noise_type, level)))
            rows.append(dict(fold=n % k, noise=noise_type, **features(noisy)))
        print(f"\rfeatures {n + 1}/{len(files)}", end="", flush=True)
    print()
    df = pd.DataFrame(rows)
    out = []
    for fold in range(k):
        train, test = df[df["fold"] != fold], df[df["fold"] == fold]
        is_sp = train["noise"] == "sp"
        many = train[train["impulses"] > SP_MIN_SHARE]
        purity = (many.loc[~is_sp, "purity"].max() + many.loc[is_sp, "purity"].min()) / 2
        pure = train[train["purity"] > SP_PURITY]
        share = (pure.loc[~is_sp, "impulses"].max() + pure.loc[is_sp, "impulses"].min()) / 2
        gauss, speckle = train[train["noise"] == "gaussian"]["slope"], train[train["noise"] == "speckle"]["slope"]
        slope = (gauss.quantile(0.99) + speckle.quantile(0.01)) / 2  # robust midpoint: BSD400 has a few outliers

        def rule(f):
            if f["purity"] > purity and f["impulses"] > share:
                return "sp"
            if f["floor"] < NOISE_FLOOR:
                return "none"
            return "speckle" if f["slope"] > slope else "gaussian"

        predicted = test.apply(rule, axis=1)
        noisy = test["noise"] != "none"
        out.append(dict(fold=fold + 1, purity=purity, share=share, slope=slope,
                        acc_noisy=(predicted[noisy] == test.loc[noisy, "noise"]).mean(),
                        acc_clean=(predicted[~noisy] == "none").mean()))
    cv = pd.DataFrame(out)
    lines = ["# Noise-type thresholds: 5-fold cross-validation on BSD400 (8-bit PNG)\n",
             "Each fold fits the thresholds on 320 images and tests on the other 80 (9 noise conditions each, "
             "plus the clean image). Noise floor fixed at 4.\n",
             "| fold | purity threshold | impulse share threshold | slope threshold | accuracy, noisy | clean → none |",
             "|---|---|---|---|---|---|"]
    lines += [f"| {r.fold} | {r.purity:.3f} | {r.share:.4f} | {r.slope:.3f} | {r.acc_noisy:.1%} | {r.acc_clean:.1%} |"
              for r in cv.itertuples()]
    lines.append(f"| **mean ± std** | {cv.purity.mean():.3f} ± {cv.purity.std():.3f} | {cv.share.mean():.4f} ± {cv.share.std():.4f} "
                 f"| {cv.slope.mean():.3f} ± {cv.slope.std():.3f} | **{cv.acc_noisy.mean():.1%} ± {cv.acc_noisy.std():.1%}** "
                 f"| {cv.acc_clean.mean():.1%} ± {cv.acc_clean.std():.1%} |")
    lines.append(f"\nThresholds used by the pipeline: purity {SP_PURITY}, impulse share {SP_MIN_SHARE}, slope {SPECKLE_SLOPE}.")
    return "\n".join(lines) + "\n"


def runtime(repeats=5):
    """CPU time per 512x512 grey image (Set12 images 08-12), Gaussian sigma = 25, median of repeats."""
    import torch
    from src.dncnn import load_model
    from src.filters import warm_up
    from src.noise import noisy_version
    warm_up()
    files = [p for p in list_images("set12") if load_image(p).shape == (512, 512)]
    samples = [noisy_version(p, "gaussian", 25)[1] for p in files]
    rows = []
    for name in ["detection"] + list(ALL_METHODS):
        if name.startswith("dncnn"):
            load_model("dncnn_25"), load_model("dncnn_gray_blind")
        times = []
        for noisy in samples:
            for _ in range(repeats):
                start = time.perf_counter()
                detect(noisy) if name == "detection" else apply_method(noisy, name)
                times.append((time.perf_counter() - start) * 1000)
        rows.append((name, np.median(times)))
    lines = [f"# CPU runtime for a 512 × 512 grey image ({DEVICE}, {torch.get_num_threads()} threads)\n",
             f"Median of {repeats} runs on each of the {len(samples)} Set12 images of this size, Gaussian σ = 25. "
             "Proposal targets: < 1 s for the classical branches, < 3 s for the CNN branch.\n",
             "| step | ms |", "|---|---|"]
    lines += [f"| {name} | {ms:.0f} |" for name, ms in rows]
    return "\n".join(lines) + "\n"


def _jpeg(img, quality):
    u8 = np.uint8(np.round(np.clip(img, 0, 1) * 255))
    bgr = u8[..., ::-1] if u8.ndim == 3 else u8
    decoded = cv2.imdecode(cv2.imencode(".jpg", bgr, [cv2.IMWRITE_JPEG_QUALITY, quality])[1], cv2.IMREAD_UNCHANGED)
    return to_float(decoded[..., ::-1] if decoded.ndim == 3 else decoded)


def evaluate(dataset, gray, jpeg_qualities=(90, 75)):
    """Detection on PNG + JPEG; PSNR/SSIM of automatic hybrid vs oracle vs adaptive median on PNG."""
    rows, detections = [], []
    files = list_images(dataset)
    for n, path in enumerate(files, 1):
        clean = load_image(path, gray=gray)
        samples = [("none", 0)] + conditions() + UNSEEN_LEVELS
        for noise_type, level in samples:
            raw = clean if noise_type == "none" else add_noise(clean, noise_type, level, make_seed(path.stem, noise_type, level))
            noisy = quantize(raw)
            start = time.perf_counter()
            detection = detect(noisy)
            auto = choose_method(detection)
            outputs = {None: noisy, auto: noisy if auto is None else apply_method(noisy, auto)}
            ms = (time.perf_counter() - start) * 1000
            detections.append(dict(dataset=dataset, format="PNG", noise=noise_type, level=level, detected=detection["noise"]))
            for q in jpeg_qualities:
                detections.append(dict(dataset=dataset, format=f"JPEG {q}", noise=noise_type, level=level,
                                       detected=classify(features(_jpeg(raw, q)))))
            if noise_type == "none":
                continue
            for m in {BEST_METHOD[noise_type], "adaptive_median"} - outputs.keys():
                outputs[m] = apply_method(noisy, m)
            scores = {}
            for key, m in [("noisy", None), ("auto", auto), ("oracle", BEST_METHOD[noise_type]), ("single", "adaptive_median")]:
                scores[f"psnr_{key}"], scores[f"ssim_{key}"] = psnr(clean, outputs[m]), ssim(clean, outputs[m])
            rows.append(dict(dataset=dataset, image=path.stem, noise=noise_type, level=level, detected=detection["noise"],
                             method=auto, ms=ms, unseen=(noise_type, level) in UNSEEN_LEVELS, **scores))
        print(f"\r{dataset}: {n}/{len(files)}", end="", flush=True)
    print()
    return pd.DataFrame(rows), pd.DataFrame(detections)


def report(scores, detections):
    names = ["none", "gaussian", "sp", "speckle"]
    lines = ["# Hybrid pipeline: automatic noise detection + best method\n",
             f"Thresholds (validation: Set12 + every 4th BSD400 image): salt & pepper if purity > {SP_PURITY} "
             f"(tolerance {SP_TOLERANCE}) and impulse share > {SP_MIN_SHARE}; no visible noise if noise floor "
             f"< {NOISE_FLOOR}; speckle if brightness slope > {SPECKLE_SLOPE}, otherwise Gaussian.\n",
             "Methods: " + ", ".join(f"{k} → {v}" for k, v in BEST_METHOD.items())
             + " (median when JPEG has smeared the impulses). Test inputs are 8-bit images.\n",
             "## Noise-type detection accuracy\n",
             "Clean = original image without added noise (correct answer: no visible noise). "
             "Unseen levels: σ=35, 15%, 0.07.\n",
             "| dataset | input | clean | Gaussian | salt & pepper | speckle | 9 levels | unseen levels |",
             "|---|---|---|---|---|---|---|---|"]
    detections = detections.assign(ok=detections["noise"] == detections["detected"],
                                   unseen=[(t, l) in UNSEEN_LEVELS for t, l in zip(detections["noise"], detections["level"])])
    for (dataset, fmt), g in detections.groupby(["dataset", "format"], sort=False):
        seen = g[~g["unseen"]]
        cells = [f"{seen[seen['noise'] == t]['ok'].mean():.1%}" for t in names]
        noisy = seen[seen["noise"] != "none"]
        lines.append(f"| {dataset} | {fmt} | " + " | ".join(cells)
                     + f" | {noisy['ok'].mean():.1%} | {g[g['unseen']]['ok'].mean():.1%} |")
    for dataset, g in detections[detections["format"] == "PNG"].groupby("dataset", sort=False):
        cm = pd.crosstab(g["noise"], g["detected"]).reindex(index=names, columns=names, fill_value=0)
        lines += [f"\n### Confusion matrix: {dataset}, PNG (rows: true, columns: detected)\n",
                  "| true \\ detected | " + " | ".join(names) + " |", "|---" * (len(names) + 1) + "|"]
        lines += [f"| {t} | " + " | ".join(str(v) for v in cm.loc[t]) + " |" for t in names]

    lines += ["\n## Denoising quality: mean PSNR / SSIM over the 9 noise conditions\n",
              "| | " + " | ".join(scores["dataset"].unique()) + " |", "|---" * (scores["dataset"].nunique() + 1) + "|"]
    seen = scores[~scores["unseen"]]
    mean = seen.groupby("dataset", sort=False).mean(numeric_only=True)
    labels = [("noisy", "noisy input"), ("single", "best single fixed method (adaptive median)"),
              ("auto", "**hybrid, automatic detection**"), ("oracle", "hybrid, true noise type given (oracle)")]
    for key, label in labels:
        lines.append(f"| {label} | " + " | ".join(f"{r[f'psnr_{key}']:.2f} dB / {r[f'ssim_{key}']:.3f}" for _, r in mean.iterrows()) + " |")
    lines.append("| gain over best single method (target ≥ +1 dB) | "
                 + " | ".join(f"{r['psnr_auto'] - r['psnr_single']:+.2f} dB" for _, r in mean.iterrows()) + " |")
    lines.append("| loss against oracle (target ≤ 0.3 dB) | "
                 + " | ".join(f"{r['psnr_oracle'] - r['psnr_auto']:.2f} dB" for _, r in mean.iterrows()) + " |")

    lines += ["\n## PSNR per condition (dB): automatic hybrid / oracle / adaptive median\n",
              "| dataset | condition | detected correctly | method used (most often) | auto | oracle | adaptive median |",
              "|---|---|---|---|---|---|---|"]
    for (dataset, noise_type, level), g in scores.groupby(["dataset", "noise", "level"], sort=False):
        lines.append(f"| {dataset} | {noise_type} {level:g}{' (unseen)' if g['unseen'].iloc[0] else ''} | "
                     f"{(g['detected'] == noise_type).mean():.0%} | {g['method'].fillna('none').mode()[0]} | "
                     f"{g['psnr_auto'].mean():.2f} | {g['psnr_oracle'].mean():.2f} | {g['psnr_single'].mean():.2f} |")

    lines += [f"\n## Runtime per image: detection + method (ms, {DEVICE})\n", "| dataset | method | images | mean ms |", "|---|---|---|---|"]
    for (dataset, method), g in scores.groupby(["dataset", scores["method"].fillna("none")], sort=False):
        lines.append(f"| {dataset} | {method} | {len(g)} | {g['ms'].mean():.0f} |")
    return "\n".join(lines) + "\n"


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--fit", action="store_true", help="show the validation numbers behind the thresholds")
    parser.add_argument("--cv", action="store_true", help="5-fold CV of the thresholds on BSD400 -> results/threshold_cv.md")
    parser.add_argument("--runtime", action="store_true", help="CPU time for a 512x512 image -> results/runtime_cpu_512.md")
    parser.add_argument("--datasets", nargs="+", default=["bsd68", "kodak24"])
    args = parser.parse_args()
    if args.fit:
        fit()
        raise SystemExit
    if args.cv or args.runtime:
        RESULTS.mkdir(parents=True, exist_ok=True)
        for flag, fn, file in [(args.cv, cross_validate, "threshold_cv.md"), (args.runtime, runtime, "runtime_cpu_512.md")]:
            if flag:
                text = fn()
                (RESULTS / file).write_text(text)
                print(text)
        raise SystemExit

    all_scores, all_detections = [], []
    for dataset in args.datasets:
        try:
            list_images(dataset)
        except FileNotFoundError:
            print(f"{dataset}: not downloaded, skipped (python -m src.download --sets {dataset})")
            continue
        s, d = evaluate(dataset, gray=dataset != "kodak24")
        all_scores.append(s), all_detections.append(d)
    scores, detections = pd.concat(all_scores), pd.concat(all_detections)
    RESULTS.mkdir(parents=True, exist_ok=True)
    scores.to_csv(RESULTS / "hybrid_eval_raw.csv", index=False)
    text = report(scores, detections)
    (RESULTS / "hybrid_eval.md").write_text(text)
    print(text)
