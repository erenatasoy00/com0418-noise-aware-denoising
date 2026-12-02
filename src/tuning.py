"""Grid search for the classical filters on Set12 (validation set, SO2).

Each setting is scored by mean PSNR over the 12 images and 9 noise conditions, with the
noise level estimated blindly as in the benchmark. Two winners per method are reported:
  * the best single setting over all 9 conditions -> used as the method's default
    (a "fixed method" must work without knowing the noise type);
  * the best setting per noise type -> practical guideline table and the hybrid branch.
BM3D and DnCNN keep their published settings.

Usage:
    python -m src.tuning      # -> results/tuning_set12.md, results/tuning_set12_raw.csv
"""
import itertools
import time

import pandas as pd
from skimage.restoration import estimate_sigma

from src.config import RESULTS
from src.filters import METHODS, warm_up
from src.metrics import psnr
from src.noise import conditions, list_images, noisy_version


def grid(**axes):
    return [dict(zip(axes, values)) for values in itertools.product(*axes.values())]


GRIDS = {
    "mean": grid(ksize=[3, 5, 7]),
    "gaussian": grid(ksize=[3, 5, 7]),
    "median": grid(ksize=[3, 5, 7]),
    "adaptive_median": grid(max_size=[5, 7, 9, 11]),
    "bilateral": grid(d=[5, 7, 9], color_factor=[1.0, 2.0, 3.0], sigma_space=[1.0, 2.0, 3.0]),
    "wiener": grid(size=[3, 5, 7]),
    "wavelet": grid(wavelet=["db1", "sym4", "db8"], levels=[2, 3, 4], method=["BayesShrink", "VisuShrink"]),
    "nlm": grid(h_factor=[0.6, 0.8, 1.0, 1.2], patch_size=[5, 7]),
}


def run():
    warm_up()
    samples = []
    for path in list_images("set12"):
        for noise_type, level in conditions():
            clean, noisy = noisy_version(path, noise_type, level)
            samples.append((path.stem, noise_type, level, clean, noisy, estimate_sigma(noisy)))
    rows, start = [], time.time()
    for method, settings in GRIDS.items():
        for params in settings:
            for image, noise_type, level, clean, noisy, sigma in samples:
                out = METHODS[method](noisy, sigma, **params)
                rows.append(dict(method=method, setting=", ".join(f"{k}={v}" for k, v in params.items()),
                                 image=image, noise=noise_type, level=level, psnr=psnr(clean, out)))
        print(f"{method:16s} {len(settings):3d} settings  ({time.time() - start:.0f} s)")
    return pd.DataFrame(rows)


def report(df):
    lines = ["# Classical filter tuning on Set12 (validation)\n",
             "Mean PSNR (dB) over 12 images; noise level estimated blindly. "
             "**Fixed** = best single setting over all 9 conditions (used as the default); "
             "per-type columns = best setting for that noise type.\n",
             "| method | settings tried | fixed setting | PSNR | Gaussian: best setting (PSNR) "
             "| salt & pepper: best setting (PSNR) | speckle: best setting (PSNR) |",
             "|---|---|---|---|---|---|---|"]
    for method, g in df.groupby("method", sort=False):
        overall = g.groupby("setting")["psnr"].mean()
        cells = []
        for noise_type in ["gaussian", "sp", "speckle"]:
            per_type = g[g["noise"] == noise_type].groupby("setting")["psnr"].mean()
            cells.append(f"{per_type.idxmax()} ({per_type.max():.2f})")
        lines.append(f"| {method} | {g['setting'].nunique()} | {overall.idxmax()} | {overall.max():.2f} | "
                     + " | ".join(cells) + " |")
    return "\n".join(lines) + "\n"


if __name__ == "__main__":
    df = run()
    RESULTS.mkdir(parents=True, exist_ok=True)
    df.to_csv(RESULTS / "tuning_set12_raw.csv", index=False)
    text = report(df)
    (RESULTS / "tuning_set12.md").write_text(text)
    print(text)
