"""Extra figures for the final report, built from saved results (no re-computation).

Usage:
    python -m src.report_figures    # -> results/figures/pipeline.png, hybrid_results.png, quality_runtime.png
"""
import re

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.patches import FancyBboxPatch

from src.config import RESULTS
from src.plots import AXIS, INK, INK2, LABELS, MUTED, SERIES, SURFACE, _save

BLUE, ORANGE, GREEN = SERIES["adaptive_median"], SERIES["dncnn_blind"], SERIES["dncnn_sigma"]


def pipeline():
    fig, ax = plt.subplots(figsize=(11, 5.6))
    ax.set_xlim(0, 11), ax.set_ylim(0, 5.6), ax.axis("off")

    def box(x, y, w, h, text, edge=AXIS, bold=False):
        ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.02,rounding_size=0.12",
                                    facecolor=SURFACE, edgecolor=edge, linewidth=1.6))
        ax.text(x + w / 2, y + h / 2, text, ha="center", va="center", fontsize=10.5, color=INK,
                fontweight="bold" if bold else "normal", linespacing=1.35)

    def arrow(x1, y1, x2, y2):
        ax.annotate("", xy=(x2, y2), xytext=(x1, y1), arrowprops=dict(arrowstyle="-|>", color=INK2, lw=1.3))

    box(0.1, 2.05, 2.0, 1.1, "Input photo\ngrey or RGB\nPNG or JPEG")
    box(2.6, 2.05, 2.3, 1.1, "Noise features\n(per channel, median)\nσ̂ = median|HH| / 0.6745")
    arrow(2.1, 2.6, 2.6, 2.6)
    branches = [("Salt & pepper\nimpulse purity > 0.544\nand share > 1.5%", "Adaptive median\n(median if JPEG-smeared)", BLUE),
                ("No visible noise\nnoise floor < 4", "Unchanged", AXIS),
                ("Speckle\nbrightness slope > 0.327", "Blind DnCNN", ORANGE),
                ("Gaussian\notherwise", "DnCNN, model nearest\nto the estimated σ", GREEN)]
    ys = [4.0, 2.75, 1.5, 0.25]
    for (rule, method, color), y in zip(branches, ys):
        box(5.4, y, 2.4, 0.95, rule, edge=color)
        box(8.25, y, 2.55, 0.95, method, edge=color, bold=True)
        arrow(4.9, 2.6, 5.4, y + 0.475)
        arrow(7.8, y + 0.475, 8.25, y + 0.475)
    ax.text(5.4, 5.5, "Rules are applied from top to bottom", fontsize=9.5, color=MUTED, va="top")
    _save(fig, "pipeline.png")


def hybrid_results():
    df = pd.read_csv(RESULTS / "hybrid_eval_raw.csv")
    df = df[~df["unseen"]]
    names = {"gaussian": "Gaussian", "sp": "Salt & pepper", "speckle": "Speckle"}
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2), sharey=True, layout="constrained")
    for ax, (dataset, g) in zip(axes, df.groupby("dataset", sort=False)):
        mean = g.groupby("noise")[["psnr_noisy", "psnr_single", "psnr_auto"]].mean().loc[list(names)]
        x = np.arange(len(mean))
        for i, (col, label, color) in enumerate([("psnr_noisy", "Noisy input", "#dcdad2"),
                                                 ("psnr_single", "Best single fixed method (adaptive median)", AXIS),
                                                 ("psnr_auto", "Hybrid, automatic detection", BLUE)]):
            bars = ax.bar(x + (i - 1) * 0.27, mean[col], width=0.25, color=color, label=label,
                          edgecolor=SURFACE, linewidth=1.5)
            if col == "psnr_auto":
                for bar, v in zip(bars, mean[col]):
                    ax.text(bar.get_x() + bar.get_width() / 2, v + 0.3, f"{v:.1f}", ha="center", fontsize=9.5)
        ax.set_xticks(x, [names[n] for n in mean.index])
        ax.set_title({"bsd68": "BSD68 (grey, 68 images)", "kodak24": "Kodak24 (colour, 24 images)"}.get(dataset, dataset),
                     loc="left", fontsize=11.5)
        ax.grid(axis="x", visible=False)
    axes[0].set_ylabel("Mean PSNR over 3 levels (dB)")
    axes[0].set_ylim(0, 36)
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="outside lower center", ncol=3, frameon=False, fontsize=9.5)
    _save(fig, "hybrid_results.png")


def quality_runtime():
    text = (RESULTS / "runtime_cpu_512.md").read_text()
    ms = {m: float(v) for m, v in re.findall(r"^\| (\w+) \| (\d+) \|$", text, re.M)}
    summary = pd.read_csv(RESULTS / "bsd68_raw.csv").groupby("method")["psnr"].mean()
    hybrid = pd.read_csv(RESULTS / "hybrid_eval_raw.csv")
    hybrid = hybrid[(hybrid["dataset"] == "bsd68") & ~hybrid["unseen"]]["psnr_auto"].mean()
    hybrid_ms = ms["detection"] + np.mean([ms["adaptive_median"], ms["dncnn_sigma"], ms["dncnn_blind"]])
    fig, ax = plt.subplots(figsize=(9, 5), layout="constrained")
    for method in [m for m in LABELS if m in ms]:
        ax.scatter(ms[method], summary[method], s=60, color=AXIS, edgecolor=SURFACE, linewidth=1.5, zorder=3)
        ax.annotate(LABELS[method], (ms[method], summary[method]), xytext=(6, -3), textcoords="offset points",
                    fontsize=9, color=INK2)
    ax.scatter(hybrid_ms, hybrid, s=90, color=BLUE, edgecolor=SURFACE, linewidth=1.5, zorder=4)
    ax.annotate("Hybrid (automatic)", (hybrid_ms, hybrid), xytext=(8, -3), textcoords="offset points",
                fontsize=10, color=INK, fontweight="bold")
    ax.set_xscale("log")
    ax.set_xlabel("CPU time for a 512 × 512 grey image (ms, log scale)")
    ax.set_ylabel("Mean PSNR on BSD68, 9 conditions (dB)")
    ax.set_title("Quality vs. runtime: the hybrid is best and still under 1 s on a CPU", loc="left", fontsize=12)
    _save(fig, "quality_runtime.png")


if __name__ == "__main__":
    pipeline()
    hybrid_results()
    quality_runtime()
