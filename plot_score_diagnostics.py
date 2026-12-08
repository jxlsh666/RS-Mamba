#!/usr/bin/env python
"""Rebuild the score-density and score-autocorrelation diagnostics from CSV."""

from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd


ROOT = Path(__file__).resolve().parent
SOURCE = ROOT / "figure_source_data"
OUTPUT = ROOT / "reproduced_figures"
COLORS = {"Native Mamba": "#6684C1", "RS-Mamba": "#E08466"}


def density():
    frame = pd.read_csv(SOURCE / "figure2_density_curves_real_gecco_psm.csv")
    fig, axes = plt.subplots(1, 2, figsize=(7.0, 2.6), sharey=True)
    for ax, dataset in zip(axes, ("GECCO", "PSM")):
        subset = frame[frame.dataset == dataset]
        for method, group in subset.groupby("method", sort=False):
            ax.plot(group.bin_center, group.density, label=method, color=COLORS[method])
        ax.set_title(dataset)
        ax.set_xlabel(r"$\log_{10}(s_t/\tau)$")
        ax.grid(alpha=0.2)
    axes[0].set_ylabel("Density")
    axes[1].legend(frameon=False)
    fig.tight_layout()
    fig.savefig(OUTPUT / "score_density.pdf", bbox_inches="tight")
    plt.close(fig)


def autocorrelation():
    frame = pd.read_csv(SOURCE / "figure3_acf_curves_real_psm_smd.csv")
    fig, axes = plt.subplots(1, 2, figsize=(7.0, 2.6), sharey=True)
    for ax, dataset in zip(axes, ("PSM", "SMD")):
        subset = frame[frame.dataset == dataset]
        for method, group in subset.groupby("method", sort=False):
            mean = group.acf_mean.to_numpy()
            std = group.acf_seed_std.to_numpy()
            lag = group.lag.to_numpy()
            ax.plot(lag, mean, label=method, color=COLORS[method])
            ax.fill_between(lag, mean - std, mean + std, color=COLORS[method], alpha=0.18)
        ax.set_title(dataset)
        ax.set_xlabel("Lag")
        ax.grid(alpha=0.2)
    axes[0].set_ylabel("Autocorrelation")
    axes[1].legend(frameon=False)
    fig.tight_layout()
    fig.savefig(OUTPUT / "score_autocorrelation.pdf", bbox_inches="tight")
    plt.close(fig)


if __name__ == "__main__":
    OUTPUT.mkdir(exist_ok=True)
    density()
    autocorrelation()
