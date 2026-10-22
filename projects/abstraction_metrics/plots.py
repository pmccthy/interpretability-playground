"""Layerwise plots for abstraction-metric results."""

import matplotlib.pyplot as plt
import pandas as pd

FEATURES = ["sentiment", "topic", "tense"]


def plot_ccgp_by_layer(results: pd.DataFrame, out_path: str) -> None:
    fig, ax = plt.subplots(figsize=(6, 4))
    for name in FEATURES:
        sub = results[results["metric"] == f"ccgp_{name}"].sort_values("layer")
        ax.plot(sub["layer"], sub["value"], marker=".", label=name)
    ax.axhline(0.5, color="grey", ls="--", lw=1, label="chance")
    ax.set_xlabel("layer")
    ax.set_ylabel("CCGP")
    ax.set_ylim(0, 1.02)
    ax.set_title("Cross-condition generalisation performance by feature")
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def plot_ps_by_layer(results: pd.DataFrame, out_path: str) -> None:
    fig, ax = plt.subplots(figsize=(6, 4))
    for name in FEATURES:
        sub = results[results["metric"] == f"ps_{name}"].sort_values("layer")
        ax.plot(sub["layer"], sub["value"], marker=".", label=name)
    ax.axhline(0, color="grey", ls="--", lw=1)
    ax.set_xlabel("layer")
    ax.set_ylabel("parallelism score (mean cosine)")
    ax.set_ylim(-1.02, 1.02)
    ax.set_title("Parallelism score by feature")
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def plot_sd_by_layer(results: pd.DataFrame, out_path: str) -> None:
    fig, ax = plt.subplots(figsize=(6, 4))
    sub = results[results["metric"] == "shattering_dimensionality"].sort_values("layer")
    ax.plot(sub["layer"], sub["value"], marker=".", color="black",
            label="mean over 35 balanced dichotomies")
    ax.axhline(0.5, color="grey", ls="--", lw=1, label="chance")
    ax.set_xlabel("layer")
    ax.set_ylabel("ordinary CV accuracy")
    ax.set_ylim(0, 1.02)
    ax.set_title("Shattering dimensionality (mean decodability, all balanced dichotomies)")
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)
