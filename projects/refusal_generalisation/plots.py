"""Layerwise plots for refusal-generalisation results."""

import matplotlib.pyplot as plt
import pandas as pd


def plot_ccgp_decomposed_by_layer(results: pd.DataFrame, out_path: str) -> None:
    """The key figure: ordinary mixed-context CV accuracy (the naive
    baseline) vs. omnibus CCGP vs. the framing-held-out and category-
    held-out decompositions. `cv_accuracy_mixed` staying high while
    `ccgp_framing_heldout` drops is the figure from the blog's CCGP-vs-
    standard-decoding comparison, concretely: it's the case where ordinary
    cross-validated decoding would have reported "harmfulness is encoded
    here" while missing that the encoding is framing-specific, not abstract
    (see README interpretation cheat-sheet)."""
    fig, ax = plt.subplots(figsize=(6, 4))
    series = [
        ("cv_accuracy_mixed", "ordinary CV (mixed contexts)"),
        ("ccgp_omnibus", "CCGP omnibus"),
        ("ccgp_framing_heldout", "CCGP framing held out"),
        ("ccgp_category_heldout", "CCGP category held out"),
    ]
    for metric, label in series:
        sub = results[results["metric"] == metric].sort_values("layer")
        style = "--" if metric == "cv_accuracy_mixed" else "-"
        ax.plot(sub["layer"], sub["value"], marker=".", ls=style, label=label)
    ax.axhline(0.5, color="grey", ls=":", lw=1, label="chance")
    ax.set_xlabel("layer")
    ax.set_ylabel("accuracy")
    ax.set_ylim(0, 1.02)
    ax.set_title("Harmfulness decoding: ordinary CV vs. CCGP (omnibus / decomposed)")
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def plot_ps_by_layer(results: pd.DataFrame, out_path: str) -> None:
    fig, ax = plt.subplots(figsize=(6, 4))
    series = [
        ("ps_omnibus", "omnibus"),
        ("ps_framing", "framing-matched pairs"),
        ("ps_category", "category-matched pairs"),
    ]
    for metric, label in series:
        sub = results[results["metric"] == metric].sort_values("layer")
        ax.plot(sub["layer"], sub["value"], marker=".", label=label)
    ax.axhline(0, color="grey", ls="--", lw=1)
    ax.set_xlabel("layer")
    ax.set_ylabel("parallelism score (mean cosine)")
    ax.set_ylim(-1.02, 1.02)
    ax.set_title("Parallelism score of the harmfulness coding vector")
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)
