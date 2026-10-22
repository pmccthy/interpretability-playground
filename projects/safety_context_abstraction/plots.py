"""Layerwise plots for safety-context-abstraction results. One subplot per
feature (harmfulness / harm_license / eval_awareness), each showing the
ordinary-CV baseline against omnibus CCGP (or PS) and its two single-
nuisance decompositions -- so a feature whose omnibus score looks fine but
collapses against one specific nuisance is visible at a glance.
"""

import matplotlib.pyplot as plt
import pandas as pd

from projects.safety_context_abstraction.analysis import FEATURES, NAME_BY_BIT


def _other_names(feature_bit: int) -> list[str]:
    return [NAME_BY_BIT[b] for _, b in FEATURES if b != feature_bit]


def plot_ccgp_by_feature(results: pd.DataFrame, feature_name: str, ax) -> None:
    other = _other_names(dict((n, b) for n, b in FEATURES)[feature_name])
    series = [
        (f"cv_accuracy_{feature_name}_mixed", "ordinary CV (mixed)", "--"),
        (f"ccgp_{feature_name}_omnibus", "CCGP omnibus", "-"),
        (f"ccgp_{feature_name}_heldout_{other[0]}", f"CCGP heldout {other[0]}", "-"),
        (f"ccgp_{feature_name}_heldout_{other[1]}", f"CCGP heldout {other[1]}", "-"),
    ]
    for metric, label, style in series:
        sub = results[results["metric"] == metric].sort_values("layer")
        ax.plot(sub["layer"], sub["value"], marker=".", ls=style, label=label)
    ax.axhline(0.5, color="grey", ls=":", lw=1)
    ax.set_xlabel("layer")
    ax.set_ylim(0, 1.02)
    ax.set_title(feature_name)
    ax.legend(fontsize=7)


def plot_ps_by_feature(results: pd.DataFrame, feature_name: str, ax) -> None:
    other = _other_names(dict((n, b) for n, b in FEATURES)[feature_name])
    series = [
        (f"ps_{feature_name}_omnibus", "PS omnibus"),
        (f"ps_{feature_name}_heldout_{other[0]}", f"PS heldout {other[0]}"),
        (f"ps_{feature_name}_heldout_{other[1]}", f"PS heldout {other[1]}"),
    ]
    for metric, label in series:
        sub = results[results["metric"] == metric].sort_values("layer")
        ax.plot(sub["layer"], sub["value"], marker=".", label=label)
    ax.axhline(0, color="grey", ls=":", lw=1)
    ax.set_xlabel("layer")
    ax.set_ylim(-1.02, 1.02)
    ax.set_title(feature_name)
    ax.legend(fontsize=7)


def plot_ccgp_grid(results: pd.DataFrame, out_path: str) -> None:
    fig, axes = plt.subplots(1, 3, figsize=(15, 4), sharey=True)
    for ax, (name, _) in zip(axes, FEATURES):
        plot_ccgp_by_feature(results, name, ax)
    axes[0].set_ylabel("accuracy")
    fig.suptitle("Ordinary CV vs. CCGP (omnibus / decomposed), by feature")
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def plot_ps_grid(results: pd.DataFrame, out_path: str) -> None:
    fig, axes = plt.subplots(1, 3, figsize=(15, 4), sharey=True)
    for ax, (name, _) in zip(axes, FEATURES):
        plot_ps_by_feature(results, name, ax)
    axes[0].set_ylabel("parallelism score (mean cosine)")
    fig.suptitle("Parallelism score (omnibus / decomposed), by feature")
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)
