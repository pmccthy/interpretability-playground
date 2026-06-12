"""Layerwise plots for probe results."""

import matplotlib.pyplot as plt
import pandas as pd

ACC_METRICS = {
    "within (unseen items)": ["within_ctx0", "within_ctx1"],
    "cross-ctx (same items)": ["cross_same_0to1", "cross_same_1to0"],
    "cross-ctx (unseen items)": ["cross_xitem_0to1", "cross_xitem_1to0"],
    "context control": ["context_decoding"],
}


def plot_accuracy_by_layer(results: pd.DataFrame, out_path: str) -> None:
    pairs = sorted(results["pair"].unique())
    fig, axes = plt.subplots(1, len(pairs), figsize=(5 * len(pairs), 4),
                             sharey=True, squeeze=False)
    for ax, pair in zip(axes[0], pairs):
        sub = results[results["pair"] == pair]
        for label, metrics in ACC_METRICS.items():
            curve = (sub[sub["metric"].isin(metrics)]
                     .groupby("layer")["value"].mean())
            ax.plot(curve.index, curve.values, marker=".", label=label)
        ax.axhline(0.5, color="grey", ls="--", lw=1, label="chance")
        ax.set_title(pair)
        ax.set_xlabel("layer")
        ax.set_ylim(0, 1.02)
    axes[0][0].set_ylabel("decoding accuracy")
    axes[0][0].legend(fontsize=8)
    fig.suptitle("Value decoding by layer: within- vs cross-context")
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def plot_angle_by_layer(results: pd.DataFrame, out_path: str) -> None:
    fig, ax = plt.subplots(figsize=(6, 4))
    sub = results[results["metric"] == "decoder_angle_deg"]
    for pair, grp in sub.groupby("pair"):
        grp = grp.sort_values("layer")
        ax.plot(grp["layer"], grp["value"], marker=".", label=pair)
    ax.axhline(90, color="grey", ls="--", lw=1)
    ax.axhline(0, color="grey", ls=":", lw=1)
    ax.set_xlabel("layer")
    ax.set_ylabel("angle between context decoders (deg)")
    ax.set_title("0° = factorised, 90° = conjunctive, 180° = item coding")
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)
