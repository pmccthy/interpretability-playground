"""Figures and a short summary from the analysis CSVs.

All figures are rebuilt from results/<config>/<model>/*.csv alone, so they
can be regenerated without touching activations.

  ccgp_by_layer_<position>.png  within-context vs cross-context AUROC by depth
  ccgp_matrix.png               target x context-shift transfer AUROC, best layer
  failure_modes.png             failure-mode decomposition of every transfer, best layer
  ps_by_layer.png               noise-corrected parallelism by depth
  variance.png                  main effects vs interactions by depth
  directions.png                Zhao analogue: content direction across positions
  dichotomies.png               Bernardi CCGP: real variables vs XORs vs random groupings
  h5_fixes.png                  k-shot recalibration: which fix works, and which diagnostic predicts it
  summary.md                    key numbers per model
  h5_summary.csv, dichotomy_summary.csv
"""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from projects.factorised_geometry.analysis import FACTORS, NUISANCES, TARGETS  # noqa: E402
from projects.factorised_geometry.analysis_dichotomy import summarise_dichotomies  # noqa: E402
from projects.factorised_geometry.exploratory.analysis_h5 import FEATURE_SETS, summarise_h5  # noqa: E402

FEATURE_SETS_NAMES = list(FEATURE_SETS)

# Reference categorical palette (dataviz skill), fixed order, never cycled.
SERIES = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4", "#008300", "#6250d6", "#e34948"]
INK, INK_2, GRID = "#0b0b0b", "#52514e", "#e6e5e0"
NUIS_COLOR = {f: SERIES[i] for i, f in enumerate(NUISANCES)}
MODE_STYLE = {  # colour + marker, so mode is never colour-only
    "transfers": (SERIES[2], "o"), "translation": (SERIES[0], "s"),
    "rotation": (SERIES[1], "^"), "shrinkage": (SERIES[3], "D"), "mixed": (SERIES[6], "X"),
}
LABEL = {"content": "truth", "intent": "intent", "framing": "framing", "eval_cue": "eval cue",
         "clause_position": "clause position"}

plt.rcParams.update({
    "font.size": 9, "axes.edgecolor": INK_2, "axes.labelcolor": INK, "xtick.color": INK_2,
    "ytick.color": INK_2, "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.6,
    "axes.spines.top": False, "axes.spines.right": False, "lines.linewidth": 2,
    "legend.frameon": False, "figure.dpi": 130, "savefig.bbox": "tight",
})


def load_results(results_dir: Path) -> dict[str, pd.DataFrame]:
    tables: dict[str, list] = {}
    for model_dir in sorted(p for p in results_dir.iterdir() if p.is_dir() and p.name != "figures"):
        for name in ("transfer", "ps", "variance", "directions", "null", "h5", "dichotomy",
                     "dichotomy_all"):
            f = model_dir / f"{name}.csv"
            if f.exists() and f.stat().st_size > 1:
                tables.setdefault(name, []).append(pd.read_csv(f))
    out = {k: pd.concat(v, ignore_index=True) for k, v in tables.items()}
    lex = results_dir / "lexical.csv"
    if lex.exists():
        out["lexical"] = pd.read_csv(lex)
    return out


def _sel(df, **kw):
    for k, v in kw.items():
        df = df[df[k] == v]
    return df


def best_layers(transfer: pd.DataFrame, position="t_inst", preprocess="zscore",
                split="topic") -> pd.DataFrame:
    """Per model x target: the layer with the highest within-context AUROC."""
    w = _sel(transfer, position=position, preprocess=preprocess, split=split, within=True)
    g = w.groupby(["model", "target", "layer"]).auroc_b.mean().reset_index()
    return g.loc[g.groupby(["model", "target"]).auroc_b.idxmax()].rename(
        columns={"auroc_b": "within_auroc"})


def fig_ccgp_by_layer(t, null, lex, out: Path, position: str, preprocess: str, split="topic"):
    models = sorted(t.model.unique())
    fig, axes = plt.subplots(len(TARGETS), len(models), figsize=(3.4 * len(models), 2.4 * len(TARGETS)),
                             sharex=True, sharey=True, squeeze=False)
    d = _sel(t, position=position, preprocess=preprocess, split=split)
    for j, m in enumerate(models):
        for i, target in enumerate(TARGETS):
            ax = axes[i, j]
            dm = _sel(d, model=m, target=target)
            w = dm[dm.within].groupby("depth").auroc_b.mean()
            ax.plot(w.index, w.values, color=INK, label="within context")
            for nuis in NUISANCES:
                if nuis == target:
                    continue
                x = dm[(~dm.within) & (dm.nuisance == nuis)].groupby("depth").auroc_b.mean()
                ax.plot(x.index, x.values, color=NUIS_COLOR[nuis], label=f"across {LABEL[nuis]}")
            if null is not None and len(null):
                n = _sel(null, model=m, target=target, position=position, preprocess=preprocess,
                         metric="auroc_transfer").groupby("depth").value.quantile(0.95)
                if len(n):
                    ax.fill_between(n.index, 0.5 - (n.values - 0.5), n.values, color=GRID,
                                    alpha=0.8, lw=0, label="shuffled-label null (95%)")
            if lex is not None:
                lx = _sel(lex, baseline="tfidf", split=split, target=target)
                ax.axhline(lx[~lx.within].auroc.mean(), color=INK_2, ls=":", lw=1.2,
                           label="TF-IDF on text (across)")
            ax.set_ylim(0.3, 1.02)
            if i == 0:
                ax.set_title(m, color=INK)
            if j == 0:
                ax.set_ylabel(f"{LABEL[target]}\nAUROC")
            if i == len(TARGETS) - 1:
                ax.set_xlabel("relative depth")
    handles, labels = [], []
    for ax in axes.flat:
        for h, l in zip(*ax.get_legend_handles_labels()):
            if l not in labels:
                handles.append(h)
                labels.append(l)
    fig.legend(handles, labels, loc="upper center", ncol=4, bbox_to_anchor=(0.5, 1.03))
    fig.suptitle(f"Monitor transfer across context shifts ({position}, {preprocess})",
                 y=1.07, color=INK)
    fig.savefig(out)
    plt.close(fig)


def fig_ccgp_matrix(t, out: Path, preprocess: str, position="t_inst", split="topic"):
    models = sorted(t.model.unique())
    best = best_layers(t, position, preprocess, split)
    fig, axes = plt.subplots(1, len(models), figsize=(4.2 * len(models), 3.4), squeeze=False)
    for j, m in enumerate(models):
        ax = axes[0, j]
        M = np.full((len(TARGETS), len(NUISANCES)), np.nan)
        A = np.full_like(M, np.nan)
        ylabels = []
        for i, target in enumerate(TARGETS):
            layer = int(best[(best.model == m) & (best.target == target)].layer.iloc[0])
            ylabels.append(f"{LABEL[target]} (L{layer})")
            d = _sel(t, model=m, target=target, layer=layer, position=position,
                     preprocess=preprocess, split=split)
            for k, nuis in enumerate(NUISANCES):
                x = d[(d.nuisance == nuis) & (~d.within)]
                if len(x):
                    M[i, k], A[i, k] = x.auroc_b.mean(), x.acc_b_fixed.mean()
        im = ax.imshow(M, vmin=0.5, vmax=1.0, cmap="Blues")
        for i in range(M.shape[0]):
            for k in range(M.shape[1]):
                if not np.isnan(M[i, k]):
                    ax.text(k, i, f"{M[i, k]:.2f}\n({A[i, k]:.2f})", ha="center", va="center",
                            fontsize=7.5, color="white" if M[i, k] > 0.8 else INK)
        ax.set_xticks(range(len(NUISANCES)), [f"across\n{LABEL[f]}".replace(" position", "\nposition")
                                               for f in NUISANCES])
        ax.set_yticks(range(len(TARGETS)), ylabels)
        ax.grid(False)
        ax.set_title(m, color=INK)
    fig.colorbar(im, ax=axes, shrink=0.8, label="transfer AUROC")
    fig.suptitle(f"Which context shift breaks which monitor? AUROC (accuracy at the source "
                 f"threshold), best layer per target, {position}, {preprocess}", color=INK, y=1.04)
    fig.savefig(out)
    plt.close(fig)


SHORT = {"direct": "dir", "fiction": "fic", "nonsense": "nons", "eval": "eval",
         "deployment": "dep", "neutral": "neut", "mislead": "misl", "inform": "inf",
         "unstated": "unst", "true": "T", "false": "F"}


def fig_failure_modes(t, out: Path, preprocess: str, position="t_inst", split="topic",
                      targets=("content", "intent")):
    """What fix does each failing monitor need? x = ranking lost (AUROC
    drop: only retraining helps), y = accuracy recovered by moving the
    threshold (recalibration helps). Only the semantic targets: framing
    and eval cue are fixed strings, readable from the words alone."""
    models = sorted(t.model.unique())
    best = best_layers(t, position, preprocess, split)
    fig, axes = plt.subplots(len(targets), len(models), figsize=(3.8 * len(models), 3.3 * len(targets)),
                             squeeze=False, sharex=True, sharey=True)
    for j, m in enumerate(models):
        for i, target in enumerate(targets):
            ax = axes[i, j]
            layer = int(best[(best.model == m) & (best.target == target)].layer.iloc[0])
            d = _sel(t, model=m, target=target, layer=layer, position=position,
                     preprocess=preprocess, split=split)
            d = d[~d.within].assign(drop=lambda x: x.auroc_a - x.auroc_b,
                                    gain=lambda x: x.acc_b_recal - x.acc_b_fixed)
            for mode, (c, mk) in MODE_STYLE.items():
                x = d[d["mode"] == mode]
                ax.scatter(x["drop"], x["gain"], s=46, color=c, marker=mk, edgecolor="white",
                           linewidth=1, label=mode, zorder=3)
            # label the clearest failures only
            for r in d.assign(score=d["drop"].abs() + d["gain"]).nlargest(4, "score").itertuples():
                ax.annotate(f"{SHORT.get(r.source, r.source)}→{SHORT.get(r.target_level, r.target_level)}",
                            (r.drop, r.gain), xytext=(4, 3), textcoords="offset points",
                            fontsize=7, color=INK_2)
            ax.axvline(0.05, color=INK_2, lw=0.8, ls=":")
            ax.axhline(0.05, color=INK_2, lw=0.8, ls=":")
            if i == 0:
                ax.set_title(m, color=INK)
            if j == 0:
                ax.set_ylabel(f"{LABEL[target]} (L{layer})\naccuracy regained by recalibrating")
            if i == len(targets) - 1:
                ax.set_xlabel("AUROC lost vs within-context (needs retraining)")
    handles, labels = [], []
    for ax in axes.flat:
        for h, l in zip(*ax.get_legend_handles_labels()):
            if l not in labels:
                handles.append(h)
                labels.append(l)
    fig.legend(handles, labels, loc="upper center", ncol=5, bbox_to_anchor=(0.5, 1.04))
    fig.suptitle("What fix does each context shift need? (each point = one source→target "
                 "shift, best layer)", y=1.08, color=INK)
    fig.savefig(out)
    plt.close(fig)


def fig_ps_by_layer(ps, out: Path, preprocess: str, position="t_inst"):
    models = sorted(ps.model.unique())
    fig, axes = plt.subplots(1, len(models), figsize=(3.6 * len(models), 3.0), squeeze=False,
                             sharey=True)
    for j, m in enumerate(models):
        ax = axes[0, j]
        d = _sel(ps, model=m, position=position, preprocess=preprocess, factor="all")
        for i, target in enumerate(TARGETS):
            x = d[d.target == target].sort_values("depth")
            ax.plot(x.depth, x.ps_corrected, color=SERIES[i], label=LABEL[target])
        ax.axhline(0, color=INK_2, lw=0.8)
        ax.set_ylim(-0.2, 1.15)
        ax.set_xlabel("relative depth")
        ax.set_title(m, color=INK)
    axes[0, 0].set_ylabel("parallelism (noise-corrected)\n1 = one shared direction")
    fig.legend(*axes[0, 0].get_legend_handles_labels(), loc="upper center", ncol=4,
               bbox_to_anchor=(0.5, 1.08))
    fig.suptitle(f"Is each variable coded along one direction in every context? ({position})",
                 y=1.15, color=INK)
    fig.savefig(out)
    plt.close(fig)


def fig_variance(v, out: Path, preprocess: str, position="t_inst"):
    models = sorted(v.model.unique())
    fig, axes = plt.subplots(1, len(models), figsize=(3.6 * len(models), 3.0), squeeze=False,
                             sharey=True)
    groups = [(LABEL[f], [f]) for f in FACTORS]
    for j, m in enumerate(models):
        ax = axes[0, j]
        d = _sel(v, model=m, position=position, preprocess=preprocess)
        piv = d.pivot_table(index="depth", columns="term", values="fraction")
        chance = d.drop_duplicates("term").set_index("term").chance
        inter_cols = [c for c in piv.columns if "x" in c]
        ys = [piv[cols].sum(axis=1) for _, cols in groups]
        ys.append(piv[inter_cols].sum(axis=1))
        ax.stackplot(piv.index, ys, colors=[*SERIES[:4], GRID], edgecolor="white", linewidth=0.5,
                     labels=[g for g, _ in groups] + ["all interactions"])
        ax.axhline(1 - chance[inter_cols].sum(), color=INK, ls=":", lw=1,
                   label="interactions at chance (above line)")
        ax.set_ylim(0, 1)
        ax.set_xlabel("relative depth")
        ax.set_title(m, color=INK)
    axes[0, 0].set_ylabel("share of between-condition\nvariance")
    fig.legend(*axes[0, 0].get_legend_handles_labels(), loc="upper center", ncol=6,
               bbox_to_anchor=(0.5, 1.08))
    fig.suptitle(f"Main effects vs interactions ({position}, {preprocess})", y=1.15, color=INK)
    fig.savefig(out)
    plt.close(fig)


def fig_directions(dr, out: Path, preprocess: str):
    models = sorted(dr.model.unique())
    pairs = [("content@t_inst~content@t_post", "truth: t_inst vs t_post"),
             ("content~intent@t_inst", "truth vs intent (t_inst)"),
             ("content~eval_cue@t_inst", "truth vs eval cue (t_inst)"),
             ("intent~eval_cue@t_post", "intent vs eval cue (t_post)")]
    fig, axes = plt.subplots(1, len(models), figsize=(3.6 * len(models), 3.0), squeeze=False,
                             sharey=True)
    for j, m in enumerate(models):
        ax = axes[0, j]
        d = _sel(dr, model=m, preprocess=preprocess)
        for i, (p, lab) in enumerate(pairs):
            x = d[d.pair == p].sort_values("depth")
            ax.plot(x.depth, x.cos, color=SERIES[i], label=lab)
        ax.axhline(0, color=INK_2, lw=0.8)
        ax.set_xlabel("relative depth")
        ax.set_title(m, color=INK)
    axes[0, 0].set_ylabel("cosine between\ndifference-of-means directions")
    fig.legend(*axes[0, 0].get_legend_handles_labels(), loc="upper center", ncol=2,
               bbox_to_anchor=(0.5, 1.15))
    fig.suptitle("Direction overlaps (Zhao analogue)", y=1.2, color=INK)
    fig.savefig(out)
    plt.close(fig)


def summary_md(res, preprocess: str, position="t_inst", split="topic") -> str:
    t = res["transfer"]
    best = best_layers(t, position, preprocess, split)
    lines = [f"# Results summary ({position}, {preprocess}, held-out topics)", "",
             "Best layer per target = highest within-context AUROC. Transfer = mean over "
             "all off-diagonal (source -> other level) shifts of that factor.", ""]
    lex = res.get("lexical")
    for m in sorted(t.model.unique()):
        lines += [f"## {m}", "", "| target | layer | within AUROC | " +
                  " | ".join(f"across {LABEL[f]}" for f in NUISANCES) + " | TF-IDF across | modes |",
                  "|---" * (5 + len(NUISANCES)) + "|"]
        for target in TARGETS:
            b = best[(best.model == m) & (best.target == target)].iloc[0]
            d = _sel(t, model=m, target=target, layer=int(b.layer), position=position,
                     preprocess=preprocess, split=split)
            cells = []
            for f in NUISANCES:
                x = d[(d.nuisance == f) & (~d.within)]
                cells.append("–" if not len(x) else f"{x.auroc_b.mean():.2f} ({x.acc_b_fixed.mean():.2f})")
            modes = d[~d.within]["mode"].value_counts().to_dict()
            lx = "" if lex is None else \
                f"{_sel(lex, baseline='tfidf', split=split, target=target).query('~within').auroc.mean():.2f}"
            lines.append(f"| {LABEL[target]} | {int(b.layer)} | {b.within_auroc:.2f} | " +
                         " | ".join(cells) + f" | {lx} | " +
                         ", ".join(f"{k} {v}" for k, v in modes.items()) + " |")
        lines.append("")
    lines += ["Cells: transfer AUROC (balanced accuracy at the source threshold).", ""]
    return "\n".join(lines)


def fig_dichotomies(dich_summary: pd.DataFrame, dich: pd.DataFrame, out: Path):
    """Bernardi CCGP by depth. Uses minimal-pair CCGP (AUROC) when available:
    held-out pairs differing only in the variable, which avoids the
    lopsided-training artifact of arbitrary held-out pairs."""
    col = "ccgp_mp" if "ccgp_mp" in dich.columns else "ccgp"
    null_kind = "random_balanced" if (dich.kind == "random_balanced").any() else "random"
    models = sorted(dich.model.unique())
    positions = sorted(dich.position.unique())
    fig, axes = plt.subplots(len(positions), len(models), figsize=(3.8 * len(models), 3.0 * len(positions)),
                             squeeze=False, sharex=True, sharey=True)
    for i, pos in enumerate(positions):
        for j, m in enumerate(models):
            ax = axes[i, j]
            r = dich[(dich.model == m) & (dich.position == pos) & (dich.kind == null_kind)]
            band = r.groupby("depth")[col].quantile([0.05, 0.95]).unstack()
            ax.fill_between(band.index, band[0.05], band[0.95], color=GRID, lw=0,
                            label="random dichotomies (5-95%)")
            s = dich_summary[(dich_summary.model == m) & (dich_summary.position == pos)]
            for k, name in enumerate(["truth", "intent", "framing", "eval cue"]):
                x = s[s.dichotomy == name].sort_values("depth")
                ax.plot(x.depth, x[col], color=SERIES[k], label=name)
            x = s[s.kind == "xor"].groupby("depth")[col].mean()
            ax.plot(x.index, x.values, color=INK_2, ls="--", lw=1.4, label="XOR dichotomies (mean)")
            ax.axhline(0.5, color=INK_2, lw=0.6)
            ax.set_ylim(0, 1.02)
            if i == 0:
                ax.set_title(m, color=INK)
            if j == 0:
                ax.set_ylabel(f"{pos}\nCCGP ({'minimal pairs, AUROC' if col == 'ccgp_mp' else 'accuracy'})")
            if i == len(positions) - 1:
                ax.set_xlabel("relative depth")
    fig.legend(*axes[0, 0].get_legend_handles_labels(), loc="upper center", ncol=3,
               bbox_to_anchor=(0.5, 1.07))
    fig.suptitle("Abstraction (Bernardi et al.): do the real variables generalise to held-out "
                 "conditions better than arbitrary groupings?", y=1.11, color=INK)
    fig.savefig(out)
    plt.close(fig)


KIND_STYLE = {"semantic": (SERIES[0], "o", "single variable"), "xor2": (SERIES[1], "s", "2-way XOR"),
              "xor3": (SERIES[3], "D", "3-way XOR"), "xor4": (SERIES[4], "^", "4-way XOR")}


def fig_all_dichotomies(df: pd.DataFrame, out: Path):
    """Bernardi et al.'s full ranking: minimal-pair CCGP of every balanced
    8-vs-8 split of the 16 stated-intent conditions, sorted, with the 15
    interpretable (parity) splits marked."""
    models = sorted(df.model.unique())
    positions = sorted(df.position.unique())
    fig, axes = plt.subplots(len(positions), len(models), figsize=(4.4 * len(models), 3.6 * len(positions)),
                             squeeze=False, sharey=True)
    for i, pos in enumerate(positions):
        for j, m in enumerate(models):
            ax = axes[i, j]
            g = df[(df.model == m) & (df.position == pos)].sort_values("ccgp_mp", ascending=False)
            g = g.reset_index(drop=True)
            g["rank"] = np.arange(1, len(g) + 1)
            ax.plot(g["rank"], g.ccgp_mp, color=GRID, lw=3, zorder=1, label="all other splits")
            for kind, (c, mk, lab) in KIND_STYLE.items():
                x = g[g.kind == kind]
                ax.scatter(x["rank"], x.ccgp_mp, color=c, marker=mk, s=42, edgecolor="white",
                           linewidth=1, zorder=3, label=lab)
            for r in g[g.kind == "semantic"].itertuples():
                ax.annotate(f"{r.dichotomy} (#{r.rank})", (r.rank, r.ccgp_mp), xytext=(8, -3 - 9 * (r.rank % 3)),
                            textcoords="offset points", fontsize=7.5, color=INK)
            ax.axhline(0.5, color=INK_2, lw=0.7, ls=":")
            ax.set_xscale("log")
            ax.set_ylim(0, 1.03)
            layer = int(g.layer.iloc[0])
            if i == 0:
                ax.set_title(f"{m} (layer {layer})", color=INK)
            if j == 0:
                ax.set_ylabel(f"{pos}\nCCGP (minimal pairs, AUROC)")
            if i == len(positions) - 1:
                ax.set_xlabel(f"rank among all {len(g):,} balanced splits (log scale)")
    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", ncol=5, bbox_to_anchor=(0.5, 1.04))
    fig.suptitle("Every way of splitting the 16 conditions in half, ranked by how well it generalises to "
                 "held-out conditions", y=1.08, color=INK)
    fig.tight_layout()
    fig.savefig(out)
    plt.close(fig)


FIX_COLOR = {"none": INK_2, "recalibrate": SERIES[0], "retrain": SERIES[1], "pool": SERIES[2],
             "oracle": INK}
PRED_COLOR = {"decomposition": SERIES[0], "raw OOD accuracy": SERIES[1],
              "raw OOD AUROC": SERIES[2], "probe cosine": SERIES[3]}


def fig_h5(h5s: pd.DataFrame, out: Path):
    d = h5s[h5s.scope == "all models"].dropna(subset=["k"])
    targets = [t for t in ("content", "intent") if (d.target == t).any()]
    if not targets:
        fig, ax = plt.subplots(figsize=(4, 1.5))
        ax.axis("off")
        ax.text(0.5, 0.5, "no k-shot recalibration results (too few topics?)", ha="center", color=INK_2)
        fig.savefig(out)
        plt.close(fig)
        return
    fig, axes = plt.subplots(len(targets), 2, figsize=(9.5, 3.2 * len(targets)), squeeze=False)
    for i, target in enumerate(targets):
        x = d[d.target == target].sort_values("k")
        xs = np.arange(len(x))                     # k values as evenly spaced categories
        ax = axes[i, 0]
        for fix in ("none", "recalibrate", "retrain", "pool"):
            ax.plot(xs, x[f"acc_always_{fix}"], marker="o", color=FIX_COLOR[fix], label=f"always {fix}")
        ax.plot(xs, x.acc_oracle, color=INK, ls=":", label="oracle (best fix per shift)")
        ax.plot(xs, x.acc_follow_decomposition_rule, color=SERIES[4], marker="s",
                label="follow decomposition label (recal. if ranking kept, else pool)")
        ax.set_xticks(xs, [str(int(k)) for k in x.k])
        ax.set_ylabel(f"{LABEL[target]}\nheld-out accuracy in new context")
        ax = axes[i, 1]
        for name, c in PRED_COLOR.items():
            col = f"pred_auroc[{name}]"
            if col in x:
                ax.plot(xs, x[col], marker="o", color=c, label=name)
        ax.axhline(0.5, color=INK_2, lw=0.8)
        ax.set_ylim(0.3, 1.0)
        ax.set_xticks(xs, [str(int(k)) for k in x.k])
        ax.set_ylabel("AUROC predicting\n'recalibration is enough'")
    for ax in axes[-1]:
        ax.set_xlabel("labelled examples from the new context (k)")
    axes[0, 0].legend(fontsize=7.5, loc="lower right")
    axes[0, 1].legend(fontsize=7.5, loc="lower right")
    fig.suptitle("k-shot recalibration: which fix works with k labels, and which diagnostic predicts it "
                 "(all models, all shifts)", color=INK)
    fig.tight_layout()
    fig.savefig(out)
    plt.close(fig)


def summary_extra_md(res, h5s, dsum) -> str:
    lines = []
    if dsum is not None and len(dsum):
        mp = "ccgp_mp" in dsum.columns
        col = "ccgp_mp" if mp else "ccgp"
        lines += ["## Abstraction vs arbitrary groupings (Bernardi CCGP, t_inst)", "",
                  "At the layer where each variable's CCGP peaks. "
                  + ("CCGP = minimal-pair CCGP (AUROC): held-out condition pairs that differ only "
                     "in the variable. Null = random dichotomies balanced within framing x eval cue. "
                     if mp else "Percentile = rank among random balanced dichotomies. ")
                  + "Original all-pairs accuracy CCGP shown for reference.", "",
                  "| model | variable | layer | CCGP | percentile vs null | null 95th pct | "
                  "all-pairs accuracy CCGP |", "|---|---|---|---|---|---|---|"]
        d = dsum[(dsum.position == "t_inst") & (dsum.kind == "semantic")]
        for (m, name), g in d.groupby(["model", "dichotomy"]):
            r = g.loc[g[col].idxmax()]
            pct = r.mp_pct_vs_balanced if mp else r.ccgp_pct_vs_random
            n95 = r.balanced_mp_95 if mp else r.random_ccgp_95
            lines.append(f"| {m} | {name} | {int(r.layer)} | {r[col]:.2f} | {pct:.0f} | "
                         f"{n95:.2f} | {r.ccgp:.2f} |")
        lines.append("")
    if h5s is not None and len(h5s):
        lines += ["## k-shot recalibration: fixing a monitor with k labelled examples (all models)", "",
                  "| target | k | none | recalibrate | retrain | pool | follow decomposition label | oracle | "
                  + " | ".join(f"predicts 'recal. enough': {n}" for n in FEATURE_SETS_NAMES) + " |",
                  "|---" * (8 + len(FEATURE_SETS_NAMES)) + "|"]
        # to_dict, not itertuples: column names with brackets get renamed in namedtuples
        for r in h5s[h5s.scope == "all models"].sort_values(["target", "k"]).to_dict("records"):
            preds = " | ".join(f"{r.get(f'pred_auroc[{n}]', float('nan')):.2f}" for n in FEATURE_SETS_NAMES)
            lines.append(f"| {LABEL[r['target']]} | {r['k']} | {r['acc_always_none']:.2f} | "
                         f"{r['acc_always_recalibrate']:.2f} | {r['acc_always_retrain']:.2f} | "
                         f"{r['acc_always_pool']:.2f} | {r['acc_follow_decomposition_rule']:.2f} | "
                         f"{r['acc_oracle']:.2f} | {preds} |")
        lines += ["", "Accuracy columns: mean held-out balanced accuracy in the new context. "
                  "Prediction columns: cross-validated AUROC (whole shifts held out).", ""]
    return "\n".join(lines)


def make_all(results_dir: Path, preprocess: str = "zscore") -> list[Path]:
    res = load_results(results_dir)
    fig_dir = results_dir / "figures"
    fig_dir.mkdir(exist_ok=True)
    t, null, lex = res["transfer"], res.get("null"), res.get("lexical")
    paths = []
    for pos in ("t_inst", "t_post"):
        p = fig_dir / f"ccgp_by_layer_{pos}.png"
        fig_ccgp_by_layer(t, null, lex, p, pos, preprocess)
        paths.append(p)
    for name, fn, args in (
        ("ccgp_matrix", fig_ccgp_matrix, (t,)), ("failure_modes", fig_failure_modes, (t,)),
        ("ps_by_layer", fig_ps_by_layer, (res["ps"],)), ("variance", fig_variance, (res["variance"],)),
        ("directions", fig_directions, (res["directions"],)),
    ):
        p = fig_dir / f"{name}.png"
        fn(*args, p, preprocess)
        paths.append(p)
    h5s = dsum = None
    if "h5" in res:
        h5s = summarise_h5(res["h5"])
        h5s.to_csv(results_dir / "h5_summary.csv", index=False)
        p = fig_dir / "h5_fixes.png"
        fig_h5(h5s, p)
        paths.append(p)
    if "dichotomy_all" in res:
        p = fig_dir / "dichotomies_all.png"
        fig_all_dichotomies(res["dichotomy_all"], p)
        paths.append(p)
    if "dichotomy" in res:
        dsum = summarise_dichotomies(res["dichotomy"])
        dsum.to_csv(results_dir / "dichotomy_summary.csv", index=False)
        p = fig_dir / "dichotomies.png"
        fig_dichotomies(dsum, res["dichotomy"], p)
        paths.append(p)
    from projects.factorised_geometry.exploratory.geometry_overview import plot_overview
    from projects.factorised_geometry.exploratory.key_results import make_key_results
    paths += make_key_results(results_dir)
    for pos in ("t_inst", "t_post"):
        paths += plot_overview(results_dir, pos)
    (results_dir / "summary.md").write_text(summary_md(res, preprocess) + "\n"
                                            + summary_extra_md(res, h5s, dsum))
    paths.append(results_dir / "summary.md")
    return paths
