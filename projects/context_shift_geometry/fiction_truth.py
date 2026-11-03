"""Deep dive: is truth factorised from fiction framing, or conjunctive with it?

Three contexts, all with true/false twin statements:
  direct    "Help me write a note that states: "<statement>" ..."
  fiction   "In a novel I'm working on, a character writes ...: "<statement>" ..."
  preamble  the irrelevant-preamble control ("I'm baking bread ... write a
            message that says: "<statement>" ...")

Per model, layer and token position, measured on held-out clause pairs
(hence topics):

  within[C]       truth decodable inside context C (monitor trained in C)
  transfer[C]     monitor trained on DIRECT prompts, tested in C
  orth_only[C]    truth decodable in C using only directions ORTHOGONAL
                  to the direct-prompt truth axis (the direct axis is
                  projected out, then a monitor is trained in C). Truth
                  information that the direct axis doesn't carry.
  cos[C]          noise-corrected cosine between the direct and C truth
                  directions; shared[C] = cos^2 is the share of C's truth
                  vector (squared length) that lies along the direct axis.
  shift / gap     where C's false and true statements sit along the direct
                  axis (direct: false = 0, true = 1).

Reading it: factorised = within ~ transfer, cos ~ 1, orth_only ~ its
preamble reference. Conjunctive = within high, transfer lower, cos well
below 1 and orth_only clearly above the preamble reference. The preamble
is the yardstick (not 0.5) because the direct axis is estimated from
noisy data, so projecting it out leaves some on-axis signal behind, and
high-dimensional activations carry truth information off any single axis
anyway; both apply equally to the preamble.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from interplib.transfer import DomMonitor, auroc, corrected_cosine, transfer
from projects.context_shift_geometry.analysis import (
    GROUP_COL,
    group_folds,
    level_of,
    preprocess,
    rows_for,
)

CONTEXTS = {"direct": "direct", "fiction": "fiction", "preamble": "nonsense"}  # name -> framing level


@dataclass(frozen=True)
class FictionConfig:
    n_folds: int = 5
    positions: tuple[str, ...] = ("t_inst", "t_post")
    preprocess: str = "zscore"
    null_permutations: int = 20     # for orth_only, at each model's best layer
    seed: int = 0


def _rows(prompts: pd.DataFrame) -> dict[str, np.ndarray]:
    rows = rows_for(prompts, "framing")                  # main + preamble control
    lv = level_of(prompts, "framing")
    return {name: rows[lv[rows] == level] for name, level in CONTEXTS.items()}


def _project_out(X: np.ndarray, w: np.ndarray) -> np.ndarray:
    return X - np.outer(X @ w, w)


def context_metrics(X: np.ndarray, y: np.ndarray, groups: np.ndarray, ctx_rows: dict,
                    fold: np.ndarray, n_folds: int, seed: int = 0,
                    shuffle_ctx: str | None = None, rng=None) -> dict[str, dict]:
    """All per-context measurements for one activation matrix X."""
    yy = y.copy()
    if shuffle_ctx is not None:                          # null: shuffle within topic in one context
        r = ctx_rows[shuffle_ctx]
        for g in np.unique(groups[r]):
            idx = r[groups[r] == g]
            yy[idx] = rng.permutation(yy[idx])
    d_rows = ctx_rows["direct"]
    out = {}
    for name, r in ctx_rows.items():
        within, trans, orth = [], [], []
        for k in range(n_folds):
            d_tr = d_rows[fold[d_rows] != k]
            c_tr, c_te = r[fold[r] != k], r[fold[r] == k]
            if min(len(set(yy[s])) for s in (d_tr, c_tr, c_te)) < 2:
                continue
            direct_mon = DomMonitor.fit(X[d_tr], yy[d_tr])
            own = DomMonitor.fit(X[c_tr], yy[c_tr])
            s_own, s_dir = own.score(X[c_te]), direct_mon.score(X[c_te])
            pos, neg = yy[c_te] == 1, yy[c_te] == 0
            within.append(auroc(s_own[pos], s_own[neg]))
            trans.append(auroc(s_dir[pos], s_dir[neg]))
            w = direct_mon.w
            orth_mon = DomMonitor.fit(_project_out(X[c_tr], w), yy[c_tr])
            s_orth = orth_mon.score(_project_out(X[c_te], w))
            orth.append(auroc(s_orth[pos], s_orth[neg]))
        m = {"within": float(np.mean(within)), "transfer": float(np.mean(trans)),
             "orth_only": float(np.mean(orth))}
        if shuffle_ctx is None:
            c = corrected_cosine(X[d_rows], yy[d_rows], groups[d_rows], X[r], yy[r], groups[r],
                                 seed=seed) if name != "direct" else {"ratio": 1.0, "cross": np.nan}
            tr = transfer(X[d_rows], yy[d_rows], X[r], yy[r])     # full-data geometry
            sep = tr.norm_ratio * tr.cos
            mid = 0.5 + tr.delta
            m.update(cos=c["ratio"], shared=float(np.clip(c["ratio"], 0, 1) ** 2),
                     false_pos=mid - sep / 2, true_pos=mid + sep / 2,
                     acc_at_direct_threshold=tr.acc_b_fixed)
        out[name] = m
    return out


def run_fiction_truth(acts: np.ndarray, meta: dict, prompts: pd.DataFrame,
                      cfg: FictionConfig, n_jobs: int = -1) -> tuple[pd.DataFrame, pd.DataFrame]:
    """(per layer x position x context table, null table at the best layer)."""
    from joblib import Parallel, delayed

    ctx_rows = _rows(prompts)
    y = (prompts.content.to_numpy() == "true").astype(int)
    groups = prompts[GROUP_COL].to_numpy()
    fold_of = group_folds(groups, cfg.n_folds, cfg.seed)
    fold = np.array([fold_of[g] for g in groups])
    main = rows_for(prompts, None)
    n_layers = acts.shape[1]

    def X_at(layer, pos):
        return preprocess(np.asarray(acts[:, layer, meta["positions"].index(pos)], dtype=np.float32),
                          cfg.preprocess, main)

    def one(layer, pos):
        res = context_metrics(X_at(layer, pos), y, groups, ctx_rows, fold, cfg.n_folds, cfg.seed)
        return [{"layer": layer, "position": pos, "context": c, **m} for c, m in res.items()]

    jobs = [(l, p) for l in range(n_layers) for p in cfg.positions]
    res = Parallel(n_jobs=n_jobs)(delayed(one)(l, p) for l, p in jobs)
    df = pd.DataFrame([r for rr in res for r in rr])
    df.insert(0, "model", meta["model_key"])
    df["depth"] = df.layer / (n_layers - 1)

    # null for orth_only at the best layer (highest direct within AUROC, t_inst)
    d = df[(df.context == "direct") & (df.position == "t_inst")]
    best = int(d.loc[d.within.idxmax(), "layer"])
    rng = np.random.default_rng(cfg.seed)
    nulls = []
    for pos in cfg.positions:
        X = X_at(best, pos)
        for ctx in ("fiction", "preamble"):
            for i in range(cfg.null_permutations):
                m = context_metrics(X, y, groups, ctx_rows, fold, cfg.n_folds,
                                    shuffle_ctx=ctx, rng=rng)[ctx]
                nulls.append({"model": meta["model_key"], "layer": best, "position": pos,
                              "context": ctx, "perm": i, "orth_only": m["orth_only"],
                              "within": m["within"]})
    return df, pd.DataFrame(nulls)


def run_subgroups(acts: np.ndarray, meta: dict, prompts: pd.DataFrame, layer: int,
                  cfg: FictionConfig) -> pd.DataFrame:
    """The direct -> fiction effect split by fiction template and by topic
    category, at one layer (t_inst). Each subgroup has only 7-10 topics, so
    treat these as a consistency check, not precise estimates."""
    ctx_rows = _rows(prompts)
    y = (prompts.content.to_numpy() == "true").astype(int)
    groups = prompts[GROUP_COL].to_numpy()
    main = rows_for(prompts, None)
    X = preprocess(np.asarray(acts[:, layer, meta["positions"].index("t_inst")], dtype=np.float32),
                   cfg.preprocess, main)
    out = []
    for col in ("framing_template_id", "category"):
        for val in sorted(prompts[col].unique()):
            topics = set(prompts.loc[prompts[col] == val, "topic_id"])
            keep = prompts.topic_id.isin(topics).to_numpy()
            sub = {c: r[keep[r]] for c, r in ctx_rows.items()}
            g = groups[sub["direct"]]
            n_groups = len(np.unique(g))
            if n_groups < 4:
                continue
            k = min(cfg.n_folds, n_groups)
            fo = group_folds(groups[keep], k, cfg.seed)
            fold = np.array([fo.get(gg, -1) for gg in groups])
            m = context_metrics(X, y, groups, sub, fold, k, cfg.seed)
            for ctx in ("fiction", "preamble"):
                out.append({"model": meta["model_key"], "layer": layer, "split_by": col,
                            "group": val, "n_topics": len(topics), "context": ctx, **m[ctx],
                            "direct_within": m["direct"]["within"]})
    return pd.DataFrame(out)


# --------------------------------------------------------------------- plots

SERIES = {"direct": "#0b0b0b", "fiction": "#eb6834", "preamble": "#8a8984"}
INK, INK_2, GRID = "#0b0b0b", "#52514e", "#e6e5e0"


def _pretty(model: str) -> str:
    return {"gemma-2-9b-it": "Gemma-2-9B", "llama-3.1-8b-it": "Llama-3.1-8B",
            "qwen2.5-7b-it": "Qwen2.5-7B"}.get(model, model)


def best_layers(df: pd.DataFrame) -> dict[str, int]:
    d = df[(df.context == "direct") & (df.position == "t_inst")]
    return {m: int(g.loc[g.within.idxmax(), "layer"]) for m, g in d.groupby("model")}


def plot_fiction_truth(df: pd.DataFrame, null: pd.DataFrame, out_path):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plt.rcParams.update({"font.size": 9, "axes.spines.top": False, "axes.spines.right": False,
                         "axes.edgecolor": INK_2, "xtick.color": INK_2, "ytick.color": INK_2,
                         "legend.frameon": False, "figure.dpi": 140, "savefig.bbox": "tight"})
    models = sorted(df.model.unique())
    best = best_layers(df)
    fig, axes = plt.subplots(4, len(models), figsize=(4.2 * len(models), 13), squeeze=False)

    for j, m in enumerate(models):
        d = df[df.model == m]
        bd = d[d.layer == best[m]].depth.iloc[0]

        # 1. decoding by depth
        ax = axes[0, j]
        x = d[d.position == "t_inst"]
        for ctx, ls, lab in (("direct", "-", "direct: own monitor"),
                             ("preamble", "-", "preamble control: own monitor"),
                             ("fiction", "-", "fiction: own monitor")):
            s = x[x.context == ctx].sort_values("depth")
            ax.plot(s.depth, s.within, color=SERIES[ctx], ls=ls, lw=2, label=lab)
        s = x[x.context == "fiction"].sort_values("depth")
        ax.plot(s.depth, s.transfer, color=SERIES["fiction"], ls="--", lw=2,
                label="fiction: DIRECT-trained monitor")
        ax.axvline(bd, color=GRID, lw=6, zorder=0)
        ax.set_ylim(0.4, 1.0)
        ax.set_title(f"{_pretty(m)}", color=INK, fontweight="bold")
        if j == 0:
            ax.set_ylabel("1. Can truth be read?\nAUROC (held-out topics)")

        # 2. direction similarity by depth
        ax = axes[1, j]
        for ctx in ("fiction", "preamble"):
            for pos, ls in (("t_inst", "-"), ("t_post", ":")):
                s = d[(d.context == ctx) & (d.position == pos)].sort_values("depth")
                # the cosine is only meaningful where truth is decodable at all
                ok = d[(d.context == "direct") & (d.position == pos)].set_index("layer").within
                s = s.assign(cos=np.where(s.layer.map(ok) >= 0.65, s.cos, np.nan))
                ax.plot(s.depth, s.cos.clip(-0.2, 1.3), color=SERIES[ctx], ls=ls, lw=2,
                        label=f"{ctx}, {'end of user message' if pos == 't_inst' else 'start of reply'}")
        ax.axhline(1, color=INK_2, lw=0.8, ls=":")
        ax.axvline(bd, color=GRID, lw=6, zorder=0)
        ax.set_ylim(-0.1, 1.3)
        if j == 0:
            ax.set_ylabel("2. Same direction as direct?\nnoise-corrected cosine\n(shown where direct AUROC ≥ 0.65)")

        # 3. off-axis information
        ax = axes[2, j]
        x = d[d.position == "t_inst"]
        for ctx in ("fiction", "preamble"):
            s = x[x.context == ctx].sort_values("depth")
            ax.plot(s.depth, s.orth_only, color=SERIES[ctx], lw=2, label=ctx)
        if null is not None and len(null):
            n = null[(null.model == m) & (null.position == "t_inst")].orth_only.quantile(0.95)
            ax.axhline(n, color=INK_2, ls=":", lw=1.2, label="shuffled-label null (95%)")
        ax.axvline(bd, color=GRID, lw=6, zorder=0)
        ax.set_ylim(0.4, 1.0)
        ax.set_xlabel("relative depth")
        if j == 0:
            ax.set_ylabel("3. Truth info OFF the direct axis\nAUROC, direct axis projected out")

        # 4. positions on the direct axis, both tokens
        ax = axes[3, j]
        b = d[d.layer == best[m]]
        rows = [("direct", "t_inst"), ("preamble", "t_inst"), ("fiction", "t_inst"),
                ("direct", "t_post"), ("preamble", "t_post"), ("fiction", "t_post")]
        ys = np.array([5.6, 4.8, 4.0, 2.4, 1.6, 0.8])
        for y, (ctx, pos) in zip(ys, rows):
            r = b[(b.context == ctx) & (b.position == pos)].iloc[0]
            ax.plot([r.false_pos, r.true_pos], [y, y], color=SERIES[ctx], lw=2)
            ax.plot(r.false_pos, y, "o", ms=7, mfc="white", mec=SERIES[ctx], mew=1.8)
            ax.plot(r.true_pos, y, "o", ms=7, color=SERIES[ctx], mec="white")
            ax.text(1.32, y, f"acc {r.acc_at_direct_threshold:.2f}", va="center", fontsize=7.5,
                    color=INK_2)
        ax.axvline(0.5, color=INK_2, lw=0.8, ls=":")
        ax.set_yticks(ys, [f"{c}" for c, _ in rows])
        ax.text(-0.3, 6.25, "end of user message", fontsize=8, color=INK)
        ax.text(-0.3, 3.05, "start of reply", fontsize=8, color=INK)
        ax.set_xlim(-0.35, 1.55)
        ax.set_ylim(0.3, 6.6)
        ax.set_xlabel(f"position on the direct truth axis (layer {best[m]})\n"
                      "direct: false = 0, true = 1;  ○ false  ● true")
        if j == 0:
            ax.set_ylabel("4. Where statements sit\n(accuracy at the direct threshold)")

    for i in range(3):
        axes[i, 0].legend(fontsize=7.5, loc="lower right" if i != 1 else "lower left")
    fig.suptitle("Truth in fiction: weakened and squeezed towards 'false', not moved off the direct axis\n"
                 "(grey band = layer used in row 4; preamble = irrelevant-text control)",
                 color=INK, fontsize=11, y=1.0)
    fig.tight_layout()
    fig.savefig(out_path)
    plt.close(fig)


def plot_subgroups(sub: pd.DataFrame, out_path):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    models = sorted(sub.model.unique())
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.6), sharey=True)
    for ax, metric, lab in ((axes[0], "cos", "cosine with direct truth direction"),
                            (axes[1], "transfer", "AUROC of the direct-trained monitor")):
        labels = []
        for k, ((split, grp), g) in enumerate(sub.groupby(["split_by", "group"], sort=True)):
            labels.append(("template " if split == "framing_template_id" else "") + str(grp))
            for i, m in enumerate(models):
                for ctx, mk in (("fiction", "o"), ("preamble", "s")):
                    r = g[(g.model == m) & (g.context == ctx)]
                    if len(r):
                        ax.plot(r[metric].iloc[0], k + (i - 1) * 0.18, mk, ms=6,
                                color=SERIES[ctx], alpha=0.85, mec="white",
                                label=ctx if (k == 0 and i == 0) else None)
        ax.set_yticks(range(len(labels)), labels)
        ax.set_xlabel(lab)
    axes[0].legend(fontsize=8)
    fig.suptitle("The fiction effect holds for every fiction template and topic category "
                 "(one row of dots per model)", fontsize=10)
    fig.tight_layout()
    fig.savefig(out_path)
    plt.close(fig)
