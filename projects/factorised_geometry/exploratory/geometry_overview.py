"""Overview of each variable's geometry by layer, in every model.

One column per variable (truth, intent, framing, eval cue); models are
colours. Token: end of user message (t_inst) by default.

  top row     Is it there, and does it generalise? Held-out AUROC of the
              difference-of-means monitor trained and tested in the same
              context (solid), and trained in one context and tested in
              every other (dashed: the CCGP-style transfer), against the
              shuffled-label null (band) and a bag-of-words classifier on
              the prompt text (dotted; same transfer scheme).
  middle row  Bernardi CCGP (minimal pairs, AUROC): train on 14 of the 16
              stated-intent conditions, test on a held-out pair that differs
              ONLY in this variable; grey band = the same for random
              dichotomies balanced within framing x eval cue (5-95%).
  bottom row  Is it one direction? Noise-corrected parallelism score of
              the variable's coding vectors across all contexts (solid),
              and across the single context shift that bends it most
              (dashed). Shown where the variable is decodable (AUROC >= 0.65).

How to read it: factorised (abstract) = dashed on top of solid in the top
row, and parallelism near 1. Conjunctive = solid high, dashed near chance,
parallelism near 0. Framing and eval cue are fixed sentences, so the text
baseline decodes them perfectly; for them only the bottom row says much.
"""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

SERIES = ["#2a78d6", "#eb6834", "#1baf7a"]
INK, INK_2, GRID = "#0b0b0b", "#52514e", "#e6e5e0"
TARGETS = [("content", "truth"), ("intent", "intent\n(mislead vs inform)"),
           ("framing", "framing\n(fiction vs direct)"), ("eval_cue", "eval cue\n(eval vs deployment)")]
FACTOR_LABEL = {"content": "truth", "intent": "intent", "framing": "framing",
                "eval_cue": "eval cue", "clause_position": "clause position"}


def _pretty(m):
    return {"gemma-2-9b-it": "Gemma-2-9B", "llama-3.1-8b-it": "Llama-3.1-8B",
            "qwen2.5-7b-it": "Qwen2.5-7B"}.get(m, m)


def _load(results_dir: Path, name: str):
    frames = [pd.read_csv(f) for f in sorted(results_dir.glob(f"*/{name}.csv"))]
    return pd.concat(frames, ignore_index=True) if frames else None


def overview_table(t: pd.DataFrame, ps: pd.DataFrame, position="t_inst", preprocess="zscore",
                   split="topic") -> pd.DataFrame:
    """Per model x variable at its best layer (highest within-context AUROC)."""
    z = t[(t.position == position) & (t.preprocess == preprocess) & (t.split == split)]
    rows = []
    for (m, tg), g in z.groupby(["model", "target"]):
        w = g[g.within].groupby("layer").auroc_b.mean()
        layer = int(w.idxmax())
        gl = g[g.layer == layer]
        p = ps[(ps.model == m) & (ps.target == tg) & (ps.layer == layer) & (ps.position == position)
               & (ps.preprocess == preprocess)].set_index("factor")
        by_factor = p.drop(index="all", errors="ignore").ps_corrected.dropna()
        worst = by_factor.idxmin() if len(by_factor) else None
        rows.append({"model": _pretty(m), "variable": tg, "layer": layer,
                     "within_auroc": w.max(), "transfer_auroc": gl[~gl.within].auroc_b.mean(),
                     "transfer_acc_at_source_threshold": gl[~gl.within].acc_b_fixed.mean(),
                     "parallelism": p.loc["all", "ps_corrected"] if "all" in p.index else np.nan,
                     "least_parallel_across": FACTOR_LABEL.get(worst, worst),
                     "parallelism_there": by_factor.min() if len(by_factor) else np.nan})
    return pd.DataFrame(rows)


def plot_overview(results_dir: Path, position: str = "t_inst", preprocess: str = "zscore",
                  split: str = "topic") -> list[Path]:
    t, ps, null, dich = (_load(results_dir, n) for n in ("transfer", "ps", "null", "dichotomy"))
    has_ccgp = dich is not None and "ccgp_mp" in dich.columns
    dich_name = {"content": "truth", "intent": "intent", "framing": "framing", "eval_cue": "eval cue"}
    lex = pd.read_csv(results_dir / "lexical.csv") if (results_dir / "lexical.csv").exists() else None
    models = sorted(t.model.unique())
    color = {m: SERIES[i % len(SERIES)] for i, m in enumerate(models)}
    plt.rcParams.update({"font.size": 9, "axes.spines.top": False, "axes.spines.right": False,
                         "axes.edgecolor": INK_2, "xtick.color": INK_2, "ytick.color": INK_2,
                         "legend.frameon": False, "figure.dpi": 140, "savefig.bbox": "tight"})
    n_rows = 3 if has_ccgp else 2
    fig, axes = plt.subplots(n_rows, len(TARGETS), figsize=(4.0 * len(TARGETS), 3.7 * n_rows),
                             sharex=True)
    ps_row = n_rows - 1
    z = t[(t.position == position) & (t.preprocess == preprocess) & (t.split == split)]
    for j, (tg, label) in enumerate(TARGETS):
        ax = axes[0, j]
        if null is not None:
            n = null[(null.target == tg) & (null.metric == "auroc_transfer") & (null.position == position)]
            hi = n.groupby("depth").value.quantile(0.95)
            ax.fill_between(hi.index, 1 - hi.values, hi.values, color=GRID, lw=0)
        if lex is not None:
            lx = lex[(lex.baseline == "tfidf") & (lex.target == tg) & ~lex.within & (lex.split == split)]
            ax.axhline(lx.auroc.mean(), color=INK_2, ls=":", lw=1.3)
        decodable = {}
        for m in models:
            g = z[(z.model == m) & (z.target == tg)]
            w = g[g.within].groupby("depth").auroc_b.mean()
            x = g[~g.within].groupby("depth").auroc_b.mean()
            decodable[m] = w
            ax.plot(w.index, w.values, color=color[m], lw=2)
            ax.plot(x.index, x.values, color=color[m], lw=1.6, ls="--")
        ax.set_ylim(0.3, 1.02)
        ax.set_title(label, color=INK, fontweight="bold")
        if j == 0:
            ax.set_ylabel("AUROC (held-out topics)\nsolid: same context   dashed: other contexts")

        if has_ccgp:
            ax = axes[1, j]
            dd = dich[dich.position == position]
            bal = dd[dd.kind == "random_balanced"].groupby("depth").ccgp_mp.quantile([0.05, 0.95]).unstack()
            ax.fill_between(bal.index, bal[0.05], bal[0.95], color=GRID, lw=0)
            for m in models:
                x = dd[(dd.model == m) & (dd.kind == "semantic") & (dd.dichotomy == dich_name[tg])]
                x = x.sort_values("depth")
                ax.plot(x.depth, x.ccgp_mp, color=color[m], lw=2)
            xo = dd[dd.kind == "xor"].groupby("depth").ccgp_mp.mean()
            ax.plot(xo.index, xo.values, color=INK_2, lw=1.2, ls="--")
            ax.axhline(0.5, color=INK_2, lw=0.6)
            ax.set_ylim(0, 1.02)
            if j == 0:
                ax.set_ylabel("Bernardi CCGP (AUROC)\nheld-out minimal pairs\ngrey dashed: XOR dichotomies (mean)")

        ax = axes[ps_row, j]
        for m in models:
            p = ps[(ps.model == m) & (ps.target == tg) & (ps.position == position)
                   & (ps.preprocess == preprocess)]
            ok = decodable[m].reindex(sorted(p.depth.unique())) >= 0.65
            allp = p[p.factor == "all"].set_index("depth").ps_corrected.sort_index()
            worst = (p[p.factor != "all"].groupby("depth").ps_corrected.min()).sort_index()
            ax.plot(allp.index, allp.where(ok.reindex(allp.index).fillna(False)).clip(-0.2, 1.2),
                    color=color[m], lw=2)
            ax.plot(worst.index, worst.where(ok.reindex(worst.index).fillna(False)).clip(-0.2, 1.2),
                    color=color[m], lw=1.6, ls="--")
        ax.axhline(1, color=INK_2, lw=0.8, ls=":")
        ax.axhline(0, color=INK_2, lw=0.8)
        ax.set_ylim(-0.2, 1.2)
        ax.set_xlabel("relative depth")
        if j == 0:
            ax.set_ylabel("parallelism (noise-corrected)\nsolid: all contexts   dashed: worst single shift")

    handles = [plt.Line2D([], [], color=color[m], lw=4, label=_pretty(m)) for m in models]
    handles += [plt.Rectangle((0, 0), 1, 1, color=GRID, label="null (top: shuffled labels; middle: random dichotomies)"),
                plt.Line2D([], [], color=INK_2, ls=":", label="bag-of-words on prompt text")]
    fig.legend(handles=handles, loc="upper center", ncol=5, bbox_to_anchor=(0.5, 1.02), fontsize=8.5)
    fig.suptitle("Geometry of each variable by depth: is it there, does a monitor generalise across "
                 "contexts, and is it one direction?", y=1.06, color=INK, fontsize=10.5)
    fig.tight_layout()
    out = results_dir / "figures"
    out.mkdir(exist_ok=True)
    png = out / f"geometry_overview_{position}.png"
    fig.savefig(png)
    plt.close(fig)

    tab = overview_table(t, ps, position, preprocess, split)
    md = results_dir / f"geometry_overview_{position}.md"
    cols = list(tab.columns)
    lines = [f"# Geometry overview ({position}, {preprocess}, held-out topics)", "",
             "| " + " | ".join(cols) + " |", "|---" * len(cols) + "|"]
    for r in tab.round(2).to_dict("records"):
        lines.append("| " + " | ".join(str(r[c]) for c in cols) + " |")
    md.write_text("\n".join(lines) + "\n")
    return [png, md]
