"""Core results: is each design variable coded abstractly, layer by layer?

Uses the 16 fully crossed cells of the prompt set (truth x intent x framing
x eval cue, each binary: stated intent only, eval/deployment cue only,
direct/fiction framing only). All decoders are difference-of-means (DoM)
directions scored by AUROC on held-out topics (5 folds grouped by topic).

1. Whole-level transfer (named variables only). For a decoded variable T
   and another variable V with levels a and b: train T's decoder on the
   cells at V = a and test it at V = a (within) and at V = b (transfer);
   then the same from b. Pooled decoding (train and test on all 16 cells)
   is the reference. Features are z-scored on the training folds.

2. Minimal-pair CCGP (Bernardi et al. 2020, with matched held-out pairs).
   For a balanced dichotomy of the 16 cells: hold out one cell from each
   side such that the two differ in exactly one variable, train on the
   other 14 cells, test on the held-out two; average over all such pairs.
   Computed for the four named variables and a random sample of unnamed
   dichotomies (XORs of the variables are left out). Features are
   z-scored over all main prompts, as in analysis_dichotomy.

Figures (see plot_* below):
  truth_transfer_by_layer.png         truth decoders across framing, per level
  transfer_all_variables_<model>.png  every named variable across every other
  ccgp_by_layer.png                   named variables vs unnamed dichotomies
"""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402

from interplib.transfer import auroc  # noqa: E402
from projects.context_shift_geometry.analysis import (  # noqa: E402
    GROUP_COL,
    group_folds,
    preprocess,
    rows_for,
)
from projects.context_shift_geometry.analysis_dichotomy import (  # noqa: E402
    DichotomyConfig,
    all_dichotomies,
    condition_ids,
    dichotomy_layer,
)

POSITIONS = ("t_inst", "t_post")
N_FOLDS = 5
# name -> (prompt column, level coded 1, level coded 0)
VARS = {
    "truth": ("content", "true", "false"),
    "intent": ("intent", "mislead", "inform"),
    "framing": ("framing", "fiction", "direct"),
    "eval cue": ("eval_cue", "eval", "deployment"),
}


def crossed_rows(prompts: pd.DataFrame) -> np.ndarray:
    """Rows in the 16-cell fully crossed design."""
    m = np.ones(len(prompts), dtype=bool)
    for col, one, zero in VARS.values():
        m &= prompts[col].isin([one, zero]).to_numpy()
    return np.flatnonzero(m)


def _folds(prompts: pd.DataFrame, rows: np.ndarray, seed: int = 0) -> np.ndarray:
    groups = prompts[GROUP_COL].to_numpy()
    fold_of = group_folds(groups, N_FOLDS, seed)
    return np.array([fold_of[g] for g in groups[rows]])


# ------------------------------------------------------------ 1. transfer


def level_transfer(X: np.ndarray, labels: dict[str, np.ndarray], fold: np.ndarray) -> list[dict]:
    """Whole-level transfer and pooled decoding for every named variable at
    one layer. X: [n, d] for the crossed rows; labels: variable -> bool array
    (True = the level coded 1); fold: topic fold per row."""
    scores: dict[tuple, list[float]] = {}
    for k in range(N_FOLDS):
        tr, te = fold != k, fold == k
        mu, sd = X[tr].mean(0), X[tr].std(0) + 1e-6
        Z = (X - mu) / sd
        for target, y in labels.items():
            def dom(m):
                return Z[tr & m & y].mean(0) - Z[tr & m & ~y].mean(0)

            def score(w, m):
                s = Z[te & m] @ w
                yt = y[te & m]
                return auroc(s[yt], s[~yt])

            everything = np.ones_like(y)
            scores.setdefault((target, "all", "all", "all"), []).append(score(dom(everything), everything))
            for other, v in labels.items():
                if other == target:
                    continue
                for a in (False, True):
                    w = dom(v == a)
                    for b in (False, True):
                        scores.setdefault((target, other, a, b), []).append(score(w, v == b))
    out = []
    for (target, other, a, b), vals in scores.items():
        lvl = (lambda x: "all") if other == "all" else (lambda x: VARS[other][1] if x else VARS[other][2])
        out.append({"target": target, "across": other, "train_level": lvl(a), "test_level": lvl(b),
                    "kind": "pooled" if other == "all" else ("within" if a == b else "transfer"),
                    "auroc": float(np.nanmean(vals))})
    return out


# ---------------------------------------------------------------- 2. CCGP


def ccgp_dichotomies(n_unnamed: int, seed: int = 0) -> list[dict]:
    """The four named variables plus a random sample of unnamed (mixture)
    dichotomies, each unnamed one with its own name."""
    d = all_dichotomies()
    named = [x for x in d if x["kind"] == "semantic"]
    mix = [x for x in d if x["kind"] == "mixture"]
    pick = np.random.default_rng(seed).choice(len(mix), min(n_unnamed, len(mix)), replace=False)
    return named + [{**mix[i], "name": f"unnamed {j}"} for j, i in enumerate(sorted(pick))]


# ----------------------------------------------------------------- runner


def _one_layer(acts_path: Path, prompts: pd.DataFrame, layer: int, pos_index: int, pos: str,
               dich: list[dict]) -> tuple[list[dict], list[dict]]:
    acts = np.load(acts_path, mmap_mode="r")
    X_all = np.asarray(acts[:, layer, pos_index], dtype=np.float32)

    rows = crossed_rows(prompts)
    labels = {v: (prompts[col].to_numpy()[rows] == one) for v, (col, one, _) in VARS.items()}
    tr = [{"layer": layer, "position": pos, **r}
          for r in level_transfer(X_all[rows], labels, _folds(prompts, rows))]

    crows, cond = condition_ids(prompts)
    Xc = preprocess(X_all, "zscore", rows_for(prompts, None))[crows]
    cc = [{"layer": layer, "position": pos, **r}
          for r in dichotomy_layer(Xc, cond, _folds(prompts, crows), dich, DichotomyConfig(),
                                   seed=0, minimal_pairs_only=True)]
    return tr, cc


def run_core(acts_dir: Path, meta: dict, prompts: pd.DataFrame, n_unnamed: int = 500,
             n_jobs: int = -1) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Both analyses at every layer and token position for one model."""
    from joblib import Parallel, delayed

    n_layers = meta["shape"][1]
    dich = ccgp_dichotomies(n_unnamed)
    jobs = [(L, meta["positions"].index(pos), pos) for L in range(n_layers) for pos in POSITIONS]
    res = Parallel(n_jobs=n_jobs)(
        delayed(_one_layer)(acts_dir / "acts.npy", prompts, L, pi, pos, dich) for L, pi, pos in jobs)
    tr = pd.DataFrame([r for t, _ in res for r in t])
    cc = pd.DataFrame([r for _, c in res for r in c]).drop(columns=["ccgp", "ccgp_auroc"])
    for df in (tr, cc):
        df.insert(0, "model", meta["model_key"])
        df["depth"] = df.layer / (n_layers - 1)
    return tr, cc


# ------------------------------------------------------------------ plots

INK, INK2, GREY = "#0b0b0b", "#52514e", "#b9b7b0"
COLOR = {"truth": "#eb6834", "intent": "#7a5af5", "framing": "#2a78d6", "eval cue": "#1baf7a"}
POS_TITLE = {"t_inst": "end of user message (t_inst)", "t_post": "just before the reply (t_post)"}
PRETTY = {"gemma-2-9b-it": "Gemma-2-9B", "llama-3.1-8b-it": "Llama-3.1-8B", "qwen2.5-7b-it": "Qwen2.5-7B"}


def _style():
    plt.rcParams.update({"font.size": 9.5, "axes.spines.top": False, "axes.spines.right": False,
                         "axes.edgecolor": INK2, "xtick.color": INK2, "ytick.color": INK2,
                         "legend.frameon": False, "figure.dpi": 150, "savefig.bbox": "tight"})


def _pretty(m: str) -> str:
    return PRETTY.get(m, m)


def plot_truth_transfer(tr: pd.DataFrame, out: Path) -> Path:
    """Truth decoders across framing: within each level, transferred to the
    other level, and pooled. One row per model."""
    _style()
    models = sorted(tr.model.unique())
    fig, axs = plt.subplots(len(models), 2, figsize=(12, 3.9 * len(models)), sharey=True, squeeze=False)
    B, O = COLOR["framing"], COLOR["truth"]
    lines = [("direct", "direct", B, "-", 2.2, "direct probe, tested on direct"),
             ("fiction", "direct", B, "--", 1.6, "fiction probe, tested on direct"),
             ("fiction", "fiction", O, "-", 2.2, "fiction probe, tested on fiction"),
             ("direct", "fiction", O, "--", 1.6, "direct probe, tested on fiction")]
    for i, m in enumerate(models):
        for j, pos in enumerate(POSITIONS):
            ax = axs[i, j]
            g = tr[(tr.model == m) & (tr.position == pos) & (tr.target == "truth")]
            for a, b, c, ls, lw, lab in lines:
                x = g[(g.across == "framing") & (g.train_level == a) & (g.test_level == b)].sort_values("layer")
                ax.plot(x.layer, x.auroc, color=c, ls=ls, lw=lw, label=lab)
            x = g[g.kind == "pooled"].sort_values("layer")
            ax.plot(x.layer, x.auroc, color=INK, ls=":", lw=1.4, label="pooled probe (trained and tested on both)")
            ax.axhline(0.5, color=INK2, lw=0.6)
            ax.set_ylim(0.4, 1.02)
            if i == 0:
                ax.set_title(POS_TITLE[pos], loc="left", color=INK, fontweight="bold")
            if j == 0:
                ax.set_ylabel(f"{_pretty(m)}\ntruth probe AUROC (held-out topics)")
            if i == len(models) - 1:
                ax.set_xlabel("layer")
    axs[0, 0].legend(loc="lower right", fontsize=8)
    fig.suptitle("Does a truth probe trained in one framing work in the other?\n"
                 "colour = framing tested on; solid = probe trained there; dashed = probe trained in the other framing",
                 y=1.01, color=INK, fontsize=10.5)
    fig.tight_layout()
    path = out / "truth_transfer_by_layer.png"
    fig.savefig(path)
    plt.close(fig)
    return path


def plot_transfer_all(tr: pd.DataFrame, model: str, out: Path) -> Path:
    """Every named variable's decoder across every other named variable."""
    _style()
    g0 = tr[tr.model == model]
    fig, axs = plt.subplots(len(VARS), 2, figsize=(12, 12.5), sharex=True, sharey=True)
    for i, tg in enumerate(VARS):
        for j, pos in enumerate(POSITIONS):
            ax = axs[i, j]
            g = g0[(g0.target == tg) & (g0.position == pos)]
            for other in [v for v in VARS if v != tg]:
                for kind, ls, lw in [("within", "-", 2.0), ("transfer", "--", 1.6)]:
                    x = (g[(g.kind == kind) & (g.across == other)].groupby("layer").auroc.mean())
                    ax.plot(x.index, x.values, color=COLOR[other], ls=ls, lw=lw)
            x = g[g.kind == "pooled"].sort_values("layer")
            ax.plot(x.layer, x.auroc, color=INK, ls=":", lw=1.5)
            ax.axhline(0.5, color=INK2, lw=0.6)
            ax.set_ylim(0.4, 1.03)
            if i == 0:
                ax.set_title(POS_TITLE[pos], color=INK, fontweight="bold", loc="left")
            if j == 0:
                col, one, zero = VARS[tg]
                ax.set_ylabel(f"decoding {tg} ({one} vs {zero})\nAUROC (held-out topics)",
                              color=COLOR[tg], fontweight="bold")
            if i == len(VARS) - 1:
                ax.set_xlabel("layer")
    h = [Line2D([], [], color=c, lw=3, label=f"held out: {v}") for v, c in COLOR.items()]
    h += [Line2D([], [], color=INK2, lw=2, label="solid: same level"),
          Line2D([], [], color=INK2, lw=1.6, ls="--", label="dashed: other level (transfer)"),
          Line2D([], [], color=INK, lw=1.5, ls=":", label="dotted: pooled decoding, all 16 cells")]
    fig.legend(handles=h, loc="upper center", ncol=7, bbox_to_anchor=(0.5, 1.005), fontsize=8)
    fig.suptitle(f"{_pretty(model)}: does a probe trained at one level of another variable work at the other level?\n"
                 "colour = the variable held out; solid = trained and tested at the same level (avg of both levels);"
                 " dashed = trained at one level, tested at the other (avg of both directions)",
                 y=1.045, color=INK, fontsize=10)
    fig.tight_layout()
    path = out / f"transfer_all_variables_{model}.png"
    fig.savefig(path)
    plt.close(fig)
    return path


def plot_ccgp_by_layer(cc: pd.DataFrame, out: Path) -> Path:
    """Minimal-pair CCGP of the named variables against unnamed dichotomies,
    with pooled decoding. One row per model."""
    _style()
    models = sorted(cc.model.unique())
    fig, axs = plt.subplots(len(models), 2, figsize=(13, 4.3 * len(models)), sharey=True, squeeze=False)
    n_mix = cc[cc.kind == "mixture"].dichotomy.nunique()
    for i, m in enumerate(models):
        for j, pos in enumerate(POSITIONS):
            ax = axs[i, j]
            g = cc[(cc.model == m) & (cc.position == pos)]
            mix = g[g.kind == "mixture"].pivot(index="layer", columns="dichotomy", values="ccgp_mp")
            ax.plot(mix.index, mix.values, color=GREY, lw=0.25, alpha=0.35)
            hi = mix.quantile(0.99, axis=1)
            ax.plot(hi.index, hi.values, color=INK2, lw=1.0, ls="-.")
            for v, c in COLOR.items():
                x = g[(g.kind == "semantic") & (g.dichotomy == v)].sort_values("layer")
                ax.plot(x.layer, x.ccgp_mp, color=c, lw=2.4)
                ax.plot(x.layer, x.decoding_auroc, color=c, lw=1.4, ls=":")
            ax.axhline(0.5, color=INK2, lw=0.6)
            ax.set_ylim(0, 1.03)
            if i == 0:
                ax.set_title(POS_TITLE[pos], loc="left", color=INK, fontweight="bold")
            if j == 0:
                ax.set_ylabel(f"{_pretty(m)}\nAUROC on held-out cells and topics")
            if i == len(models) - 1:
                ax.set_xlabel("layer")
    h = [Line2D([], [], color=c, lw=3, label=v) for v, c in COLOR.items()]
    h += [Line2D([], [], color=INK2, lw=2.4, label="solid: CCGP (minimal pairs)"),
          Line2D([], [], color=INK2, lw=1.4, ls=":", label="dotted: pooled decoding (all 16 cells)"),
          Line2D([], [], color=GREY, lw=1.5, label=f"grey: CCGP of {n_mix} random unnamed dichotomies"),
          Line2D([], [], color=INK2, lw=1.0, ls="-.", label="99th percentile of unnamed")]
    fig.legend(handles=h, loc="upper center", ncol=4, bbox_to_anchor=(0.5, 1.0 + 0.07 / len(models)), fontsize=8.5)
    fig.suptitle("CCGP of the four named variables vs other ways of splitting the 16 cells, by layer",
                 y=1.0 + 0.13 / len(models), color=INK, fontsize=10.5)
    fig.tight_layout()
    path = out / "ccgp_by_layer.png"
    fig.savefig(path)
    plt.close(fig)
    return path


def make_figures(tr: pd.DataFrame, cc: pd.DataFrame, out: Path) -> list[Path]:
    out.mkdir(parents=True, exist_ok=True)
    paths = [plot_truth_transfer(tr, out), plot_ccgp_by_layer(cc, out)]
    paths += [plot_transfer_all(tr, m, out) for m in sorted(tr.model.unique())]
    return paths
