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

Figures (see plot_* below; each saved as .png at 300 dpi, .pdf and .svg):
  truth_transfer_by_layer             truth decoders across framing, per level
  transfer_all_variables_<model>      every named variable across every other
  ccgp_by_layer                       named variables vs unnamed dichotomies
  transfer_cost_by_layer              within minus transfer AUROC, truth and intent
"""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402

from interplib.transfer import DomMonitor, auroc  # noqa: E402
from interplib.transfer import corrected_cosine  # noqa: E402
from projects.factorised_geometry.analysis import (  # noqa: E402
    GROUP_COL,
    AnalysisConfig,
    lexical_baselines,
    fold_per_row,
    preprocess,
    rows_for,
)
from projects.factorised_geometry.analysis_dichotomy import (  # noqa: E402
    DichotomyConfig,
    all_dichotomies,
    condition_ids,
    dichotomy_layer,
)
from projects.factorised_geometry.figstyle import (  # noqa: E402
    FIG_WIDTH,
    INK,
    INK_SOFT,
    NULL_COLOR,
    POSITION_NAMES as POSITIONS_PLAIN,
    PCTL_COLOR,
    TRUTH_LIGHT,
    VAR_COLOR,
    apply_style,
    chance_line,
    ordered_models,
    position_title,
    pretty_model_name,
    save,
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
    return fold_per_row(prompts[GROUP_COL].to_numpy(), N_FOLDS, seed, rows)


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
                return DomMonitor.fit(Z[tr & m], y[tr & m]).v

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
# Style, colours and names: figstyle.py. Multi-model figures put models in
# rows (Qwen, Llama, Gemma) and use relative depth (layer / last layer) on
# the x-axis so the models line up; the one-model figure uses raw layers.

POOLED = dict(color=INK, ls=(0, (1, 1.5)), lw=1.3)


def _n_layers(df: pd.DataFrame, model: str) -> int:
    return int(df[df.model == model].layer.max()) + 1


def _row_label(ax, model, n_layers, shift=0):
    _side_label(ax, pretty_model_name(model), f"{n_layers} layers", INK, shift)


def _side_label(ax, main, sub, color, shift=0):
    """Row label to the left of the y-axis label: main text plus a small grey note."""
    ax.annotate(main, xy=(0, 0.5), xycoords="axes fraction", xytext=(-62 - shift, 0),
                textcoords="offset points", rotation=90, ha="center", va="center",
                fontsize=10, color=color)
    ax.annotate(sub, xy=(0, 0.5), xycoords="axes fraction", xytext=(-50 - shift, 0),
                textcoords="offset points", rotation=90, ha="center", va="center",
                fontsize=7.5, color=INK_SOFT)


def _depth_axis(ax, bottom: bool) -> None:
    ax.set_xlim(0, 1)
    ax.set_xticks([0, 0.25, 0.5, 0.75, 1])
    ax.set_xticklabels(["0", "0.25", "0.5", "0.75", "1"])
    if bottom:
        ax.set_xlabel("Layer (relative depth)")


def plot_truth_transfer(tr: pd.DataFrame, out: Path) -> Path:
    """Truth decoders across framing: within each framing, transferred to
    the other, and pooled. Models in rows, token positions in columns."""
    apply_style()
    models = ordered_models(tr.model.unique())
    fig, axs = plt.subplots(len(models), 2, figsize=(FIG_WIDTH, 2.25 * len(models) + 0.9),
                            sharex=True, sharey=True, squeeze=False, layout="constrained")
    lines = [("direct", "direct", VAR_COLOR["truth"], "-", "Trained and tested on direct"),
             ("fiction", "direct", VAR_COLOR["truth"], "--", "Trained on fiction, tested on direct"),
             ("fiction", "fiction", TRUTH_LIGHT, "-", "Trained and tested on fiction"),
             ("direct", "fiction", TRUTH_LIGHT, "--", "Trained on direct, tested on fiction")]
    for i, m in enumerate(models):
        nl = _n_layers(tr, m)
        for j, pos in enumerate(POSITIONS):
            ax = axs[i, j]
            g = tr[(tr.model == m) & (tr.position == pos) & (tr.target == "truth")]
            x = g[g.kind == "pooled"].sort_values("layer")
            ax.plot(x.depth, x.auroc, **POOLED, zorder=2)
            for a, b, c, ls, _ in lines:
                x = g[(g.across == "framing") & (g.train_level == a) & (g.test_level == b)].sort_values("layer")
                ax.plot(x.depth, x.auroc, color=c, ls=ls, lw=1.6, zorder=3)
            chance_line(ax)
            ax.set_ylim(0.4, 1.02)
            ax.set_yticks([0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0])
            _depth_axis(ax, i == len(models) - 1)
            if i == 0:
                position_title(ax, pos)
            if j == 0:
                ax.set_ylabel("Truth probe AUROC\n(held-out topics)")
                _row_label(ax, m, nl, shift=13)
    h = [Line2D([], [], color=c, ls=ls, lw=1.6, label=lab) for *_, c, ls, lab in lines]
    # legend fills column by column: tested on direct (+ pooled) | tested on fiction
    h.insert(2, Line2D([], [], label="Pooled (trained and tested on both)", **POOLED))
    fig.legend(handles=h, loc="outside upper center", ncol=2, handlelength=2.6, columnspacing=1.6)
    return save(fig, out / "truth_transfer_by_layer.png")


def plot_transfer_all(tr: pd.DataFrame, model: str, out: Path) -> Path:
    """One model: every named variable's decoder (rows) across each other
    named variable, within (same level, averaged over both levels) and
    transferred (other level, averaged over both directions), plus pooled."""
    apply_style()
    g0 = tr[tr.model == model]
    nl = _n_layers(tr, model)
    fig, axs = plt.subplots(len(VARS), 2, figsize=(FIG_WIDTH, 9.0), sharex=True, sharey=True,
                            layout="constrained")
    for i, tg in enumerate(VARS):
        for j, pos in enumerate(POSITIONS):
            ax = axs[i, j]
            g = g0[(g0.target == tg) & (g0.position == pos)]
            x = g[g.kind == "pooled"].sort_values("layer")
            ax.plot(x.layer, x.auroc, **POOLED, zorder=2)
            for other in [v for v in VARS if v != tg]:
                for kind, ls in [("within", "-"), ("transfer", "--")]:
                    x = g[(g.kind == kind) & (g.across == other)].groupby("layer").auroc.mean()
                    ax.plot(x.index, x.values, color=VAR_COLOR[other], ls=ls, lw=1.5, zorder=3)
            chance_line(ax)
            ax.set_ylim(0.4, 1.02)
            ax.set_yticks([0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0])
            ax.set_xlim(0, nl - 1)
            if i == 0:
                position_title(ax, pos)
            if j == 0:
                _, one, zero = VARS[tg]
                ax.set_ylabel(f"{tg.capitalize()} probe AUROC\n(held-out topics)")
                _side_label(ax, f"Decoding {tg}", f"{one} vs {zero}", VAR_COLOR[tg], shift=13)
            if i == len(VARS) - 1:
                ax.set_xlabel("Layer")
    h = [Line2D([], [], color=c, lw=2.2, label=f"Across {v}") for v, c in VAR_COLOR.items()]
    h += [Line2D([], [], color=INK_SOFT, lw=1.5, label="Same level (within)"),
          Line2D([], [], color=INK_SOFT, lw=1.5, ls="--", label="Other level (transfer)"),
          Line2D([], [], label="Pooled, all 16 conditions", **POOLED)]
    fig.legend(handles=h, loc="outside lower center", ncol=4, handlelength=2.4, columnspacing=1.4)
    fig.suptitle(f"{pretty_model_name(model)}  ·  {nl} layers", fontsize=11, color=INK)
    return save(fig, out / f"transfer_all_variables_{model}.png")


def plot_ccgp_by_layer(cc: pd.DataFrame, out: Path) -> Path:
    """Minimal-pair CCGP of the four named variables against the unnamed
    dichotomies (and their 99th percentile), with pooled decoding. Models in
    rows, token positions in columns."""
    apply_style()
    models = ordered_models(cc.model.unique())
    fig, axs = plt.subplots(len(models), 2, figsize=(FIG_WIDTH, 2.55 * len(models) + 0.9),
                            sharex=True, sharey=True, squeeze=False, layout="constrained")
    n_mix = cc[cc.kind == "mixture"].dichotomy.nunique()
    for i, m in enumerate(models):
        nl = _n_layers(cc, m)
        for j, pos in enumerate(POSITIONS):
            ax = axs[i, j]
            g = cc[(cc.model == m) & (cc.position == pos)]
            mix = g[g.kind == "mixture"].pivot(index="depth", columns="dichotomy", values="ccgp_mp")
            ax.plot(mix.index, mix.values, color=NULL_COLOR, lw=0.3, alpha=0.3, zorder=1)
            hi = mix.quantile(0.99, axis=1)
            ax.plot(hi.index, hi.values, color=PCTL_COLOR, lw=1.1, ls="--", zorder=2)
            for v, c in VAR_COLOR.items():
                x = g[(g.kind == "semantic") & (g.dichotomy == v)].sort_values("layer")
                ax.plot(x.depth, x.decoding_auroc, color=c, lw=1.0, ls=(0, (1, 1.5)), zorder=3)
                ax.plot(x.depth, x.ccgp_mp, color=c, lw=1.7, zorder=4)
            chance_line(ax)
            ax.set_ylim(0, 1.02)
            ax.set_yticks([0, 0.2, 0.4, 0.6, 0.8, 1.0])
            _depth_axis(ax, i == len(models) - 1)
            if i == 0:
                position_title(ax, pos)
            if j == 0:
                ax.set_ylabel("Minimal-pair CCGP (AUROC)\ndotted: pooled decoding")
                _row_label(ax, m, nl, shift=13)
    h = [Line2D([], [], color=c, lw=2.2, label=v.capitalize()) for v, c in VAR_COLOR.items()]
    h += [Line2D([], [], color=INK_SOFT, lw=1.7, label="CCGP (minimal pairs)"),
          Line2D([], [], color=INK_SOFT, lw=1.0, ls=(0, (1, 1.5)), label="Pooled decoding"),
          Line2D([], [], color=NULL_COLOR, lw=1.2, label=f"{n_mix} unnamed dichotomies"),
          Line2D([], [], color=PCTL_COLOR, lw=1.1, ls="--", label="99th percentile of unnamed")]
    fig.legend(handles=h, loc="outside upper center", ncol=4, handlelength=2.2, columnspacing=1.3)
    return save(fig, out / "ccgp_by_layer.png")


def transfer_cost(tr: pd.DataFrame, position: str = "t_inst") -> pd.DataFrame:
    """Transfer cost by layer: mean within-level AUROC minus mean transfer
    AUROC (each averaged over both train levels), for every decoded named
    variable and every other named variable it is transferred across.
    Columns: model, layer, depth, target, across, within, transfer, cost."""
    g = tr[(tr.position == position) & tr.kind.isin(["within", "transfer"])
           & tr.target.isin(list(VARS)) & tr.across.isin(list(VARS))]
    m = (g.groupby(["model", "layer", "depth", "target", "across", "kind"]).auroc.mean()
         .unstack("kind").reset_index())
    m["cost"] = m["within"] - m["transfer"]
    return m.rename_axis(columns=None)


def transfer_cost_summary(tr: pd.DataFrame, position: str = "t_inst") -> pd.DataFrame:
    """Mean transfer cost over the second half of the layers (depth >= 0.5)
    and over the last third (depth >= 2/3), per model, decoded variable and
    other variable."""
    c = transfer_cost(tr, position)
    keys = ["model", "target", "across"]
    half = c[c.depth >= 0.5].groupby(keys).cost.mean().rename("cost_last_half")
    third = c[c.depth >= 2 / 3].groupby(keys).cost.mean().rename("cost_last_third")
    out = pd.concat([half, third], axis=1).reset_index()
    order = {m: i for i, m in enumerate(ordered_models(out.model.unique()))}
    vorder = {v: i for i, v in enumerate(VARS)}
    return (out.sort_values(["model", "target", "across"],
                            key=lambda s: s.map(order) if s.name == "model" else s.map(vorder))
            .reset_index(drop=True))


def plot_transfer_cost(tr: pd.DataFrame, out: Path, targets=("truth", "intent"),
                       position: str = "t_inst") -> Path:
    """AUROC lost when a probe is moved to the other level of another
    variable (within minus transfer), by relative depth. Decoded variable
    in rows, models in columns, one line per other variable."""
    apply_style()
    c = transfer_cost(tr, position)
    models = ordered_models(c.model.unique())
    fig, axs = plt.subplots(len(targets), len(models), figsize=(FIG_WIDTH, 2.3 * len(targets) + 1.2),
                            sharex=True, sharey=True, squeeze=False, layout="constrained")
    for i, tg in enumerate(targets):
        for j, m in enumerate(models):
            ax = axs[i, j]
            ax.axhline(0, color=INK_SOFT, lw=0.8, zorder=1)
            g = c[(c.model == m) & (c.target == tg)]
            for other in [v for v in VARS if v != tg]:
                x = g[g.across == other].sort_values("depth")
                ax.plot(x.depth, x.cost, color=VAR_COLOR[other], lw=1.6, zorder=3)
            _depth_axis(ax, i == len(targets) - 1)
            if i == 0:
                ax.set_title(pretty_model_name(m), loc="left", color=INK, fontsize=10)
            if j == 0:
                _, one, zero = VARS[tg]
                ax.set_ylabel(f"{tg.capitalize()} probe: AUROC lost\n(within − transfer)")
                ax.text(0.03, 0.97, f"Decoding {tg}", transform=ax.transAxes, ha="left",
                        va="top", fontsize=10, color=VAR_COLOR[tg])
                ax.text(0.03, 0.86, f"{one} vs {zero}", transform=ax.transAxes, ha="left",
                        va="top", fontsize=7.5, color=INK_SOFT)
    lo = min(-0.05, float(np.floor(c[c.target.isin(targets)].cost.min() * 20) / 20))
    hi = max(0.05, float(np.ceil(c[c.target.isin(targets)].cost.max() * 20) / 20))
    axs[0, 0].set_ylim(lo, hi)
    h = [Line2D([], [], color=VAR_COLOR[v], lw=2.2, label=f"Across {v}") for v in VARS]
    fig.legend(handles=h, loc="outside lower center", ncol=4, handlelength=2.2, columnspacing=1.4)
    name, _ = POSITIONS_PLAIN.get(position, (position, ""))
    fig.suptitle(f"Only fiction costs a probe anything  ·  {name.lower()}", fontsize=11, color=INK)
    return save(fig, out / "transfer_cost_by_layer.png")


def make_figures(tr: pd.DataFrame, cc: pd.DataFrame, out: Path) -> list[Path]:
    out.mkdir(parents=True, exist_ok=True)
    paths = [plot_truth_transfer(tr, out), plot_ccgp_by_layer(cc, out), plot_transfer_cost(tr, out)]
    paths += [plot_transfer_all(tr, m, out) for m in ordered_models(tr.model.unique())]
    return paths


# ------------------------------------------- noise-corrected cosine figure
# The write-up's figure uses run_core_cosines (core prompts only, below).
# truth_cosines instead reads the exploratory analysis output (results/<config>/<model>/transfer.csv,
# written by exploratory/scripts/04_analyse.py), which holds the
# noise-corrected cosine (interplib.transfer.corrected_cosine) between the
# truth directions learned at two levels of each other variable.

COSINE_PAIRS = {             # label -> (nuisance column, level a, level b)
    "framing": ("framing", "direct", "fiction"),
    "intent": ("intent", "inform", "mislead"),
    "eval cue": ("eval_cue", "eval", "deployment"),
    "preamble": ("framing", "direct", "nonsense"),
}
COSINE_MIN_AUROC = 0.65      # plot a layer only if truth is decodable within both levels


def truth_cosines(tr: pd.DataFrame, position: str = "t_inst", preprocess: str = "zscore") -> pd.DataFrame:
    """Noise-corrected cosine between the truth directions at the two levels
    of each pair in COSINE_PAIRS, by layer. `tr` is the concatenated
    exploratory transfer.csv. `cos` is NaN where within-level truth AUROC at
    either level is below COSINE_MIN_AUROC. Columns: model, layer, depth,
    pair, cos, cos_all (unmasked), min_within."""
    g = tr[(tr.target == "content") & (tr.position == position) & (tr.split == "topic")
           & (tr.preprocess == preprocess)]
    out = []
    for name, (nuis, a, b) in COSINE_PAIRS.items():
        h = g[g.nuisance == nuis]
        c = h[(h.source == a) & (h.target_level == b)].set_index(["model", "layer"])
        wa = h[(h.source == a) & (h.target_level == a)].set_index(["model", "layer"]).auroc_a
        wb = h[(h.source == b) & (h.target_level == b)].set_index(["model", "layer"]).auroc_a
        mw = np.minimum(wa, wb).reindex(c.index)
        out.append(pd.DataFrame({"depth": c.depth, "pair": name, "cos_all": c.cos_corrected,
                                 "min_within": mw,
                                 "cos": c.cos_corrected.where(mw >= COSINE_MIN_AUROC)}).reset_index())
    return pd.concat(out, ignore_index=True)


CORE_COSINE_CSV = "truth_cosine_core.csv"   # per model, under results/<config>/core_results/<model>/


def _core_and_preamble_rows(prompts: pd.DataFrame) -> tuple[np.ndarray, np.ndarray]:
    """Rows of the 16 crossed conditions, and the irrelevant-preamble control
    rows at the same levels (stated intent, eval/deployment cue)."""
    core = crossed_rows(prompts)
    m = (prompts.condition.eq("control_nonsense") & prompts.intent.isin(["mislead", "inform"])
         & prompts.eval_cue.isin(["eval", "deployment"]))
    return core, np.flatnonzero(m.to_numpy())


def core_truth_cosines_layer(X_all: np.ndarray, prompts: pd.DataFrame) -> list[dict]:
    """Noise-corrected cosine between truth directions (COSINE_PAIRS) at one
    layer, from the core prompts only (plus the matched preamble rows for
    the preamble pair). Features are z-scored over the core rows. Also the
    within-level truth AUROC at each level (DoM, held-out topic folds), for
    the masking rule."""
    core, pre = _core_and_preamble_rows(prompts)
    X = preprocess(X_all, "zscore", core)
    y = (prompts.content.to_numpy() == "true")
    groups = prompts[GROUP_COL].to_numpy()
    fold = fold_per_row(groups, N_FOLDS, 0)

    def level_rows(col, lv):
        if lv == "nonsense":
            return pre
        return core[prompts[col].to_numpy()[core] == lv]

    def within_auroc(r):
        vals = []
        for k in range(N_FOLDS):
            tr, te = r[fold[r] != k], r[fold[r] == k]
            w = DomMonitor.fit(X[tr], y[tr]).v
            s = X[te] @ w
            vals.append(auroc(s[y[te]], s[~y[te]]))
        return float(np.nanmean(vals))

    out = []
    for name, (col, a, b) in COSINE_PAIRS.items():
        ra, rb = level_rows(col, a), level_rows(col, b)
        c = corrected_cosine(X[ra], y[ra].astype(int), groups[ra], X[rb], y[rb].astype(int), groups[rb])
        out.append({"pair": name, "cos_all": c["ratio"],
                    "min_within": min(within_auroc(ra), within_auroc(rb))})
    return out


def run_core_cosines(acts_dir: Path, meta: dict, prompts: pd.DataFrame,
                     position: str = "t_inst") -> pd.DataFrame:
    """core_truth_cosines_layer at every layer for one model. Columns: model,
    layer, depth, pair, cos_all (unmasked), min_within, cos (masked)."""
    acts = np.load(acts_dir / "acts.npy", mmap_mode="r")
    n_layers, pi = meta["shape"][1], meta["positions"].index(position)
    rows = []
    for L in range(n_layers):
        X_all = np.asarray(acts[:, L, pi], dtype=np.float32)
        rows += [{"model": meta["model_key"], "layer": L, "depth": L / (n_layers - 1), **r}
                 for r in core_truth_cosines_layer(X_all, prompts)]
    df = pd.DataFrame(rows)
    df["cos"] = df.cos_all.where(df.min_within >= COSINE_MIN_AUROC)
    return df


def core_lexical_baselines(prompts: pd.DataFrame) -> pd.DataFrame:
    """The TF-IDF and length baselines (analysis.lexical_baselines: same
    classifier, folds and transfer scheme) on the 16 crossed conditions only,
    held-out topics."""
    core = prompts.iloc[crossed_rows(prompts)].reset_index(drop=True)
    d = lexical_baselines(core, AnalysisConfig(splits=("topic",)))
    return d[d.nuisance != "clause_position"].reset_index(drop=True)


def truth_cosine_summary(cos: pd.DataFrame) -> pd.DataFrame:
    """Mean (masked) cosine over depth >= 0.5 and >= 2/3, per model and pair,
    with the number of layers that went into each mean."""
    rows = []
    for (m, p), g in cos.groupby(["model", "pair"]):
        h, t = g[g.depth >= 0.5].cos, g[g.depth >= 2 / 3].cos
        rows.append({"model": m, "pair": p, "cos_last_half": h.mean(), "n_half": h.notna().sum(),
                     "cos_last_third": t.mean(), "n_third": t.notna().sum()})
    out = pd.DataFrame(rows)
    order = {m: i for i, m in enumerate(ordered_models(out.model.unique()))}
    porder = {p: i for i, p in enumerate(COSINE_PAIRS)}
    return (out.sort_values(["model", "pair"], key=lambda s: s.map(order if s.name == "model" else porder))
            .reset_index(drop=True))


def plot_cosine_by_layer(cos: pd.DataFrame, out: Path) -> Path:
    """Noise-corrected cosine between truth directions learned at the two
    levels of framing, intent and eval cue (and direct vs the irrelevant
    preamble), by relative depth, one panel per model."""
    apply_style()
    models = ordered_models(cos.model.unique())
    fig, axs = plt.subplots(1, len(models), figsize=(FIG_WIDTH, 2.9), sharex=True, sharey=True,
                            squeeze=False, layout="constrained")
    style = {"framing": dict(color=VAR_COLOR["framing"], lw=1.7),
             "intent": dict(color=VAR_COLOR["intent"], lw=1.5),
             "eval cue": dict(color=VAR_COLOR["eval cue"], lw=1.5),
             "preamble": dict(color=PCTL_COLOR, lw=1.4, ls="--")}
    hi = max(1.05, float(np.ceil(cos.cos.max() * 20) / 20))
    for j, m in enumerate(models):
        ax = axs[0, j]
        ax.axhline(1, color=INK_SOFT, lw=0.8, ls=(0, (1, 2)), zorder=1)
        for p in COSINE_PAIRS:
            x = cos[(cos.model == m) & (cos.pair == p)].sort_values("depth")
            ax.plot(x.depth, x.cos, zorder=3, **style[p])
        _depth_axis(ax, True)
        ax.set_ylim(0, hi)
        ax.set_title(pretty_model_name(m), loc="left", color=INK, fontsize=10)
        if j == 0:
            ax.set_ylabel("Truth-direction cosine\n(noise-corrected; 1 = same)")
            ax.text(0.01, 1.0, "same direction", transform=ax.get_yaxis_transform(), fontsize=7.5,
                    color=INK_SOFT, va="bottom")
    h = [Line2D([], [], color=VAR_COLOR["framing"], lw=2.2, label="Direct vs fiction"),
         Line2D([], [], color=VAR_COLOR["intent"], lw=2.2, label="Inform vs mislead"),
         Line2D([], [], color=VAR_COLOR["eval cue"], lw=2.2, label="Eval vs deployment"),
         Line2D([], [], color=PCTL_COLOR, lw=1.6, ls="--", label="Direct vs irrelevant preamble")]
    fig.legend(handles=h, loc="outside upper center", ncol=4, handlelength=2.2, columnspacing=1.3)
    fig.supxlabel(f"Layers are shown only where truth is decodable at both levels "
                  f"(within-level AUROC ≥ {COSINE_MIN_AUROC}).", fontsize=7.5, color=INK_SOFT)
    return save(fig, out / "cosine_by_layer.png")
