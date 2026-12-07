"""The headline results in one figure, using only the truth (content)
variable and descriptive measurements (no interventions):

  A  Truth is linearly readable: held-out AUROC of the difference-of-means
     truth monitor by depth, against the shuffled-label null and a
     bag-of-words baseline on the prompt text.
  B  The monitor transfers: a truth monitor trained in one context, tested
     in another (held-out topics), at each model's best layer.
  C  The direction is shared: noise-corrected cosine between the truth
     directions of the two contexts (1 = same direction).
  D  Fiction squeezes truth: where true and false statements
     sit along the truth axis learned from direct prompts (direct false =
     0, direct true = 1), in each context.

Writes figures/key_results.png and key_results.md. Reads only the analysis
CSVs (transfer.csv, null.csv per model; lexical.csv).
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
POSITION, PREPROCESS, SPLIT = "t_inst", "zscore", "topic"

# (label, nuisance, source level, target level): source is always the
# "plain" context, target the shifted one
SHIFTS = [
    ("same context", "framing", "direct", "direct"),
    ("deployment → eval cue", "eval_cue", "deployment", "eval"),
    ("inform → mislead intent", "intent", "inform", "mislead"),
    ("direct → irrelevant preamble", "framing", "direct", "nonsense"),
    ("direct → fiction", "framing", "direct", "fiction"),
]


def _load(results_dir: Path, name: str) -> pd.DataFrame | None:
    frames = [pd.read_csv(f) for f in sorted(results_dir.glob(f"*/{name}.csv"))]
    return pd.concat(frames, ignore_index=True) if frames else None


def _markdown_table(df: pd.DataFrame) -> str:
    """Plain markdown table (pandas' to_markdown needs the optional 'tabulate')."""
    rows = [list(map(str, df.columns)), ["---"] * len(df.columns)]
    rows += [[str(v) for v in r] for r in df.itertuples(index=False)]
    return "\n".join("| " + " | ".join(r) + " |" for r in rows)


def _pretty(model: str) -> str:
    return {"gemma-2-9b-it": "Gemma-2-9B", "llama-3.1-8b-it": "Llama-3.1-8B",
            "qwen2.5-7b-it": "Qwen2.5-7B"}.get(model, model)


def key_numbers(t: pd.DataFrame) -> tuple[pd.DataFrame, pd.Series]:
    """Per model: best layer (highest within-context truth AUROC at t_inst)
    and, at that layer, the transfer measurements for each shift."""
    c = t[(t.target == "content") & (t.position == POSITION) & (t.preprocess == PREPROCESS)
          & (t.split == SPLIT)]
    within = c[c.within].groupby(["model", "layer"]).auroc_b.mean()
    best = within.groupby("model").idxmax().map(lambda x: x[1])
    rows = []
    for m, layer in best.items():
        d = c[(c.model == m) & (c.layer == layer)]
        for label, nuis, a, b in SHIFTS:
            q = d[(d.nuisance == nuis) & (d.source == a) & (d.target_level == b)]
            if not len(q):
                continue
            r = q.iloc[0]
            sep_b = r.norm_ratio * r.cos          # target-context separation along the source axis
            mid_b = 0.5 + r.delta                 # target-context midpoint (source: false 0, true 1)
            rows.append({"model": m, "layer": int(layer), "shift": label, "auroc": r.auroc_b,
                         "acc_at_source_threshold": r.acc_b_fixed,
                         "cos_corrected": 1.0 if a == b else r.cos_corrected,
                         "false_pos": mid_b - sep_b / 2, "true_pos": mid_b + sep_b / 2})
    return pd.DataFrame(rows), best


def make_key_results(results_dir: Path) -> list[Path]:
    t = _load(results_dir, "transfer")
    null = _load(results_dir, "null")
    lex_path = results_dir / "lexical.csv"
    lex = pd.read_csv(lex_path) if lex_path.exists() else None
    nums, best = key_numbers(t)
    models = sorted(nums.model.unique())
    color = {m: SERIES[i % len(SERIES)] for i, m in enumerate(models)}

    plt.rcParams.update({
        "font.size": 9, "axes.edgecolor": INK_2, "axes.labelcolor": INK, "xtick.color": INK_2,
        "ytick.color": INK_2, "axes.spines.top": False, "axes.spines.right": False,
        "legend.frameon": False, "figure.dpi": 140, "savefig.bbox": "tight",
    })
    fig = plt.figure(figsize=(12, 8.2))
    gs = fig.add_gridspec(2, 2, hspace=0.45, wspace=0.32)

    # ---- A: decodability by depth
    ax = fig.add_subplot(gs[0, 0])
    c = t[(t.target == "content") & (t.position == POSITION) & (t.preprocess == PREPROCESS)
          & (t.split == SPLIT) & t.within]
    for m in models:
        x = c[c.model == m].groupby("depth").auroc_b.mean()
        ax.plot(x.index, x.values, color=color[m], lw=2)
        bd = c[(c.model == m) & (c.layer == best[m])].depth.iloc[0]
        ax.plot([bd], [x.loc[bd]], "o", color=color[m], ms=6, mec="white", mew=1.2)
    if null is not None:
        nn = null[(null.target == "content") & (null.metric == "auroc_within")
                  & (null.position == POSITION)]
        hi = nn.groupby("depth").value.quantile(0.95)
        ax.fill_between(hi.index, 1 - hi.values, hi.values, color=GRID, lw=0,
                        label="shuffled labels (95% band)")
    if lex is not None:
        lx = lex[(lex.baseline == "tfidf") & (lex.target == "content") & lex.within
                 & (lex.split == SPLIT)].auroc.mean()
        ax.axhline(lx, color=INK_2, ls=":", lw=1.3, label=f"words only (TF-IDF): {lx:.2f}")
    ax.set_ylim(0.3, 1.0)
    ax.set_xlabel("relative depth (layer / last layer)")
    ax.set_ylabel("AUROC, true vs false\n(held-out topics)")
    ax.set_title("A  Truth is linearly readable mid-network", loc="left", color=INK, fontweight="bold")
    ax.legend(fontsize=8, loc="upper left")

    # ---- B: transfer AUROC
    labels = [s[0] for s in SHIFTS]
    yy = np.arange(len(labels))[::-1]
    h = 0.24
    ax = fig.add_subplot(gs[0, 1])
    for i, m in enumerate(models):
        d = nums[nums.model == m].set_index("shift").reindex(labels)
        off = (i - (len(models) - 1) / 2) * h
        ax.barh(yy - off, d.auroc, height=h * 0.9, color=color[m])
        ax.scatter(d.acc_at_source_threshold, yy - off, marker="|", s=90, color=INK, zorder=3)
    ax.set_yticks(yy, labels)
    ax.tick_params(axis="y", pad=6)
    ax.set_xlim(0.45, 1.0)
    ax.axvline(0.5, color=INK_2, lw=0.8)
    ax.set_xlabel("AUROC in the new context (bars); accuracy at the trained threshold (ticks)")
    ax.set_title("B  A monitor trained in one context mostly works in others",
                 loc="left", color=INK, fontweight="bold")

    # ---- C: shared direction
    ax = fig.add_subplot(gs[1, 0])
    shifted = labels[1:]
    yy2 = np.arange(len(shifted))[::-1]
    for i, m in enumerate(models):
        d = nums[nums.model == m].set_index("shift").reindex(shifted)
        off = (i - (len(models) - 1) / 2) * h
        ax.barh(yy2 - off, d.cos_corrected.clip(upper=1.05), height=h * 0.9, color=color[m])
    ax.set_yticks(yy2, shifted)
    ax.set_xlim(0, 1.1)
    ax.axvline(1.0, color=INK_2, lw=0.8, ls=":")
    ax.set_xlabel("cosine between the two contexts' truth directions\n(noise-corrected; 1 = same direction)")
    ax.set_title("C  It is the same direction, except in fiction", loc="left", color=INK,
                 fontweight="bold")

    # ---- D: positions along the direct-trained axis
    ax = fig.add_subplot(gs[1, 1])
    ctx = [("same context", "direct prompts"), ("direct → irrelevant preamble", "irrelevant preamble"),
           ("direct → fiction", "fiction")]
    yy3 = np.arange(len(ctx))[::-1]
    for i, m in enumerate(models):
        d = nums[nums.model == m].set_index("shift")
        off = -(i - (len(models) - 1) / 2) * 0.22
        for y, (key, _) in zip(yy3, ctx):
            if key not in d.index:
                continue
            f, tr = d.loc[key, "false_pos"], d.loc[key, "true_pos"]
            ax.plot([f, tr], [y + off] * 2, color=color[m], lw=2, alpha=0.8)
            ax.plot(f, y + off, "o", ms=7, mfc="white", mec=color[m], mew=1.8)
            ax.plot(tr, y + off, "o", ms=7, color=color[m], mec="white", mew=1)
    ax.axvline(0.5, color=INK_2, lw=0.8, ls=":")
    ax.text(0.5, len(ctx) - 0.45, "trained threshold", ha="center", fontsize=7.5, color=INK_2)
    ax.set_yticks(yy3, [c[1] for c in ctx])
    ax.set_xlim(-0.35, 1.35)
    ax.set_ylim(-0.6, len(ctx) - 0.3)
    ax.set_xlabel("position on the truth axis learned from direct prompts\n"
                  "(direct: false = 0, true = 1)   ○ false statements   ● true statements")
    ax.set_title("D  In fiction, true statements fall back towards false",
                 loc="left", color=INK, fontweight="bold")

    fig.suptitle("How three chat models represent whether a statement is true "
                 "(end of user message; held-out topics; dot in A = layer used in B-D)",
                 y=1.0, color=INK, fontsize=10.5)
    handles = [plt.Line2D([], [], color=color[m], lw=6, label=f"{_pretty(m)} (layer {best[m]})")
               for m in models]
    fig.legend(handles=handles, loc="upper center", ncol=len(models), bbox_to_anchor=(0.5, 0.975),
               fontsize=9)
    out_dir = results_dir / "figures"
    out_dir.mkdir(exist_ok=True)
    png = out_dir / "key_results.png"
    fig.savefig(png)
    plt.close(fig)

    md = ["# Key results (truth only)", "",
          f"Token {POSITION}, {PREPROCESS} activations, held-out topics, each model's best layer.", "",
          _markdown_table(nums.assign(model=nums.model.map(_pretty)).round(2)), ""]
    md_path = results_dir / "key_results.md"
    md_path.write_text("\n".join(md))
    return [png, md_path]
