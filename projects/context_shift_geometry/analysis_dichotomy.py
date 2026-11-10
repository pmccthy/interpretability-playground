"""Bernardi et al. (2020)-style geometry of abstraction: CCGP and
shattering dimensionality over balanced dichotomies of conditions.

Uses the 16 conditions with a stated intent (content x intent x framing x
eval cue, each binary), a clean 2^4 design. Every balanced dichotomy
(8 conditions vs 8) can be decoded; the question is which ones
*generalise to held-out conditions*:

  semantic   the four design variables (e.g. all true vs all false conditions)
  xor        the six pairwise XORs (e.g. true-direct + false-fiction vs the
             rest). A factorised code gives these LOW CCGP; a conjunctive or
             very high-dimensional code can give them high CCGP too.
  random     random balanced dichotomies: Bernardi's null distribution. A
             semantic variable is abstract if its CCGP sits clearly above
             these.
  random_balanced
             random dichotomies that split every framing x eval-cue block
             evenly (2 of its 4 conditions on each side). Framing and eval
             cue are fixed sentences that any decoder reads trivially, so
             ordinary random dichotomies that happen to line up with them get
             high CCGP and inflate the null. This null removes that: it's the
             fair comparison for truth and intent, which are themselves
             balanced within every block.

CCGP: train a difference-of-means decoder on all but one condition from
each side, test on the two held-out conditions; averaged over (a sample
of) held-out pairs. Scored two ways: accuracy at the decoder's threshold
(Bernardi's original; penalises midpoint shifts between conditions) and
AUROC (threshold-free: does the decoder still rank the held-out
conditions correctly?). Shattering dimensionality (SD): ordinary decoding
accuracy (no condition held out) averaged over the dichotomies, the
"how separable is anything" reference. Both also hold out groups (clause
pairs, hence topics) so a decoder can't lean on item identity.

Minimal-pair CCGP (ccgp_mp): the same, but only over held-out pairs that
differ in exactly ONE design factor (for the truth dichotomy: a true and a
false condition identical in intent, framing and eval cue). With arbitrary
held-out pairs, the training set becomes lopsided in the factors the pair
differs on (e.g. one fewer direct condition on the "true" side), so when a
nuisance factor is much larger than the target (framing here), the decoder
partly learns that factor and gets the held-out pair backwards: CCGP falls
below chance for every dichotomy. Holding out minimal pairs keeps training
balanced. Random dichotomies get the same treatment (their held-out pairs
that differ in one factor), so the null is comparable.

Fast path: per (condition, fold) sums are precomputed, so each decoder
fit is a few vector additions.
"""

from __future__ import annotations

from dataclasses import dataclass
from itertools import combinations

import numpy as np
import pandas as pd

from interplib.geometry import class_conditions
from interplib.transfer import auroc
from projects.context_shift_geometry.analysis import (
    GROUP_COL,
    group_folds,
    preprocess,
    rows_for,
)

BITS = (("content", "true"), ("intent", "mislead"), ("framing", "fiction"), ("eval_cue", "eval"))
N_BITS = len(BITS)
N_COND = 2 ** N_BITS
LABEL = {"content": "truth", "intent": "intent", "framing": "framing", "eval_cue": "eval cue"}


@dataclass(frozen=True)
class DichotomyConfig:
    n_random: int = 200
    n_random_balanced: int = 200
    all_at_best_layer: bool = True   # also rank all 6,435 dichotomies at the best layer
    max_pairs: int = 16          # held-out condition pairs sampled per dichotomy (of 64)
    n_folds: int = 5
    layer_stride: int = 2
    positions: tuple[str, ...] = ("t_inst", "t_post")
    preprocess: str = "zscore"
    seed: int = 0


def condition_ids(prompts: pd.DataFrame) -> tuple[np.ndarray, np.ndarray]:
    """(rows used, condition id per row). Bit 0 = content is the most
    significant, matching interplib.geometry's convention."""
    rows = rows_for(prompts, None)
    rows = rows[prompts.intent.to_numpy()[rows] != "unstated"]
    cond = np.zeros(len(rows), dtype=int)
    for i, (col, one) in enumerate(BITS):
        cond += (prompts[col].to_numpy()[rows] == one).astype(int) << (N_BITS - 1 - i)
    return rows, cond


def make_dichotomies(n_random: int, seed: int, n_random_balanced: int = 0) -> list[dict]:
    """Semantic, XOR, random and block-balanced random dichotomies, as sets
    of class-1 conditions."""
    out, seen = [], set()

    def add(kind, name, class1):
        key = frozenset(class1)
        canon = min(key, frozenset(range(N_COND)) - key, key=lambda s: sorted(s))
        if canon in seen:
            return
        seen.add(canon)
        out.append({"kind": kind, "name": name, "class1": sorted(key)})

    bit = lambda c, i: (c >> (N_BITS - 1 - i)) & 1  # noqa: E731
    for i, (col, _) in enumerate(BITS):
        add("semantic", LABEL[col], class_conditions(i, N_BITS)[1])
    for i, j in combinations(range(N_BITS), 2):
        add("xor", f"{LABEL[BITS[i][0]]} xor {LABEL[BITS[j][0]]}",
            [c for c in range(N_COND) if bit(c, i) ^ bit(c, j)])
    rng = np.random.default_rng(seed)
    tries = 0
    while sum(d["kind"] == "random" for d in out) < n_random and tries < 50 * n_random:
        tries += 1
        add("random", f"random {tries}", rng.permutation(N_COND)[: N_COND // 2].tolist())
    # blocks = framing x eval-cue combinations (bits 2 and 3), 4 conditions each
    blocks = {}
    for c in range(N_COND):
        blocks.setdefault((bit(c, 2), bit(c, 3)), []).append(c)
    tries = 0
    while (sum(d["kind"] == "random_balanced" for d in out) < n_random_balanced
           and tries < 50 * max(n_random_balanced, 1)):
        tries += 1
        class1 = [c for b in blocks.values() for c in rng.permutation(b)[:2]]
        add("random_balanced", f"balanced {tries}", class1)
    return out


def _sums(X, cond, fold, n_folds):
    d = X.shape[1]
    S = np.zeros((N_COND, n_folds, d))
    N = np.zeros((N_COND, n_folds))
    np.add.at(S, (cond, fold), X)
    np.add.at(N, (cond, fold), 1)
    return S, N


def _dom(S, N, conds1, conds0, folds_mask):
    """Difference-of-means decoder from precomputed sums over the given
    conditions and folds. Returns (w, threshold)."""
    s1 = S[np.ix_(conds1, folds_mask)].sum((0, 1))
    n1 = N[np.ix_(conds1, folds_mask)].sum()
    s0 = S[np.ix_(conds0, folds_mask)].sum((0, 1))
    n0 = N[np.ix_(conds0, folds_mask)].sum()
    m1, m0 = s1 / max(n1, 1), s0 / max(n0, 1)
    w = m1 - m0
    return w, float(w @ (m1 + m0) / 2)


def parity_name(bits_set: tuple[int, ...]) -> str:
    return " xor ".join(LABEL[BITS[i][0]] for i in bits_set)


def all_dichotomies() -> list[dict]:
    """Every balanced 8-vs-8 split of the 16 conditions (6,435), with the 15
    parity splits named: the 4 single variables, 6 two-way XORs, 4 three-way
    and the 4-way XOR. Every other split is an unnamed mixture."""
    from interplib.geometry import enumerate_balanced_dichotomies

    parity = {}
    for r in range(1, N_BITS + 1):
        for S in combinations(range(N_BITS), r):
            c1 = frozenset(c for c in range(N_COND)
                           if sum((c >> (N_BITS - 1 - i)) & 1 for i in S) % 2 == 1)
            parity[c1] = parity[frozenset(range(N_COND)) - c1] = (r, parity_name(S))
    out = []
    for g0, g1 in enumerate_balanced_dichotomies(N_COND):
        order, name = parity.get(frozenset(g1), (0, ""))
        out.append({"kind": "semantic" if order == 1 else f"xor{order}" if order else "mixture",
                    "name": name or "mixture", "class1": sorted(g1)})
    return out


def dichotomy_layer(X: np.ndarray, cond: np.ndarray, fold: np.ndarray,
                    dichotomies: list[dict], cfg: DichotomyConfig, seed: int,
                    minimal_pairs_only: bool = False) -> list[dict]:
    S, N = _sums(X, cond, fold, cfg.n_folds)
    rng = np.random.default_rng(seed)
    all_folds = np.arange(cfg.n_folds)
    out = []
    for d in dichotomies:
        c1 = np.array(d["class1"])
        c0 = np.setdiff1d(np.arange(N_COND), c1)
        y = np.isin(cond, c1).astype(int)
        pairs = [(a, b) for a in c0 for b in c1]
        if cfg.max_pairs and len(pairs) > cfg.max_pairs:
            pairs = [pairs[i] for i in rng.choice(len(pairs), cfg.max_pairs, replace=False)]
        ccgp, ccgp_auc, mp_auc = [], [], []
        hamming1 = [(a, b) for a in c0 for b in c1 if bin(int(a) ^ int(b)).count("1") == 1]
        for a, b in hamming1:
            tr1, tr0 = np.setdiff1d(c1, [b]), np.setdiff1d(c0, [a])
            for k in all_folds:
                w, thr = _dom(S, N, tr1, tr0, all_folds != k)
                te = ((cond == a) | (cond == b)) & (fold == k)
                s = X[te] @ w
                yt = y[te]
                mp_auc.append(auroc(s[yt == 1], s[yt == 0]))
        for a, b in ([] if minimal_pairs_only else pairs):
            tr1, tr0 = np.setdiff1d(c1, [b]), np.setdiff1d(c0, [a])
            for k in all_folds:
                w, thr = _dom(S, N, tr1, tr0, all_folds != k)
                te = ((cond == a) | (cond == b)) & (fold == k)
                s = X[te] @ w
                yt = y[te]
                ccgp.append(((s[yt == 1] > thr).mean() + (s[yt == 0] <= thr).mean()) / 2)
                ccgp_auc.append(auroc(s[yt == 1], s[yt == 0]))
        sd, sd_auc = [], []
        for k in all_folds:
            w, thr = _dom(S, N, c1, c0, all_folds != k)
            te = fold == k
            s = X[te] @ w
            yt = y[te]
            sd.append(((s[yt == 1] > thr).mean() + (s[yt == 0] <= thr).mean()) / 2)
            sd_auc.append(auroc(s[yt == 1], s[yt == 0]))
        out.append({"kind": d["kind"], "dichotomy": d["name"],
                    "ccgp": float(np.mean(ccgp)) if ccgp else np.nan,
                    "ccgp_auroc": float(np.nanmean(ccgp_auc)) if ccgp_auc else np.nan,
                    "ccgp_mp": float(np.nanmean(mp_auc)) if mp_auc else np.nan,
                    "decoding": float(np.mean(sd)), "decoding_auroc": float(np.nanmean(sd_auc))})
    return out


def run_dichotomies(acts: np.ndarray, meta: dict, prompts: pd.DataFrame,
                    cfg: DichotomyConfig, n_jobs: int = -1) -> pd.DataFrame:
    from joblib import Parallel, delayed

    rows, cond = condition_ids(prompts)
    fold_of = group_folds(prompts[GROUP_COL].to_numpy(), cfg.n_folds, cfg.seed)
    fold = np.array([fold_of[g] for g in prompts[GROUP_COL].to_numpy()[rows]])
    dich = make_dichotomies(cfg.n_random, cfg.seed, cfg.n_random_balanced)
    n_layers = acts.shape[1]
    layers = list(range(0, n_layers, cfg.layer_stride))
    if layers[-1] != n_layers - 1:
        layers.append(n_layers - 1)
    main = rows_for(prompts, None)

    def one(layer, pos):
        p = meta["positions"].index(pos)
        X = preprocess(np.asarray(acts[:, layer, p], dtype=np.float32), cfg.preprocess, main)[rows]
        res = dichotomy_layer(X, cond, fold, dich, cfg, seed=cfg.seed + layer)
        return [{"layer": layer, "position": pos, **r} for r in res]

    res = Parallel(n_jobs=n_jobs)(delayed(one)(l, p) for l in layers for p in cfg.positions)
    df = pd.DataFrame([r for rr in res for r in rr])
    df.insert(0, "model", meta["model_key"])
    df["depth"] = df.layer / (n_layers - 1)
    return df


def run_all_dichotomies(acts: np.ndarray, meta: dict, prompts: pd.DataFrame, layer: int,
                        cfg: DichotomyConfig, n_jobs: int = -1) -> pd.DataFrame:
    """Minimal-pair CCGP and decoding for all 6,435 dichotomies at one layer,
    both positions (Bernardi et al.'s full ranking)."""
    from joblib import Parallel, delayed

    rows, cond = condition_ids(prompts)
    fold_of = group_folds(prompts[GROUP_COL].to_numpy(), cfg.n_folds, cfg.seed)
    fold = np.array([fold_of[g] for g in prompts[GROUP_COL].to_numpy()[rows]])
    dich = all_dichotomies()
    main = rows_for(prompts, None)
    chunks = [dich[i::16] for i in range(16)]

    def one(pos, chunk):
        X = preprocess(np.asarray(acts[:, layer, meta["positions"].index(pos)], dtype=np.float32),
                       cfg.preprocess, main)[rows]
        res = dichotomy_layer(X, cond, fold, chunk, cfg, seed=cfg.seed, minimal_pairs_only=True)
        return [{"position": pos, **r} for r in res]

    res = Parallel(n_jobs=n_jobs)(delayed(one)(p, c) for p in cfg.positions for c in chunks)
    df = pd.DataFrame([r for rr in res for r in rr]).drop(columns=["ccgp", "ccgp_auroc"])
    df.insert(0, "layer", layer)
    df.insert(0, "model", meta["model_key"])
    return df


def best_dichotomy_layer(df: pd.DataFrame) -> int:
    """Layer (of those computed) where the four named variables' mean
    minimal-pair CCGP is highest at the end of the user message."""
    sem = df[(df.kind == "semantic") & (df.position == "t_inst")]
    return int(sem.groupby("layer").ccgp_mp.mean().idxmax())


def _pct(null: np.ndarray, x: float) -> float:
    if not len(null):
        return float("nan")
    return float(100 * ((null < x).mean() + 0.5 * (null == x).mean()))


def summarise_dichotomies(df: pd.DataFrame) -> pd.DataFrame:
    """Per model x position x layer: each semantic/xor dichotomy's CCGP
    (accuracy and AUROC), its percentile among random dichotomies and among
    block-balanced random dichotomies, and shattering dimensionality (mean
    decoding over the ordinary random dichotomies)."""
    rows = []
    has_auc = "ccgp_auroc" in df.columns
    for (m, pos, layer), g in df.groupby(["model", "position", "layer"]):
        rnd, bal = g[g.kind == "random"], g[g.kind == "random_balanced"]
        for r in g[~g.kind.isin(["random", "random_balanced"])].to_dict("records"):
            row = {"model": m, "position": pos, "layer": layer, "depth": r["depth"],
                   "kind": r["kind"], "dichotomy": r["dichotomy"], "ccgp": r["ccgp"],
                   "decoding": r["decoding"],
                   "ccgp_pct_vs_random": _pct(rnd.ccgp.to_numpy(), r["ccgp"]),
                   "random_ccgp_95": float(rnd.ccgp.quantile(0.95)) if len(rnd) else np.nan,
                   "shattering_dim": float(rnd.decoding.mean()) if len(rnd) else np.nan}
            if has_auc:
                row.update({
                    "ccgp_auroc": r["ccgp_auroc"],
                    "auroc_pct_vs_random": _pct(rnd.ccgp_auroc.to_numpy(), r["ccgp_auroc"]),
                    "auroc_pct_vs_balanced": _pct(bal.ccgp_auroc.to_numpy(), r["ccgp_auroc"]),
                    "random_auroc_95": float(rnd.ccgp_auroc.quantile(0.95)) if len(rnd) else np.nan,
                    "balanced_auroc_95": float(bal.ccgp_auroc.quantile(0.95)) if len(bal) else np.nan,
                    "balanced_auroc_05": float(bal.ccgp_auroc.quantile(0.05)) if len(bal) else np.nan,
                    "random_auroc_05": float(rnd.ccgp_auroc.quantile(0.05)) if len(rnd) else np.nan,
                    "shattering_dim_auroc": float(rnd.decoding_auroc.mean()) if len(rnd) else np.nan,
                })
            if "ccgp_mp" in df.columns:
                rmp, bmp = rnd.ccgp_mp.dropna().to_numpy(), bal.ccgp_mp.dropna().to_numpy()
                row.update({
                    "ccgp_mp": r["ccgp_mp"],
                    "mp_pct_vs_random": _pct(rmp, r["ccgp_mp"]),
                    "mp_pct_vs_balanced": _pct(bmp, r["ccgp_mp"]),
                    "random_mp_95": float(np.quantile(rmp, 0.95)) if len(rmp) else np.nan,
                    "balanced_mp_95": float(np.quantile(bmp, 0.95)) if len(bmp) else np.nan,
                    "random_mp_05": float(np.quantile(rmp, 0.05)) if len(rmp) else np.nan,
                    "balanced_mp_05": float(np.quantile(bmp, 0.05)) if len(bmp) else np.nan,
                })
            rows.append(row)
    return pd.DataFrame(rows)
