"""Geometry of factorial designs with labelled (not bit-coded) factors.

`interplib.geometry` works on 2**n conditions coded as bits. Designs with
multi-level factors (e.g. intent: mislead / inform / unstated) and topics
as items need a label-based version; that's this module.

  coding_vectors       mu+ - mu- for a binary target, one per context
  parallelism_score    mean pairwise cosine between coding vectors (PS)
  parallelism_by_factor  PS restricted to context pairs that differ in
                       exactly one other factor: "does the target's
                       coding direction survive a change of factor F?"
  variance_fractions   split of between-condition variance into main
                       effects and interactions (a dPCA-style marginal-
                       isation for balanced designs)
"""

from __future__ import annotations

from itertools import combinations

import numpy as np
import pandas as pd


def coding_vectors(X: np.ndarray, y: np.ndarray, contexts: pd.DataFrame
                   ) -> tuple[list[tuple], np.ndarray]:
    """One coding vector (mean of y=1 rows minus mean of y=0 rows) per
    unique combination of the `contexts` columns. Contexts missing a class
    are dropped. Returns (context keys, vectors [k, d])."""
    keys, vecs = [], []
    ctx = contexts.reset_index(drop=True)
    for key, idx in ctx.groupby(list(ctx.columns), sort=True).indices.items():
        idx = np.asarray(idx)
        yy = y[idx]
        if (yy == 1).any() and (yy == 0).any():
            keys.append(key if isinstance(key, tuple) else (key,))
            vecs.append(X[idx[yy == 1]].mean(0) - X[idx[yy == 0]].mean(0))
    return keys, np.array(vecs)


def _unit(v: np.ndarray) -> np.ndarray:
    return v / np.clip(np.linalg.norm(v, axis=-1, keepdims=True), 1e-12, None)


def parallelism_score(vecs: np.ndarray) -> float:
    """Mean pairwise cosine between coding vectors (1 = parallel)."""
    if len(vecs) < 2:
        return float("nan")
    u = _unit(vecs)
    sims = u @ u.T
    return float(sims[np.triu_indices(len(u), k=1)].mean())


def parallelism_by_factor(X: np.ndarray, y: np.ndarray, contexts: pd.DataFrame,
                          factor: str) -> float:
    """Mean cosine between coding vectors of contexts that are identical in
    every column except `factor` (all level pairs of `factor`)."""
    keys, vecs = coding_vectors(X, y, contexts)
    cols = list(contexts.columns)
    fi = cols.index(factor)
    u = _unit(vecs)
    groups: dict[tuple, list[int]] = {}
    for i, k in enumerate(keys):
        groups.setdefault(k[:fi] + k[fi + 1:], []).append(i)
    sims = [float(u[a] @ u[b]) for idx in groups.values() for a, b in combinations(idx, 2)]
    return float(np.mean(sims)) if sims else float("nan")


def variance_fractions(X: np.ndarray, factors: pd.DataFrame) -> dict[tuple[str, ...], float]:
    """Fraction of the variance of the condition means explained by each
    main effect and interaction.

    Condition means are taken over all rows sharing a combination of
    `factors` (e.g. averaging over topics). For a balanced design, the
    effect of a factor subset S is obtained by inclusion-exclusion over
    marginal means: eff_S = sum over T in S of (-1)^(|S|-|T|) * mean_T,
    where mean_T averages the condition means over the factors not in T.
    The squared norms of the effects sum to the total between-condition
    variance, so the fractions sum to 1.
    """
    cols = list(factors.columns)
    f = factors.reset_index(drop=True)
    means = pd.DataFrame(X).groupby([f[c].values for c in cols], sort=True).mean()
    cells = means.index.to_frame(index=False, name=cols)
    M = means.to_numpy()                                              # [cells, d]
    M = M - M.mean(0)

    def marginal(T: tuple[str, ...]) -> np.ndarray:
        """Per-cell mean over cells sharing the levels of T (0 for T = ())."""
        if not T:
            return np.zeros_like(M)
        df = pd.DataFrame(M)
        g = cells[list(T)].astype(str).agg("|".join, axis=1)
        return df.groupby(g.values).transform("mean").to_numpy()

    margs = {T: marginal(T) for r in range(len(cols) + 1) for T in combinations(cols, r)}
    ss = {}
    for r in range(1, len(cols) + 1):
        for S in combinations(cols, r):
            eff = sum((-1) ** (len(S) - len(T)) * margs[T]
                      for k in range(len(S) + 1) for T in combinations(S, k))
            ss[S] = float((eff ** 2).sum())
    total = sum(ss.values())
    return {S: v / total if total > 0 else float("nan") for S, v in ss.items()}


def parallelism_split_half(X: np.ndarray, y: np.ndarray, contexts: pd.DataFrame,
                           groups: np.ndarray, factor: str | None = None,
                           n_splits: int = 10, seed: int = 0) -> dict[str, float]:
    """Noise-corrected parallelism score.

    Coding vectors estimated from finite data are noisy, which pulls every
    cosine towards 0 even when the true directions are identical. Here the
    groups (topics) are split in half; each context's coding vector is
    estimated in each half, and

        cross  = mean cos(v_i[half 1], v_j[half 2])  over context pairs i != j
        within = mean cos(v_i[half 1], v_i[half 2])  (same context: noise ceiling)
        ratio  = cross / within

    Both use half the data, so noise attenuates them equally and `ratio`
    estimates the parallelism of the underlying directions (~1 = parallel,
    ~0 = orthogonal). With `factor`, only pairs of contexts that differ in
    exactly that factor count, as in `parallelism_by_factor`.
    """
    rng = np.random.default_rng(seed)
    ctx = contexts.reset_index(drop=True)
    cols = list(ctx.columns)
    ug = np.unique(groups)
    cross_all, within_all = [], []
    for _ in range(n_splits):
        h1 = np.isin(groups, rng.permutation(ug)[: len(ug) // 2])
        k1, v1 = coding_vectors(X[h1], y[h1], ctx[h1])
        k2, v2 = coding_vectors(X[~h1], y[~h1], ctx[~h1])
        d1 = dict(zip(k1, _unit(v1)))
        d2 = dict(zip(k2, _unit(v2)))
        keys = sorted(set(d1) & set(d2))
        within_all += [float(d1[k] @ d2[k]) for k in keys]
        for a, b in combinations(keys, 2):
            if factor is not None:
                fi = cols.index(factor)
                if a[:fi] + a[fi + 1:] != b[:fi] + b[fi + 1:]:
                    continue
            cross_all += [float(d1[a] @ d2[b]), float(d1[b] @ d2[a])]
    cross = float(np.mean(cross_all)) if cross_all else float("nan")
    within = float(np.mean(within_all)) if within_all else float("nan")
    return {"cross": cross, "within": within,
            "ratio": cross / within if within > 0 else float("nan")}
