"""k-shot recalibration analysis: does the failure-mode decomposition
predict which cheap fix restores a monitor in a new context, better than
existing diagnostics? (Files and settings are named "h5" for historical
reasons.)

For every context shift A -> B (target x nuisance x source level x target
level), at a set of layers, and for k labelled examples from B
(k in {5, 10, 20, 50}, half per class):

  fixes (scored on held-out B data, balanced accuracy)
    none         the source monitor and threshold, unchanged
    recalibrate  source direction, threshold moved to the k examples' midpoint
    retrain      difference-of-means monitor fitted on the k examples alone
    pool         monitor fitted on the source data plus the k examples

  diagnostics estimated from the same k examples
    decomposition  cos(v_A, v_B), midpoint shift along the monitor, d' ratio,
                   AUROC drop (ranking lost), and the resulting failure-mode label
    baselines      raw OOD accuracy at the source threshold, raw OOD AUROC,
                   cosine between separately trained monitors (Azizian et al.)

The question each diagnostic answers: "is recalibrating enough?", i.e. is
recalibration within `tolerance` of the best fix. Each diagnostic is
scored by (a) how well it predicts that (cross-validated AUROC, holding
out whole shifts) and (b) the test accuracy you'd get by following its
advice (recalibrate if it says so, otherwise pool), against always
recalibrating, always pooling, and the oracle.

Data hygiene: groups (intent-clause pairs, hence topics) are split in
half per repeat. The source monitor and the k examples come from one
half; every fix is scored on the other half.
"""

from __future__ import annotations

from dataclasses import dataclass
from itertools import product

import numpy as np
import pandas as pd

from interplib.transfer import (
    DomMonitor,
    TransferResult,
    auroc,
    balanced_accuracy,
    cosine,
    failure_mode,
)
from projects.factorised_geometry.analysis import (
    GROUP_COL,
    NUISANCES,
    level_of,
    preprocess,
    rows_for,
)

H5_TARGETS = {"content": ("true", "false"), "intent": ("mislead", "inform")}
FIXES = ("none", "recalibrate", "retrain", "pool")
FEATURE_SETS = {
    "decomposition": ["cos_k", "delta_sigma_abs_k", "dprime_ratio_k", "auroc_drop_k"],
    "raw OOD accuracy": ["acc_none_k"],
    "raw OOD AUROC": ["auroc_k"],
    "probe cosine": ["cos_k"],
}


@dataclass(frozen=True)
class H5Config:
    ks: tuple[int, ...] = (5, 10, 20, 50)
    repeats: int = 5
    layer_stride: int = 4
    position: str = "t_inst"
    preprocess: str = "zscore"
    tolerance: float = 0.02     # recalibration "enough" if within this of the best fix
    seed: int = 0


def _dprime(scores, y):
    """d' with the two classes' variances averaged unweighted (and NaN for
    fewer than 2 per class). Deliberately not interplib.transfer.dprime,
    which pools the variances weighted by n - 1: with the small, unequal
    k-shot samples here the two differ, and switching would change results."""
    p, n = scores[y == 1], scores[y == 0]
    if len(p) < 2 or len(n) < 2:
        return np.nan
    sd = np.sqrt((p.var(ddof=1) + n.var(ddof=1)) / 2)
    return float((p.mean() - n.mean()) / max(sd, 1e-12))


def _sample_k(rng, idx, y, k):
    pos, neg = idx[y[idx] == 1], idx[y[idx] == 0]
    h = k // 2
    if len(pos) < k - h or len(neg) < h:
        return None
    return np.concatenate([rng.choice(pos, k - h, replace=False), rng.choice(neg, h, replace=False)])


def h5_layer(X: np.ndarray, prompts: pd.DataFrame, layer: int, cfg: H5Config) -> list[dict]:
    groups = prompts[GROUP_COL].to_numpy()
    ug = np.unique(groups)
    out = []
    for rep in range(cfg.repeats):
        rng = np.random.default_rng([cfg.seed, layer, rep])
        half = np.isin(groups, rng.permutation(ug)[: len(ug) // 2])
        for target, (pos, neg) in H5_TARGETS.items():
            tl = prompts[target].to_numpy()
            y = (tl == pos).astype(int)
            for nuis in NUISANCES:
                if nuis == target:
                    continue
                rows = rows_for(prompts, nuis)
                rows = rows[np.isin(tl[rows], [pos, neg])]
                lv = level_of(prompts, nuis)
                levels = sorted(set(lv[rows]))
                for a, b in product(levels, levels):
                    if a == b:
                        continue
                    h = half[rows]
                    a_tr = rows[(lv[rows] == a) & h]
                    a_te = rows[(lv[rows] == a) & ~h]
                    b_pool = rows[(lv[rows] == b) & h]
                    b_te = rows[(lv[rows] == b) & ~h]
                    if min(len(set(y[s])) for s in (a_tr, a_te, b_pool, b_te)) < 2:
                        continue
                    src = DomMonitor.fit(X[a_tr], y[a_tr])
                    sa, sb = src.score(X[a_te]), src.score(X[b_te])
                    auroc_a = auroc(sa[y[a_te] == 1], sa[y[a_te] == 0])
                    acc_a = balanced_accuracy(sa[y[a_te] == 1], sa[y[a_te] == 0], src.threshold)
                    dprime_a = _dprime(sa, y[a_te])
                    yb = y[b_te]

                    def acc_on_b(mon_w, thr):
                        s = X[b_te] @ mon_w
                        return balanced_accuracy(s[yb == 1], s[yb == 0], thr)

                    acc_none = acc_on_b(src.w, src.threshold)
                    # full-data (oracle) decomposition label, for grouping results
                    full = DomMonitor.fit(X[b_pool], y[b_pool])
                    sbp = src.score(X[b_pool])
                    oracle = TransferResult(
                        auroc_a=auroc_a, auroc_b=auroc(sbp[y[b_pool] == 1], sbp[y[b_pool] == 0]),
                        acc_a=acc_a,
                        acc_b_fixed=balanced_accuracy(sbp[y[b_pool] == 1], sbp[y[b_pool] == 0], src.threshold),
                        acc_b_recal=balanced_accuracy(sbp[y[b_pool] == 1], sbp[y[b_pool] == 0],
                                                      float(src.w @ full.midpoint)),
                        cos=cosine(src.v, full.v), delta=0.0, delta_sigma=0.0, dprime_a=dprime_a,
                        dprime_b=_dprime(sbp, y[b_pool]),
                        dprime_ratio=_dprime(sbp, y[b_pool]) / dprime_a if dprime_a > 0 else np.nan,
                        norm_ratio=np.nan)
                    mode_full = failure_mode(oracle)
                    for k in cfg.ks:
                        kk = _sample_k(rng, b_pool, y, k)
                        if kk is None:
                            continue
                        Xk, yk = X[kk], y[kk]
                        mk = DomMonitor.fit(Xk, yk)
                        sk = src.score(Xk)
                        pooled = DomMonitor.fit(np.concatenate([X[a_tr], Xk]), np.concatenate([y[a_tr], yk]))
                        acc = {
                            "none": acc_none,
                            "recalibrate": acc_on_b(src.w, float(src.w @ mk.midpoint)),
                            "retrain": acc_on_b(mk.w, mk.threshold),
                            "pool": acc_on_b(pooled.w, pooled.threshold),
                        }
                        dk = _dprime(sk, yk)
                        pk, nk = sk[yk == 1], sk[yk == 0]
                        sd_k = np.sqrt((pk.var(ddof=1) + nk.var(ddof=1)) / 2) if min(len(pk), len(nk)) > 1 else np.nan
                        shift = float(src.w @ (mk.midpoint - src.midpoint))
                        res = TransferResult(
                            auroc_a=auroc_a, auroc_b=auroc(pk, nk), acc_a=acc_a,
                            acc_b_fixed=balanced_accuracy(pk, nk, src.threshold),
                            acc_b_recal=balanced_accuracy(pk, nk, float(src.w @ mk.midpoint)),
                            cos=cosine(src.v, mk.v), delta=shift / max(np.linalg.norm(src.v), 1e-12),
                            delta_sigma=shift / sd_k if sd_k and sd_k > 0 else np.nan,
                            dprime_a=dprime_a, dprime_b=dk,
                            dprime_ratio=dk / dprime_a if dprime_a > 0 else np.nan, norm_ratio=np.nan)
                        best = max(acc.values())
                        out.append({
                            "layer": layer, "repeat": rep, "target": target, "nuisance": nuis,
                            "source": a, "target_level": b, "k": k,
                            **{f"acc_{f}": v for f, v in acc.items()},
                            "best_fix": max(acc, key=acc.get),
                            "recal_enough": int(acc["recalibrate"] >= best - cfg.tolerance),
                            "acc_a": acc_a, "auroc_a": auroc_a,
                            "cos_k": res.cos, "delta_k": res.delta,
                            "delta_sigma_abs_k": abs(res.delta_sigma),
                            "dprime_ratio_k": res.dprime_ratio,
                            "auroc_k": res.auroc_b, "auroc_drop_k": auroc_a - res.auroc_b,
                            "acc_none_k": res.acc_b_fixed,
                            "mode_k": failure_mode(res), "mode_full": mode_full,
                        })
    return out


def run_h5(acts: np.ndarray, meta: dict, prompts: pd.DataFrame, cfg: H5Config,
           n_jobs: int = -1) -> pd.DataFrame:
    from joblib import Parallel, delayed

    n_layers = acts.shape[1]
    layers = list(range(cfg.layer_stride // 2, n_layers, cfg.layer_stride)) or [n_layers // 2]
    p = meta["positions"].index(cfg.position)
    main = rows_for(prompts, None)

    def one(layer):
        X = preprocess(np.asarray(acts[:, layer, p], dtype=np.float32), cfg.preprocess, main)
        return h5_layer(X, prompts, layer, cfg)

    res = Parallel(n_jobs=n_jobs)(delayed(one)(l) for l in layers)
    df = pd.DataFrame([r for rr in res for r in rr])
    if len(df):
        df.insert(0, "model", meta["model_key"])
        df["depth"] = df.layer / (n_layers - 1)
    return df


# ----------------------------------------------------------------- summary


def _cv_auroc(df: pd.DataFrame, cols: list[str], n_splits: int = 5, seed: int = 0) -> float:
    """Cross-validated AUROC of a logistic model on `cols` for predicting
    recal_enough, holding out whole shifts."""
    from sklearn.linear_model import LogisticRegression
    from sklearn.model_selection import GroupKFold
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler

    d = df.dropna(subset=cols)
    y = d.recal_enough.to_numpy()
    if len(set(y)) < 2 or len(d) < 20:
        return np.nan
    g = d[["model", "target", "nuisance", "source", "target_level"]].astype(str).agg("|".join, axis=1)
    n = min(n_splits, g.nunique())
    s = np.zeros(len(d))
    for tr, te in GroupKFold(n_splits=n).split(d, y, g):
        if len(set(y[tr])) < 2:
            s[te] = 0.5
            continue
        clf = make_pipeline(StandardScaler(), LogisticRegression(max_iter=2000))
        clf.fit(d[cols].to_numpy()[tr], y[tr])
        s[te] = clf.predict_proba(d[cols].to_numpy()[te])[:, 1]
    return auroc(s[y == 1], s[y == 0])


def summarise_h5(df: pd.DataFrame) -> pd.DataFrame:
    """Per model (and pooled) x target x k: how well each diagnostic predicts
    whether recalibration is enough, and the accuracy you get by following
    it, vs fixed policies and the oracle."""
    rows = []
    scopes = [("all models", df)] + [(m, g) for m, g in df.groupby("model")]
    for scope, d0 in scopes:
        for (target, k), d in d0.groupby(["target", "k"]):
            base = {"scope": scope, "target": target, "k": k, "n_shifts": len(d),
                    "recal_enough_rate": d.recal_enough.mean(),
                    "acc_always_none": d.acc_none.mean(),
                    "acc_always_recalibrate": d.acc_recalibrate.mean(),
                    "acc_always_retrain": d.acc_retrain.mean(),
                    "acc_always_pool": d.acc_pool.mean(),
                    "acc_oracle": d[[f"acc_{f}" for f in FIXES]].max(axis=1).mean()}
            # rule from the failure-mode label: recalibrate if the k-shot label says the
            # ranking survived (transfers / translation), otherwise pool
            use_recal = d.mode_k.isin(["transfers", "translation"])
            base["acc_follow_decomposition_rule"] = np.where(
                use_recal, d.acc_recalibrate, d.acc_pool).mean()
            for name, cols in FEATURE_SETS.items():
                base[f"pred_auroc[{name}]"] = _cv_auroc(d, cols)
            rows.append(base)
    return pd.DataFrame(rows)
