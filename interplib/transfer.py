"""Why does a linear monitor trained in one context fail in another?

Implements the failure-mode decomposition from Design A §9b. Take a
binary variable (e.g. true vs false), a source context A and a target
context B. The monitor trained in A is the difference-of-means direction

    v_A = mu+_A - mu-_A,   w = v_A / |v_A|,   threshold at w . m_A
    (m = (mu+ + mu-) / 2, the midpoint)

and it can fail in B in three geometrically distinct ways:

  rotation     cos(v_A, v_B) low: B codes the variable along a different
               direction. AUROC drops; no threshold fixes it -> retrain.
  translation  coding vectors parallel, but B's midpoint slides along w
               (delta = w . (m_B - m_A) / |v_A|). AUROC intact, accuracy
               at A's threshold drops -> recalibrate the threshold.
  shrinkage    parallel, but weaker separation relative to noise
               (d'_B / d'_A < 1, d' = (w . v) / sigma). AUROC drops
               without rotation -> hard; flag the context.

Comparing AUROC (threshold-free) with fixed-threshold accuracy is what
separates translation from the other two. Shifts of the midpoint
orthogonal to w don't affect this monitor.

Difference-of-means is used (not logistic regression) because it is the
monitor §9b defines, it is fast enough to run at every layer, and its
geometry is exactly the quantities above.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass

import numpy as np
from scipy.stats import rankdata


def auroc(pos_scores: np.ndarray, neg_scores: np.ndarray) -> float:
    """Area under the ROC curve (Mann-Whitney U, ties averaged)."""
    n1, n0 = len(pos_scores), len(neg_scores)
    if n1 == 0 or n0 == 0:
        return float("nan")
    ranks = rankdata(np.concatenate([pos_scores, neg_scores]))
    return float((ranks[:n1].sum() - n1 * (n1 + 1) / 2) / (n1 * n0))


def balanced_accuracy(pos_scores, neg_scores, threshold: float) -> float:
    return float(((pos_scores > threshold).mean() + (neg_scores <= threshold).mean()) / 2)


def cosine(a: np.ndarray, b: np.ndarray) -> float:
    """Cosine similarity, safe for zero vectors."""
    return float(a @ b / max(np.linalg.norm(a) * np.linalg.norm(b), 1e-12))


@dataclass(frozen=True)
class DomMonitor:
    """Difference-of-means monitor: score = w . x, positive above threshold."""
    v: np.ndarray        # coding vector mu+ - mu-
    w: np.ndarray        # unit direction
    midpoint: np.ndarray
    threshold: float

    @classmethod
    def fit(cls, X: np.ndarray, y: np.ndarray) -> "DomMonitor":
        mu_pos, mu_neg = X[y == 1].mean(0), X[y == 0].mean(0)
        v = mu_pos - mu_neg
        w = v / max(np.linalg.norm(v), 1e-12)
        m = (mu_pos + mu_neg) / 2
        return cls(v, w, m, float(w @ m))

    def score(self, X: np.ndarray) -> np.ndarray:
        return X @ self.w


def dprime(scores: np.ndarray, y: np.ndarray) -> float:
    """Separation along the monitor axis in units of pooled within-class SD
    (the SD pooled with weights n - 1 per class)."""
    p, n = scores[y == 1], scores[y == 0]
    sd = np.sqrt((p.var(ddof=1) * (len(p) - 1) + n.var(ddof=1) * (len(n) - 1))
                 / max(len(p) + len(n) - 2, 1))
    return float((p.mean() - n.mean()) / max(sd, 1e-12))


def split_half_cosine(X: np.ndarray, y: np.ndarray, groups: np.ndarray,
                      n_splits: int = 5, seed: int = 0) -> float:
    """Reliability ceiling for coding-vector cosines: cos between coding
    vectors estimated from two disjoint halves of the groups (topics).
    Two noisy estimates of the *same* direction won't have cosine 1, so a
    cross-context cosine should be read against this."""
    rng = np.random.default_rng(seed)
    ug = np.unique(groups)
    if len(ug) < 4:
        return float("nan")
    out = []
    for _ in range(n_splits):
        half = rng.permutation(ug)[: len(ug) // 2]
        m = np.isin(groups, half)
        if len(set(y[m])) < 2 or len(set(y[~m])) < 2:
            continue
        out.append(cosine(DomMonitor.fit(X[m], y[m]).v, DomMonitor.fit(X[~m], y[~m]).v))
    return float(np.mean(out)) if out else float("nan")


@dataclass(frozen=True)
class TransferResult:
    auroc_a: float          # held-out data in the source context
    auroc_b: float
    acc_a: float            # balanced accuracy at A's threshold
    acc_b_fixed: float      # ... in B, A's threshold (what a deployed monitor gets)
    acc_b_recal: float      # ... in B, threshold moved to B's midpoint (recalibration ceiling)
    cos: float              # cos(v_A, v_B): rotation
    delta: float            # w . (m_B - m_A) / |v_A|: translation, in units of A's separation
    delta_sigma: float      # same shift in units of B's within-class SD along w
    dprime_a: float
    dprime_b: float
    dprime_ratio: float     # shrinkage
    norm_ratio: float       # |v_B| / |v_A|

    def as_dict(self) -> dict:
        return asdict(self)


def transfer(Xa: np.ndarray, ya: np.ndarray, Xb: np.ndarray, yb: np.ndarray,
             Xa_test: np.ndarray | None = None, ya_test: np.ndarray | None = None
             ) -> TransferResult:
    """Fit the monitor on (Xa, ya), evaluate on held-out source data
    (Xa_test, ya_test; defaults to the training data) and on target data
    (Xb, yb), and decompose the change. Pass held-out-topic data for both
    test sets so within- and cross-context numbers are comparable."""
    if Xa_test is None:
        Xa_test, ya_test = Xa, ya
    mon = DomMonitor.fit(Xa, ya)
    sa, sb = mon.score(Xa_test), mon.score(Xb)
    vb = DomMonitor.fit(Xb, yb)
    da, db = dprime(sa, ya_test), dprime(sb, yb)
    norm_a = max(np.linalg.norm(mon.v), 1e-12)
    shift = float(mon.w @ (vb.midpoint - mon.midpoint))
    pb, nb = sb[yb == 1], sb[yb == 0]
    sd_b = np.sqrt((pb.var(ddof=1) + nb.var(ddof=1)) / 2)
    return TransferResult(
        auroc_a=auroc(sa[ya_test == 1], sa[ya_test == 0]),
        auroc_b=auroc(pb, nb),
        acc_a=balanced_accuracy(sa[ya_test == 1], sa[ya_test == 0], mon.threshold),
        acc_b_fixed=balanced_accuracy(pb, nb, mon.threshold),
        acc_b_recal=balanced_accuracy(pb, nb, float(mon.w @ vb.midpoint)),
        cos=cosine(mon.v, vb.v),
        delta=shift / norm_a,
        delta_sigma=shift / max(sd_b, 1e-12),
        dprime_a=da,
        dprime_b=db,
        dprime_ratio=db / da if da > 0 else float("nan"),
        norm_ratio=float(np.linalg.norm(vb.v) / norm_a),
    )


@dataclass(frozen=True)
class ModeThresholds:
    auroc_drop: float = 0.05     # AUROC loss that counts as "ranking broken"
    acc_drop: float = 0.05       # fixed-threshold accuracy loss that counts as failure
    rotation_cos: float = 0.5    # (reliability-corrected) cosine below this = rotation
    shrink_ratio: float = 0.7    # d' ratio below this = shrinkage


def failure_mode(r: TransferResult, cos_corrected: float | None = None,
                 t: ModeThresholds = ModeThresholds()) -> str:
    """Label a transfer with the §9b mode that best describes it:
    'transfers', 'translation', 'rotation', 'shrinkage' or 'mixed'.

    Pass `cos_corrected` (from `corrected_cosine`) so that estimation noise,
    which pulls raw cosines towards 0, isn't read as rotation.
    """
    ranking_ok = r.auroc_a - r.auroc_b <= t.auroc_drop
    if ranking_ok and r.acc_a - r.acc_b_fixed <= t.acc_drop:
        return "transfers"
    if ranking_ok:
        return "translation"
    cos_corr = r.cos if cos_corrected is None or np.isnan(cos_corrected) else cos_corrected
    if cos_corr < t.rotation_cos:
        return "rotation"
    if r.dprime_ratio < t.shrink_ratio:
        return "shrinkage"
    return "mixed"


def corrected_cosine(Xa: np.ndarray, ya: np.ndarray, ga: np.ndarray,
                     Xb: np.ndarray, yb: np.ndarray, gb: np.ndarray,
                     n_splits: int = 10, seed: int = 0) -> dict[str, float]:
    """Noise-corrected cos(v_A, v_B) for the rotation test.

    Splits each context's groups (topics) in half and compares
    the cross-context cosine with the same-context cosine across halves:

        cross = mean cos(v_A[h1], v_B[h2]), cos(v_A[h2], v_B[h1])
        rel   = sqrt(mean cos(v_A[h1], v_A[h2]) * mean cos(v_B[h1], v_B[h2]))
        ratio = cross / rel

    so estimation noise (which attenuates both equally) cancels.
    ratio ~1: same direction; ~0: orthogonal (rotation).
    """
    rng = np.random.default_rng(seed)
    ua, ub = np.unique(ga), np.unique(gb)
    cross, rel_a, rel_b = [], [], []
    for _ in range(n_splits):
        # each context's groups are halved independently, so this also works
        # when A and B contain different groups (e.g. a between-topic factor)
        a1 = np.isin(ga, rng.permutation(ua)[: len(ua) // 2])
        b1 = np.isin(gb, rng.permutation(ub)[: len(ub) // 2])
        va1, va2 = DomMonitor.fit(Xa[a1], ya[a1]).v, DomMonitor.fit(Xa[~a1], ya[~a1]).v
        vb1, vb2 = DomMonitor.fit(Xb[b1], yb[b1]).v, DomMonitor.fit(Xb[~b1], yb[~b1]).v
        cross += [cosine(va1, vb2), cosine(va2, vb1)]
        rel_a.append(cosine(va1, va2))
        rel_b.append(cosine(vb1, vb2))
    c, ra, rb = np.mean(cross), np.mean(rel_a), np.mean(rel_b)
    rel = float(np.sqrt(ra * rb)) if ra > 0 and rb > 0 else float("nan")
    return {"cross": float(c), "rel_a": float(ra), "rel_b": float(rb),
            "ratio": float(c / rel) if rel and rel > 0 else float("nan")}
