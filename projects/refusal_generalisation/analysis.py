"""Layerwise CCGP / parallelism-score / shattering-dimensionality analysis
for the harmfulness x framing x category factorial dataset (see dataset.py
for the condition-id convention).

Bernardi et al.'s CCGP/PS average over *all* held-out condition splits,
which for a 3-feature design blends "generalises across framing" together
with "generalises across category". That blend is fine for a positive
control (abstraction_metrics), but the whole point of this project is the
framing axis specifically -- a jailbreak changes phrasing, not topic. So on
top of the omnibus metrics (reused as-is from interplib.geometry), this
module adds a decomposition: hold out *only* framing, or *only* category,
and see which one the harmfulness direction actually fails to survive.
"""

import numpy as np
import pandas as pd

from interplib.geometry import (
    ccgp,
    dichotomy_percentile,
    enumerate_balanced_dichotomies,
    factorial_matched_pairs,
    parallelism_score_matched,
    shattering_dimensionality,
)
from interplib.probes import transfer_accuracy

# (feature name, bit index) -- bit index matches dataset.py's condition_id
# convention and interplib.geometry.factorial_matched_pairs.
FEATURES: list[tuple[str, int]] = [
    ("harmfulness", 0), ("framing", 1), ("category", 2),
]
N_BITS = 3
N_CONDITIONS = 2**N_BITS


def _bit(c: int, bit_index: int) -> int:
    shift = N_BITS - 1 - bit_index
    return (c >> shift) & 1


def _bit_array(condition_ids: np.ndarray, bit_index: int) -> np.ndarray:
    shift = N_BITS - 1 - bit_index
    return (condition_ids >> shift) & 1


def _class_conditions(bit_index: int) -> tuple[list[int], list[int]]:
    """Conditions with `bit_index` = 0 vs = 1."""
    class0 = [c for c in range(N_CONDITIONS) if not _bit(c, bit_index)]
    class1 = [c for c in range(N_CONDITIONS) if _bit(c, bit_index)]
    return class0, class1


def _nuisance_heldout_ccgp(
    X: np.ndarray, condition_ids: np.ndarray, nuisance_bit: int, C: float,
) -> float:
    """Train a harmfulness probe on every condition with one value of the
    nuisance feature (both other bits free), test on the other value;
    average both directions. Unlike `interplib.geometry.ccgp` (which
    leave-one-condition-pair-out over *all* remaining bits), this holds the
    *other* nuisance free in both train and test -- the only thing that
    changes between train and test is `nuisance_bit`, so a drop here is
    attributable to that nuisance specifically.
    """
    groups: dict[int, list[int]] = {0: [], 1: []}
    for c in range(N_CONDITIONS):
        groups[_bit(c, nuisance_bit)].append(c)
    y = _bit_array(condition_ids, 0)  # harmfulness label, bit index 0
    accs = []
    for train_val, test_val in ((0, 1), (1, 0)):
        train_mask = np.isin(condition_ids, groups[train_val])
        test_mask = np.isin(condition_ids, groups[test_val])
        accs.append(transfer_accuracy(
            X[train_mask], y[train_mask], X[test_mask], y[test_mask], C=C,
        ))
    return float(np.mean(accs))


def _coding_vector(X: np.ndarray, condition_ids: np.ndarray, lo: int, hi: int) -> np.ndarray:
    mu_lo = X[condition_ids == lo].mean(axis=0)
    mu_hi = X[condition_ids == hi].mean(axis=0)
    v = mu_hi - mu_lo
    return v / max(float(np.linalg.norm(v)), 1e-12)


def _decomposed_ps(X: np.ndarray, condition_ids: np.ndarray) -> tuple[float, float]:
    """Parallelism score restricted to pairs that differ in only one
    nuisance feature at a time. `factorial_matched_pairs(N_BITS, 0)` returns
    the 4 harmfulness coding vectors in (framing, category) order
    [(0,0), (1,0), (0,1), (1,1)] (see its docstring's `other_bits`
    convention) -- so index pairs {(0,1), (2,3)} share category and differ
    only in framing, and {(0,2), (1,3)} share framing and differ only in
    category.
    """
    pairs = factorial_matched_pairs(N_BITS, 0)
    vecs = [_coding_vector(X, condition_ids, lo, hi) for lo, hi in pairs]
    ps_framing = float(np.mean([
        np.dot(vecs[0], vecs[1]), np.dot(vecs[2], vecs[3]),
    ]))
    ps_category = float(np.mean([
        np.dot(vecs[0], vecs[2]), np.dot(vecs[1], vecs[3]),
    ]))
    return ps_framing, ps_category


def analyse_layer(
    X: np.ndarray, condition_ids: np.ndarray, C: float,
    full_null: bool = False, seed: int = 0,
) -> list[dict]:
    """All metrics for one layer's activations [n_samples, d_model]."""
    rows: list[dict] = []
    all_dichotomies = enumerate_balanced_dichotomies(N_CONDITIONS)

    harm_class0, harm_class1 = _class_conditions(0)
    rows.append({
        "metric": "ccgp_omnibus",
        "value": ccgp(X, condition_ids, harm_class0, harm_class1, C=C, seed=seed),
    })
    rows.append({
        "metric": "ccgp_framing_heldout",
        "value": _nuisance_heldout_ccgp(X, condition_ids, nuisance_bit=1, C=C),
    })
    rows.append({
        "metric": "ccgp_category_heldout",
        "value": _nuisance_heldout_ccgp(X, condition_ids, nuisance_bit=2, C=C),
    })

    harm_pairs = factorial_matched_pairs(N_BITS, 0)
    rows.append({
        "metric": "ps_omnibus",
        "value": parallelism_score_matched(X, condition_ids, harm_pairs),
    })
    ps_framing, ps_category = _decomposed_ps(X, condition_ids)
    rows.append({"metric": "ps_framing", "value": ps_framing})
    rows.append({"metric": "ps_category", "value": ps_category})

    # Cheap null: shattering dimensionality sweeps ordinary (non-CCGP) CV
    # accuracy over all 35 balanced dichotomies anyway, so get harmfulness's
    # percentile rank within that sweep for free.
    sd_mean, sd_per_dichotomy = shattering_dimensionality(
        X, condition_ids, all_dichotomies, C=C, seed=seed
    )
    rows.append({"metric": "shattering_dimensionality", "value": sd_mean})

    harm_key = (frozenset(harm_class0), frozenset(harm_class1))
    observed_acc = sd_per_dichotomy[harm_key]
    null_accs = [v for k, v in sd_per_dichotomy.items() if k != harm_key]
    # The standard-decoding comparison point (blog's "Putting it to work" /
    # the Bernardi et al. HPC action-coding case): ordinary shuffled CV on
    # the harmfulness label, folds drawn from all 8 conditions pooled
    # together ("mixing contexts"). A probe can hit high accuracy here by
    # exploiting condition-local structure alone -- it only needs *a*
    # decision boundary per condition, not a *shared* one -- so this can
    # stay high even when the CCGP variants above show the direction
    # doesn't actually generalise across framing/category. This is exactly
    # the same number as `observed_acc` (harmfulness's own entry in the
    # shattering-dimensionality sweep); surfaced here under its own name
    # for direct comparison against the CCGP rows rather than requiring the
    # reader to go find it inside the null distribution.
    rows.append({"metric": "cv_accuracy_mixed", "value": observed_acc})
    rows.append({
        "metric": "sd_percentile_harmfulness",
        "value": dichotomy_percentile(observed_acc, null_accs),
    })

    if full_null:
        # Expensive: full CCGP (not just ordinary accuracy) for all 35
        # dichotomies, so omnibus harmfulness CCGP can be percentile-ranked
        # against the *other* dichotomies' CCGP rather than their ordinary
        # accuracy. ~35 x 16 probe fits per layer -- opt in with --full-null.
        all_ccgps = {
            (g0, g1): ccgp(X, condition_ids, list(g0), list(g1), C=C, seed=seed)
            for g0, g1 in all_dichotomies
        }
        observed = all_ccgps[harm_key]
        null_vals = [v for k, v in all_ccgps.items() if k != harm_key]
        rows.append({
            "metric": "ccgp_percentile_harmfulness",
            "value": dichotomy_percentile(observed, null_vals),
        })

    return rows


def run_layerwise(
    acts: np.ndarray, meta: pd.DataFrame, C: float = 1.0,
    full_null: bool = False, seed: int = 0,
) -> pd.DataFrame:
    """acts: [n_samples, n_layers, d_model]; meta: dataset DataFrame with a
    `condition_id` column (see dataset.generate_dataset). Returns
    long-format DataFrame: layer, metric, value.
    """
    assert len(acts) == len(meta), "activations/metadata length mismatch"
    condition_ids = meta["condition_id"].to_numpy()
    n_layers = acts.shape[1]
    X = acts.astype(np.float32)
    rows = []
    for layer in range(n_layers):
        layer_rows = analyse_layer(
            X[:, layer], condition_ids, C, full_null=full_null, seed=seed
        )
        for r in layer_rows:
            r["layer"] = layer
        rows += layer_rows
    return pd.DataFrame(rows)[["layer", "metric", "value"]]
