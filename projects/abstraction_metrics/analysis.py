"""Layerwise CCGP / parallelism-score / shattering-dimensionality analysis
for the sentiment x topic x tense factorial dataset (see dataset.py for the
condition-id convention).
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

# (feature name, bit index) -- bit index matches dataset.py's condition_id
# convention and interplib.geometry.factorial_matched_pairs.
FEATURES: list[tuple[str, int]] = [("sentiment", 0), ("topic", 1), ("tense", 2)]
N_BITS = 3
N_CONDITIONS = 2**N_BITS


def _class_conditions(bit_index: int) -> tuple[list[int], list[int]]:
    """Conditions with `bit_index` = 0 vs = 1, under the dataset's
    condition_id = sum(bit_i * 2**(n_bits-1-i)) convention."""
    shift = N_BITS - 1 - bit_index
    class0 = [c for c in range(N_CONDITIONS) if not (c >> shift) & 1]
    class1 = [c for c in range(N_CONDITIONS) if (c >> shift) & 1]
    return class0, class1


def analyse_layer(
    X: np.ndarray, condition_ids: np.ndarray, C: float,
    full_null: bool = False, seed: int = 0,
) -> list[dict]:
    """All metrics for one layer's activations [n_samples, d_model]."""
    rows: list[dict] = []
    all_dichotomies = enumerate_balanced_dichotomies(N_CONDITIONS)

    for name, bit in FEATURES:
        class0, class1 = _class_conditions(bit)
        rows.append({
            "metric": f"ccgp_{name}",
            "value": ccgp(X, condition_ids, class0, class1, C=C, seed=seed),
        })
        pairs = factorial_matched_pairs(N_BITS, bit)
        rows.append({
            "metric": f"ps_{name}",
            "value": parallelism_score_matched(X, condition_ids, pairs),
        })

    # Cheap null: shattering dimensionality sweeps ordinary (non-CCGP) CV
    # accuracy over all 35 balanced dichotomies anyway, so get each main
    # feature's percentile rank within that sweep for free.
    sd_mean, sd_per_dichotomy = shattering_dimensionality(
        X, condition_ids, all_dichotomies, C=C, seed=seed
    )
    rows.append({"metric": "shattering_dimensionality", "value": sd_mean})

    for name, bit in FEATURES:
        class0, class1 = _class_conditions(bit)
        key = (frozenset(class0), frozenset(class1))
        observed_acc = sd_per_dichotomy[key]
        null_accs = [v for k, v in sd_per_dichotomy.items() if k != key]
        rows.append({
            "metric": f"sd_percentile_{name}",
            "value": dichotomy_percentile(observed_acc, null_accs),
        })

    if full_null:
        # Expensive: full CCGP (not just ordinary accuracy) for all 35
        # dichotomies, so each main feature's CCGP can be percentile-ranked
        # against the *other* dichotomies' CCGP rather than their ordinary
        # accuracy. ~35 x 16 probe fits per layer -- opt in with --full-null.
        all_ccgps = {
            (g0, g1): ccgp(X, condition_ids, list(g0), list(g1), C=C, seed=seed)
            for g0, g1 in all_dichotomies
        }
        for name, bit in FEATURES:
            class0, class1 = _class_conditions(bit)
            key = (frozenset(class0), frozenset(class1))
            observed = all_ccgps[key]
            null_vals = [v for k, v in all_ccgps.items() if k != key]
            rows.append({
                "metric": f"ccgp_percentile_{name}",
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
