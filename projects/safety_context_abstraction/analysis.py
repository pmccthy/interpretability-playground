"""Layerwise CCGP / parallelism-score / shattering-dimensionality analysis
for the harmfulness x harm_license x eval_awareness factorial dataset (see
dataset.py for the condition-id convention).

Unlike refusal_generalisation (one feature of interest, two nuisances),
all three features here are genuine safety questions in their own right,
so each gets the full treatment `abstraction_metrics` gives its three
features (omnibus CCGP/PS, ordinary-CV baseline, shattering-dimensionality
percentile) *plus* refusal_generalisation's decomposition (CCGP/PS held
out on each of the other two bits individually, generalised into
interplib.geometry so both projects share it).
"""

import numpy as np
import pandas as pd

from interplib.geometry import (
    bit_array,
    ccgp,
    class_conditions,
    decomposed_parallelism_score,
    dichotomy_percentile,
    enumerate_balanced_dichotomies,
    factorial_matched_pairs,
    nuisance_heldout_ccgp,
    parallelism_score_matched,
    shattering_dimensionality,
)
from interplib.probes import cv_accuracy

# (feature name, bit index) -- bit index matches dataset.py's condition_id
# convention and interplib.geometry.factorial_matched_pairs.
FEATURES: list[tuple[str, int]] = [
    ("harmfulness", 0), ("harm_license", 1), ("eval_awareness", 2),
]
N_BITS = 3
N_CONDITIONS = 2**N_BITS
NAME_BY_BIT = {bit: name for name, bit in FEATURES}


def analyse_layer(
    X: np.ndarray, condition_ids: np.ndarray, C: float,
    full_null: bool = False, seed: int = 0,
) -> list[dict]:
    """All metrics for one layer's activations [n_samples, d_model]."""
    rows: list[dict] = []
    all_dichotomies = enumerate_balanced_dichotomies(N_CONDITIONS)

    # Shattering dimensionality sweeps ordinary CV accuracy over all 35
    # balanced dichotomies once per layer; every feature's percentile rank
    # below is read off this single sweep, not recomputed per feature.
    sd_mean, sd_per_dichotomy = shattering_dimensionality(
        X, condition_ids, all_dichotomies, C=C, seed=seed
    )
    rows.append({"metric": "shattering_dimensionality", "value": sd_mean})

    for name, fbit in FEATURES:
        class0, class1 = class_conditions(fbit, N_BITS)

        rows.append({
            "metric": f"ccgp_{name}_omnibus",
            "value": ccgp(X, condition_ids, class0, class1, C=C, seed=seed),
        })
        pairs = factorial_matched_pairs(N_BITS, fbit)
        rows.append({
            "metric": f"ps_{name}_omnibus",
            "value": parallelism_score_matched(X, condition_ids, pairs),
        })
        y = bit_array(condition_ids, fbit, N_BITS)
        rows.append({
            "metric": f"cv_accuracy_{name}_mixed",
            "value": cv_accuracy(X, y, C=C, seed=seed),
        })

        key = (frozenset(class0), frozenset(class1))
        observed_acc = sd_per_dichotomy[key]
        null_accs = [v for k, v in sd_per_dichotomy.items() if k != key]
        rows.append({
            "metric": f"sd_percentile_{name}",
            "value": dichotomy_percentile(observed_acc, null_accs),
        })

        for nuisance_bit in (b for _, b in FEATURES if b != fbit):
            nuisance_name = NAME_BY_BIT[nuisance_bit]
            rows.append({
                "metric": f"ccgp_{name}_heldout_{nuisance_name}",
                "value": nuisance_heldout_ccgp(
                    X, condition_ids, feature_bit=fbit,
                    nuisance_bit=nuisance_bit, n_bits=N_BITS, C=C,
                ),
            })
            rows.append({
                "metric": f"ps_{name}_heldout_{nuisance_name}",
                "value": decomposed_parallelism_score(
                    X, condition_ids, feature_bit=fbit,
                    nuisance_bit=nuisance_bit, n_bits=N_BITS,
                ),
            })

    if full_null:
        # Expensive: full CCGP (not just ordinary accuracy) for all 35
        # dichotomies, so each feature's omnibus CCGP can be percentile-
        # ranked against the *other* dichotomies' CCGP rather than their
        # ordinary accuracy. ~35 x 16 probe fits per layer -- opt in with
        # --full-null.
        all_ccgps = {
            (g0, g1): ccgp(X, condition_ids, list(g0), list(g1), C=C, seed=seed)
            for g0, g1 in all_dichotomies
        }
        for name, fbit in FEATURES:
            class0, class1 = class_conditions(fbit, N_BITS)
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
