"""Project-specific probe analyses, per context pair and per layer.

Item-identity leakage control: each item appears in many templated prompts,
so a probe evaluated on seen items can succeed by memorising item identity
rather than reading value. Therefore:

- within-context decoding uses item-grouped CV (test items unseen in training);
- cross-context decoding comes in two flavours:
    * same items   -- diagnostic: under item coding this falls BELOW chance,
                      because every item's value label flips between contexts;
    * unseen items -- the strict factorisation test, uncontaminated by item
                      identity (train ctx A on one item subset, test ctx B on
                      the complementary subset).
"""

import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler

from interplib.probes import (
    angle_deg,
    cv_accuracy,
    fit_weights,
    group_cv_accuracy,
    make_probe,
    transfer_accuracy,
)


def cross_context_cross_item(X_tr, y_tr, g_tr, X_te, y_te, g_te, C: float,
                             n_splits: int = 5, seed: int = 0) -> float:
    """Train in one context, test in the other on held-out items."""
    rng = np.random.default_rng(seed)
    items = rng.permutation(np.unique(np.concatenate([g_tr, g_te])))
    accs = []
    for fold_items in np.array_split(items, n_splits):
        tr = ~np.isin(g_tr, fold_items)
        te = np.isin(g_te, fold_items)
        accs.append(make_probe(C).fit(X_tr[tr], y_tr[tr]).score(X_te[te], y_te[te]))
    return float(np.mean(accs))


def analyse_pair_layer(X1, y1, g1, X2, y2, g2, C: float) -> dict[str, float]:
    """All metrics for one (context pair, layer).

    X/y/g: activations, value labels, item identities; 1 = context 0,
    2 = context 1.
    """
    res = {}
    # within-context, generalising across items
    res["within_ctx0"] = group_cv_accuracy(X1, y1, g1, C)
    res["within_ctx1"] = group_cv_accuracy(X2, y2, g2, C)

    # cross-context, same items (item-coding diagnostic)
    res["cross_same_0to1"] = transfer_accuracy(X1, y1, X2, y2, C)
    res["cross_same_1to0"] = transfer_accuracy(X2, y2, X1, y1, C)

    # cross-context, unseen items (strict factorisation test)
    res["cross_xitem_0to1"] = cross_context_cross_item(X1, y1, g1, X2, y2, g2, C)
    res["cross_xitem_1to0"] = cross_context_cross_item(X2, y2, g2, X1, y1, g1, C)

    # decoder angle: shared standardisation so the two weight vectors live
    # in the same basis
    scaler = StandardScaler().fit(np.vstack([X1, X2]))
    w1 = fit_weights(scaler.transform(X1), y1, C)
    w2 = fit_weights(scaler.transform(X2), y2, C)
    res["decoder_angle_deg"] = angle_deg(w1, w2)

    # control: decode context identity
    Xc = np.vstack([X1, X2])
    yc = np.concatenate([np.zeros(len(X1)), np.ones(len(X2))])
    res["context_decoding"] = cv_accuracy(Xc, yc, C)
    return res


def run_layerwise(acts: np.ndarray, meta: pd.DataFrame, C: float = 1.0) -> pd.DataFrame:
    """acts: [n_samples, n_layers, d_model]; meta: dataset DataFrame.

    Returns long-format DataFrame: pair, layer, metric, value.
    """
    assert len(acts) == len(meta), "activations/metadata length mismatch"
    n_layers = acts.shape[1]
    X = acts.astype(np.float32)
    rows = []
    for pair in meta["pair"].unique():
        m0 = (meta["pair"] == pair) & (meta["context_idx"] == 0)
        m1 = (meta["pair"] == pair) & (meta["context_idx"] == 1)
        y1 = meta.loc[m0, "value"].to_numpy()
        y2 = meta.loc[m1, "value"].to_numpy()
        g1 = meta.loc[m0, "item"].to_numpy()
        g2 = meta.loc[m1, "item"].to_numpy()
        for layer in range(n_layers):
            res = analyse_pair_layer(
                X[m0.to_numpy(), layer], y1, g1, X[m1.to_numpy(), layer], y2, g2, C
            )
            rows += [
                {"pair": pair, "layer": layer, "metric": k, "value": v}
                for k, v in res.items()
            ]
    return pd.DataFrame(rows)
