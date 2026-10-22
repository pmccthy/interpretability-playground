"""Geometry-of-abstraction metrics from Bernardi et al. (2020), "The
Geometry of Abstraction in the Hippocampus and Prefrontal Cortex": cross-
condition generalisation performance (CCGP), parallelism score (PS), and
shattering dimensionality (SD), plus a null distribution over balanced
dichotomies of a set of task conditions.

A "condition" is one combination of task-feature levels (e.g. one cell of a
factorial design, such as sentiment x topic x tense). Conditions are
identified by small integers 0..C-1; `condition_ids` maps each sample
(trial/prompt) to its condition. A "dichotomy" is a balanced binary
partition of the C conditions into two equal-sized groups -- e.g. the
sentiment dichotomy groups all positive-sentiment conditions against all
negative-sentiment ones, regardless of topic or tense.
"""

from __future__ import annotations

import math
from itertools import combinations, permutations
from typing import Iterable, Sequence

import numpy as np

from interplib.probes import cv_accuracy, make_probe, transfer_accuracy

Dichotomy = tuple[frozenset[int], frozenset[int]]


def enumerate_balanced_dichotomies(n_conditions: int) -> list[Dichotomy]:
    """All balanced (equal-size) binary partitions of range(n_conditions).

    Canonicalised so condition 0 is always in the first group, so each
    partition {A, B} appears once (not once as (A, B) and once as (B, A)).
    For n_conditions=8 this returns C(8,4)/2 = 35 dichotomies, matching
    Bernardi et al.'s count for a 3-binary-feature design.
    """
    if n_conditions % 2 != 0:
        raise ValueError("n_conditions must be even for a balanced dichotomy")
    k = n_conditions // 2
    rest = list(range(1, n_conditions))
    out = []
    for combo in combinations(rest, k - 1):
        group0 = frozenset((0,) + combo)
        group1 = frozenset(set(range(n_conditions)) - group0)
        out.append((group0, group1))
    return out


def factorial_matched_pairs(n_bits: int, bit_index: int) -> list[tuple[int, int]]:
    """Pairs of conditions in a 2**n_bits factorial design that differ only
    in `bit_index`, holding every other feature fixed -- the "coding vector"
    endpoints used by `parallelism_score_matched` when the conditions come
    from a known factorial design (rather than needing a search).

    Conditions are indexed as sum(bit_i * 2**(n_bits-1-i)) for i in
    range(n_bits), i.e. bit 0 is the most-significant feature. This matches
    the convention used by projects/abstraction_metrics/dataset.py. Returns
    (low, high) pairs where `low` has bit_index=0 and `high` has bit_index=1.
    """
    pairs = []
    other_bits = [b for b in range(n_bits) if b != bit_index]
    for combo in range(2 ** (n_bits - 1)):
        bits = [0] * n_bits
        for i, b in enumerate(other_bits):
            bits[b] = (combo >> i) & 1
        bits[bit_index] = 0
        low = sum(v << (n_bits - 1 - i) for i, v in enumerate(bits))
        bits[bit_index] = 1
        high = sum(v << (n_bits - 1 - i) for i, v in enumerate(bits))
        pairs.append((low, high))
    return pairs


def ccgp(
    X: np.ndarray,
    condition_ids: np.ndarray,
    class0_conditions: Iterable[int],
    class1_conditions: Iterable[int],
    C: float = 1.0,
    max_pairs: int | None = None,
    seed: int = 0,
) -> float:
    """Cross-condition generalisation performance for one dichotomy.

    For every way of holding out one condition from each class, train a
    linear probe on the *other* conditions (labelled by class) and test on
    the held-out pair; CCGP is the mean held-out accuracy. The decoder never
    sees activity from the held-out conditions during training, so success
    requires the class boundary to generalise across conditions -- not just
    be linearly decodable within them. This is the condition-level analogue
    of the desert_arctic-style cross-context transfer in value_coding, but
    computed over an arbitrary balanced dichotomy of conditions rather than
    just "the other context".
    """
    class0_conditions = list(class0_conditions)
    class1_conditions = list(class1_conditions)
    all_conditions = set(class0_conditions) | set(class1_conditions)
    class1_set = set(class1_conditions)

    pairs = [(c0, c1) for c0 in class0_conditions for c1 in class1_conditions]
    if max_pairs is not None and len(pairs) > max_pairs:
        rng = np.random.default_rng(seed)
        idx = rng.choice(len(pairs), size=max_pairs, replace=False)
        pairs = [pairs[i] for i in idx]

    y_full = np.isin(condition_ids, list(class1_set)).astype(int)
    accs = []
    for c0, c1 in pairs:
        train_conditions = all_conditions - {c0, c1}
        train_mask = np.isin(condition_ids, list(train_conditions))
        test_mask = np.isin(condition_ids, [c0, c1])
        if train_mask.sum() == 0 or test_mask.sum() == 0:
            continue
        probe = make_probe(C)
        probe.fit(X[train_mask], y_full[train_mask])
        accs.append(probe.score(X[test_mask], y_full[test_mask]))
    return float(np.mean(accs)) if accs else float("nan")


def _coding_vectors(X: np.ndarray, condition_ids: np.ndarray,
                     pairs: Sequence[tuple[int, int]]) -> np.ndarray:
    vecs = []
    for lo, hi in pairs:
        mu_lo = X[condition_ids == lo].mean(axis=0)
        mu_hi = X[condition_ids == hi].mean(axis=0)
        vecs.append(mu_hi - mu_lo)
    return np.stack(vecs)


def _mean_pairwise_cosine(vecs: np.ndarray) -> float:
    norm = vecs / np.linalg.norm(vecs, axis=1, keepdims=True).clip(min=1e-12)
    sims = norm @ norm.T
    iu = np.triu_indices(len(vecs), k=1)
    return float(sims[iu].mean())


def parallelism_score_matched(
    X: np.ndarray, condition_ids: np.ndarray,
    matched_pairs: Sequence[tuple[int, int]],
) -> float:
    """Parallelism score using an a-priori matching of conditions (e.g. from
    known factorial structure -- see `factorial_matched_pairs`).

    Each matched pair (lo, hi) gives one "coding vector" (centroid(hi) -
    centroid(lo)) for the dichotomy feature, holding the other features
    fixed. PS is the mean pairwise cosine similarity between these coding
    vectors: 1 = perfectly parallel (abstract/factorised), 0 = orthogonal
    on average, -1 = anti-parallel.
    """
    vecs = _coding_vectors(X, condition_ids, matched_pairs)
    if len(vecs) < 2:
        return float("nan")
    return _mean_pairwise_cosine(vecs)


def parallelism_score_search(
    X: np.ndarray,
    condition_ids: np.ndarray,
    class0_conditions: Iterable[int],
    class1_conditions: Iterable[int],
    max_perms: int = 5000,
    seed: int = 0,
) -> float:
    """Parallelism score without assuming a known matching between the two
    classes' conditions: search over bijections class0 <-> class1 for the
    one maximising mean pairwise cosine of the induced coding vectors, as
    in Bernardi et al.'s original definition (used when conditions aren't
    organised by a known factorial design, or as a cross-check on
    `parallelism_score_matched`). Brute-forces all k! bijections when
    small enough, otherwise samples `max_perms` random ones.
    """
    class0_conditions = list(class0_conditions)
    class1_conditions = list(class1_conditions)
    k = len(class0_conditions)
    assert k == len(class1_conditions), "dichotomy must be balanced"

    if math.factorial(k) <= max_perms:
        perms: Iterable[Sequence[int]] = permutations(class1_conditions)
    else:
        rng = np.random.default_rng(seed)
        perms = (rng.permutation(class1_conditions) for _ in range(max_perms))

    best = -np.inf
    for perm in perms:
        pairs = list(zip(class0_conditions, perm))
        vecs = _coding_vectors(X, condition_ids, pairs)
        score = _mean_pairwise_cosine(vecs)
        if score > best:
            best = score
    return float(best)


def shattering_dimensionality(
    X: np.ndarray,
    condition_ids: np.ndarray,
    dichotomies: Sequence[Dichotomy] | None = None,
    C: float = 1.0,
    n_splits: int = 5,
    seed: int = 0,
) -> tuple[float, dict[Dichotomy, float]]:
    """Mean ordinary (within-condition-pool) cross-validated decoding
    accuracy across all balanced dichotomies of the conditions.

    Unlike CCGP, this uses standard shuffled CV (train/test trials can come
    from the same conditions), so it doesn't test cross-condition
    generalisation -- it tests linear separability. A high-dimensional or
    unstructured representation can shatter (linearly separate) almost
    every dichotomy, meaningful or not, so SD is a reference point: it's
    the accuracy a "boring" dichotomy typically gets, for comparing against
    the CCGP/PS of dichotomies you actually care about (see
    `dichotomy_percentile`).
    """
    n_conditions = int(condition_ids.max()) + 1
    if dichotomies is None:
        dichotomies = enumerate_balanced_dichotomies(n_conditions)

    per_dichotomy: dict[Dichotomy, float] = {}
    for group0, group1 in dichotomies:
        y = np.isin(condition_ids, list(group1)).astype(int)
        per_dichotomy[(group0, group1)] = cv_accuracy(
            X, y, C=C, n_splits=n_splits, seed=seed
        )
    mean_sd = float(np.mean(list(per_dichotomy.values())))
    return mean_sd, per_dichotomy


def bit(condition_id: int, bit_index: int, n_bits: int) -> int:
    """Value of feature `bit_index` for one condition id, under the
    convention condition_id = sum(bit_i * 2**(n_bits-1-i)) -- bit 0 is the
    most-significant feature (matches `factorial_matched_pairs`)."""
    shift = n_bits - 1 - bit_index
    return (condition_id >> shift) & 1


def bit_array(condition_ids: np.ndarray, bit_index: int, n_bits: int) -> np.ndarray:
    """Vectorised `bit` over an array of condition ids -- e.g. the per-
    sample label array for feature `bit_index`."""
    shift = n_bits - 1 - bit_index
    return (condition_ids >> shift) & 1


def class_conditions(bit_index: int, n_bits: int) -> tuple[list[int], list[int]]:
    """Conditions with feature `bit_index` = 0 vs. = 1."""
    n_conditions = 2**n_bits
    class0 = [c for c in range(n_conditions) if not bit(c, bit_index, n_bits)]
    class1 = [c for c in range(n_conditions) if bit(c, bit_index, n_bits)]
    return class0, class1


def nuisance_heldout_ccgp(
    X: np.ndarray, condition_ids: np.ndarray,
    feature_bit: int, nuisance_bit: int, n_bits: int, C: float = 1.0,
) -> float:
    """Train a `feature_bit` probe on every condition sharing one value of
    `nuisance_bit` (every other bit free), test on the other value of
    `nuisance_bit`; average both directions.

    Unlike `ccgp` (which leave-one-condition-pair-out over *all* remaining
    bits, blending every nuisance together), this holds every bit except
    `nuisance_bit` free in both train and test, so a drop in accuracy here
    is attributable to that one nuisance specifically -- e.g. "does a
    harmfulness probe trained in a deployment-framed context transfer to
    an evaluation-framed one" without that question being diluted by
    whatever other factors also vary in the design. First written ad hoc
    (hardcoded to one feature/nuisance pair) in projects/refusal_
    generalisation; generalised here once projects/safety_context_
    abstraction needed the same decomposition across a different pair of
    bits -- see the root README's "promote to interplib" rule.
    """
    assert feature_bit != nuisance_bit
    groups: dict[int, list[int]] = {0: [], 1: []}
    for c in range(2**n_bits):
        groups[bit(c, nuisance_bit, n_bits)].append(c)
    y = bit_array(condition_ids, feature_bit, n_bits)
    accs = []
    for train_val, test_val in ((0, 1), (1, 0)):
        train_mask = np.isin(condition_ids, groups[train_val])
        test_mask = np.isin(condition_ids, groups[test_val])
        accs.append(transfer_accuracy(
            X[train_mask], y[train_mask], X[test_mask], y[test_mask], C=C,
        ))
    return float(np.mean(accs))


def decomposed_parallelism_score(
    X: np.ndarray, condition_ids: np.ndarray,
    feature_bit: int, nuisance_bit: int, n_bits: int,
) -> float:
    """Parallelism score for `feature_bit`, restricted to the coding-vector
    pairs that differ in only `nuisance_bit` (every other bit matched).

    `factorial_matched_pairs(n_bits, feature_bit)` returns one coding
    vector per combination of the *other* `n_bits - 1` bits, ordered by
    `other_bits = [b for b in range(n_bits) if b != feature_bit]` (see its
    docstring). This groups those vectors by their value on every other
    bit except `nuisance_bit`, pairs up the two vectors within each group
    (which differ only in `nuisance_bit`), and averages their cosine
    similarity -- e.g. "does the harmfulness coding *direction* stay
    aligned when only the eval-awareness framing changes, holding every
    other designed factor fixed." NaN if `n_bits < 2` (no pairing
    possible). See `nuisance_heldout_ccgp` for the analogous CCGP
    decomposition and its reuse history.
    """
    assert feature_bit != nuisance_bit
    other_bits = [b for b in range(n_bits) if b != feature_bit]
    p = other_bits.index(nuisance_bit)
    pairs = factorial_matched_pairs(n_bits, feature_bit)
    vecs = _coding_vectors(X, condition_ids, pairs)
    norm = vecs / np.linalg.norm(vecs, axis=1, keepdims=True).clip(min=1e-12)

    n_other = len(other_bits)
    groups: dict[tuple[int, ...], dict[int, np.ndarray]] = {}
    for idx in range(len(pairs)):
        bits = [(idx >> i) & 1 for i in range(n_other)]
        free_key = tuple(b for i, b in enumerate(bits) if i != p)
        groups.setdefault(free_key, {})[bits[p]] = norm[idx]

    cosines = [
        float(np.dot(pair[0], pair[1]))
        for pair in groups.values() if 0 in pair and 1 in pair
    ]
    return float(np.mean(cosines)) if cosines else float("nan")


def dichotomy_percentile(observed: float, null_values: Sequence[float]) -> float:
    """Percentile rank of `observed` within `null_values` (e.g. CCGP or
    ordinary decoding accuracy for all *other* balanced dichotomies), in
    [0, 100]. 100 = the dichotomy of interest strictly beats every null
    dichotomy, 0 = it's strictly beaten by every one.

    Ties count as half a "win" (the standard mean/average-rank convention),
    not a loss: without this, a representation that shatters *every*
    dichotomy at ceiling (e.g. shattering_dimensionality ~= 1.0, common in
    high-dimensional/well-separated representations) would score 0 for
    every feature just because none of them strictly exceeds an already-
    perfect null, which misreads "nothing is unusual here" as "this
    feature is unusually badly coded".
    """
    null_values = np.asarray(list(null_values), dtype=float)
    wins = (null_values < observed).sum() + 0.5 * (null_values == observed).sum()
    return float(wins / len(null_values) * 100)
