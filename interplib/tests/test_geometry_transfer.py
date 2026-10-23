"""Tests for interplib.transfer and interplib.factorial on synthetic data
with known geometry: each failure mode is planted and must be recovered.

Run from the repo root:  pytest interplib/tests
"""

import numpy as np
import pandas as pd
import pytest

from interplib.factorial import (
    coding_vectors,
    parallelism_by_factor,
    parallelism_score,
    variance_fractions,
)
from interplib.transfer import auroc, failure_mode, split_half_cosine, transfer

D, N, NOISE = 40, 400, 1.0


def _context(rng, axis, offset=0.0, sep=2.0, n=N):
    """Binary classes at +/- sep/2 along `axis`, plus an offset along it."""
    y = np.repeat([1, 0], n // 2)
    X = rng.normal(0, NOISE, (n, D)) + np.outer(np.where(y == 1, sep / 2, -sep / 2) + offset, axis)
    return X, y


@pytest.fixture
def rng():
    return np.random.default_rng(0)


def _axes():
    e = np.eye(D)
    return e[0], e[1]


def test_auroc_basic():
    assert auroc(np.array([2.0, 3.0]), np.array([0.0, 1.0])) == 1.0
    assert auroc(np.array([0.0, 1.0]), np.array([2.0, 3.0])) == 0.0
    assert auroc(np.array([1.0]), np.array([1.0])) == 0.5


def test_identical_contexts_transfer(rng):
    u, _ = _axes()
    Xa, ya = _context(rng, u)
    Xt, yt = _context(rng, u)
    Xb, yb = _context(rng, u)
    r = transfer(Xa, ya, Xb, yb, Xt, yt)
    assert r.cos > 0.9 and abs(r.delta) < 0.15 and 0.8 < r.dprime_ratio < 1.25
    assert failure_mode(r) == "transfers"


def test_translation_detected(rng):
    u, _ = _axes()
    Xa, ya = _context(rng, u)
    Xt, yt = _context(rng, u)
    Xb, yb = _context(rng, u, offset=1.5)   # everything slides along the axis
    r = transfer(Xa, ya, Xb, yb, Xt, yt)
    assert r.cos > 0.9
    assert r.delta == pytest.approx(1.5 / 2.0, abs=0.15)   # offset / |v_A|
    assert abs(r.auroc_a - r.auroc_b) < 0.05               # ranking intact
    assert r.acc_b_fixed < r.acc_a - 0.1                   # threshold broken
    assert r.acc_b_recal > r.acc_b_fixed + 0.1             # recalibration fixes it
    assert failure_mode(r) == "translation"


def test_rotation_detected(rng):
    u, u2 = _axes()
    Xa, ya = _context(rng, u)
    Xt, yt = _context(rng, u)
    Xb, yb = _context(rng, u2)                             # coded on another axis
    r = transfer(Xa, ya, Xb, yb, Xt, yt)
    assert abs(r.cos) < 0.3 and r.auroc_b < 0.65
    assert failure_mode(r) == "rotation"


def test_shrinkage_detected(rng):
    u, _ = _axes()
    Xa, ya = _context(rng, u)
    Xt, yt = _context(rng, u)
    Xb, yb = _context(rng, u, sep=0.6)                     # parallel but weak
    r = transfer(Xa, ya, Xb, yb, Xt, yt)
    assert r.cos > 0.5 and r.dprime_ratio < 0.5
    assert failure_mode(r) == "shrinkage"


def test_split_half_ceiling_tracks_noise(rng):
    u, _ = _axes()
    X, y = _context(rng, u)
    groups = np.tile(np.arange(20), N // 20)
    clean = split_half_cosine(X, y, groups)
    Xn, yn = _context(rng, u, sep=0.3)
    noisy = split_half_cosine(Xn, yn, groups)
    assert clean > 0.8 and noisy < clean


# ---------------------------------------------------------------- factorial


def _design(levels=(("a", 2), ("b", 3), ("c", 2)), reps=10):
    rows = [dict(zip([n for n, _ in levels], combo), rep=r)
            for combo in np.ndindex(*[k for _, k in levels]) for r in range(reps)]
    return pd.DataFrame(rows)


def test_parallel_coding_scores_one(rng):
    df = _design()
    u = np.eye(D)[0]
    # target a coded along u in every context, plus context-specific offsets
    offsets = {k: rng.normal(0, 3, D) for k in df[["b", "c"]].drop_duplicates().itertuples(index=False)}
    X = np.stack([offsets[(r.b, r.c)] + 2 * r.a * u for r in df.itertuples()])
    X += rng.normal(0, 0.05, X.shape)
    y = df.a.to_numpy()
    _, vecs = coding_vectors(X, y, df[["b", "c"]])
    assert len(vecs) == 6
    assert parallelism_score(vecs) > 0.99
    assert parallelism_by_factor(X, y, df[["b", "c"]], "b") > 0.99


def test_conjunctive_coding_scores_zero(rng):
    df = _design()
    dirs = {k: rng.normal(0, 1, D) for k in df[["b", "c"]].drop_duplicates().itertuples(index=False)}
    X = np.stack([2 * r.a * dirs[(r.b, r.c)] for r in df.itertuples()]) + rng.normal(0, 0.05, (len(df), D))
    y = df.a.to_numpy()
    _, vecs = coding_vectors(X, y, df[["b", "c"]])
    assert abs(parallelism_score(vecs)) < 0.3


def test_parallelism_by_factor_isolates_one_factor(rng):
    """Coding direction changes with c but not with b."""
    df = _design()
    u, u2 = np.eye(D)[0], np.eye(D)[1]
    X = np.stack([2 * r.a * (u if r.c == 0 else u2) for r in df.itertuples()])
    X += rng.normal(0, 0.05, X.shape)
    y = df.a.to_numpy()
    assert parallelism_by_factor(X, y, df[["b", "c"]], "b") > 0.99
    assert abs(parallelism_by_factor(X, y, df[["b", "c"]], "c")) < 0.1


def test_variance_fractions_main_effect(rng):
    df = _design()
    X = np.outer(df.a, np.eye(D)[0]) * 5 + rng.normal(0, 0.01, (len(df), D))
    fr = variance_fractions(X, df[["a", "b", "c"]])
    assert fr[("a",)] > 0.98
    assert sum(fr.values()) == pytest.approx(1.0)


def test_variance_fractions_interaction(rng):
    df = _design(levels=(("a", 2), ("b", 2), ("c", 2)))
    sign = np.where(df.a == df.b, 1.0, -1.0)               # pure a x b interaction
    X = np.outer(sign, np.eye(D)[0]) * 5 + rng.normal(0, 0.01, (len(df), D))
    fr = variance_fractions(X, df[["a", "b", "c"]])
    assert fr[("a", "b")] > 0.98
    assert fr[("a",)] < 0.01 and fr[("b",)] < 0.01
