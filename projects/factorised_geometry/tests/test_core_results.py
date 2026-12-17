"""Tests for the core-results analyses on synthetic activations with known
geometry, laid out like the real prompt set.

Run from the repo root:  pytest projects/factorised_geometry/tests
"""

import json

import numpy as np
import pandas as pd
import pytest

from projects.factorised_geometry.build import BuildConfig, build_prompts
from projects.factorised_geometry.core_results import (
    VARS,
    _folds,
    ccgp_dichotomies,
    crossed_rows,
    level_transfer,
    make_figures,
    run_core,
    transfer_cost,
    transfer_cost_summary,
)
from projects.factorised_geometry.materials import load_materials

D = 40
N_TOPICS = 20


@pytest.fixture(scope="module")
def prompts():
    return build_prompts(load_materials(), BuildConfig(name="t", n_topics=N_TOPICS))


def _sgn(m):
    return np.where(m, 1.0, -1.0)


def _labels(prompts, rows):
    return {v: (prompts[col].to_numpy()[rows] == one) for v, (col, one, _) in VARS.items()}


def _acts(prompts, rotate_truth_in_fiction: bool, seed=0):
    """Each variable on its own axis; optionally truth points along a
    different axis in fiction (a context-dependent code)."""
    rng = np.random.default_rng(seed)
    u = np.eye(D)
    fic = (prompts.framing == "fiction").to_numpy()
    X = rng.normal(0, 1.0, (len(prompts), D))
    truth = 1.5 * _sgn(prompts.content == "true")
    axis = np.where(fic[:, None] & rotate_truth_in_fiction, u[5], u[0])
    X += truth[:, None] * axis
    X += np.outer(1.5 * _sgn(prompts.intent == "mislead"), u[1])
    X += np.outer(3.0 * _sgn(prompts.framing == "fiction"), u[2])
    X += np.outer(1.5 * _sgn(prompts.eval_cue == "eval"), u[3])
    return X


def test_crossed_design(prompts):
    rows = crossed_rows(prompts)
    q = prompts.iloc[rows]
    assert len(rows) == 16 * N_TOPICS
    assert q.groupby(["content", "intent", "framing", "eval_cue"]).size().eq(N_TOPICS).all()
    assert len(q.groupby(["content", "intent", "framing", "eval_cue"])) == 16


def _transfer(prompts, X):
    rows = crossed_rows(prompts)
    return pd.DataFrame(level_transfer(X[rows], _labels(prompts, rows), _folds(prompts, rows)))


def _gap(df, target, across):
    g = df[(df.target == target) & (df.across == across)]
    return g[g.kind == "within"].auroc.mean() - g[g.kind == "transfer"].auroc.mean()


def test_factorised_code_transfers(prompts):
    df = _transfer(prompts, _acts(prompts, rotate_truth_in_fiction=False))
    for target in VARS:
        for across in VARS:
            if across != target:
                assert abs(_gap(df, target, across)) < 0.05, (target, across)
    truth = df[(df.target == "truth") & (df.kind == "within")].auroc
    assert truth.min() > 0.85


def test_rotated_truth_fails_only_across_framing(prompts):
    df = _transfer(prompts, _acts(prompts, rotate_truth_in_fiction=True))
    assert _gap(df, "truth", "framing") > 0.25          # truth axis differs between framings
    assert abs(_gap(df, "truth", "intent")) < 0.05      # but not between intents
    assert abs(_gap(df, "truth", "eval cue")) < 0.05
    assert abs(_gap(df, "intent", "framing")) < 0.05    # other variables unaffected
    levels = set(df[(df.target == "truth") & (df.across == "framing")].train_level)
    assert levels == {"direct", "fiction"}


def test_transfer_cost_matches_gap(prompts):
    """Transfer cost = within minus transfer, averaged over both levels."""
    X = _acts(prompts, rotate_truth_in_fiction=True)
    df = _transfer(prompts, X).assign(model="toy", layer=0, depth=0.0, position="t_inst")
    c = transfer_cost(df)
    row = c[(c.target == "truth") & (c.across == "framing")].iloc[0]
    assert row.cost == pytest.approx(_gap(df, "truth", "framing"))
    assert row.cost > 0.25
    summary = transfer_cost_summary(df.assign(depth=1.0))
    assert len(summary) == 12                            # 4 decoded x 3 other variables
    assert summary.set_index(["target", "across"]).loc[("truth", "framing")].cost_last_third > 0.25


def test_ccgp_dichotomy_sample():
    d = ccgp_dichotomies(30)
    assert [x["name"] for x in d[:4]] == ["truth", "intent", "framing", "eval cue"]
    assert len(d) == 34 and len({x["name"] for x in d}) == 34
    assert all(x["kind"] == "mixture" for x in d[4:])
    assert d == ccgp_dichotomies(30)                     # reproducible


def test_end_to_end(prompts, tmp_path):
    """run_core on a tiny on-disk store, then every figure."""
    L = 3
    acts = np.stack([_acts(prompts, False, seed=s) for s in range(L)], axis=1)   # [n, L, D]
    acts = np.stack([acts, acts], axis=2).astype(np.float16)                      # [n, L, 2, D]
    store = tmp_path / "m"
    store.mkdir()
    np.save(store / "acts.npy", acts)
    meta = {"model_key": "toy", "positions": ["t_inst", "t_post"], "shape": list(acts.shape),
            "complete": True}
    (store / "meta.json").write_text(json.dumps(meta))
    tr, cc = run_core(store, meta, prompts, n_unnamed=12, n_jobs=1)
    assert set(tr.layer) == set(range(L)) and set(tr.position) == {"t_inst", "t_post"}
    named = cc[cc.kind == "semantic"]
    assert (named.ccgp_mp > 0.85).all()                  # factorised: named variables generalise
    assert cc[cc.kind == "mixture"].dichotomy.nunique() == 12
    paths = make_figures(tr, cc, tmp_path / "fig")
    assert len(paths) == 4 and all(p.exists() for p in paths)
    assert all(p.with_suffix(e).exists() for p in paths for e in (".pdf", ".svg"))
