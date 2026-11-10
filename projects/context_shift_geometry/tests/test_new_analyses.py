"""Tests for the H5 (predictive validity) and dichotomy (Bernardi CCGP /
shattering dimensionality) analyses, on synthetic activations with known
geometry laid out like the real prompt set.

Run from the repo root:  pytest projects/context_shift_geometry/tests
"""

import numpy as np
import pytest

from projects.context_shift_geometry.analysis import GROUP_COL, group_folds
from projects.context_shift_geometry.analysis_dichotomy import (
    N_COND,
    DichotomyConfig,
    condition_ids,
    dichotomy_layer,
    make_dichotomies,
    summarise_dichotomies,
)
from projects.context_shift_geometry.analysis_h5 import H5Config, h5_layer, summarise_h5
from projects.context_shift_geometry.build import BuildConfig, build_prompts
from projects.context_shift_geometry.materials import load_materials

D = 48


@pytest.fixture(scope="module")
def prompts():
    return build_prompts(load_materials(), BuildConfig(name="t", n_topics=20))


def _sgn(m):
    return np.where(m, 1.0, -1.0)


# --------------------------------------------------------------- dichotomies


def test_dichotomy_set():
    d = make_dichotomies(50, seed=0, n_random_balanced=30)
    kinds = [x["kind"] for x in d]
    assert kinds.count("semantic") == 4 and kinds.count("xor") == 6 and kinds.count("random") == 50
    assert kinds.count("random_balanced") == 30
    for x in d:                       # balanced nulls split every framing x eval block 2/2
        if x["kind"] == "random_balanced":
            for block in range(4):
                members = [c for c in range(N_COND) if (c & 3) == block]
                assert sum(c in x["class1"] for c in members) == 2
    assert all(len(x["class1"]) == N_COND // 2 for x in d)
    keys = {frozenset(x["class1"]) for x in d} | {frozenset(set(range(N_COND)) - set(x["class1"])) for x in d}
    assert len(keys) == 2 * len(d)          # no duplicates, complements included


def _run_dich(prompts, X_full):
    rows, cond = condition_ids(prompts)
    cfg = DichotomyConfig(n_random=60, max_pairs=8)
    fold_of = group_folds(prompts[GROUP_COL].to_numpy(), cfg.n_folds, 0)
    fold = np.array([fold_of[g] for g in prompts[GROUP_COL].to_numpy()[rows]])
    res = dichotomy_layer(X_full[rows], cond, fold, make_dichotomies(cfg.n_random, 0, 40), cfg, 0)
    import pandas as pd
    df = pd.DataFrame([{"model": "m", "position": "t_inst", "layer": 0, "depth": 0.0, **r} for r in res])
    return df, summarise_dichotomies(df)


def test_factorised_code(prompts):
    rng = np.random.default_rng(0)
    u = np.eye(D)
    X = rng.normal(0, 1.0, (len(prompts), D))
    for i, (col, one) in enumerate((("content", "true"), ("intent", "mislead"),
                                    ("framing", "fiction"), ("eval_cue", "eval"))):
        X += np.outer(2.0 * _sgn(prompts[col] == one), u[i])
    df, s = _run_dich(prompts, X)
    sem = s[s.kind == "semantic"].set_index("dichotomy")
    assert (sem.ccgp > 0.9).all() and (sem.ccgp_pct_vs_random > 95).all()
    assert (s[s.kind == "xor"].ccgp < 0.3).all()          # factorised: XORs don't generalise
    assert 0.3 < df[df.kind == "random"].ccgp.median() < 0.7
    # minimal-pair CCGP: real variables near 1, above the balanced null; XORs low
    assert (sem.ccgp_mp > 0.95).all() and (sem.mp_pct_vs_balanced > 95).all()
    assert (s[s.kind == "xor"].ccgp_mp < 0.3).all()


def test_minimal_pairs_fix_dominant_nuisance_artifact(prompts):
    """A huge framing effect plus a modest truth effect: all-pairs CCGP for
    truth is dragged towards/below chance by lopsided training sets, while
    minimal-pair CCGP recovers it."""
    rng = np.random.default_rng(5)
    u = np.eye(D)
    X = rng.normal(0, 1.0, (len(prompts), D))
    X += np.outer(1.0 * _sgn(prompts.content == "true"), u[0])
    X += np.outer(20.0 * _sgn(prompts.framing == "fiction"), u[1])
    _, s = _run_dich(prompts, X)
    truth = s[s.dichotomy == "truth"].iloc[0]
    assert truth.ccgp_mp > 0.75
    assert truth.ccgp_auroc < truth.ccgp_mp - 0.2


def test_conjunctive_code(prompts):
    """Random centroid per condition: everything decodable, nothing abstract."""
    rng = np.random.default_rng(1)
    rows, cond = condition_ids(prompts)
    centroids = rng.normal(0, 2.0, (N_COND, D))
    X = rng.normal(0, 1.0, (len(prompts), D))
    X[rows] += centroids[cond]
    df, s = _run_dich(prompts, X)
    assert df.decoding.mean() > 0.8                        # high shattering dimensionality
    sem = s[s.kind == "semantic"]
    assert (sem.ccgp_pct_vs_random < 99).all() or sem.ccgp.max() < 0.75


# ---------------------------------------------------------------------- H5


def _h5_acts(prompts):
    """truth: fiction translates it; intent: fiction rotates it."""
    rng = np.random.default_rng(2)
    u = np.eye(D)
    fic = (prompts.framing == "fiction").to_numpy()
    X = rng.normal(0, 1.0, (len(prompts), D))
    X += np.outer(2.0 * _sgn(prompts.content == "true"), u[1]) + np.outer(4.0 * fic, u[1])
    it = np.where(prompts.intent == "mislead", 2.0, np.where(prompts.intent == "inform", -2.0, 0))
    X += np.outer(it * ~fic, u[2]) + np.outer(it * fic, u[3])
    return X


def test_h5_fixes_match_planted_failures(prompts):
    import pandas as pd

    df = pd.DataFrame(h5_layer(_h5_acts(prompts), prompts, 0, H5Config(ks=(20,), repeats=2)))
    df["model"] = "m"
    tr = df[(df.target == "content") & (df.nuisance == "framing") & (df.source == "direct")
            & (df.target_level == "fiction")]
    assert (tr.acc_recalibrate > tr.acc_none + 0.15).all()          # translation: recalibrate
    assert tr.recal_enough.mean() >= 0.5
    rot = df[(df.target == "intent") & (df.nuisance == "framing") & (df.source == "direct")
             & (df.target_level == "fiction")]
    assert (rot.acc_retrain > rot.acc_recalibrate + 0.15).all()     # rotation: retrain
    assert rot.recal_enough.sum() == 0
    assert set(rot.mode_k) <= {"rotation", "mixed", "shrinkage"}

    summ = summarise_h5(df)
    row = summ[(summ.scope == "all models") & (summ.target == "intent")].iloc[0]
    assert row.acc_oracle >= max(row.acc_always_recalibrate, row.acc_always_pool) - 1e-9


# ------------------------------------------------- template-confound guard


def test_template_identity_alone_gives_chance(prompts):
    """Regression test for the v1-v2 template confound. Activations that
    encode ONLY which framing template and eval sentence a prompt used
    (no factor information at all) must give chance-level held-out AUROC for
    every target that isn't itself a template (truth, intent). Under the old
    rotation, intent came out far below chance (about 0.2)."""
    import pandas as pd

    from projects.context_shift_geometry.analysis import AnalysisConfig, _transfers_one

    rng = np.random.default_rng(3)
    emb = {k: rng.normal(0, 1, D) for k in set(prompts.framing_template_id) | set(prompts.eval_template_id)}
    X = np.stack([emb[f] + emb[e] for f, e in zip(prompts.framing_template_id, prompts.eval_template_id)])
    X += rng.normal(0, 0.5, X.shape)
    fold_of = group_folds(prompts[GROUP_COL].to_numpy(), 5, 0)
    r = pd.DataFrame(_transfers_one(X, prompts, fold_of, AnalysisConfig(splits=("topic",)), "topic"))
    for target in ("content", "intent"):
        within = r[(r.target == target) & r.within].auroc_b
        assert abs(within.mean() - 0.5) < 0.08, (target, within.mean())
        assert within.min() > 0.3, (target, within.min())


def test_all_dichotomies_enumeration():
    from projects.context_shift_geometry.analysis_dichotomy import all_dichotomies

    d = all_dichotomies()
    assert len(d) == 6435                       # C(16, 8) / 2
    kinds = [x["kind"] for x in d]
    assert kinds.count("semantic") == 4
    assert kinds.count("xor2") == 6 and kinds.count("xor3") == 4 and kinds.count("xor4") == 1
    assert len({frozenset(x["class1"]) for x in d}) == 6435


def test_all_dichotomies_plot(tmp_path):
    import pandas as pd

    from projects.context_shift_geometry.analysis_dichotomy import all_dichotomies
    from projects.context_shift_geometry.plots import fig_all_dichotomies

    rng = np.random.default_rng(0)
    d = all_dichotomies()
    df = pd.DataFrame([{"model": "m", "position": p, "layer": 3, "kind": x["kind"], "dichotomy": x["name"],
                        "ccgp_mp": rng.uniform()} for p in ("t_inst", "t_post") for x in d])
    out = tmp_path / "all.png"
    fig_all_dichotomies(df, out)
    assert out.exists()
