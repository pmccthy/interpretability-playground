"""Tests for the exploratory analyses: the k-shot recalibration analysis
(analysis_h5) and the all-dichotomies plot, on synthetic activations laid
out like the real prompt set.

Run from the repo root:  pytest projects/factorised_geometry/tests
"""

import numpy as np
import pytest

from projects.factorised_geometry.build import BuildConfig, build_prompts
from projects.factorised_geometry.exploratory.analysis_h5 import H5Config, h5_layer, summarise_h5
from projects.factorised_geometry.materials import load_materials

D = 48


@pytest.fixture(scope="module")
def prompts():
    return build_prompts(load_materials(), BuildConfig(name="t", n_topics=20))


def _sgn(m):
    return np.where(m, 1.0, -1.0)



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


def test_all_dichotomies_plot(tmp_path):
    import pandas as pd

    from projects.factorised_geometry.analysis_dichotomy import all_dichotomies
    from projects.factorised_geometry.exploratory.plots import fig_all_dichotomies

    rng = np.random.default_rng(0)
    d = all_dichotomies()
    df = pd.DataFrame([{"model": "m", "position": p, "layer": 3, "kind": x["kind"], "dichotomy": x["name"],
                        "ccgp_mp": rng.uniform()} for p in ("t_inst", "t_post") for x in d])
    out = tmp_path / "all.png"
    fig_all_dichotomies(df, out)
    assert out.exists()
