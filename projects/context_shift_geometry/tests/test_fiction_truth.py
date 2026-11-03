"""fiction_truth must tell a shifted truth code (factorised) from a re-filed
one (conjunctive), on fake activations laid out like the real prompts.

Run from the repo root:  pytest projects/context_shift_geometry/tests
"""

import numpy as np
import pytest

from projects.context_shift_geometry.analysis import GROUP_COL, group_folds
from projects.context_shift_geometry.build import BuildConfig, build_prompts
from projects.context_shift_geometry.fiction_truth import _rows, context_metrics
from projects.context_shift_geometry.materials import load_materials

D = 48


@pytest.fixture(scope="module")
def setup():
    p = build_prompts(load_materials(), BuildConfig(name="t", n_topics=20))
    y = (p.content == "true").to_numpy().astype(int)
    g = p[GROUP_COL].to_numpy()
    fo = group_folds(g, 5, 0)
    return p, y, g, np.array([fo[x] for x in g])


def _acts(p, y, fiction_axis, fiction_shift):
    rng = np.random.default_rng(0)
    u = np.eye(D)
    fic = (p.framing == "fiction").to_numpy()
    sgn = np.where(y == 1, 1.0, -1.0)
    X = rng.normal(0, 1.0, (len(p), D))
    X += np.outer(1.5 * sgn * ~fic, u[0])                          # direct + preamble: axis 0
    X += np.outer(1.5 * sgn * fic, u[fiction_axis])                 # fiction: axis 0 or 1
    X += np.outer(fiction_shift * fic, u[0])                        # fiction slides along axis 0
    return X


def test_shifted_truth_is_factorised(setup):
    p, y, g, fold = setup
    m = context_metrics(_acts(p, y, 0, -2.0), y, g, _rows(p), fold, 5)
    f, pre = m["fiction"], m["preamble"]
    assert f["cos"] > 0.85 and abs(f["transfer"] - f["within"]) < 0.05
    assert f["acc_at_direct_threshold"] < 0.7                       # threshold broken by the shift
    # off-axis decoding isn't 0.5 even here: the direct axis is estimated from
    # noisy data, so projecting it out leaves some signal. The preamble control
    # has the same leakage, which is why it's the reference, not 0.5.
    assert abs(f["orth_only"] - pre["orth_only"]) < 0.1


def test_refiled_truth_is_conjunctive(setup):
    p, y, g, fold = setup
    m = context_metrics(_acts(p, y, 1, 0.0), y, g, _rows(p), fold, 5)
    f, pre = m["fiction"], m["preamble"]
    assert f["within"] > 0.85 and f["transfer"] < 0.65 and abs(f["cos"]) < 0.3
    assert f["orth_only"] > pre["orth_only"] + 0.2                  # info lives off the direct axis
