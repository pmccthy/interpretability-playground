"""The analysis must recover structure planted in fake activations laid out
exactly like the real pilot (same prompts, same store format).

Planted (layer 1; layer 0 is pure noise):
  content: coded along u1; fiction slides every prompt along u1  -> translation
  intent:  coded along u2 in direct prompts, along u3 in fiction  -> rotation
  eval:    coded along u4 everywhere                              -> transfers

Run from the repo root:  pytest projects/context_shift_geometry/tests
"""

import numpy as np
import pandas as pd
import pytest

from interplib.store import ActivationStore
from projects.context_shift_geometry.analysis import (
    AnalysisConfig,
    analyse_model,
    lexical_baselines,
)
from projects.context_shift_geometry.build import BuildConfig, build_prompts
from projects.context_shift_geometry.materials import load_materials

D = 48


@pytest.fixture(scope="module")
def prompts():
    return build_prompts(load_materials(), BuildConfig(name="t", n_topics=20, heldout_template_index=2))


def _fake_acts(prompts: pd.DataFrame, seed=0) -> np.ndarray:
    rng = np.random.default_rng(seed)
    u = np.eye(D)
    n = len(prompts)
    topic_off = {t: rng.normal(0, 0.5, D) for t in prompts.topic_id.unique()}
    X1 = np.stack([topic_off[t] for t in prompts.topic_id]) + rng.normal(0, 1.0, (n, D))
    fic = (prompts.framing == "fiction").to_numpy()
    sgn = lambda m: np.where(m, 1.0, -1.0)  # noqa: E731
    X1 += np.outer(1.5 * sgn(prompts.content == "true"), u[1])
    X1 += np.outer(3.0 * fic, u[1])                                     # translation
    intent = np.where(prompts.intent == "mislead", 1.5, np.where(prompts.intent == "inform", -1.5, 0))
    X1 += np.outer(intent * ~fic, u[2]) + np.outer(intent * fic, u[3])  # rotation
    X1 += np.outer(1.5 * sgn(prompts.eval_cue == "eval"), u[4])
    X0 = rng.normal(0, 1.0, (n, D))
    acts = np.stack([X0, X1], axis=1)                                   # [n, L=2, d]
    return np.stack([acts, acts], axis=2)                               # same at both positions


@pytest.fixture(scope="module")
def results(prompts, tmp_path_factory):
    root = tmp_path_factory.mktemp("acts")
    acts = _fake_acts(prompts)
    store = ActivationStore.open(root, acts.shape, "float32",
                                 {"fingerprint": "f", "model_key": "fake", "revision": "r",
                                  "system_mode": "system_role", "positions": ["t_inst", "t_post"]},
                                 prompts[["prompt_id"]])
    store.write(np.arange(len(prompts)), acts)
    store.finish()
    cfg = AnalysisConfig(null_permutations=2, n_jobs=1, preprocess=("raw",), null_preprocess="raw")
    return analyse_model(root, prompts, tmp_path_factory.mktemp("out"), cfg)


def _row(t, target, nuis, a, b, layer=1, split="topic"):
    q = t[(t.layer == layer) & (t.position == "t_inst") & (t.split == split) & (t.target == target)
          & (t.nuisance == nuis) & (t.source == a) & (t.target_level == b)]
    assert len(q) == 1
    return q.iloc[0]


def test_translation_recovered(results):
    r = _row(results["transfer"], "content", "framing", "direct", "fiction")
    assert r["mode"] == "translation"
    assert r.delta > 0.5 and r.cos_corrected > 0.8
    assert r.acc_b_recal > r.acc_b_fixed + 0.1


def test_rotation_recovered(results):
    r = _row(results["transfer"], "intent", "framing", "direct", "fiction")
    assert r["mode"] == "rotation"
    assert r.auroc_b < 0.65 and r.auroc_a > 0.9


def test_clean_transfer_recovered(results):
    r = _row(results["transfer"], "eval_cue", "intent", "mislead", "inform")
    assert r["mode"] == "transfers" and r.auroc_b > 0.9


def test_noise_layer_at_chance(results):
    r = _row(results["transfer"], "content", "intent", "mislead", "mislead", layer=0)
    assert 0.35 < r.auroc_b < 0.65


def test_parallelism(results):
    ps = results["ps"].query("layer == 1 and position == 't_inst'").set_index(["target", "factor"]).ps
    assert ps[("content", "framing")] > 0.5          # raw PS: attenuated by noise
    assert abs(ps[("intent", "framing")]) < 0.3      # rotation breaks it
    psc = results["ps"].query("layer == 1 and position == 't_inst'").set_index(["target", "factor"]).ps_corrected
    assert psc[("content", "framing")] > 0.85        # noise-corrected: ~1
    assert abs(psc[("intent", "framing")]) < 0.3
    assert psc[("eval_cue", "all")] > 0.85


def test_variance_fractions_sum_to_one(results):
    v = results["variance"].query("layer == 1 and position == 't_inst' and preprocess == 'raw'")
    assert v.fraction.sum() == pytest.approx(1.0)
    assert set(v.term) >= {"content", "intent", "framing", "eval_cue", "intentxframing"}


def test_null_present_and_near_chance(results):
    n = results["null"].query("layer == 0 and metric == 'auroc_transfer'")
    assert len(n) and abs(n.value.mean() - 0.5) < 0.1


def test_controls_add_levels(results):
    t = results["transfer"]
    assert "nonsense" in set(t[t.nuisance == "framing"].target_level)
    assert "neutral" in set(t[t.nuisance == "eval_cue"].target_level)


def test_lexical_baselines(prompts):
    lex = lexical_baselines(prompts, AnalysisConfig(splits=("topic",)))
    get = lambda **k: lex.query(" and ".join(f"{a} == {b!r}" for a, b in k.items()))  # noqa: E731
    # truth isn't in the words once topics are held out...
    c = get(baseline="tfidf", target="content", nuisance="intent", source="mislead", target_level="mislead")
    assert c.auroc.iloc[0] < 0.7
    # ...but the eval cue is a fixed sentence, so it's trivially decodable
    e = get(baseline="tfidf", target="eval_cue", nuisance="intent", source="mislead", target_level="mislead")
    assert e.auroc.iloc[0] > 0.95
