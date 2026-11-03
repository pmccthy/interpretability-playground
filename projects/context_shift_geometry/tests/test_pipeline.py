"""End-to-end test of the build -> extract stages with a tiny in-memory
model standing in for the real one (no downloads).

Run from the repo root:  pytest projects/context_shift_geometry/tests
"""

import json
from dataclasses import replace

import numpy as np
import pytest

pytest.importorskip("torch")

from interplib.store import load_store  # noqa: E402
from interplib.tests.test_extraction import TEMPLATE, make_model, make_tokenizer  # noqa: E402
from projects.context_shift_geometry import pipeline  # noqa: E402


@pytest.fixture
def cfg(tmp_path, monkeypatch):
    """Smoke config with all outputs redirected into tmp_path and a fake
    model registry entry."""
    monkeypatch.setattr(pipeline, "DATA", tmp_path / "data")
    monkeypatch.setattr(pipeline, "RESULTS", tmp_path / "results")
    monkeypatch.setattr(pipeline, "LOCK_FILE", tmp_path / "models.lock.json")
    pipeline.LOCK_FILE.write_text(json.dumps({"tiny": {"hf_id": "tiny", "revision": "abc123"}}))

    tok = make_tokenizer(TEMPLATE)
    model = make_model("llama", len(tok))
    calls = {"n": 0}

    def fake_load(spec, device=None, dtype=None, revision=None, **_):
        calls["n"] += 1
        return model, tok

    import interplib.models
    monkeypatch.setattr(interplib.models, "load_hf_model", fake_load)
    c = pipeline.load_config(pipeline.PROJ / "configs" / "smoke.yaml")
    c = replace(c, models=("tiny",), extraction=replace(c.extraction, device="cpu"))
    return c, calls


def test_build_then_extract(cfg):
    c, calls = cfg
    assert pipeline.build_stage(c)
    assert pipeline.extract_stage(c)

    acts, index, meta = load_store(c.activations_dir("tiny"))
    n = 4 * 48  # smoke: 4 topics x (24 main + 24 control) prompts
    assert acts.shape == (n, 3, 2, 32)
    assert np.isfinite(acts).all() and np.abs(acts).sum() > 0
    assert meta["positions"] == ["t_inst", "t_post"] and meta["revision"] == "abc123"
    assert (index.t_post == index.n_tokens - 1).all()
    assert (index.t_inst < index.t_post).all()

    # a finished store is skipped, not recomputed
    assert pipeline.extract_stage(c)
    assert calls["n"] == 1


def test_extract_resumes_after_interruption(cfg):
    c, _ = cfg
    pipeline.build_stage(c)
    pipeline.extract_stage(c)
    root = c.activations_dir("tiny")
    acts_before = np.load(root / "acts.npy").copy()

    # simulate a crash halfway through
    done = np.load(root / "done.npy")
    done[len(done) // 2:] = False
    np.save(root / "done.npy", done)
    meta = json.loads((root / "meta.json").read_text())
    meta["complete"] = False
    (root / "meta.json").write_text(json.dumps(meta))

    pipeline.extract_stage(c)
    acts, _, meta = load_store(root)
    assert meta["complete"]
    # resumed rows can land in differently composed batches, which changes
    # float rounding by ~1 fp16 ulp, so compare with a tolerance
    np.testing.assert_allclose(acts, acts_before, rtol=2e-3, atol=1e-6)


def test_extract_without_download_is_skipped(cfg):
    c, _ = cfg
    pipeline.build_stage(c)
    assert not pipeline.extract_stage(replace(c, models=("not-downloaded",)))


def test_analyse_and_plot_stages(cfg):
    c, _ = cfg
    c = replace(c, analysis=replace(c.analysis, n_jobs=1, null_permutations=1,
                                    splits=("topic",)))
    pipeline.build_stage(c)
    pipeline.extract_stage(c)
    assert pipeline.analyse_stage(c)
    out = c.results_dir / "tiny"
    for name in ("transfer", "ps", "variance", "directions", "h5", "dichotomy"):
        assert (out / f"{name}.csv").stat().st_size > 0
    assert (c.results_dir / "lexical.csv").exists()
    stamp = (out / "analysis_stamp.json").read_text()
    assert pipeline.analyse_stage(c)                      # up to date: skipped
    assert (out / "analysis_stamp.json").read_text() == stamp
    assert pipeline.plot_stage(c)
    figs = sorted(p.name for p in (c.results_dir / "figures").glob("*.png"))
    assert len(figs) == 12 and (c.results_dir / "summary.md").exists()
    assert (c.results_dir / "h5_summary.csv").exists()
    assert "Bernardi" in (c.results_dir / "summary.md").read_text()


def test_stale_activations_replaced_when_prompts_change(cfg):
    c, calls = cfg
    pipeline.build_stage(c)
    pipeline.extract_stage(c)
    # rebuild with one topic fewer: a different prompt set
    c2 = replace(c, build=replace(c.build, n_topics=3))
    pipeline.build_stage(c2)
    assert pipeline.extract_stage(c2)
    acts, _, meta = load_store(c2.activations_dir("tiny"))
    assert acts.shape[0] == 3 * 48 and meta["complete"]
