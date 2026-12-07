"""Shared fixtures for the project tests."""

import json
from dataclasses import replace

import pytest


@pytest.fixture
def cfg(tmp_path, monkeypatch):
    """Smoke config with all outputs redirected into tmp_path and a fake
    model registry entry. Needs torch (skips without it)."""
    pytest.importorskip("torch")
    from interplib.tests.test_extraction import TEMPLATE, make_model, make_tokenizer
    from projects.factorised_geometry import pipeline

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
