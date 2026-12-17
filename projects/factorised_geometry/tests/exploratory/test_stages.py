"""End-to-end test of the exploratory analyse and plot stages, on
activations from the tiny stand-in model (see the `cfg` fixture in
tests/conftest.py).

Run from the repo root:  pytest projects/factorised_geometry/tests
"""

from dataclasses import replace

import pytest

pytest.importorskip("torch")

from projects.factorised_geometry import pipeline  # noqa: E402
from projects.factorised_geometry.exploratory import stages  # noqa: E402


def test_analyse_and_plot_stages(cfg):
    c, _ = cfg
    x = stages.load_exploratory_config(c)
    x = replace(x, analysis=replace(x.analysis, n_jobs=1, null_permutations=1, splits=("topic",)))
    pipeline.build_stage(c)
    pipeline.extract_stage(c)
    assert stages.analyse_stage(c, xcfg=x)
    out = c.results_dir / "tiny"
    for name in ("transfer", "ps", "variance", "directions", "h5", "dichotomy"):
        assert (out / f"{name}.csv").stat().st_size > 0
    assert (c.results_dir / "lexical.csv").exists()
    stamp = (out / "analysis_stamp.json").read_text()
    assert stages.analyse_stage(c, xcfg=x)                # up to date: skipped
    assert (out / "analysis_stamp.json").read_text() == stamp
    assert stages.plot_stage(c)
    figs = sorted(p.name for p in (c.results_dir / "figures").glob("*.png"))
    assert len(figs) == 12 and (c.results_dir / "summary.md").exists()
    assert (c.results_dir / "h5_summary.csv").exists()
    assert "Bernardi" in (c.results_dir / "summary.md").read_text()
