"""Analyse and plot stages for the exploratory analyses.

These run after the main pipeline's extract stage, on the same stored
activations, and write to results/<config>/<model>/*.csv and
results/<config>/figures/. Their settings are the `analysis`, `h5` and
`dichotomy` sections of the config file (see load_exploratory_config).

The analyse stage skips a model whose results match its activations,
settings and analysis code; the plot stage always redraws.
"""

from __future__ import annotations

import hashlib
import json
import time
from dataclasses import asdict, dataclass

import pandas as pd

from projects.factorised_geometry.analysis import AnalysisConfig
from projects.factorised_geometry.analysis_dichotomy import DichotomyConfig
from projects.factorised_geometry.exploratory.analysis_h5 import H5Config
from projects.factorised_geometry.pipeline import PROJ, PipelineConfig, file_sha256


@dataclass(frozen=True)
class ExploratoryConfig:
    analysis: AnalysisConfig
    h5: H5Config
    dichotomy: DichotomyConfig


def _tuples(d: dict) -> dict:
    return {k: tuple(v) if isinstance(v, list) else v for k, v in d.items()}


def load_exploratory_config(cfg: PipelineConfig) -> ExploratoryConfig:
    """The exploratory analyses' settings, from the same YAML file."""
    raw = cfg.raw
    return ExploratoryConfig(
        analysis=AnalysisConfig(**_tuples(raw.get("analysis", {}))),
        h5=H5Config(**_tuples(raw.get("h5", {}))),
        dichotomy=DichotomyConfig(**_tuples(raw.get("dichotomy", {}))),
    )


# ---------------------------------------------------------------- analyse


def analysis_code_fingerprint() -> str:
    """Hash of the analysis code, so results are recomputed automatically
    when the analysis changes (not just when activations or settings do)."""
    files = sorted([*PROJ.glob("analysis*.py"), *(PROJ / "exploratory").glob("analysis*.py"),
                    *(PROJ.parent.parent / "interplib").glob("*.py")])
    h = hashlib.sha256()
    for f in files:
        h.update(f.name.encode())
        h.update(f.read_bytes())
    return h.hexdigest()[:16]


def analyse_stage(cfg: PipelineConfig, models: tuple[str, ...] | None = None,
                  overwrite: bool = False, xcfg: ExploratoryConfig | None = None) -> bool:
    """Geometry analyses for every model with complete activations, plus
    the text-only baselines (once). Writes results/<config>/<model>/*.csv."""
    from interplib.models import get_spec
    from interplib.store import load_store
    from projects.factorised_geometry.analysis import analyse_model, lexical_baselines
    from projects.factorised_geometry.analysis_dichotomy import (
        best_dichotomy_layer,
        run_all_dichotomies,
        run_dichotomies,
    )
    from projects.factorised_geometry.exploratory.analysis_h5 import run_h5

    xcfg = xcfg or load_exploratory_config(cfg)
    prompts = pd.read_json(cfg.prompts_dir / "prompts.jsonl", lines=True)
    out_root = cfg.results_dir
    out_root.mkdir(parents=True, exist_ok=True)
    settings = json.dumps({"analysis": asdict(xcfg.analysis), "h5": asdict(xcfg.h5),
                           "dichotomy": asdict(xcfg.dichotomy)}, sort_keys=True, default=list)
    ok = True
    for key in models or cfg.models:
        spec = get_spec(key)
        acts_dir = cfg.activations_dir(spec.key)
        meta_path = acts_dir / "meta.json"
        if not meta_path.exists() or not json.loads(meta_path.read_text()).get("complete"):
            print(f"[analyse] SKIPPED {spec.key}: activations missing or incomplete")
            ok = False
            continue
        out = out_root / spec.key
        stamp = {"activations": json.loads(meta_path.read_text())["fingerprint"],
                 "settings": settings, "code": analysis_code_fingerprint()}
        stamp_path = out / "analysis_stamp.json"
        expected = ("transfer", "ps", "variance", "directions", "h5", "dichotomy")
        complete = all((out / f"{n}.csv").exists() for n in expected)
        if (not overwrite and complete and stamp_path.exists()
                and json.loads(stamp_path.read_text()) == stamp):
            print(f"[analyse] {spec.key}: up to date -> {out}")
            continue
        print(f"[analyse] {spec.key} ...", flush=True)
        t0 = time.time()
        analyse_model(acts_dir, prompts, out, xcfg.analysis)
        acts, _, meta = load_store(acts_dir)
        print(f"[analyse] {spec.key}: k-shot recalibration analysis ...", flush=True)
        run_h5(acts, meta, prompts, xcfg.h5, xcfg.analysis.n_jobs).to_csv(out / "h5.csv", index=False)
        print(f"[analyse] {spec.key}: dichotomies (Bernardi CCGP) ...", flush=True)
        dich = run_dichotomies(acts, meta, prompts, xcfg.dichotomy, xcfg.analysis.n_jobs)
        dich.to_csv(out / "dichotomy.csv", index=False)
        if xcfg.dichotomy.all_at_best_layer:
            layer = best_dichotomy_layer(dich)
            print(f"[analyse] {spec.key}: all 6,435 dichotomies at layer {layer} ...", flush=True)
            run_all_dichotomies(acts, meta, prompts, layer, xcfg.dichotomy,
                                xcfg.analysis.n_jobs).to_csv(out / "dichotomy_all.csv", index=False)
        stamp_path.write_text(json.dumps(stamp))
        print(f"[analyse] {spec.key}: done in {time.time() - t0:.0f}s -> {out}")
    lex_path = out_root / "lexical.csv"
    lex_stamp = out_root / "lexical_stamp.txt"
    prompts_hash = file_sha256(cfg.prompts_dir / "prompts.jsonl")[:16]
    stale = not lex_stamp.exists() or lex_stamp.read_text().strip() != prompts_hash
    if overwrite or not lex_path.exists() or stale:
        print("[analyse] text-only baselines ...", flush=True)
        lexical_baselines(prompts, xcfg.analysis).to_csv(lex_path, index=False)
        lex_stamp.write_text(prompts_hash)
    return ok


# ------------------------------------------------------------------- plot


def plot_stage(cfg: PipelineConfig) -> bool:
    from projects.factorised_geometry.exploratory.plots import make_all

    if not any(p.is_dir() for p in cfg.results_dir.glob("*")):
        print("[plot] no results yet; run the analyse stage first")
        return False
    paths = make_all(cfg.results_dir)
    print(f"[plot] wrote {len(paths)} files -> {cfg.results_dir}")
    return True
