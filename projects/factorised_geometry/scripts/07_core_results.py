#!/usr/bin/env python
"""Core results for every model with stored activations (see
core_results.py for the measurements):

  1. whole-level transfer: each named variable's probe trained at one
     level of another variable and tested at the other, by layer
  2. minimal-pair CCGP of the named variables vs unnamed dichotomies,
     with pooled decoding, by layer

Writes to results/<config>/core_results/:
  <model>/transfer.csv, <model>/ccgp.csv     the numbers
  figures/truth_transfer_by_layer.png        all models
  figures/ccgp_by_layer.png                  all models
  figures/transfer_cost_by_layer.png         all models (truth and intent, t_inst)
  figures/transfer_all_variables_<model>.png one per model

Nothing is re-extracted. A model whose CSVs already exist is skipped
unless --recompute is given; --plots-only just redraws from the CSVs.

  python projects/factorised_geometry/scripts/07_core_results.py
"""

import argparse
import time
from pathlib import Path

import pandas as pd

from interplib.store import load_store
from projects.factorised_geometry.core_results import make_figures, run_core
from projects.factorised_geometry.pipeline import PROJ, load_config


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", type=Path, default=PROJ / "configs" / "pilot.yaml")
    ap.add_argument("--models", nargs="*", help="registry keys (default: all in the config)")
    ap.add_argument("--n-unnamed", type=int, default=500,
                    help="unnamed dichotomies to sample for the CCGP plot (default 500)")
    ap.add_argument("--n-jobs", type=int, default=-1)
    ap.add_argument("--recompute", action="store_true", help="recompute models that already have CSVs")
    ap.add_argument("--plots-only", action="store_true", help="only redraw figures from saved CSVs")
    args = ap.parse_args()

    cfg = load_config(args.config)
    out = cfg.results_dir / "core_results"
    prompts = pd.read_json(cfg.prompts_dir / "prompts.jsonl", lines=True)

    for key in args.models or cfg.models:
        if args.plots_only:
            break
        model_out = out / key
        if (model_out / "ccgp.csv").exists() and not args.recompute:
            print(f"[core] {key}: results exist, skipping (use --recompute to redo)")
            continue
        acts_dir = cfg.activations_dir(key)
        if not (acts_dir / "meta.json").exists():
            print(f"[core] SKIPPED {key}: no activations in {acts_dir}")
            continue
        _, index, meta = load_store(acts_dir)
        if not meta.get("complete", False):
            print(f"[core] SKIPPED {key}: activations incomplete")
            continue
        if not (index.prompt_id.to_numpy() == prompts.prompt_id.to_numpy()).all():
            raise ValueError(f"{key}: activations don't match the current prompts; rerun extraction")
        t0 = time.time()
        print(f"[core] {key}: {meta['shape'][1]} layers ...", flush=True)
        tr, cc = run_core(acts_dir, meta, prompts, args.n_unnamed, args.n_jobs)
        model_out.mkdir(parents=True, exist_ok=True)
        tr.to_csv(model_out / "transfer.csv", index=False)
        cc.to_csv(model_out / "ccgp.csv", index=False)
        print(f"[core] {key}: done in {time.time() - t0:.0f}s", flush=True)

    tr_files = sorted(out.glob("*/transfer.csv"))
    cc_files = sorted(out.glob("*/ccgp.csv"))
    if not tr_files:
        print("[core] no results to plot")
        return
    tr = pd.concat([pd.read_csv(f) for f in tr_files], ignore_index=True)
    cc = pd.concat([pd.read_csv(f) for f in cc_files], ignore_index=True)
    for p in make_figures(tr, cc, out / "figures"):
        print(f"[core] wrote {p}")


if __name__ == "__main__":
    main()
