#!/usr/bin/env python
"""Run the data pipeline with one command:

    python projects/factorised_geometry/scripts/run_pipeline.py --config projects/factorised_geometry/configs/pilot.yaml

Default stages, in order: build -> download -> extract. Every stage is safe
to rerun (finished work is skipped), so after a crash or once a gated model
is approved, just run the same command again. Pick stages or models with
--stages / --models. Then run scripts/07_core_results.py for the write-up
results.

Two optional exploratory stages run after extraction, if you ask for them:
--stages analyse plot (see exploratory/stages.py).
"""

import argparse
import sys
from pathlib import Path

from projects.factorised_geometry.pipeline import (
    PROJ,
    build_stage,
    download_stage,
    extract_stage,
    load_config,
)

MAIN_STAGES = ("build", "download", "extract")
EXPLORATORY_STAGES = ("analyse", "plot")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", type=Path, default=PROJ / "configs" / "pilot.yaml")
    ap.add_argument("--stages", nargs="+", choices=MAIN_STAGES + EXPLORATORY_STAGES,
                    default=list(MAIN_STAGES))
    ap.add_argument("--models", nargs="+", default=None)
    ap.add_argument("--overwrite", action="store_true",
                    help="redo extraction (and exploratory analysis) from scratch")
    args = ap.parse_args()

    cfg = load_config(args.config)
    models = tuple(args.models) if args.models else None
    ok = True
    if "build" in args.stages and not build_stage(cfg):
        sys.exit("build failed validation; fix the materials before extracting")
    if "download" in args.stages:
        ok &= download_stage(cfg, models)
    if "extract" in args.stages:
        ok &= extract_stage(cfg, models, overwrite=args.overwrite)
    if "analyse" in args.stages:
        from projects.factorised_geometry.exploratory.stages import analyse_stage
        ok &= analyse_stage(cfg, models, overwrite=args.overwrite)
    if "plot" in args.stages:
        from projects.factorised_geometry.exploratory.stages import plot_stage
        ok &= plot_stage(cfg)
    if not ok:
        print("\nSome models were skipped (see above); rerun when they're available.")
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
