#!/usr/bin/env python
"""Run the whole pipeline with one command:

    python projects/context_shift_geometry/scripts/run_pipeline.py --config projects/context_shift_geometry/configs/pilot.yaml

Stages run in order: build -> download -> extract -> analyse -> plot. Every stage is safe to
rerun (finished work is skipped), so after a crash or once a gated model
is approved, just run the same command again. Pick stages or models with
--stages / --models.
"""

import argparse
import sys
from pathlib import Path

from projects.context_shift_geometry.pipeline import (
    PROJ,
    build_stage,
    download_stage,
    analyse_stage,
    extract_stage,
    load_config,
    plot_stage,
)

STAGES = ("build", "download", "extract", "analyse", "plot")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", type=Path, default=PROJ / "configs" / "pilot.yaml")
    ap.add_argument("--stages", nargs="+", choices=STAGES, default=list(STAGES))
    ap.add_argument("--models", nargs="+", default=None)
    ap.add_argument("--overwrite", action="store_true",
                    help="redo extraction and analysis from scratch")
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
        ok &= analyse_stage(cfg, models, overwrite=args.overwrite)
    if "plot" in args.stages:
        ok &= plot_stage(cfg)
    if not ok:
        print("\nSome models were skipped (see above); rerun when they're available.")
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
