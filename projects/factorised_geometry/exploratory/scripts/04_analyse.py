#!/usr/bin/env python
"""Run the geometry analyses on the stored activations (see analysis.py)
and the text-only baselines. Writes results/<config>/<model>/*.csv.

A model whose results already match its activations and the analysis
settings is skipped; --overwrite recomputes.
"""

import argparse
import sys
from pathlib import Path

from projects.factorised_geometry.exploratory.stages import analyse_stage
from projects.factorised_geometry.pipeline import PROJ, load_config


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--config", type=Path, default=PROJ / "configs" / "pilot.yaml")
    ap.add_argument("--models", nargs="+", default=None)
    ap.add_argument("--overwrite", action="store_true")
    args = ap.parse_args()
    ok = analyse_stage(load_config(args.config), tuple(args.models) if args.models else None,
                       overwrite=args.overwrite)
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
