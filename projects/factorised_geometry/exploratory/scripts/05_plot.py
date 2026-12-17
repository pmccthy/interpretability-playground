#!/usr/bin/env python
"""Draw the figures and summary.md from the analysis CSVs
(results/<config>/figures/ and results/<config>/summary.md)."""

import argparse
import sys
from pathlib import Path

from projects.factorised_geometry.exploratory.stages import plot_stage
from projects.factorised_geometry.pipeline import PROJ, load_config


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--config", type=Path, default=PROJ / "configs" / "pilot.yaml")
    args = ap.parse_args()
    sys.exit(0 if plot_stage(load_config(args.config)) else 1)


if __name__ == "__main__":
    main()
