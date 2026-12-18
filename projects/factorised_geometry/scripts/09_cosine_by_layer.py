#!/usr/bin/env python
"""Draw cosine_by_layer: the noise-corrected cosine between truth directions
learned at the two levels of framing, intent and eval cue (and direct vs the
irrelevant-preamble control), at the end of the user message, by relative
depth. Reads results/<config>/<model>/transfer.csv from the exploratory
analysis (exploratory/scripts/04_analyse.py); nothing is recomputed. Writes
results/<config>/core_results/figures/cosine_by_layer.{png,pdf,svg} and
prints the mean cosine over the last half and last third of the layers.

  python projects/factorised_geometry/scripts/09_cosine_by_layer.py
"""

import argparse
from pathlib import Path

import pandas as pd

from projects.factorised_geometry.core_results import (
    plot_cosine_by_layer,
    truth_cosine_summary,
    truth_cosines,
)
from projects.factorised_geometry.pipeline import PROJ, load_config


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", type=Path, default=PROJ / "configs" / "pilot.yaml")
    args = ap.parse_args()
    cfg = load_config(args.config)
    files = sorted(cfg.results_dir.glob("*/transfer.csv"))
    files = [f for f in files if f.parent.name != "core_results"]
    tr = pd.concat([pd.read_csv(f) for f in files], ignore_index=True)
    cos = truth_cosines(tr)
    print(f"[cosine] wrote {plot_cosine_by_layer(cos, cfg.results_dir / 'core_results' / 'figures')}")
    with pd.option_context("display.width", 200):
        print(truth_cosine_summary(cos).round(2).to_string(index=False))


if __name__ == "__main__":
    main()
