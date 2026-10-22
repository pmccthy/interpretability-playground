#!/usr/bin/env python
"""Collect residual-stream activations at t_inst and t_post, every layer,
for each model in the config (one model in memory at a time).

Output per model: data/activations/<config name>/<model>/ with acts.npy
[prompt, layer, position, d_model], index.csv (token positions and the
decoded tokens there, worth a look), meta.json and done.npy.

Safe to interrupt: rerunning resumes where it stopped, and a finished
model is skipped. --overwrite starts a model's store again.
"""

import argparse
import sys
from pathlib import Path

from projects.context_shift_geometry.pipeline import PROJ, extract_stage, load_config


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", type=Path, default=PROJ / "configs" / "pilot.yaml")
    ap.add_argument("--models", nargs="+", default=None)
    ap.add_argument("--batch-size", type=int, default=None)
    ap.add_argument("--overwrite", action="store_true")
    ap.add_argument("--limit", type=int, default=None,
                    help="only the first N prompts (quick checks)")
    args = ap.parse_args()
    ok = extract_stage(load_config(args.config), tuple(args.models) if args.models else None,
                       overwrite=args.overwrite, batch_size=args.batch_size, limit=args.limit)
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
