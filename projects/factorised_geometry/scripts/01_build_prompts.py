#!/usr/bin/env python
"""Build and validate the prompt set.

Writes to data/prompts/<config name>/:
  prompts.jsonl          one row per prompt (columns: see prompt_set/README.md)
  validation_report.md   result of every check
  manifest.json          config, materials fingerprint, git commit, counts

Exits with status 1 if any error-level check fails (use --allow-failures
to keep going while you iterate on the materials).
"""

import argparse
import sys
from pathlib import Path

from projects.factorised_geometry.pipeline import PROJ, build_stage, load_config


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", type=Path, default=PROJ / "configs" / "pilot.yaml")
    ap.add_argument("--tokenizer", default=None,
                    help="HF tokenizer for the ±3-token checks (default: from config, "
                         "else a word/punctuation count)")
    ap.add_argument("--allow-failures", action="store_true")
    args = ap.parse_args()
    ok = build_stage(load_config(args.config), args.tokenizer, args.allow_failures)
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
