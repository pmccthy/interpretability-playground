#!/usr/bin/env python
"""Download the config's models (weights + tokenizer only) into the
Hugging Face cache and pin each one's revision in models.lock.json.

Gated models you don't have access to yet are reported and skipped; rerun
once access is granted. Already-downloaded files are not fetched again.
"""

import argparse
import sys
from pathlib import Path

from projects.context_shift_geometry.pipeline import PROJ, download_stage, load_config


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--config", type=Path, default=PROJ / "configs" / "pilot.yaml")
    ap.add_argument("--models", nargs="+", default=None,
                    help="registry keys or HF ids (default: the config's models)")
    args = ap.parse_args()
    ok = download_stage(load_config(args.config), tuple(args.models) if args.models else None)
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
