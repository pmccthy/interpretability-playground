#!/usr/bin/env python
"""Export the prompt set to prompt_set/<config name>_prompts.csv (committed,
browsable on GitHub). The prompts are built fresh from materials/, so
data/ isn't needed. If data/prompts/<config name>/prompts.jsonl exists,
the export is also compared with it and any difference is reported.

  python projects/context_shift_geometry/scripts/08_export_prompt_set.py
"""

import argparse
import sys
from pathlib import Path

from projects.context_shift_geometry.export import (
    PILOT_CONFIG,
    build_export_frame,
    compare_with_built,
    write_export,
)
from projects.context_shift_geometry.pipeline import load_config


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", type=Path, default=PILOT_CONFIG)
    args = ap.parse_args()

    out = write_export(args.config)
    df = build_export_frame(args.config)
    print(f"{len(df)} prompts, {df.topic_id.nunique()} topics -> {out}")

    built = load_config(args.config).prompts_dir / "prompts.jsonl"
    if not built.exists():
        print(f"(no {built}; skipped the comparison with the built prompt set)")
        return
    problems = compare_with_built(df, built)
    if problems:
        print(f"MISMATCH with {built}:")
        for p in problems:
            print("  " + p)
        sys.exit(1)
    print(f"matches {built} on every exported column")


if __name__ == "__main__":
    main()
