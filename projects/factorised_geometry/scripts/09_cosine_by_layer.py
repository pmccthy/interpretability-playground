#!/usr/bin/env python
"""Draw cosine_by_layer: the noise-corrected cosine between truth directions
learned at the two levels of framing, intent and eval cue (and direct vs the
irrelevant-preamble control), at the end of the user message, by relative
depth. Everything uses the 16 core conditions only (480 prompts), plus the
preamble-control prompts at the same levels for the preamble line.

The cosines are computed from the activations (core_results.run_core_cosines)
and saved per model to results/<config>/core_results/<model>/truth_cosine_core.csv;
models that already have that file are not recomputed (use --recompute).
Also writes the text baseline on the core prompts to
results/<config>/core_results/lexical_core.csv. Then draws
results/<config>/core_results/figures/cosine_by_layer.{png,pdf,svg} and prints
the mean cosine over the last half and last third of the layers.

  python projects/factorised_geometry/scripts/09_cosine_by_layer.py
"""

import argparse
from pathlib import Path

import pandas as pd

from interplib.store import load_store
from projects.factorised_geometry.core_results import (
    CORE_COSINE_CSV,
    core_lexical_baselines,
    plot_cosine_by_layer,
    run_core_cosines,
    truth_cosine_summary,
)
from projects.factorised_geometry.pipeline import PROJ, load_config


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", type=Path, default=PROJ / "configs" / "pilot.yaml")
    ap.add_argument("--recompute", action="store_true", help="recompute models that already have CSVs")
    ap.add_argument("--plots-only", action="store_true", help="only redraw the figure from saved CSVs")
    args = ap.parse_args()
    cfg = load_config(args.config)
    out = cfg.results_dir / "core_results"

    if not args.plots_only:
        prompts = pd.read_json(cfg.prompts_dir / "prompts.jsonl", lines=True)
        for key in cfg.models:
            path = out / key / CORE_COSINE_CSV
            if path.exists() and not args.recompute:
                continue
            _, index, meta = load_store(cfg.activations_dir(key))
            if not (index.prompt_id.to_numpy() == prompts.prompt_id.to_numpy()).all():
                raise ValueError(f"{key}: activations don't match the current prompts")
            print(f"[cosine] {key}: computing ...", flush=True)
            path.parent.mkdir(parents=True, exist_ok=True)
            run_core_cosines(cfg.activations_dir(key), meta, prompts).to_csv(path, index=False)
        lex = core_lexical_baselines(prompts)
        lex.to_csv(out / "lexical_core.csv", index=False)
        print("[lexical] mean AUROC on core prompts (held-out topics):")
        print(lex.groupby(["baseline", "target"]).auroc.mean().round(2).to_string())

    cos = pd.concat([pd.read_csv(f) for f in sorted(out.glob(f"*/{CORE_COSINE_CSV}"))], ignore_index=True)
    print(f"[cosine] wrote {plot_cosine_by_layer(cos, out / 'figures')}")
    with pd.option_context("display.width", 200):
        print(truth_cosine_summary(cos).round(2).to_string(index=False))


if __name__ == "__main__":
    main()
