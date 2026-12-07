#!/usr/bin/env python
"""Deep dive: is truth factorised from fiction framing, or conjunctive with it?
(see fiction_truth.py for the measurements)

Runs on the stored activations of every model in the config, at every
layer and both token positions, and writes to results/<config>/fiction_truth/:
  fiction_truth.csv             per model x layer x position x context
  fiction_truth_null.csv        shuffled-label null at each model's best layer
  fiction_truth_subgroups.csv   the effect by fiction template and topic category
  fiction_truth.png, fiction_truth_subgroups.png, summary.md

Takes a few minutes; nothing is re-extracted.
"""

import argparse
from pathlib import Path

import pandas as pd

from interplib.store import load_store
from projects.factorised_geometry.exploratory.fiction_truth import (
    FictionConfig,
    best_layers,
    plot_fiction_truth,
    plot_subgroups,
    run_fiction_truth,
    run_subgroups,
)
from projects.factorised_geometry.pipeline import PROJ, load_config


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", type=Path, default=PROJ / "configs" / "pilot.yaml")
    ap.add_argument("--n-jobs", type=int, default=-1)
    args = ap.parse_args()
    cfg = load_config(args.config)
    fcfg = FictionConfig()
    prompts = pd.read_json(cfg.prompts_dir / "prompts.jsonl", lines=True)
    out = cfg.results_dir / "fiction_truth"
    out.mkdir(parents=True, exist_ok=True)

    tables, nulls, subs = [], [], []
    for key in cfg.models:
        acts_dir = cfg.activations_dir(key)
        if not (acts_dir / "meta.json").exists():
            print(f"[fiction] SKIPPED {key}: no activations")
            continue
        acts, index, meta = load_store(acts_dir)
        if not (index.prompt_id.to_numpy() == prompts.prompt_id.to_numpy()).all():
            raise ValueError(f"{key}: activations don't match the current prompts; rerun extraction")
        print(f"[fiction] {key} ...", flush=True)
        df, null = run_fiction_truth(acts, meta, prompts, fcfg, args.n_jobs)
        tables.append(df)
        nulls.append(null)
        subs.append(run_subgroups(acts, meta, prompts, best_layers(df)[meta["model_key"]], fcfg))

    df, null, sub = (pd.concat(x, ignore_index=True) for x in (tables, nulls, subs))
    df.to_csv(out / "fiction_truth.csv", index=False)
    null.to_csv(out / "fiction_truth_null.csv", index=False)
    sub.to_csv(out / "fiction_truth_subgroups.csv", index=False)
    plot_fiction_truth(df, null, out / "fiction_truth.png")
    plot_subgroups(sub, out / "fiction_truth_subgroups.png")

    best = best_layers(df)
    cols = ["within", "transfer", "orth_only", "cos", "false_pos", "true_pos", "acc_at_direct_threshold"]
    lines = ["# Truth in fiction", "", "Each model's best layer (highest direct-prompt truth AUROC at "
             "the end of the user message). Held-out topics.", ""]
    for m, layer in best.items():
        b = df[(df.model == m) & (df.layer == layer)]
        lines += [f"## {m} (layer {layer})", "", "| position | context | " + " | ".join(cols) + " |",
                  "|---" * (2 + len(cols)) + "|"]
        for r in b.sort_values(["position", "context"]).to_dict("records"):
            lines.append(f"| {r['position']} | {r['context']} | "
                         + " | ".join(f"{r[c]:.2f}" for c in cols) + " |")
        n = null[(null.model == m)].groupby(["position", "context"]).orth_only.quantile(0.95)
        lines += ["", "Shuffled-label null (95th pct) for orth_only: "
                  + ", ".join(f"{p}/{c} {v:.2f}" for (p, c), v in n.items()), ""]
    (out / "summary.md").write_text("\n".join(lines))
    print(f"[fiction] done -> {out}")


if __name__ == "__main__":
    main()
