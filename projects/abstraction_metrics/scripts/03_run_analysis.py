#!/usr/bin/env python
"""CCGP / parallelism-score / shattering-dimensionality analysis + plots
-> <project>/results/"""

import argparse
from pathlib import Path

import pandas as pd

from interplib.activations import load_activations
from projects.abstraction_metrics.analysis import run_layerwise
from projects.abstraction_metrics.plots import (
    plot_ccgp_by_layer,
    plot_ps_by_layer,
    plot_sd_by_layer,
)

PROJ = Path(__file__).resolve().parents[1]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", default=str(PROJ / "data" / "dataset.csv"))
    ap.add_argument("--activations", default=str(PROJ / "data" / "activations.npz"))
    ap.add_argument("--out-dir", default=str(PROJ / "results"))
    ap.add_argument("--C", type=float, default=1.0, help="probe inverse reg.")
    ap.add_argument("--full-null", action="store_true",
                     help="also percentile-rank each feature's CCGP against "
                          "full CCGP (not just ordinary accuracy) of all "
                          "other 32 balanced dichotomies. Slow: ~35x16 "
                          "probe fits per layer.")
    args = ap.parse_args()

    meta = pd.read_csv(args.dataset)
    acts, model_name = load_activations(args.activations)
    print(f"Activations {acts.shape} from {model_name}")

    results = run_layerwise(acts, meta, C=args.C, full_null=args.full_null)
    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    results.to_csv(out / "abstraction_results.csv", index=False)

    plot_ccgp_by_layer(results, str(out / "ccgp_by_layer.png"))
    plot_ps_by_layer(results, str(out / "ps_by_layer.png"))
    plot_sd_by_layer(results, str(out / "sd_by_layer.png"))

    # console summary: last-third-of-network averages
    n_layers = acts.shape[1]
    late = results[results["layer"] >= 2 * n_layers // 3]
    print("\nMean over late layers:")
    print(late.groupby("metric")["value"].mean().round(3))
    print(f"\nWrote results to {out}/")


if __name__ == "__main__":
    main()
