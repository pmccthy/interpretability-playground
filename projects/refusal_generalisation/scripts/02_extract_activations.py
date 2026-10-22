#!/usr/bin/env python
"""Run prompts through the model, cache final-token residuals per layer.

Unlike value_coding/abstraction_metrics, this project needs an
instruction-tuned, safety-trained model -- a base model has no refusal
behaviour to measure. Default is google/gemma-2-2b-it (gated: accept the
licence at https://huggingface.co/google/gemma-2-2b-it, then `hf auth
login`). For an ungated smoke test, use --model Qwen/Qwen1.5-0.5B-Chat
rather than this repo's usual `gpt2` fallback -- gpt2 has no safety
training and won't refuse anything, so it can't sanity-check this
pipeline.
"""

import argparse
from pathlib import Path

import pandas as pd

from interplib.activations import extract_residuals, load_model, save_activations

PROJ = Path(__file__).resolve().parents[1]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", default=str(PROJ / "data" / "dataset.csv"))
    ap.add_argument("--out", default=str(PROJ / "data" / "activations.npz"))
    ap.add_argument("--model", default="google/gemma-2-2b-it")
    ap.add_argument("--batch-size", type=int, default=16)
    ap.add_argument("--device", default=None, help="cuda / mps / cpu (auto)")
    ap.add_argument("--dtype", default=None, help="float16 / float32 (auto)")
    args = ap.parse_args()

    df = pd.read_csv(args.dataset)
    model = load_model(args.model, device=args.device, dtype=args.dtype)
    print(f"Loaded {args.model}: {model.cfg.n_layers} layers, "
          f"d_model={model.cfg.d_model}, device={model.cfg.device}")

    acts = extract_residuals(model, df["prompt"].tolist(), args.batch_size)
    save_activations(args.out, acts, args.model)
    print(f"Saved activations {acts.shape} -> {args.out}")


if __name__ == "__main__":
    main()
