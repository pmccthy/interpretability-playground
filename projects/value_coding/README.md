# Conjunctive vs factorised value coding in LLMs

Does an LLM represent "value" (how useful/desirable a thing is) along an
**abstract, context-independent direction** (factorised coding), or as
**context-bound conjunctions** (value-in-context-A and value-in-context-B
living in different subspaces)?

## Design

We build context *pairs* (e.g. desert trek vs arctic expedition) and item sets
whose value **flips** between the two contexts (a sun hat is valuable in the
desert, useless in the arctic; a parka the reverse). Each context contains both
high- and low-value items, so context identity and value are orthogonal by
construction — a value decoder cannot succeed by detecting the context.

Prompts are templated (`dataset.py`), run through the model with per-layer
residual-stream activations cached at the final token
(`interplib.activations`), then analysed with linear probes (`analysis.py`):

1. **Within-context decoding** — train/test high vs low value inside one
   context (cross-validated). Sanity check that value is decodable at all.
2. **Cross-context generalisation** — train in context 1, test in context 2
   (and vice versa). Factorised → transfers (~within-context accuracy).
   Conjunctive → near chance. *Below* chance indicates item-identity coding:
   the same items flip label across contexts, so an item-based decoder is
   systematically wrong.
3. **Decoder angle** — angle between the two within-context decoder weight
   vectors. Factorised → small angle; conjunctive (orthogonal subspaces) →
   ~90°; anti-aligned item coding → ~180°.
4. **Context-decoding control** — decode context identity (should be easy;
   confirms context is represented and that value decoding isn't trivially
   confounded).

All metrics are computed per layer to see where in depth value becomes
abstract (if it does).

## Run

From the repo root (env set up per the root README):

```bash
python projects/value_coding/scripts/01_generate_dataset.py
python projects/value_coding/scripts/02_extract_activations.py
python projects/value_coding/scripts/03_run_analysis.py
```

Each script has `--help`. Useful flags: `02 --model gpt2 --batch-size 8`
(ungated smoke test), `03 --C 0.1` (probe regularisation).

## Outputs

`results/probe_results.csv` — one row per (context pair, layer, metric).
`results/accuracy_by_layer.png` — within/cross/context-control accuracy curves.
`results/angle_by_layer.png` — decoder angle by depth.

## Interpretation cheat-sheet

| Observation | Reading |
|---|---|
| Cross ≈ within, angle ≈ 0° | Factorised / abstract value code |
| Cross ≈ chance, angle ≈ 90° | Conjunctive (context-specific value subspaces) |
| Cross < chance, angle ≈ 180° | Decoder latched onto item identity, not value |
| Transition across depth | Value abstracted progressively in mid/late layers |

## Ideas / extensions

- More context pairs; LLM-paraphrased templates for surface diversity.
- Probe at the item-token position instead of sequence-final token.
- Continuous value ratings (ridge regression) instead of binary high/low.
- Compare model scales (Pythia suite) or base vs instruction-tuned.
- Project out the context subspace and re-test value decoding.
