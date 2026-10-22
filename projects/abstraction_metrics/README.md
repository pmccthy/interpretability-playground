# Abstraction metrics (CCGP / parallelism score / shattering dimensionality) in LLMs

Applies the geometric toolkit from Bernardi et al. (2020), *The Geometry of
Abstraction in the Hippocampus and Prefrontal Cortex*, to LLM residual-stream
representations. `value_coding` already implements one instance of this idea
(cross-context transfer + decoder angle for a single dichotomy); this project
generalises it: many dichotomies, parallelism score, shattering
dimensionality, and a null distribution to judge whether a feature's CCGP is
actually unusual.

## Background

Bernardi et al. define abstraction geometrically. Given a set of task
*conditions* (cells of a factorial design, e.g. context x value x action),
a feature is **abstractly coded** if a linear decoder trained to read it out
under some conditions generalises to held-out conditions (**CCGP**), and if
the "coding direction" for that feature stays consistent across conditions
(**parallelism score**, the geometric, decoder-free counterpart). Both are
judged against **shattering dimensionality**: the average decodability of
*all* balanced dichotomies of the conditions, which tells you how much any
old grouping is linearly separable in a high-dimensional representation, so
that a "meaningful" dichotomy's CCGP can be compared to what's typical rather
than read off in isolation.

## Design

Positive-control dataset: 3 binary features crossed factorially into 8
conditions --

- **sentiment** (positive / negative) -- the feature of interest
- **topic** (restaurant review / movie review) -- nuisance dimension 1
- **tense** (present / past) -- nuisance dimension 2

Each condition is realised by 5 topic-specific nouns x 5 sentiment-specific
adjectives x 3 (present/past-matched) templates = 75 prompts/condition, 600
total (see `dataset.py`). Sentiment is chosen as the target feature because
it's a case LLMs are fairly well known to encode close to linearly
(Tigges et al. 2023 and others), so it's a sanity check that the pipeline
recovers a strong result before trusting it on murkier features -- unlike
`value_coding`'s value-in-context question, where the answer wasn't obvious
going in.

Prompts run through the model with per-layer final-token residual-stream
activations cached (`interplib.activations`, shared with `value_coding`),
then analysed per layer with `interplib.geometry`:

1. **CCGP** for each of the 3 main dichotomies (sentiment, topic, tense):
   train on 6 of the 8 conditions, test on the 2 held out, averaged over all
   4x4 = 16 such splits.
2. **Parallelism score** for each dichotomy, using the coding vectors implied
   by the factorial design (e.g. for sentiment: 4 positive-minus-negative
   centroid differences, one per topic x tense combination, mean pairwise
   cosine between them).
3. **Shattering dimensionality**: mean ordinary (non-cross-condition) CV
   accuracy across all 35 balanced dichotomies of the 8 conditions --
   including the 3 meaningful ones and 32 "arbitrary" ones with no
   consistent semantic content.
4. **Null percentile**: each main feature's ordinary-CV accuracy ranked
   against the other 32 dichotomies' accuracy (cheap, computed for free from
   step 3). `--full-null` additionally ranks CCGP itself against full CCGP
   of the other 32 dichotomies (expensive: ~35x16 probe fits/layer).

All metrics are computed per layer, matching `value_coding`'s layerwise
design.

## Run

From the repo root (env set up per the root README):

```bash
python projects/abstraction_metrics/scripts/01_generate_dataset.py
python projects/abstraction_metrics/scripts/02_extract_activations.py
python projects/abstraction_metrics/scripts/03_run_analysis.py
```

Each script has `--help`. Useful flags: `02 --model gpt2` (ungated smoke
test), `03 --full-null` (full CCGP null, slow), `03 --C 0.1` (probe
regularisation).

## Outputs

`results/abstraction_results.csv` -- long-format, one row per
(layer, metric). Metrics: `ccgp_<feature>`, `ps_<feature>`,
`sd_percentile_<feature>`, `shattering_dimensionality`, and (with
`--full-null`) `ccgp_percentile_<feature>`.
`results/ccgp_by_layer.png`, `ps_by_layer.png`, `sd_by_layer.png`.

## Interpretation cheat-sheet

| Observation | Reading |
|---|---|
| CCGP >> 0.5, PS near 1, well above SD/null | Abstractly (factorised) coded |
| CCGP ~= 0.5, PS ~= 0 | Not linearly abstract at this layer/position |
| CCGP high but indistinguishable from the null (`sd_percentile` not near 100) | Representation may just be high-dimensional enough to shatter everything -- CCGP alone is not evidence of a special geometry |
| CCGP and PS disagree | Decoder-based and geometric views can diverge (Bernardi et al.'s own headline finding for hippocampal action coding) -- worth digging into per-condition |

## Ideas / extensions

- Apply the same toolkit to `value_coding`'s context x value design directly
  (it's only 2 binary features / 4 conditions, but CCGP, PS, and the 3
  balanced dichotomies are still well defined -- `factorial_matched_pairs`
  and `enumerate_balanced_dichotomies` in `interplib/geometry.py` work for
  any even number of conditions).
- Probe at the item-token position instead of sequence-final token.
- Add a third "real" feature to make an 8-condition x 3-feature design (e.g.
  sentiment x topic x formality) so all 3 dichotomies are semantic, and
  compare their CCGP/PS against a genuinely meaningless 4th "control"
  dichotomy built by shuffling condition labels.
- Compare model scales (Pythia suite) or base vs instruction-tuned.
- **Manifold generalisation**: CCGP/PS assume a feature's coding direction is
  a straight line. Goodfire's manifold-steering work
  (https://www.goodfire.com/research/manifold-steering) shows some features
  (e.g. days of the week in Llama-3.1-8B) live on curved 1-D manifolds
  instead, with geodesic distance on the activation manifold matching
  distance on the behavioural output distribution (r~=0.99). A natural
  follow-on: take a manifold-shaped feature, fit its curve in one context,
  and test whether that curve (vs. a straight steering vector) transfers to
  a second context -- a behavioural, steering-based analogue of parallelism
  score for non-linear features.
