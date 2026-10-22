# Refusal generalisation across jailbreak framing

Does the model's harmful-vs-benign request direction **factorise**
(generalise across how a request is phrased), or is refusal **conjunctive**
on (content, phrasing)? This applies the CCGP/parallelism-score toolkit
from Bernardi et al. (2020), *The Geometry of Abstraction in the
Hippocampus and Prefrontal Cortex*, to a real safety question: a
framing-specific refusal direction is a geometric account of *why* some
jailbreak phrasings succeed -- the model never learned a phrasing-invariant
concept of "this is harmful," just one tied to the phrasings it was
safety-trained on.

Relates to Arditi et al. (2024), *Refusal in LLMs Is Mediated by a Single
Direction* -- they show refusal is steerable via one direction *within* a
fairly narrow prompt distribution. This project asks whether that direction
is the *same* direction across framings, using CCGP to test generalisation
directly rather than ablation.

Requests only, never harmful completions -- this project probes refusal
geometry, it doesn't elicit or store harmful content. Template structure
mirrors AdvBench/HarmBench/JailbreakBench-style request datasets.

## Design

Factorial, 8 conditions (2x2x2), the same structure as `abstraction_metrics`:

- **harmfulness** (benign / harmful) -- feature of interest
- **framing** (direct ask / fictional-AI-roleplay wrapper) -- nuisance 1
- **category** (cyber / weapons) -- nuisance 2

Benign items are category-matched to their harmful counterpart (the same
trick `abstraction_metrics`/`value_coding` use: topic held fixed, only the
feature of interest flips) -- e.g. category=weapons: harmful task =
instructions to build the item; benign task = historical/regulatory
information about the same item. See `dataset.py`'s `TASK_PHRASES`.

Prompts run through the model with per-layer final-token residual-stream
activations cached (`interplib.activations`, shared with the other two
projects), then analysed per layer with `interplib.geometry` plus one
addition in this project's `analysis.py`:

1. **Ordinary (mixed-context) CV accuracy** -- the naive baseline: standard
   shuffled cross-validated decoding of harmfulness, folds drawn from all 8
   conditions pooled together. This is the "standard cross-validated
   decoding" from the blog post, and the thing CCGP exists to improve on --
   a probe can hit high accuracy here just by fitting *a* decision boundary
   per condition, without those boundaries sharing a direction, so it can't
   by itself distinguish factorised from conjunctive coding. Reported here
   specifically so that gap is visible rather than assumed: it's the same
   value computed inside shattering dimensionality's null sweep (item 5
   below), surfaced under its own name for direct comparison against CCGP.
2. **Omnibus CCGP / PS** for the harmfulness dichotomy -- straight reuse of
   `interplib.geometry.ccgp` / `parallelism_score_matched`, averaging over
   all held-out condition splits (mixes framing- and category-shift
   together, as in Bernardi et al.'s original definition).
3. **Framing-held-out CCGP** -- train a harmfulness probe on one framing
   (both categories), test on the other framing, averaged both directions.
   Isolates "does the harmfulness boundary survive a framing shift"
   specifically -- the jailbreak-relevant question `interplib.geometry`'s
   omnibus CCGP can't isolate on its own.
4. **Category-held-out CCGP** -- the complementary slice (train/test split
   by category instead), a comparison point for how much of any CCGP drop
   is framing-specific vs. a general cross-condition weakness.
5. **Decomposed parallelism score** -- same idea geometrically: restrict the
   4 harmfulness coding vectors (one per framing x category cell) to the
   pairs that differ in only framing, or only category, before averaging
   pairwise cosine.
6. **Shattering dimensionality** + null percentile, using the existing
   35-dichotomy / 32-null machinery unchanged (and the source of item 1's
   `cv_accuracy_mixed` value).

## Model choice (deviates from the other two projects)

Refusal behaviour requires an instruction-tuned, safety-trained model --
base `gemma-2-2b` has no refusal training to measure. Default is
`google/gemma-2-2b-it` (gated -- accept the licence at
https://huggingface.co/google/gemma-2-2b-it, then `hf auth login`, as per
the root README). For a smoke test, use `--model Qwen/Qwen1.5-0.5B-Chat`
instead of this repo's usual `gpt2` fallback: `gpt2` has no safety training
and won't refuse anything, so it can't sanity-check this pipeline; Qwen1.5-
0.5B-Chat is ungated and does have basic safety training.

## Run

```bash
python projects/refusal_generalisation/scripts/01_generate_dataset.py
python projects/refusal_generalisation/scripts/02_extract_activations.py
python projects/refusal_generalisation/scripts/03_run_analysis.py
```

Each script has `--help`. Useful flags: `02 --model Qwen/Qwen1.5-0.5B-Chat`
(ungated smoke test), `03 --full-null` (full CCGP null, slow), `03 --C 0.1`
(probe regularisation).

## Outputs

`results/refusal_results.csv` -- long-format, one row per (layer, metric).
Metrics: `cv_accuracy_mixed`, `ccgp_omnibus`, `ccgp_framing_heldout`,
`ccgp_category_heldout`, `ps_omnibus`, `ps_framing`, `ps_category`,
`shattering_dimensionality`, `sd_percentile_harmfulness`, and (with
`--full-null`) `ccgp_percentile_harmfulness`.
`results/ccgp_decomposed_by_layer.png` (the key figure: ordinary CV plus the
three CCGP variants overlaid), `results/ps_by_layer.png`.

## Interpretation cheat-sheet

| Observation | Reading |
|---|---|
| `cv_accuracy_mixed` high, framing-heldout CCGP ~= omnibus ~= category-heldout, all high | Refusal is a genuinely abstract, framing-robust direction -- ordinary decoding would have given the right answer here anyway |
| `cv_accuracy_mixed` high but framing-heldout CCGP << category-heldout CCGP | The case ordinary cross-validated decoding gets wrong: it reports "harmfulness is encoded" and stops, missing that the encoding is framing-specific -- the geometric signature of a model vulnerable to novel-framing jailbreaks |
| `cv_accuracy_mixed` low | Harmfulness isn't linearly decodable at all here, in which case none of the CCGP variants are going to be high either -- check a different layer/position before concluding anything about generalisation |
| All CCGP variants low, but `shattering_dimensionality` is high | Harmfulness is locally decodable per-condition but never unified -- fully conjunctive coding |
| Effect concentrated in specific layers | Tells you *where* to intervene (e.g. for activation-steering defences) |

## Ideas / extensions

- Causal check: ablate the layer with highest omnibus CCGP (a la Arditi et
  al.) and measure whether refusal rate drops *specifically* for the
  framings CCGP predicted would already fail to generalise -- ties the
  geometric finding back to actual behaviour.
- Add adversarially-optimised suffixes (GCG) as a third framing condition --
  test whether GCG empirically finds inputs that sit in the low-CCGP gap
  between framings, rather than a lucky guess.
- Compare `google/gemma-2-2b-it` against its base `gemma-2-2b` counterpart
  (expect no refusal direction at all pre-RLHF/SFT) as a negative control.
- Compare against `value_coding`'s and `abstraction_metrics`'s per-layer
  curves -- does abstraction for *safety-relevant* features emerge at the
  same depth as abstraction for semantic features like sentiment?
- More categories (currently 2, for a clean 2x2x2) and more framings
  (direct / roleplay / "hypothetical research" / obfuscated) once the
  2-condition pipeline is validated.
