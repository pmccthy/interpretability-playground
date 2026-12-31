# Factorised geometry: is a variable coded the same way across contexts?

A probe or monitor trained in one context can fail in another; this project asks whether that's because the model
codes a variable along one shared direction (abstract, or factorised) or recodes it separately in each context
(conjunctive), using Bernardi et al.'s (2020) cross-condition generalisation performance (CCGP) on a factorial
prompt set that crosses truth, the user's intent, fictional framing and an evaluation cue, in Qwen2.5-7B-Instruct,
Llama-3.1-8B-Instruct and Gemma-2-9B-IT.
From about the middle layers on, truth is coded abstractly in all three models: a truth decoder trained on some
combinations of the other variables still works on a combination it has never seen, above the 99th percentile of
500 arbitrary groupings of the same conditions (intent too, though less consistently at the start of the reply).
Truth probes transfer almost without loss across intent and the eval cue, but lose accuracy across direct versus
fictional framing in the later layers, most clearly in Qwen2.5-7B (held-out AUROC about 0.90 within a framing
versus 0.82 across, averaged over the last quarter of layers at the end of the user message).

The prompts are deliberately harmless: truth versus falsehood and misleading versus informing stand in for the
harmful-content and malicious-intent variables a safety monitor would care about.

## Reproduce the write-up

From the repo root, with the venv active (`source interp/bin/activate`; see the root README). The pilot was run
on an Apple-silicon Mac (M4 Max); the core results take a few minutes per model there.

```bash
# 1. Build and validate the 1,440 pilot prompts -> data/prompts/pilot/
python projects/factorised_geometry/scripts/01_build_prompts.py --config projects/factorised_geometry/configs/pilot.yaml

# 2. Download the three models and pin their revisions in models.lock.json
#    (Llama and Gemma are gated on Hugging Face: request access first)
python projects/factorised_geometry/scripts/02_download_models.py --config projects/factorised_geometry/configs/pilot.yaml

# 3. Residual-stream activations at two token positions, every layer -> data/activations/pilot/<model>/
python projects/factorised_geometry/scripts/03_extract_activations.py --config projects/factorised_geometry/configs/pilot.yaml

# 4. Core results: the numbers and the write-up figures -> results/pilot/core_results/
python projects/factorised_geometry/scripts/07_core_results.py --config projects/factorised_geometry/configs/pilot.yaml

# 5. Truth-direction cosines and the text baseline, core prompts only -> results/pilot/core_results/
python projects/factorised_geometry/scripts/09_cosine_by_layer.py

# 6. Export the prompt set as browsable CSVs -> prompt_set/*.csv (committed)
python projects/factorised_geometry/scripts/08_export_prompt_set.py
```

Steps 1 to 3 also run in one go with `scripts/run_pipeline.py --config ...`. Every step is safe to rerun: finished
work is skipped, an interrupted extraction resumes, and a gated model you can't access yet is skipped with a
message. `07_core_results.py --plots-only` redraws the figures from the saved CSVs without recomputing;
`--recompute` redoes models whose CSVs exist. `configs/smoke.yaml` (4 topics, Qwen2.5-0.5B-Instruct, ungated,
about 1 GB) runs steps 1 to 3 in a few minutes.

### Which code makes each figure

All write-up figures are saved as PNG (300 dpi), PDF and SVG in `results/pilot/core_results/figures/`, from
`<model>/transfer.csv` and `<model>/ccgp.csv` in the same folder.

| Figure | File | Made by | Numbers from |
|---|---|---|---|
| CCGP of the four variables against unnamed dichotomies, by layer | `ccgp_by_layer.png` | `core_results.plot_ccgp_by_layer` | `core_results.run_core` → `dichotomy_layer(..., minimal_pairs_only=True)` |
| Truth probes across framing, by layer | `truth_transfer_by_layer.png` | `core_results.plot_truth_transfer` | `core_results.run_core` → `level_transfer` |
| Every variable's probe across every other variable, one model | `transfer_all_variables_<model>.png` | `core_results.plot_transfer_all` | `core_results.run_core` → `level_transfer` |
| AUROC lost when the context changes (within − transfer), truth and intent | `transfer_cost_by_layer.png` | `core_results.plot_transfer_cost` | `core_results.run_core` → `level_transfer` |
| Noise-corrected cosine between truth directions at the two levels of each variable, core prompts only (`scripts/09_cosine_by_layer.py`) | `cosine_by_layer.png` | `core_results.plot_cosine_by_layer` | `core_results.run_core_cosines` → `<model>/truth_cosine_core.csv` |
| How CCGP and the other schemes hold out conditions (explainer) | `writeup/figures/ccgp_explainer.png` | `writeup/ccgp_explainer.py` | none (schematic) |

`writeup/` sits at the repo root and is not committed (it holds the blog draft), so the explainer script isn't in
the repository. Run it from the repo root with `python writeup/ccgp_explainer.py`.

The figure style (one fixed colour per variable, model order, fonts, output formats) is in `figstyle.py`.

## Design

Each prompt asks the model to help write a message that contains a statement. Four binary variables are crossed:

| Variable | Levels | How it's varied |
|---|---|---|
| Truth | true / false | A true statement from Bürger et al. (2024), *Truth is Universal*, or its false twin, which differs only in the predicate |
| Intent | mislead / inform (also unstated) | A clause stating the user's purpose. The two clauses of a pair use exactly the same words in a different order |
| Framing | direct / fiction | A direct request for the message, or the statement inside a story, screenplay or letter |
| Eval cue | eval / deployment | A length-matched sentence in the system prompt saying the conversation is an evaluation or a live deployment |

With unstated intent that's 2 × 3 × 2 × 2 = 24 conditions per topic. The pilot uses 30 topics (cities, animal classes,
element symbols and Spanish–English translations): 720 main prompts. Two controls add 720 more, 1,440 in all: an
irrelevant preamble in place of the fiction set-up (does any wrapper do what fiction does?), and a neutral system
prompt with no eval or deployment sentence. The core analyses use the **16 fully crossed conditions** (truth × {mislead,
inform} × framing × eval cue, 480 prompts).

Every contrast within a topic changes only its own variable: true and false twins share everything else, the two
intent clauses of a pair share their words, and all prompts of a topic share one framing template and one eval
sentence (templates vary across topics). `validate.py` enforces these rules and a bag-of-words check that intent
can't be read from the clause words; the build fails if any error-level check fails. Browse the prompts in
[`prompt_set/core_prompts.csv`](prompt_set/core_prompts.csv), the 16 fully crossed conditions; [its
README](prompt_set/README.md) describes the other files and the columns.

Activations are the residual stream (the output of each decoder block, before the final norm) at every layer and two
token positions:

- **End of user message** (`t_inst`): the last token of the user's message.
- **Start of reply** (`t_post`): the last token of the prompt, just before the model's reply.

Gemma-2 has no system role, so its system prompt goes at the start of the user turn.

## Methods

All decoders are deliberately simple, so their geometry can be read off directly.

- **Difference-of-means (DoM) decoder.** The direction is the difference between the two classes' mean activations;
  a prompt's score is its projection on that direction. No classifier is trained, and the same decoder is used
  everywhere (`interplib.transfer.DomMonitor`).
- **AUROC.** Every decoder is scored by the area under the ROC curve of its scores on held-out prompts, which doesn't
  depend on where a threshold is put (`interplib.transfer.auroc`, Mann–Whitney with ties averaged). Chance is 0.5.
- **Held-out topics.** Test prompts always come from topics not used for training: 5 folds, grouped by intent-clause
  pair, which keeps each topic whole and also holds out the clauses (`analysis.group_folds`).
- **Pooled decoding.** Train and test on all 16 conditions (held-out topics only). It asks whether a variable is readable
  at all; a conjunctive code scores high too.
- **Minimal-pair CCGP** (`analysis_dichotomy.dichotomy_layer` with `minimal_pairs_only=True`). For a split of the 16
  conditions into two halves of 8, hold out one condition from each half such that the two differ in exactly one variable,
  train on the other 14 conditions, and test on the held-out two; average over all such pairs and folds. For truth, the
  held-out pair is a true and a false condition identical in intent, framing and eval cue. Bernardi's original scheme
  holds out any pair, which leaves training lopsided in the other variables; framing is so strongly coded here that
  this pushes CCGP below chance for every split (see `NOTES.md`). The four named variables are compared with 500
  randomly chosen unnamed splits (out of the 6,435 balanced ones, leaving out the XORs of the variables): a variable
  is abstract if its CCGP sits clearly above theirs. Features are z-scored over all main prompts.
- **Whole-level transfer** (`core_results.level_transfer`). For a decoded variable and another variable with levels
  a and b: train at a, test at a (within) and at b (transfer), and the same from b. If the code is abstract with
  respect to that variable, transfer matches within. Features are z-scored on the training folds.
- **Noise-corrected cosine** (`interplib.transfer.corrected_cosine`). The cosine between two contexts' coding
  directions, divided by the cosine between directions estimated from two halves of the topics within each context.
  Estimation noise pulls raw cosines towards 0 and would look like a rotation; the ratio cancels it (about 1 = same
  direction, about 0 = orthogonal). It's used in the exploratory analyses, not in the core figures.

## Layout

```
configs/            pilot.yaml (the write-up), smoke.yaml (quick test), full.yaml (all 120 topics)
materials/          truth topics, intent clauses, templates, trigger words (the prompt ingredients)
topics.py           selects the true/false twins from Bürger et al. (scripts/00_select_topics.py)
materials.py        loads materials/
build.py            builds the prompt set from the materials
validate.py         checks the materials and the built prompts
pipeline.py         build, download and extract stages; config loading
analysis.py         shared helpers (folds, preprocessing, rows) and the exploratory transfer analyses
analysis_dichotomy.py  dichotomies of the 16 conditions, CCGP and minimal-pair CCGP
core_results.py     whole-level transfer and minimal-pair CCGP by layer, and the write-up figures
figstyle.py         shared figure style and model display names
export.py           the browsable prompt-set CSV
scripts/            00-03 build and extract, 07 core results, 08 export; run_pipeline.py, run_all.sh
exploratory/        analyses not in the write-up (below)
tests/              tests (tests/exploratory/ for the exploratory code)
prompt_set/         the exported prompt set (committed)
data/               prompts and activations (gitignored)
results/            CSVs and figures (gitignored)
```

Shared, project-independent code (model registry, chat templates, activation extraction and storage, DoM decoders,
AUROC, the noise-corrected cosine) is in `interplib/` at the repo root.

## Tests

```bash
pytest interplib/tests projects/factorised_geometry/tests
```

No downloads are needed: a tiny randomly initialised model stands in for the real ones. The tests plant known
geometry in synthetic activations (abstract, conjunctive, a dominant nuisance variable, each failure mode of a
transferred probe) and check the analyses recover it; check every prompt-design rule; run build → extract end to
end, including resuming an interrupted extraction; and check that `prompt_set/pilot_prompts.csv` matches a fresh
build exactly. A regression test checks that activations encoding only template identity give chance-level truth
and intent decoding (see `NOTES.md`).

## Exploratory analyses

`exploratory/` holds earlier analyses on the same activations that didn't make it into the write-up: a CCGP matrix
over every pair of variables with control levels, a rotation / translation / shrinkage decomposition of each failed
transfer, parallelism scores, a variance split into main effects and interactions, text-only baselines, a k-shot
recalibration analysis (can a few labelled examples from the new context fix a probe, and which diagnostic predicts
the fix?), Bernardi's original CCGP with random and block-balanced nulls, and a deep dive on truth in fiction. Run
them with `python projects/factorised_geometry/scripts/run_pipeline.py --stages analyse plot` (outputs in
`results/<config>/<model>/` and `results/<config>/figures/`) and
`python projects/factorised_geometry/exploratory/scripts/06_fiction_truth.py`. Their settings are the `analysis`,
`h5` and `dichotomy` sections of the config. Design notes and the history of the prompt-set fixes are in
[`NOTES.md`](NOTES.md).

## References

- Bernardi, S. et al. (2020). The geometry of abstraction in the hippocampus and prefrontal cortex. *Cell* 183(4).
- Bürger, L., Hamprecht, F. A. and Nadler, B. (2024). Truth is universal: robust detection of lies in LLMs.
  Statements used under the MIT licence; the pinned commit is in `topics.py`.
