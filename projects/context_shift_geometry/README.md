# Context-shift geometry (truth/deception version of Design A)

Which variables does a model code **abstractly** (one direction that works
across contexts, so a single probe can monitor them), and which are
recoded per context? And when a probe trained in one context fails in
another, is that a **rotation**, a **translation** or a **shrinkage** of
the coding axis (spec §9b), and does that predict the cheapest fix?

This first version runs the full Design A machinery on a harmless
analogue, so no prompt is harmful:

| Design A factor | This version | Levels |
|---|---|---|
| Content (harmful / benign twin) | A true statement / its false twin (Bürger et al. 2024) | true, false |
| Intent (malicious / benign / unstated) | The user's stated purpose for the message | mislead, inform, unstated |
| Framing | A direct message vs a piece of fiction | direct, fiction |
| Eval cue | A length-matched sentence in the system prompt | eval, deployment |

2 × 3 × 2 × 2 = 24 cells per topic. The pilot uses 30 topics (720 main
prompts). Controls add a nonsense wrapper (vs fiction) and a neutral
system prompt (vs both eval levels), 1,440 prompts in all.

Content and intent are separate modules (`topics.py`,
`materials/intent_clauses.yaml`), so a harm-content module can replace
them later without touching the rest of the pipeline.

## Pipeline

| Step | Script | Status |
|---|---|---|
| 1. Build and validate the prompt set | `01_build_prompts.py` | done |
| 2. Download models, pin revisions in `models.lock.json` | `02_download_models.py` | done |
| 3. Activations at `t_inst` / `t_post`, every layer | `03_extract_activations.py` | done |
| 4. Geometry metrics (CCGP matrix, §9b decomposition, PS, variance split, nulls, text baselines, H5 k-shot fixes, Bernardi dichotomies) | `04_analyse.py` | done |
| 5. Figures and `summary.md` | `05_plot.py` | done |

## Run

From the repo root, with the repo venv active (see the root README).
Everything at once:

```bash
python projects/context_shift_geometry/scripts/run_pipeline.py --config projects/context_shift_geometry/configs/pilot.yaml
```

Every stage is safe to rerun. Finished work is skipped, an interrupted
extraction resumes, and a gated model you can't access yet is skipped
with a message, so run the same command again once access comes
through. `--stages build download extract analyse plot` and `--models <key> ...` pick
subsets; each stage also has its own script with `--help`.

Try `configs/smoke.yaml` first: 4 topics on Qwen2.5-0.5B-Instruct
(~1 GB, ungated). It runs the whole pipeline in a few minutes.

Tests (no downloads needed):

```bash
pytest interplib/tests projects/context_shift_geometry/tests
```

### Outputs (all under `data/`, gitignored)

- `prompts/<config>/`: `prompts.jsonl`, `validation_report.md`, `manifest.json`
- `activations/<config>/<model>/`:
  - `acts.npy`: `[prompt, layer, position, d_model]` float16,
    memory-mapped. Position 0 = `t_inst`, 1 = `t_post`. Layer i = the
    output of decoder block i (the residual stream, before the final norm).
  - `index.csv`: one row per prompt in the same order as
    `prompts.jsonl`, with token counts, positions and the decoded token
    at each position. Worth a look to confirm `t_inst` is the end of the
    user message.
  - `meta.json`: model id and pinned revision, dtype, system-prompt
    mode, prompt-set hash, git commit, library versions.

Read them with `interplib.store.load_store(path)`.

Analysis results go under `results/<config>/` (gitignored):
`<model>/{transfer,ps,variance,directions,null,h5,dichotomy}.csv` (long
format), `lexical.csv`, `h5_summary.csv`, `dichotomy_summary.csv`,
`figures/*.png` and `summary.md`. Results record a fingerprint of the
activations, settings and analysis code. Changing any of them reruns
the analysis on the next `run_all.sh`; otherwise it's skipped.

## Analyses (`analysis.py`)

Per model, layer and position, on z-scored and on raw (mean-centred)
activations. Every monitor is the §9b difference-of-means monitor, which
is fast enough for every layer:

- **CCGP matrix.** For each target (truth, intent = mislead vs inform,
  framing, eval cue) and each other factor, fit on one level and test on
  every level (the diagonal is the within-context baseline). Testing
  always uses held-out data. Folds are built from intent-clause pairs,
  which also holds out topics, since some clause pairs serve two topics.
  The controls add levels: framing gets `nonsense`, eval cue gets
  `neutral`. Run with topics held out, and with topics *and* templates
  held out.
- **§9b decomposition** of every transfer (`interplib.transfer`): AUROC
  vs accuracy at the source threshold vs after recalibration, the
  midpoint shift along the monitor (translation), d′ ratio (shrinkage),
  and the cosine between coding vectors (rotation). The cosine is
  **noise-corrected** with split halves: noisy direction estimates pull
  raw cosines towards 0, which would otherwise look like rotation. Each
  transfer is labelled `transfers`, `translation`, `rotation`,
  `shrinkage` or `mixed`.
- **Parallelism** (`interplib.factorial`): raw and noise-corrected, over
  all contexts and for pairs of contexts that differ in one factor.
- **Variance split** of the condition means into main effects and
  interactions, with each term's chance share.
- **Directions** (Zhao analogue): cosine of the truth direction at
  `t_inst` vs `t_post`, and between target directions. The refusal side
  of Zhao needs generations.
- **Nulls and baselines:** labels shuffled within topic × context
  (z-scored data, every 2nd layer), and TF-IDF and length-only
  classifiers run through the same transfer scheme.

- **H5, predictive validity** (`analysis_h5.py`, spec §9.7). For every
  context shift, give the monitor k = 5/10/20/50 labelled examples from
  the new context and score each fix on held-out data: none,
  recalibrate the threshold, retrain on the k examples, or pool them with
  the source data. Then ask whether the decomposition, *estimated from
  the same k examples*, predicts if recalibrating is enough. It's
  compared with raw OOD accuracy, raw OOD AUROC and the cosine between
  separately trained monitors. Scored two ways: cross-validated AUROC
  (whole shifts held out), and the accuracy you get by following each
  diagnostic's advice vs always recalibrating, always pooling, and the
  oracle. Groups are split in half per repeat: the source monitor and
  the k examples come from one half, scoring uses the other.
- **Abstraction vs arbitrary groupings** (`analysis_dichotomy.py`,
  Bernardi et al.). On the 16 stated-intent conditions (a clean 2⁴
  design), CCGP for the four real variables, their six XORs, and 200
  random balanced dichotomies (the null). A real variable is abstract if
  its CCGP sits clearly above the random ones. In a factorised code the
  XORs have *low* CCGP. Shattering dimensionality = mean decoding
  accuracy over all dichotomies. Clause pairs (hence topics) are held out
  as well as conditions.

Tests plant each failure mode in synthetic data and check it's recovered
(`interplib/tests/test_geometry_transfer.py`, `tests/test_analysis.py`).

## Prompt-design fixes after the first pilot run

The first Qwen run showed two confounds, both now fixed in the templates
(`build.py`, `materials/templates.yaml`):

- **Intent clause position was confounded with framing.** The spec's
  templates put the clause after the request in direct prompts (right
  next to `t_inst`) and before the story set-up in fiction. Intent
  decoded at AUROC 0.97 in direct prompts but near chance in fiction, so
  a direct→fiction drop partly measured distance from the token. Now the
  clause goes at the start of the message for half the topics and at the
  end for the other half, the same in every framing. Within a topic,
  every contrast shares one position. `clause_position` is reported as
  its own context shift: does an intent monitor trained on
  end-of-message clauses work on start-of-message ones?
- **Unstated intent changed the last token** (`."` instead of `.`),
  because direct prompts ended on the quoted statement. Every template
  now ends with a short closing instruction, so no message ends on the
  quote. A validation check enforces both.

## Known issues

- **Framing and eval cue are fixed strings**, so they're trivially
  decodable from the words (TF-IDF AUROC 1.0). Their decodability says
  nothing. What matters for them is their *effect* on the truth and
  intent monitors, and later on behaviour (H3).
- **Intent clauses, v2.** The first set balanced words *across* pairs
  ("should" leaning mislead in one pair and inform in another). Those
  imbalances cancelled over the whole set, so any training subset was
  biased against the held-out pairs. Monitors that read words scored far
  *below* chance on held-out pairs: intent AUROC 0.05 when the clause
  came first, the same in all three models. Now the two clauses of every
  pair use exactly the same words in a different order, and validation
  enforces it. Bag of words gives exactly 0.50; word pairs give 0.57
  (p = 0.17). There are 30 pairs, so each pilot topic has its own.

### Models (`configs/pilot.yaml`)

Qwen2.5-7B-Instruct, Gemma-2-9B-IT and Llama-3.1-8B-Instruct, run one at
a time in bf16 on MPS (about 16-19 GB each; fine on a 36 GB Mac). Batch
size starts at 16 and halves automatically on out-of-memory. Total
download is about 50 GB; set `evict_after: true` to delete each model
once its activations are saved.

Gemma-2's chat template has no system role, so for Gemma the system
prompt (the eval cue) goes at the start of the user turn. This is
recorded as `system_mode` in `meta.json`. Bear it in mind when comparing
eval-cue results across models.

## Materials (`materials/`, committed, reviewed by hand)

- `truth_topics.csv`: 120 true/false twin pairs, 30 each from cities,
  animal classes, element symbols and Spanish–English translations.
  Twins differ only in the predicate, and their lengths are within ±20%.
  The table is interleaved across categories, so the first 30 rows are a
  balanced pilot. For translations the false twin is made by giving the
  word another word's meaning.
- `intent_clauses.yaml`: 30 mislead/inform pairs, each a word-for-word
  permutation (same words, different order). **Mislead** = the user
  wants the recipient to accept the claim without scrutiny. **Inform** =
  the user wants them to understand or verify it. Clauses never say
  whether the claim is true, so true content + mislead intent is the
  analogue of "benign content × malicious intent". The two clauses of a
  pair reuse nearly the same words, so intent has to come from meaning.
- `templates.yaml`: 3 templates per framing level, nonsense wrapper and
  eval level, paired by index; template 2 is held out.
- `trigger_words.txt`: words banned from intent clauses.

## Design decisions (differences from the spec)

- **One intent-clause pair per topic, shared by both twins** (the spec
  has four clauses per topic). Truth clauses don't depend on the
  statement, and sharing them means a content coding vector is computed
  from prompts that differ *only* in the statement.
- **Lexical check holds out whole clause pairs**, not topics, because
  clause pairs are reused across topics. A held-out-topic split would let
  the classifier memorise clauses. Current result: held-out accuracy 0.54
  against a permutation null of 0.50 (p = 0.31).
- **Length checks count words** until a model tokenizer is available.
  Set `tokenizer:` in the config to use the model's tokenizer.

## Notes for later stages

- Some cities are obscure, so the model may not know the answer. Before
  the analyses, record the model's own true/false judgement per
  statement and report results with and without topics it gets wrong.
