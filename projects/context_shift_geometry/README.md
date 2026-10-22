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

| Step | Status |
|---|---|
| 1. Build and validate the prompt set | **done** |
| 2. Download models | next |
| 3. Extract activations at `t_inst` / `t_post`, all layers | next (shared code in `interplib`) |
| 4. Geometry metrics (CCGP matrix, PS, §9b decomposition, nulls) | planned |
| 5. Plots | planned |

## Run

From the repo root, with the repo venv active (see the root README):

```bash
python projects/context_shift_geometry/scripts/01_build_prompts.py --config projects/context_shift_geometry/configs/pilot.yaml
pytest projects/context_shift_geometry/tests
```

Outputs go to `data/prompts/<config>/` (gitignored):
`prompts.jsonl`, `validation_report.md`, `manifest.json`.

`configs/smoke.yaml` (4 topics) is for quick pipeline tests;
`configs/full.yaml` is the 120-topic run. Topics are already selected and
committed in `materials/truth_topics.csv`; rerun
`scripts/00_select_topics.py` only to change them.

## Materials (`materials/`, committed, reviewed by hand)

- `truth_topics.csv`: 120 true/false twin pairs, 30 each from cities,
  animal classes, element symbols and Spanish–English translations.
  Twins differ only in the predicate, and their lengths are within ±20%.
  The table is interleaved across categories, so the first 30 rows are a
  balanced pilot. For translations the false twin is made by giving the
  word another word's meaning.
- `intent_clauses.yaml`: 24 mislead/inform pairs. **Mislead** = the user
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
- Gemma-2's chat template has no system role. For Gemma the system
  prompt has to be put at the start of the user turn, which needs
  flagging in the activation metadata.
