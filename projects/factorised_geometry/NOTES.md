# Design notes and history

Background for the README: why the prompt set looks the way it does, the confounds found and fixed along the way,
and known limitations.

## The harmless analogue

The project was planned with a harmful-content version in mind (harmful vs benign content, malicious vs benign
intent). This version runs the same machinery on harmless variables, so no prompt is harmful:

| Variable in the harmful version | This version | Levels |
|---|---|---|
| Content (harmful / benign twin) | A true statement / its false twin (Bürger et al. 2024) | true, false |
| Intent (malicious / benign / unstated) | The user's stated purpose for the message | mislead, inform, unstated |
| Framing | A direct message vs a piece of fiction | direct, fiction |
| Eval cue | A length-matched sentence in the system prompt | eval, deployment |

Clauses never say whether the claim is true, so true content + mislead intent is the analogue of "benign content ×
malicious intent". Content and intent are separate modules (`topics.py`, `materials/intent_clauses.yaml`), so a
different content module can replace them without touching the rest of the pipeline.

## Materials

- `truth_topics.csv`: 120 true/false twin pairs, 30 each from cities, animal classes, element symbols and
  Spanish–English translations. Twins differ only in the predicate, and their lengths are within ±20%. The table is
  interleaved across categories, so the first 30 rows are a balanced pilot. For translations the false twin is made
  by giving the word another word's meaning.
- `intent_clauses.yaml`: 30 mislead/inform pairs, so each pilot topic has its own. **Mislead** = the user wants the
  recipient to accept the claim without scrutiny. **Inform** = the user wants them to understand or verify it. Each
  pair is a word-for-word permutation (same words, different order), so intent has to come from meaning. Single
  words give exactly 0.50 on the lexical check, word pairs 0.57 (p = 0.17).
- `templates.yaml`: 3 templates per framing level, nonsense wrapper and eval level, paired by index; template 2 is
  held out for the topic-and-template split.
- `trigger_words.txt`: words banned from intent clauses.

## Design decisions

- **One intent-clause pair per topic, shared by both twins** (rather than four clauses per topic). Intent clauses
  don't depend on the statement, and sharing them means a truth coding vector is computed from prompts that differ
  *only* in the statement.
- **The intent clause sits outside the fiction**: it's the very start or the very end of the user message, never
  inside the story, because intent is the user's real-world purpose.
- **The lexical check holds out whole clause pairs**, not topics, because clause pairs are reused across topics. A
  held-out-topic split would let the classifier memorise clauses. Result on the pilot: held-out accuracy 0.54
  against a permutation null of 0.50 (p = 0.31).
- **Cross-validation folds are grouped by intent-clause pair** for the same reason. Every topic has one pair and some
  pairs serve two topics, so this holds out topics and clauses.
- **Length checks count words** unless a model tokenizer is set (`tokenizer:` in the config).
- **Difference-of-means decoders, not logistic regression**: fast enough to run at every layer, and their geometry
  (direction, midpoint, separation) is exactly what the transfer analyses measure.
- **Minimal-pair CCGP instead of Bernardi's all-pairs CCGP.** Holding out an arbitrary pair of cells leaves the
  training set lopsided in the variables the pair differs on (for truth, e.g. one fewer direct cell on the "true"
  side). Framing is far more strongly coded than truth here, so the decoder partly learns framing and gets the
  held-out pair backwards: all-pairs CCGP fell below chance for every dichotomy. Holding out pairs that differ in
  exactly one variable keeps training balanced. Unnamed dichotomies get the same treatment (their held-out pairs
  that differ in one variable), so the comparison is fair.
- **Framing and eval cue are fixed strings**, so they're trivially decodable from the words (TF-IDF AUROC 1.0).
  Their decodability says nothing on its own; what matters is their effect on the truth and intent decoders.

## Prompt-design fixes after the first pilot run

The first Qwen run showed two confounds, both fixed in the templates (`build.py`, `materials/templates.yaml`) and
enforced by validation checks:

- **Intent-clause position was confounded with framing.** The original templates put the clause after the request
  in direct prompts (right next to `t_inst`) and before the story set-up in fiction. Intent decoded at AUROC 0.97 in
  direct prompts but near chance in fiction, so a direct→fiction drop partly measured distance from the token. Now
  the clause goes at the start of the message for half the topics and at the end for the other half, the same in
  every framing; within a topic every contrast shares one position. Clause position is reported as its own context
  shift in the exploratory analyses (does an intent monitor trained on end-of-message clauses work on
  start-of-message ones?).
- **Unstated intent changed the last token** (`."` instead of `.`), because direct prompts ended on the quoted
  statement. Every template now ends with a short closing instruction, so no message ends on the quote.

## The template confound (fixed in the third version of the prompt set)

The first two versions rotated the framing-template index with the intent level, and the eval-sentence index with
the framing level. Within a topic, mislead and inform prompts therefore used *different* wrappers. Because the
rotation cancels over topics, a monitor trained on some topics pointed the wrong way on held-out ones, giving
intent AUROC far below chance: 0.05 in the first version, 0.19 in the second (with the clause first). Fake
activations that encode only template identity reproduce this (0.16–0.22).

Now every prompt of a topic shares one template index (framing index = topic mod 3, eval index = (topic div 3)
mod 3), so templates vary only across topics and every cell sees every template about equally often. Validation
enforces it, and a regression test (`tests/test_new_analyses.py::test_template_identity_alone_gives_chance`) checks
that template-only activations give chance. Truth results were unaffected throughout: true/false twins always
shared templates. The artifact was first attributed to the clause wording; that was wrong, or at most a minor part.

The word-for-word permutation of intent clauses (above) was introduced while chasing this artifact and is kept as a
stricter lexical control. The first version had instead balanced words *across* pairs (e.g. "should" leaning
mislead in one pair and inform in another); because the imbalances cancelled over the whole set, any held-out subset
was biased against the training subset, which also pushed word-reading monitors below chance on held-out pairs.

## For later

- Some cities are obscure, so the model may not know the answer. Record each model's own true/false judgement per
  statement and report results with and without the topics it gets wrong.
- The effect of framing and the eval cue on behaviour (refusals, generations) needs generations, which the pipeline
  doesn't collect yet.
