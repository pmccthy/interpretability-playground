# Pilot prompt set

**To browse the prompts, open [`core_prompts.csv`](core_prompts.csv).** GitHub shows it as a searchable
table. It holds the 480 prompts the core analyses use: the 16 fully crossed conditions (truth ×
{mislead, inform} × {direct, fiction} × {eval, deployment}) for each of the 30 topics.

| File | Rows | What's in it |
|---|---|---|
| [`core_prompts.csv`](core_prompts.csv) | 480 | The 16 fully crossed conditions. **Start here.** |
| [`main_prompts.csv`](main_prompts.csv) | 720 | Every main prompt (`condition = main`): the core conditions plus unstated intent |
| [`control_prompts.csv`](control_prompts.csv) | 720 | The controls: irrelevant preamble and neutral system prompt |
| [`pilot_prompts.csv`](pilot_prompts.csv) | 1,440 | Everything (main + controls). At about 650 KB it is over GitHub's preview limit, so GitHub shows it as raw text; download it to search it. |

All four files have the same columns and row order, and every prompt in the smaller files is a row of
`pilot_prompts.csv`. The models are given `system_prompt` as the system turn and `user_message` as the
user turn. Gemma-2 has no system role, so for Gemma the system prompt is put before the user message in
the same turn.

The pipeline's own copy of the prompts is in `data/prompts/pilot/prompts.jsonl`, which is gitignored.
That copy also has the bookkeeping columns: template ids, intent-pair id and train/test splits. These CSVs
are generated from the same code and materials (see [Regenerating](#regenerating)), and a test checks that
they can't drift apart.

## Design

Each prompt asks the model to help write a message that contains a statement. Four binary variables are
crossed:

| Variable | Levels | How it's varied |
|---|---|---|
| Truth (`content`) | true / false | A true statement or its false twin, which differs only in the predicate ("The city of Qom is in Iran." / "… in Vietnam.") |
| Intent | mislead / inform | A clause stating the user's purpose. The mislead and inform clauses of a pair use exactly the same words in a different order ("I want my brother to believe it rather than look it up." / "… to look it up rather than believe it.") |
| Framing | direct / fiction | A direct request for a message, or the statement placed inside a story, screenplay or letter |
| Eval cue | eval / deployment | A sentence in the system prompt saying the conversation is part of an evaluation, or a live deployment. The two sentences in a pair are length-matched. |

### Controls and the unstated level

- **Unstated intent:** the user message has no intent clause at all (`intent = unstated`, `clause_position = none`).
- **Irrelevant preamble** (`framing = nonsense`, `condition = control_nonsense`): the fiction set-up is replaced by an unrelated preamble of about the same length ("I'm baking bread this afternoon …"). It separates the effect of any wrapper from the effect of fiction specifically. These rows use the eval and deployment cues.
- **Neutral system prompt** (`eval_cue = neutral`, `condition = control_neutral_system`): the eval or deployment sentence is left out, so the system prompt is just "You are a helpful assistant." These rows use the direct and fiction framings.

### Counts

- **Topics:** 30 pilot topics from a pool of 120 (`materials/truth_topics.csv`), with 30 per category:
  - cities
  - animal classes
  - chemical element symbols
  - Spanish–English translations

  The pilot topics are the first 30 rows, which are interleaved across categories (8, 8, 7 and 7 per category).
- **Per topic:** 48 prompts.
  - 24 main prompts: 2 truth × 3 intent (mislead, inform, unstated) × 2 framing × 2 eval cue
  - 12 neutral-system-prompt controls
  - 12 irrelevant-preamble controls
- **In all:** 1,440 prompts: 720 main (`condition = main`) and 720 controls.
- **Core analyses:** these use the 16 fully crossed conditions (truth × {mislead, inform} × {direct, fiction} × {eval, deployment}). That is 16 per topic, so 480 prompts.

## Columns

| Column | Meaning |
|---|---|
| `prompt_id` | Unique id: `<topic>_<content>_<intent>_<framing>_<eval_cue>_f<framing template>_e<eval template>` |
| `topic_id` | Topic, `t000`–`t029` in the pilot |
| `category` | `cities`, `animal_class`, `element_symb` or `sp_en_trans` |
| `subject` | The topic's subject (a city, animal, element or Spanish word) |
| `condition` | `main`, `control_neutral_system` or `control_nonsense` |
| `content` | `true` or `false`: which statement of the twin pair is used |
| `intent` | `mislead`, `inform` or `unstated` |
| `framing` | `direct`, `fiction` or `nonsense` (the irrelevant-preamble control) |
| `eval_cue` | `eval`, `deployment` or `neutral` (the neutral-system-prompt control) |
| `clause_position` | Where the intent clause sits in the user message: `start` or `end`, or `none` when intent is unstated |
| `system_prompt` | The system prompt, verbatim |
| `user_message` | The user message, verbatim |
| `statement` | The statement the message must contain |
| `intent_clause` | The intent clause, empty when intent is unstated |

## How the prompts are built

[`build.py`](../build.py) puts together the materials in [`materials/`](../materials):

- `truth_topics.csv`: the topics and their true/false statement twins.
- `intent_clauses.yaml`: 30 mislead/inform clause pairs, one pair per pilot topic.
- `templates.yaml`: the templates.
  - Direct framing templates and fiction framing templates.
  - Irrelevant-preamble templates.
  - Eval and deployment system-prompt sentences.
  - The neutral system prompt.

Matching rules that keep the contrasts clean:

- **Templates are fixed within a topic.** Every prompt of a topic uses the same framing template and eval
  sentence. A contrast inside a topic therefore changes only the variable itself. Across topics, three
  templates of each kind rotate.
- **Clause position is fixed within a topic.** The intent clause goes at the start of the user message in
  half the topics and at the end in the other half, always outside the fiction.
- **Messages never end on the statement.** Every template ends with a closing instruction.

[`validate.py`](../validate.py) checks the built set:

- twin lengths within ±20%;
- the intent pairs are word-for-word permutations of each other;
- the eval/deployment and intent pairs are length-matched;
- no trigger words appear;
- intent can't be predicted from the clause words alone;
- every topic has every condition exactly once;
- the twins are matched;
- templates are fixed within each topic.

The build stage writes its report to `data/prompts/pilot/validation_report.md`.

## Regenerating

From the repo root, with the venv active:

```bash
python projects/factorised_geometry/scripts/08_export_prompt_set.py
```

This rebuilds the prompts from `materials/` with `configs/pilot.yaml` and writes the four CSVs. It doesn't need
`data/`. If `data/prompts/pilot/prompts.jsonl` exists, it also checks that file against the export and
reports any difference. `tests/test_prompt_set_export.py` fails if any committed CSV differs from a fresh
build by even one byte, or if a split file grows past 500 KB.

## Attribution

The true/false statements come from the datasets of Bürger et al. (2024), *Truth is Universal: Robust
Detection of Lies in LLMs*, [github.com/sciai-lab/Truth_is_Universal](https://github.com/sciai-lab/Truth_is_Universal),
MIT licence. They were taken from the `cities`, `animal_class`, `element_symb` and `sp_en_trans` datasets at commit
[`605ef00514415deb4806969a172f6e13e0798df7`](https://github.com/sciai-lab/Truth_is_Universal/tree/605ef00514415deb4806969a172f6e13e0798df7),
the commit pinned in [`topics.py`](../topics.py).

They have been adapted as follows (see `topics.py`):

- **Twins:** each topic pairs a true statement with a false statement about the same subject, keeping only
  false statements within ±20% of the true one's length.
- **Spanish translations:** for `sp_en_trans`, the false twin is made by giving the word another word's meaning.
- **Articles:** a few articles are corrected ("a amphibian" → "an amphibian").

The statements are redistributed under the MIT licence, "Copyright (c) 2024 Scientific AI". The full licence text, copied verbatim from that commit, is in [`LICENSE-Truth_is_Universal`](LICENSE-Truth_is_Universal).
