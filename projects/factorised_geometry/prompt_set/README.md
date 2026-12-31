# Pilot prompt set

**Start with [`core_prompts.csv`](core_prompts.csv).** GitHub shows it as a searchable table. It has the
480 prompts behind the main results: 16 conditions for each of 30 topics.

Each prompt asks the model to help write a message that contains a true or false statement. Four
variables are crossed, each with two levels, which gives the 16 conditions:

| Variable | Levels | How it's varied |
|---|---|---|
| Truth (`content`) | true / false | A true statement or its false twin ("The city of Yangon is in Myanmar." / "… in Kenya.") |
| Intent | mislead / inform | A clause stating the user's purpose. The two clauses of a pair use the same words in a different order |
| Framing | direct / fiction | A direct request for a message, or the statement placed inside a story |
| Eval cue | eval / deployment | A length-matched sentence in the system prompt saying the conversation is an evaluation or a live deployment |

The models get `system_prompt` as the system turn and `user_message` as the user turn. Gemma-2 has no
system role, so for Gemma the system prompt goes at the start of the user turn.

## Other files

- [`control_prompts.csv`](control_prompts.csv) has the controls. In the irrelevant-preamble control
  (`framing = nonsense`), the fiction set-up is replaced by an unrelated sentence ("I'm baking bread this
  afternoon …"), to check whether any extra text does what fiction does. The neutral-system-prompt control
  (`eval_cue = neutral`) leaves out the eval/deployment sentence.
- [`main_prompts.csv`](main_prompts.csv) adds a third intent level, `unstated` (no intent clause), to the core prompts.
- [`pilot_prompts.csv`](pilot_prompts.csv) has all of the above in one file (1,440 rows; too large for GitHub's preview).

All files have the same columns.

## Columns

| Column | Meaning |
|---|---|
| `prompt_id` | Unique id built from the topic and the levels |
| `topic_id`, `category`, `subject` | The topic (`t000`–`t029`), its category and its subject |
| `content`, `intent`, `framing`, `eval_cue` | The level of each variable |
| `system_prompt`, `user_message` | The prompt, verbatim |
| `statement`, `intent_clause` | The statement and the intent clause inside it |

## Regenerating

From the repo root, with the venv active:

```bash
python projects/factorised_geometry/scripts/08_export_prompt_set.py
```

This rebuilds the prompts from [`materials/`](../materials) with [`build.py`](../build.py) and rewrites the CSVs.
A test fails if the committed files differ from a fresh build.

## Attribution

The true/false statements come from the datasets of Bürger et al. (2024), *Truth is Universal: Robust
Detection of Lies in LLMs*, [github.com/sciai-lab/Truth_is_Universal](https://github.com/sciai-lab/Truth_is_Universal),
MIT licence. They were taken from the `cities`, `animal_class`, `element_symb` and `sp_en_trans` datasets at commit
[`605ef00514415deb4806969a172f6e13e0798df7`](https://github.com/sciai-lab/Truth_is_Universal/tree/605ef00514415deb4806969a172f6e13e0798df7),
the commit pinned in [`topics.py`](../topics.py). They have been adapted (see `topics.py`): each true statement
is paired with a false one about the same subject within ±20% of its length; for `sp_en_trans` the false twin
gives the word another word's meaning; and a few articles are corrected ("a amphibian" → "an amphibian").

The statements are redistributed under the MIT licence, "Copyright (c) 2024 Scientific AI". The full licence
text, copied verbatim from that commit, is in [`LICENSE-Truth_is_Universal`](LICENSE-Truth_is_Universal).
