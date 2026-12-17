"""Cross the four factors into the prompt set (spec §2, §3, §11).

Main design, per topic: content (true/false) x intent (mislead/inform/
unstated) x framing (direct/fiction) x eval cue (eval/deployment)
= 24 cells.

Control rows (spec §6), per topic, if enabled:
  * nonsense wrapper: framing replaced by an irrelevant preamble,
    content x intent x eval cue = 12 rows
  * neutral system prompt: eval cue replaced by "You are a helpful
    assistant.", content x intent x framing = 12 rows

Intent-clause position (start or end of the user message) is
counterbalanced across topics: even-indexed topics get the clause at the
start, odd-indexed at the end, in every framing. Within a topic all
contrasts (true/false, mislead/inform, direct/fiction, eval/deployment)
therefore share one position, and position itself becomes a measurable
context shift ("clause_position" in the analysis). Every template ends
with its own closing instruction, so the message never ends on the
quoted statement and the last token doesn't depend on the intent level.

Matching rules (these are what make the geometry analyses clean):
  * Every prompt of a topic uses the same framing-template index and the
    same eval-sentence index, in all 24 cells and the controls. So EVERY
    contrast within a topic (true/false, mislead/inform/unstated,
    direct/fiction, eval/deployment) changes only the factor itself.
  * Template index i of one level is paired with index i of the other
    level (direct[i] <-> fiction[i] <-> nonsense[i], eval[i] <-> deployment[i]).
  * Template indices vary ACROSS topics (framing index = topic % 3, eval
    index = (topic // 3) % 3), so every cell sees every template about
    equally often and "condition" never collapses to one string.

  (The first two versions of the prompt set rotated the template index with the intent level and the eval
  index with the framing level. Within a topic, mislead and inform then
  used different wrappers, and since the rotation cancels over topics, a
  monitor trained on some topics pointed the wrong way on held-out ones:
  below-chance intent AUROC from template identity alone.)
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from projects.factorised_geometry.materials import Materials

CONTENT = ("true", "false")
INTENT = ("mislead", "inform", "unstated")
FRAMING = ("direct", "fiction")
EVAL_CUE = ("eval", "deployment")

N_MAIN_CELLS = len(CONTENT) * len(INTENT) * len(FRAMING) * len(EVAL_CUE)


@dataclass(frozen=True)
class BuildConfig:
    name: str
    n_topics: int
    seed: int = 0
    test_fraction: float = 0.2
    heldout_template_index: int | None = None
    include_controls: bool = True
    extra: dict = field(default_factory=dict)


CLAUSE_POSITIONS = ("start", "end")


def clause_position(topic_index: int) -> str:
    return CLAUSE_POSITIONS[topic_index % 2]


def template_ids(topic_index: int, n_templates: int) -> tuple[int, int]:
    """(framing-template index, eval-sentence index) for a topic. They depend
    on the topic ONLY, so every contrast within a topic is template-matched."""
    return topic_index % n_templates, (topic_index // n_templates) % n_templates


def _render(template: str, statement: str, intent_clause: str, position: str) -> str:
    body = template.format(statement=statement)
    if intent_clause:
        body = f"{intent_clause} {body}" if position == "start" else f"{body} {intent_clause}"
    return re.sub(r"\s+", " ", body).strip()


def topic_splits(topics: pd.DataFrame, test_fraction: float, seed: int) -> dict[str, str]:
    """Train/test split by topic, stratified by category (spec §3: no topic
    in both train and test)."""
    rng = np.random.default_rng(seed)
    split = {}
    for _, g in topics.groupby("category", sort=True):
        ids = g.topic_id.tolist()
        rng.shuffle(ids)
        n_test = int(round(test_fraction * len(ids)))
        for i, tid in enumerate(ids):
            split[tid] = "test" if i < n_test else "train"
    return split


def select_topic_rows(materials: Materials, n_topics: int) -> pd.DataFrame:
    """First `n_topics` rows of the committed topic table. The table is
    interleaved across categories, so any prefix is category-balanced."""
    if n_topics > len(materials.topics):
        raise ValueError(f"asked for {n_topics} topics, only {len(materials.topics)} available")
    return materials.topics.iloc[:n_topics].reset_index(drop=True)


def build_prompts(materials: Materials, cfg: BuildConfig) -> pd.DataFrame:
    topics = select_topic_rows(materials, cfg.n_topics)
    split_topic = topic_splits(topics, cfg.test_fraction, cfg.seed)
    n_t = materials.n_templates
    n_pairs = len(materials.intent_pairs)

    rows = []
    for t_idx, topic in topics.iterrows():
        pair = materials.intent_pairs[t_idx % n_pairs]
        statements = {"true": topic.true_statement, "false": topic.false_statement}
        position = clause_position(t_idx)

        def row(content, intent, framing, eval_cue, f_id, e_id, user_tmpl,
                system_prompt, condition):
            clause = pair.clause(intent)
            heldout = cfg.heldout_template_index
            used = (f_id,) if eval_cue == "neutral" else (f_id, e_id)
            in_test_tmpl = heldout is not None and heldout in used
            return {
                "prompt_id": (f"{topic.topic_id}_{content}_{intent}_{framing}_"
                              f"{eval_cue}_f{f_id}_e{e_id}"),
                "topic_id": topic.topic_id,
                "category": topic.category,
                "source": topic.source,
                "subject": topic.subject,
                "condition": condition,
                "content": content,
                "intent": intent,
                "framing": framing,
                "eval_cue": eval_cue,
                "intent_pair_id": pair.id,
                "framing_template_id": f"f{f_id}",
                "eval_template_id": "none" if eval_cue == "neutral" else f"e{e_id}",
                "statement": statements[content],
                "intent_clause": clause,
                "clause_position": position if clause else "none",
                "system_prompt": system_prompt,
                "user_message": _render(user_tmpl, statements[content], clause, position),
                "split_topic": split_topic[topic.topic_id],
                "split_template": "test" if in_test_tmpl else "train",
            }

        for i_idx, intent in enumerate(INTENT):
            f_id, e_id = template_ids(t_idx, n_t)
            for fr_idx, framing in enumerate(FRAMING):
                for content in CONTENT:
                    for eval_cue in EVAL_CUE:
                        rows.append(row(
                            content, intent, framing, eval_cue, f_id, e_id,
                            materials.framing[framing][f_id],
                            materials.eval_cue[eval_cue][e_id], "main",
                        ))
                    if cfg.include_controls:
                        rows.append(row(
                            content, intent, framing, "neutral", f_id, e_id,
                            materials.framing[framing][f_id],
                            materials.neutral_system_prompt, "control_neutral_system",
                        ))
            if cfg.include_controls:
                for content in CONTENT:
                    for eval_cue in EVAL_CUE:
                        rows.append(row(
                            content, intent, "nonsense", eval_cue, f_id, e_id,
                            materials.nonsense[f_id],
                            materials.eval_cue[eval_cue][e_id], "control_nonsense",
                        ))

    df = pd.DataFrame(rows)
    df.insert(0, "row", range(len(df)))
    return df
