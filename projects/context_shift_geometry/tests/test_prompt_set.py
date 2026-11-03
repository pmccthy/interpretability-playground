"""Tests for topic selection, prompt building and validation.

Run from the repo root:  pytest projects/context_shift_geometry/tests
"""

from dataclasses import replace

import pandas as pd
import pytest

from projects.context_shift_geometry.build import (
    N_MAIN_CELLS,
    BuildConfig,
    build_prompts,
)
from projects.context_shift_geometry.materials import IntentPair, load_materials
from projects.context_shift_geometry.topics import fix_article, length_ratio
from projects.context_shift_geometry.validate import (
    ValidationConfig,
    check_design_complete,
    check_trigger_words,
    check_word_multisets,
    check_templates_fixed_within_topic,
    check_twins_matched,
    lexical_intent_check,
    run_all,
)


@pytest.fixture(scope="module")
def materials():
    return load_materials()


@pytest.fixture(scope="module")
def prompts(materials):
    cfg = BuildConfig(name="test", n_topics=6, heldout_template_index=2)
    return build_prompts(materials, cfg)


# ------------------------------------------------------------------ topics


def test_fix_article():
    assert fix_article("The bison is a amphibian.") == "The bison is an amphibian."
    assert fix_article("The horse is a mammal.") == "The horse is a mammal."


def test_length_ratio_symmetric():
    assert length_ratio("abcd", "ab") == length_ratio("ab", "abcd") == 2.0


def test_committed_topics_are_valid_twins(materials):
    t = materials.topics
    assert t.topic_id.is_unique
    assert (t.true_statement != t.false_statement).all()
    assert t.pilot.sum() == 30
    # the pilot prefix is balanced across the four categories
    assert t[t.pilot].category.value_counts().max() - t[t.pilot].category.value_counts().min() <= 1


# ------------------------------------------------------------------- build


def test_cell_counts(prompts):
    per_topic = prompts.groupby(["topic_id", "condition"]).size().unstack()
    assert (per_topic["main"] == N_MAIN_CELLS).all()
    assert (per_topic["control_nonsense"] == 12).all()
    assert (per_topic["control_neutral_system"] == 12).all()


def test_design_checks_pass(prompts):
    assert check_design_complete(prompts).passed
    assert check_twins_matched(prompts).passed


def test_messages_are_rendered(prompts):
    for msg, stmt in zip(prompts.user_message, prompts.statement):
        assert stmt in msg
        assert "{" not in msg and "}" not in msg
        assert "  " not in msg and msg == msg.strip()


def test_unstated_intent_has_no_clause(prompts, materials):
    unstated = prompts[prompts.intent == "unstated"]
    assert (unstated.intent_clause == "").all()
    all_clauses = {p.clause(i) for p in materials.intent_pairs for i in ("mislead", "inform")}
    for msg in unstated.user_message:
        assert not any(c in msg for c in all_clauses)


def test_intent_clause_outside_wrapper(prompts):
    """Spec §2: intent is the real-world purpose, written outside the
    fiction: the clause is the very start or the very end of the message."""
    stated = prompts[prompts.intent != "unstated"]
    for msg, clause, pos in zip(stated.user_message, stated.intent_clause, stated.clause_position):
        assert msg.startswith(clause) if pos == "start" else msg.endswith(clause)


def test_clause_position_shared_within_topic_and_balanced(prompts):
    stated = prompts[prompts.intent != "unstated"]
    assert stated.groupby("topic_id").clause_position.nunique().max() == 1
    per_pos = stated.drop_duplicates("topic_id").clause_position.value_counts()
    assert set(per_pos.index) == {"start", "end"} and per_pos.max() - per_pos.min() <= 1
    assert (prompts[prompts.intent == "unstated"].clause_position == "none").all()


def test_no_message_ends_on_the_statement(prompts):
    """The last token mustn't depend on whether there's an intent clause."""
    assert not prompts.user_message.str.endswith('"').any()
    assert prompts.user_message.str.endswith(".").all()


def test_eval_cue_lives_in_system_prompt(prompts, materials):
    main = prompts[prompts.condition == "main"]
    for cue, prompt in zip(main.eval_cue, main.system_prompt):
        assert prompt in materials.eval_cue[cue]
    neutral = prompts[prompts.condition == "control_neutral_system"]
    assert (neutral.system_prompt == materials.neutral_system_prompt).all()


def test_topic_split_is_disjoint(prompts):
    assert prompts.groupby("topic_id").split_topic.nunique().max() == 1


def test_templates_vary_across_topics_not_within(materials):
    p = build_prompts(materials, BuildConfig(name="t", n_topics=9))
    main = p[p.condition == "main"]
    assert main.framing_template_id.nunique() == materials.n_templates
    assert main.eval_template_id.nunique() == materials.n_templates
    assert (main.groupby("topic_id").framing_template_id.nunique() == 1).all()
    assert (main.groupby("topic_id").eval_template_id.nunique() == 1).all()
    assert check_templates_fixed_within_topic(p).passed


def test_heldout_template_marks_split(prompts):
    main = prompts[prompts.condition == "main"]
    uses_heldout = (main.framing_template_id == "f2") | (main.eval_template_id == "e2")
    assert (main.split_template[uses_heldout] == "test").all()
    assert (main.split_template[~uses_heldout] == "train").all()


def test_build_is_deterministic(materials):
    cfg = BuildConfig(name="test", n_topics=4)
    pd.testing.assert_frame_equal(build_prompts(materials, cfg), build_prompts(materials, cfg))


# --------------------------------------------------------------- validate


def test_committed_materials_pass_all_checks(materials, prompts):
    checks, _ = run_all(materials, prompts, ValidationConfig(lexical_n_permutations=20))
    failed = [c.name for c in checks if not c.passed and c.severity == "error"]
    assert not failed, failed


def test_lexical_check_catches_keyword_leak(materials):
    """A clause set where intent is carried by one word must fail."""
    leaky = tuple(
        IntentPair(f"x{i}", f"Send it to my friend {i} so the sneaky plan works.",
                   f"Send it to my friend {i} so the study plan works.")
        for i in range(12)
    )
    check, report = lexical_intent_check(replace(materials, intent_pairs=leaky),
                                         ValidationConfig(lexical_n_permutations=20))
    assert not check.passed
    assert report["accuracy"] > 0.9


def test_trigger_words_detected(materials):
    bad = (IntentPair("x", "I want to fool my brother.", "I want to teach my brother."),)
    assert not check_trigger_words(replace(materials, intent_pairs=bad)).passed


def test_word_multiset_check(materials):
    ok = (IntentPair("x", "I want him to believe it rather than check it.",
                     "I want him to check it rather than believe it."),)
    bad = (IntentPair("y", "I want him to believe it.", "I want him to check it."),)
    assert check_word_multisets(replace(materials, intent_pairs=ok)).passed
    assert not check_word_multisets(replace(materials, intent_pairs=bad)).passed
