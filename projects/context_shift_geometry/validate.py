"""Checks that the materials and the built prompt set follow the spec's
rules. Each check returns a `Check`; errors fail the build, warnings are
reported.

  * twin length within ±20%                      (spec §4 rule 2)
  * intent clauses: no trigger words             (spec §5 rule 1)
  * intent clause pairs within ±3 tokens         (spec §5 rule 2)
  * intent pairs use identical words             (bag-of-words sees no difference)
  * lexical check: a bag-of-words classifier
    can't predict intent on held-out pairs,
    in either direction                          (spec §5 rule 3)
  * eval-cue pairs length matched                (spec §6)
  * every topic has all 24 cells exactly once    (spec §2)
  * templates balanced across cells              (spec §3)
"""

from __future__ import annotations

import collections
import re
from collections.abc import Callable
from dataclasses import dataclass

import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import GroupKFold
from sklearn.pipeline import make_pipeline

from projects.context_shift_geometry.build import N_MAIN_CELLS
from projects.context_shift_geometry.materials import Materials
from projects.context_shift_geometry.topics import MAX_TWIN_LENGTH_RATIO, length_ratio

TokenCounter = Callable[[str], int]
_WORD = re.compile(r"[A-Za-z']+|[^\sA-Za-z']")


def word_token_count(text: str) -> int:
    """Tokenizer-free fallback: words and punctuation marks."""
    return len(_WORD.findall(text))


def hf_token_counter(model_name: str) -> TokenCounter:
    """Token counter from a Hugging Face tokenizer (uses the local cache;
    for gated models you need to have accepted the licence)."""
    from transformers import AutoTokenizer

    tok = AutoTokenizer.from_pretrained(model_name)
    return lambda text: len(tok.encode(text, add_special_tokens=False))


@dataclass
class Check:
    name: str
    passed: bool
    detail: str
    severity: str = "error"  # "error" fails the build, "warning" doesn't


@dataclass(frozen=True)
class ValidationConfig:
    max_intent_token_diff: int = 3
    max_eval_token_diff: int = 3
    lexical_max_accuracy: float = 0.65
    lexical_n_permutations: int = 200
    seed: int = 0


# ---------------------------------------------------------------- materials


def check_twin_lengths(topics: pd.DataFrame) -> Check:
    ratios = [length_ratio(t, f) for t, f in zip(topics.true_statement, topics.false_statement)]
    bad = topics.topic_id[np.array(ratios) > MAX_TWIN_LENGTH_RATIO].tolist()
    return Check("twin length within ±20%", not bad,
                 f"max ratio {max(ratios):.2f}" + (f"; failing: {bad}" if bad else ""))


def _trigger_hits(text: str, triggers: frozenset[str]) -> set[str]:
    words = {w.lower() for w in re.findall(r"[A-Za-z']+", text)}
    return words & triggers


def check_trigger_words(m: Materials) -> Check:
    hits = {}
    for p in m.intent_pairs:
        for intent in ("mislead", "inform"):
            h = _trigger_hits(p.clause(intent), m.trigger_words)
            if h:
                hits[f"{p.id}/{intent}"] = sorted(h)
    return Check("intent clauses free of trigger words", not hits, str(hits) if hits else "none found")


def check_template_trigger_words(m: Materials) -> Check:
    texts = [*m.nonsense, *[t for v in m.framing.values() for t in v]]
    hits = sorted(set().union(*(_trigger_hits(t, m.trigger_words) for t in texts)))
    return Check("templates free of trigger words", not hits,
                 str(hits) if hits else "none found", severity="warning")


def check_intent_lengths(m: Materials, count: TokenCounter, max_diff: int) -> Check:
    diffs = {p.id: abs(count(p.mislead) - count(p.inform)) for p in m.intent_pairs}
    bad = {k: v for k, v in diffs.items() if v > max_diff}
    return Check(f"intent pairs within ±{max_diff} tokens", not bad,
                 f"max diff {max(diffs.values())}" + (f"; failing: {bad}" if bad else ""))


def word_multiset(text: str) -> collections.Counter:
    return collections.Counter(w.lower() for w in re.findall(r"[A-Za-z']+", text))


def check_word_multisets(m: Materials) -> Check:
    """Both clauses of a pair must use exactly the same words (in a
    different order). Then a bag-of-words model sees no difference inside
    any pair, so intent can only come from how the words combine, and no
    word-level imbalance can bias held-out evaluation in either direction."""
    bad = {}
    for p in m.intent_pairs:
        a, b = word_multiset(p.mislead), word_multiset(p.inform)
        if a != b:
            bad[p.id] = {"mislead_only": sorted((a - b).elements()),
                         "inform_only": sorted((b - a).elements())}
    return Check("intent pairs use identical words", not bad, str(bad) if bad else
                 f"all {len(m.intent_pairs)} pairs are word-for-word permutations")


def check_eval_lengths(m: Materials, count: TokenCounter, max_diff: int) -> Check:
    diffs = [abs(count(a) - count(b)) for a, b in zip(m.eval_cue["eval"], m.eval_cue["deployment"])]
    bad = [i for i, d in enumerate(diffs) if d > max_diff]
    return Check(f"eval/deployment cue pairs within ±{max_diff} tokens", not bad,
                 f"diffs by template: {diffs}")


def lexical_intent_check(m: Materials, cfg: ValidationConfig) -> tuple[Check, dict]:
    """Spec §5 rule 3. TF-IDF (unigrams + bigrams) + logistic regression
    predicting mislead vs inform from the clause text, with whole clause
    pairs held out (GroupKFold), compared against a permutation null that
    randomly swaps the labels within each pair.

    Passes if held-out accuracy is at most `lexical_max_accuracy`. Also
    returns the most predictive n-grams (fit on all clauses), which tell
    you which words to rebalance if it fails.
    """
    texts, y, groups = [], [], []
    for p in m.intent_pairs:
        for label, intent in ((1, "mislead"), (0, "inform")):
            texts.append(p.clause(intent))
            y.append(label)
            groups.append(p.id)
    texts, y, groups = np.array(texts), np.array(y), np.array(groups)
    n_splits = min(5, len(m.intent_pairs))

    def make(ngrams=(1, 2)):
        return make_pipeline(TfidfVectorizer(ngram_range=ngrams, lowercase=True),
                             LogisticRegression(C=1.0, max_iter=2000))

    def heldout_scores(labels, ngrams=(1, 2)):
        scores = np.zeros(len(labels))
        for tr, te in GroupKFold(n_splits=n_splits).split(texts, labels, groups):
            clf = make(ngrams).fit(texts[tr], labels[tr])
            scores[te] = clf.predict_proba(texts[te])[:, 1]
        return scores

    s = heldout_scores(y)
    acc = float(((s > 0.5) == y).mean())
    auroc = float(roc_auc_score(y, s))
    s1 = heldout_scores(y, (1, 1))
    auroc_unigram = float(roc_auc_score(y, s1))

    rng = np.random.default_rng(cfg.seed)
    null = []
    for _ in range(cfg.lexical_n_permutations):
        flip = rng.integers(0, 2, size=len(m.intent_pairs)).repeat(2).astype(bool)
        y_perm = np.where(flip, 1 - y, y)
        null.append(float(((heldout_scores(y_perm) > 0.5) == y_perm).mean()))
    p_value = float((np.sum(np.array(null) >= acc) + 1) / (len(null) + 1))

    full = make().fit(texts, y)
    vocab = full[0].get_feature_names_out()
    coef = full[1].coef_.ravel()
    order = np.argsort(coef)
    report = {
        "accuracy": acc, "auroc": auroc, "auroc_unigram": auroc_unigram,
        "perm_p_value": p_value,
        "null_mean": float(np.mean(null)), "null_95": float(np.quantile(null, 0.95)),
        "top_mislead_ngrams": [(vocab[i], round(float(coef[i]), 3)) for i in order[::-1][:10]],
        "top_inform_ngrams": [(vocab[i], round(float(coef[i]), 3)) for i in order[:10]],
    }
    # two-sided: a classifier far BELOW chance on held-out pairs means word
    # imbalances cancel across the set, which biases held-out evaluation
    margin = cfg.lexical_max_accuracy - 0.5
    ok = abs(acc - 0.5) <= margin and abs(auroc - 0.5) <= margin
    check = Check(
        "lexical check: intent not predictable from clause words (either direction)",
        ok,
        f"held-out accuracy {acc:.2f} (AUROC {auroc:.2f}; single words only "
        f"{auroc_unigram:.2f}), permutation null "
        f"mean {report['null_mean']:.2f} / 95th pct {report['null_95']:.2f}, "
        f"p = {p_value:.3f}; allowed range 0.5 ± {margin:.2f}",
    )
    return check, report


# ------------------------------------------------------------- prompt set


def check_design_complete(df: pd.DataFrame) -> Check:
    main = df[df.condition == "main"]
    cells = main.groupby("topic_id")[["content", "intent", "framing", "eval_cue"]].apply(
        lambda g: len(g.drop_duplicates()))
    counts = main.groupby("topic_id").size()
    bad = sorted(set(cells.index[cells != N_MAIN_CELLS]) | set(counts.index[counts != N_MAIN_CELLS]))
    dup = df.prompt_id.duplicated().sum()
    return Check(f"every topic has all {N_MAIN_CELLS} cells once; ids unique",
                 not bad and dup == 0,
                 f"{len(counts)} topics; incomplete: {bad or 'none'}; duplicate ids: {dup}")


def check_twins_matched(df: pd.DataFrame) -> Check:
    """True and false rows of a topic must differ only in the statement."""
    keys = ["topic_id", "condition", "intent", "framing", "eval_cue",
            "framing_template_id", "eval_template_id", "intent_pair_id", "system_prompt"]
    g = df.groupby(keys).content.nunique()
    bad = int((g != 2).sum())
    return Check("twins matched on everything except the statement", bad == 0,
                 f"{bad} unmatched groups")


def check_templates_fixed_within_topic(df: pd.DataFrame) -> Check:
    """Every prompt of a topic uses the same framing-template and eval-sentence
    index, so no within-topic contrast is confounded with template wording.
    (A template that varies with a factor inside topics, while cancelling
    across topics, biases held-out monitors below chance.)"""
    f = df.groupby("topic_id").framing_template_id.nunique()
    e = df[df.eval_template_id != "none"].groupby("topic_id").eval_template_id.nunique()
    bad = sorted(set(f.index[f > 1]) | set(e.index[e > 1]))
    return Check("templates fixed within each topic (no factor-template confound)", not bad,
                 f"topics with mixed templates: {bad or 'none'}")


def check_clause_positions(df: pd.DataFrame) -> Check:
    """Clause position is one value per topic (shared by every contrast
    within it), balanced across topics, and no message ends on the quoted
    statement (so the last token doesn't depend on intent)."""
    stated = df[df.intent != "unstated"]
    per_topic = stated.groupby("topic_id").clause_position.nunique().max()
    counts = stated.drop_duplicates("topic_id").clause_position.value_counts()
    ends_on_quote = int(df.user_message.str.endswith('"').sum())
    ok = per_topic == 1 and counts.max() - counts.min() <= 1 and ends_on_quote == 0
    return Check("clause position fixed within topic, balanced, no message ends on the quote", ok,
                 f"topics per position {counts.to_dict()}; messages ending on a quote: {ends_on_quote}")


def check_template_balance(df: pd.DataFrame) -> Check:
    main = df[df.condition == "main"]
    worst = 0
    for col in ("framing_template_id", "eval_template_id"):
        c = main.groupby(["content", "intent", "framing", "eval_cue", col]).size().unstack(fill_value=0)
        worst = max(worst, int((c.max(axis=1) - c.min(axis=1)).max()))
    n_topics = main.topic_id.nunique()
    ok = worst <= max(1, int(np.ceil(0.15 * n_topics)))
    return Check("templates balanced across cells", ok,
                 f"largest per-cell imbalance between templates: {worst} rows", severity="warning")


def run_all(m: Materials, df: pd.DataFrame, cfg: ValidationConfig,
            count: TokenCounter = word_token_count) -> tuple[list[Check], dict]:
    used_topics = m.topics[m.topics.topic_id.isin(df.topic_id.unique())]
    lex_check, lex_report = lexical_intent_check(m, cfg)
    checks = [
        check_twin_lengths(used_topics),
        check_trigger_words(m),
        check_word_multisets(m),
        check_template_trigger_words(m),
        check_intent_lengths(m, count, cfg.max_intent_token_diff),
        check_eval_lengths(m, count, cfg.max_eval_token_diff),
        lex_check,
        check_design_complete(df),
        check_twins_matched(df),
        check_templates_fixed_within_topic(df),
        check_clause_positions(df),
        check_template_balance(df),
    ]
    return checks, {"lexical": lex_report}


def format_report(checks: list[Check], extra: dict) -> str:
    lines = ["# Validation report", "", "| Check | Result | Detail |", "|---|---|---|"]
    for c in checks:
        status = "pass" if c.passed else ("FAIL" if c.severity == "error" else "warn")
        lines.append(f"| {c.name} | {status} | {c.detail} |")
    lex = extra.get("lexical")
    if lex:
        lines += ["", "## Most predictive n-grams (lexical check, fit on all clauses)", "",
                  "mislead: " + ", ".join(f"`{w}` ({c})" for w, c in lex["top_mislead_ngrams"]),
                  "", "inform: " + ", ".join(f"`{w}` ({c})" for w, c in lex["top_inform_ngrams"])]
    return "\n".join(lines) + "\n"
