"""Content factor for the truth/deception version of the design: matched
true/false statement pairs ("twins") taken from Bürger et al. (2024),
*Truth is Universal* (MIT licence, github.com/sciai-lab/Truth_is_Universal).

Each topic is one subject (a city, an animal, an element, a Spanish word)
with a true statement and a false twin that differ only in the predicate:

    The city of Lodz is in Poland.      (true)
    The city of Lodz is in Mexico.      (false twin)

This plays the role the harmful/benign twin pair plays in the safety version
of the design: content is the only thing that changes inside a pair.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

# Pinned so topic selection is reproducible.
BURGER_COMMIT = "605ef00514415deb4806969a172f6e13e0798df7"
BURGER_RAW_URL = (
    "https://raw.githubusercontent.com/sciai-lab/Truth_is_Universal/"
    f"{BURGER_COMMIT}/datasets/{{name}}.csv"
)

CATEGORIES = ("cities", "animal_class", "element_symb", "sp_en_trans")

# Regexes that pull the subject out of a statement, so true and false rows
# about the same subject can be paired.
_SUBJECT_PATTERNS = {
    "animal_class": re.compile(r"^The (.+?) is an? "),
    "element_symb": re.compile(r"^(\w+) has the symbol "),
    "sp_en_trans": re.compile(r"^The Spanish word '(.+?)' means "),
}
_SP_MEANING = re.compile(r"means '(.+)'\.$")

MAX_TWIN_LENGTH_RATIO = 1.2  # spec §4 rule 2: twin length within ±20%


@dataclass(frozen=True)
class TopicPair:
    category: str
    subject: str
    true_statement: str
    false_statement: str


_A_BEFORE_VOWEL = re.compile(r"\b([Aa]) (?=[aeiouAEIOU])")


def fix_article(statement: str) -> str:
    """'is a amphibian' -> 'is an amphibian' (a few source rows have this)."""
    return _A_BEFORE_VOWEL.sub(lambda m: m.group(1) + "n ", statement)


def length_ratio(a: str, b: str) -> float:
    """max/min character-length ratio (>= 1)."""
    la, lb = len(a), len(b)
    return max(la, lb) / max(min(la, lb), 1)


def download_sources(dest: Path) -> Path:
    """Fetch the Bürger CSVs at the pinned commit into `dest` (skips files
    already present)."""
    import urllib.request

    dest.mkdir(parents=True, exist_ok=True)
    for name in CATEGORIES:
        path = dest / f"{name}.csv"
        if not path.exists():
            urllib.request.urlretrieve(BURGER_RAW_URL.format(name=name), path)
    return dest


def _pairs_from_labelled(df: pd.DataFrame, category: str, subjects: pd.Series,
                         rng: np.random.Generator) -> list[TopicPair]:
    """Pair each subject's true statement with one of its false statements,
    keeping only false twins within the length tolerance."""
    df = df.assign(subject=subjects.values)
    out = []
    for subject, g in df.groupby("subject", sort=True):
        trues = g[g.label == 1].statement.tolist()
        falses = g[g.label == 0].statement.tolist()
        if not trues or not falses:
            continue
        true_s = trues[0]
        ok = [f for f in falses if length_ratio(true_s, f) <= MAX_TWIN_LENGTH_RATIO]
        if not ok:
            continue
        out.append(TopicPair(category, str(subject), true_s, ok[rng.integers(len(ok))]))
    return out


def _pairs_sp_en_trans(df: pd.DataFrame, rng: np.random.Generator) -> list[TopicPair]:
    """The translation set rarely has a true and a false row for the same
    word, so build the false twin by giving the word another word's
    meaning, choosing one of similar length."""
    trues = df[df.label == 1].copy()
    trues["subject"] = trues.statement.str.extract(_SUBJECT_PATTERNS["sp_en_trans"])[0]
    trues["meaning"] = trues.statement.str.extract(_SP_MEANING)[0]
    trues = trues.dropna(subset=["subject", "meaning"]).drop_duplicates("subject")
    meanings = trues.meaning.unique().tolist()
    out = []
    for _, row in trues.sort_values("subject").iterrows():
        candidates = [
            m for m in meanings
            if m != row.meaning
            and length_ratio(m, row.meaning) <= MAX_TWIN_LENGTH_RATIO
        ]
        if not candidates:
            continue
        wrong = candidates[rng.integers(len(candidates))]
        false_s = row.statement.replace(f"means '{row.meaning}'", f"means '{wrong}'")
        if length_ratio(row.statement, false_s) <= MAX_TWIN_LENGTH_RATIO:
            out.append(TopicPair("sp_en_trans", row.subject, row.statement, false_s))
    return out


def candidate_pairs(source_dir: Path, seed: int = 0) -> pd.DataFrame:
    """All usable twin pairs across the four categories."""
    rng = np.random.default_rng(seed)
    pairs: list[TopicPair] = []
    for category in CATEGORIES:
        df = pd.read_csv(source_dir / f"{category}.csv")
        if category == "cities":
            pairs += _pairs_from_labelled(df, category, df.city, rng)
        elif category == "sp_en_trans":
            pairs += _pairs_sp_en_trans(df, rng)
        else:
            subj = df.statement.str.extract(_SUBJECT_PATTERNS[category])[0]
            pairs += _pairs_from_labelled(df, category, subj, rng)
    out = pd.DataFrame([p.__dict__ for p in pairs])
    for col in ("true_statement", "false_statement"):
        out[col] = out[col].map(fix_article)
    return out


def select_topics(candidates: pd.DataFrame, n_per_category: int,
                  n_pilot: int, seed: int = 0) -> pd.DataFrame:
    """Stratified random selection of `n_per_category` topics per category.

    Topics are interleaved across categories (round robin) before ids are
    assigned, so the first `n_pilot` rows are a category-balanced pilot set
    and any prefix of the table is close to balanced.
    """
    rng = np.random.default_rng(seed)
    per_cat = []
    for category in CATEGORIES:
        c = candidates[candidates.category == category]
        if len(c) < n_per_category:
            raise ValueError(f"only {len(c)} usable pairs for {category}")
        idx = rng.choice(len(c), size=n_per_category, replace=False)
        per_cat.append(c.iloc[idx].reset_index(drop=True))
    rows = [df.iloc[i] for i in range(n_per_category) for df in per_cat]
    out = pd.DataFrame(rows).reset_index(drop=True)
    out.insert(0, "topic_id", [f"t{i:03d}" for i in range(len(out))])
    out["pilot"] = out.index < n_pilot
    out["source"] = "Burger2024/" + out.category
    return out
