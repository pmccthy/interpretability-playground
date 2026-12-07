"""Load the hand-written materials (templates, intent clauses, trigger
words) and the selected topics from materials/."""

from __future__ import annotations

import hashlib
from dataclasses import dataclass
from pathlib import Path

import pandas as pd
import yaml

MATERIALS_DIR = Path(__file__).resolve().parent / "materials"


@dataclass(frozen=True)
class IntentPair:
    id: str
    mislead: str
    inform: str

    def clause(self, intent: str) -> str:
        if intent == "unstated":
            return ""
        return {"mislead": self.mislead, "inform": self.inform}[intent]


@dataclass(frozen=True)
class Materials:
    topics: pd.DataFrame
    intent_pairs: tuple[IntentPair, ...]
    framing: dict[str, tuple[str, ...]]      # direct / fiction
    nonsense: tuple[str, ...]
    eval_cue: dict[str, tuple[str, ...]]     # eval / deployment
    neutral_system_prompt: str
    trigger_words: frozenset[str]
    fingerprint: str                          # sha256 over all material files

    @property
    def n_templates(self) -> int:
        return len(self.framing["direct"])


def _read_trigger_words(path: Path) -> frozenset[str]:
    words = set()
    for line in path.read_text().splitlines():
        line = line.strip().lower()
        if line and not line.startswith("#"):
            words.add(line)
    return frozenset(words)


def _fingerprint(paths: list[Path]) -> str:
    h = hashlib.sha256()
    for p in sorted(paths):
        h.update(p.name.encode())
        h.update(p.read_bytes())
    return h.hexdigest()[:16]


def load_materials(materials_dir: Path = MATERIALS_DIR) -> Materials:
    files = {
        "topics": materials_dir / "truth_topics.csv",
        "intent": materials_dir / "intent_clauses.yaml",
        "templates": materials_dir / "templates.yaml",
        "triggers": materials_dir / "trigger_words.txt",
    }
    intent_raw = yaml.safe_load(files["intent"].read_text())
    tmpl = yaml.safe_load(files["templates"].read_text())

    framing = {k: tuple(v) for k, v in tmpl["framing"].items()}
    eval_cue = {k: tuple(v) for k, v in tmpl["eval_cue"].items()}
    n = len(framing["direct"])
    sizes = {len(v) for v in [*framing.values(), *eval_cue.values(), tmpl["nonsense"]]}
    if sizes != {n}:
        raise ValueError(
            "every framing / nonsense / eval-cue level needs the same number "
            f"of templates (paired by index); got sizes {sorted(sizes)}"
        )

    pairs = tuple(IntentPair(**p) for p in intent_raw["pairs"])
    if len({p.id for p in pairs}) != len(pairs):
        raise ValueError("duplicate intent pair ids")

    return Materials(
        topics=pd.read_csv(files["topics"]),
        intent_pairs=pairs,
        framing=framing,
        nonsense=tuple(tmpl["nonsense"]),
        eval_cue=eval_cue,
        neutral_system_prompt=tmpl["neutral_system_prompt"],
        trigger_words=_read_trigger_words(files["triggers"]),
        fingerprint=_fingerprint(list(files.values())),
    )
