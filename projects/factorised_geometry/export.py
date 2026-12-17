"""Export the prompt set to a browsable CSV in the repo (prompt_set/).

data/ is gitignored, so the built prompts aren't on GitHub. This writes the
same prompts, built fresh from materials/ with a pipeline config, as one
CSV that GitHub renders as a searchable table. The output is deterministic
(row order of the build, fixed columns, UTF-8, '\\n' line endings, no
timestamps), so a test can check that the committed file matches a fresh
build: see tests/test_prompt_set_export.py.
"""

from __future__ import annotations

import csv
import io
from pathlib import Path

import pandas as pd

from projects.factorised_geometry.build import build_prompts
from projects.factorised_geometry.materials import load_materials
from projects.factorised_geometry.pipeline import PROJ, load_config

PILOT_CONFIG = PROJ / "configs" / "pilot.yaml"
PROMPT_SET_DIR = PROJ / "prompt_set"

EXPORT_COLUMNS = [
    "prompt_id", "topic_id", "category", "subject", "condition", "content",
    "intent", "framing", "eval_cue", "clause_position", "system_prompt",
    "user_message", "statement", "intent_clause",
]


def export_path(config_path: Path = PILOT_CONFIG) -> Path:
    return PROMPT_SET_DIR / f"{load_config(config_path).build.name}_prompts.csv"


def build_export_frame(config_path: Path = PILOT_CONFIG) -> pd.DataFrame:
    """The prompt set as the pipeline's build stage makes it, in build
    order, with the export columns only."""
    cfg = load_config(config_path)
    return build_prompts(load_materials(), cfg.build)[EXPORT_COLUMNS]


def to_csv_text(df: pd.DataFrame) -> str:
    buf = io.StringIO(newline="")
    writer = csv.writer(buf, lineterminator="\n", quoting=csv.QUOTE_MINIMAL)
    writer.writerow(EXPORT_COLUMNS)
    for rec in df[EXPORT_COLUMNS].itertuples(index=False, name=None):
        writer.writerow(["" if pd.isna(v) else str(v) for v in rec])
    return buf.getvalue()


# Subsets small enough for GitHub's CSV preview (about 512 KB), which
# doesn't render the full file. Same columns and row order as the full export.
CORE_INTENTS = ("mislead", "inform")
CORE_FRAMINGS = ("direct", "fiction")
CORE_EVAL_CUES = ("eval", "deployment")


def split_frames(df: pd.DataFrame) -> dict[str, pd.DataFrame]:
    """Named subsets of the export: `core` (the 16 fully crossed
    conditions), `main` (condition == main) and `control` (the rest)."""
    core = (df.condition.eq("main") & df.intent.isin(CORE_INTENTS)
            & df.framing.isin(CORE_FRAMINGS) & df.eval_cue.isin(CORE_EVAL_CUES))
    main = df.condition.eq("main")
    return {"core": df[core], "main": df[main], "control": df[~main]}


def split_paths(config_path: Path = PILOT_CONFIG) -> dict[str, Path]:
    return {name: PROMPT_SET_DIR / f"{name}_prompts.csv"
            for name in ("core", "main", "control")}


def export_texts(config_path: Path = PILOT_CONFIG) -> dict[Path, str]:
    """Every exported file and its exact text."""
    df = build_export_frame(config_path)
    out = {export_path(config_path): to_csv_text(df)}
    paths = split_paths(config_path)
    for name, sub in split_frames(df).items():
        out[paths[name]] = to_csv_text(sub)
    return out


def write_export(config_path: Path = PILOT_CONFIG) -> list[Path]:
    written = []
    for path, text in export_texts(config_path).items():
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(text.encode("utf-8"))
        written.append(path)
    return written


def compare_with_built(df: pd.DataFrame, prompts_jsonl: Path) -> list[str]:
    """Differences between `df` and a built prompts.jsonl on the export
    columns (row order included). Empty list = identical."""
    built = pd.read_json(prompts_jsonl, lines=True, dtype=False)[EXPORT_COLUMNS]
    problems = []
    if len(built) != len(df):
        problems.append(f"row count: export {len(df)} vs built {len(built)}")
        return problems
    for col in EXPORT_COLUMNS:
        a = df[col].fillna("").astype(str).to_numpy()
        b = built[col].fillna("").astype(str).to_numpy()
        bad = (a != b).nonzero()[0]
        if len(bad):
            i = int(bad[0])
            problems.append(f"{col}: {len(bad)} rows differ, first at row {i}: "
                            f"{a[i]!r} vs {b[i]!r}")
    return problems
