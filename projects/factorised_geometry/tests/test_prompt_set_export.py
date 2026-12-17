"""The committed prompt_set/ CSVs must match a fresh build byte for byte, so
they can't drift from materials/ and build.py. If this fails after a
deliberate change to the prompts, regenerate them:

  python projects/factorised_geometry/scripts/08_export_prompt_set.py
"""

import pytest

from projects.factorised_geometry.export import (
    EXPORT_COLUMNS,
    build_export_frame,
    export_texts,
    split_frames,
    to_csv_text,
)

# GitHub's CSV preview stops at about 512 KB; keep the split files under it.
SPLIT_LIMIT_BYTES = 500 * 1024

EXPORTS = export_texts()


@pytest.mark.parametrize("path", list(EXPORTS), ids=lambda p: p.name)
def test_committed_csv_matches_fresh_build(path):
    assert path.exists(), f"{path} missing; run scripts/08_export_prompt_set.py"
    assert path.read_bytes() == EXPORTS[path].encode("utf-8"), (
        f"{path.name} is out of date; run scripts/08_export_prompt_set.py")


def test_export_shape():
    df = build_export_frame()
    assert list(df.columns) == EXPORT_COLUMNS
    assert len(df) == 1440
    assert df.prompt_id.is_unique
    text = to_csv_text(df)
    assert "\r" not in text
    assert text.splitlines()[0] == ",".join(EXPORT_COLUMNS)


def test_splits():
    df = build_export_frame()
    splits = split_frames(df)
    core, main, control = splits["core"], splits["main"], splits["control"]
    assert (len(core), len(main), len(control)) == (480, 720, 720)
    assert set(main.prompt_id).isdisjoint(control.prompt_id)
    assert set(core.prompt_id) <= set(main.prompt_id)
    # 16 conditions, each once per topic
    cells = core.groupby(["content", "intent", "framing", "eval_cue"]).size()
    assert len(cells) == 16 and (cells == df.topic_id.nunique()).all()
    for sub in splits.values():
        assert list(sub.columns) == EXPORT_COLUMNS


@pytest.mark.parametrize("name", ["core", "main", "control"])
def test_split_files_fit_github_preview(name):
    path = next(p for p in EXPORTS if p.name == f"{name}_prompts.csv")
    assert len(EXPORTS[path].encode("utf-8")) < SPLIT_LIMIT_BYTES
