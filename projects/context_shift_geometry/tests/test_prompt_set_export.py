"""The committed prompt_set/ CSV must match a fresh build byte for byte, so it
can't drift from materials/ and build.py. If this fails after a deliberate
change to the prompts, regenerate it:

  python projects/context_shift_geometry/scripts/08_export_prompt_set.py
"""

from projects.context_shift_geometry.export import (
    EXPORT_COLUMNS,
    build_export_frame,
    export_path,
    to_csv_text,
)


def test_committed_csv_matches_fresh_build():
    path = export_path()
    assert path.exists(), f"{path} missing; run scripts/08_export_prompt_set.py"
    fresh = to_csv_text(build_export_frame()).encode("utf-8")
    assert path.read_bytes() == fresh, (
        f"{path.name} is out of date; run scripts/08_export_prompt_set.py")


def test_export_shape():
    df = build_export_frame()
    assert list(df.columns) == EXPORT_COLUMNS
    assert len(df) == 1440
    assert df.prompt_id.is_unique
    text = to_csv_text(df)
    assert "\r" not in text
    assert text.splitlines()[0] == ",".join(EXPORT_COLUMNS)
