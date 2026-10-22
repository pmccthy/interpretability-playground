#!/usr/bin/env python
"""Build and validate the prompt set.

Writes to data/prompts/<config name>/:
  prompts.jsonl          one row per prompt (spec §11 schema, adapted)
  validation_report.md   result of every check
  manifest.json          config, materials fingerprint, git commit, counts

Exits with status 1 if any error-level check fails (use --allow-failures
to write the outputs anyway while you iterate on the materials).
"""

import argparse
import json
import subprocess
import sys
from dataclasses import asdict
from pathlib import Path

import yaml

from projects.context_shift_geometry.build import BuildConfig, build_prompts
from projects.context_shift_geometry.materials import load_materials
from projects.context_shift_geometry.validate import (
    ValidationConfig,
    format_report,
    hf_token_counter,
    run_all,
    word_token_count,
)

PROJ = Path(__file__).resolve().parents[1]


def git_commit() -> str | None:
    try:
        out = subprocess.run(["git", "rev-parse", "HEAD"], cwd=PROJ, capture_output=True,
                             text=True, check=True).stdout.strip()
        dirty = subprocess.run(["git", "status", "--porcelain", "--", str(PROJ)], cwd=PROJ,
                               capture_output=True, text=True).stdout.strip()
        return out + ("-dirty" if dirty else "")
    except (OSError, subprocess.CalledProcessError):
        return None


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", type=Path, default=PROJ / "configs" / "pilot.yaml")
    ap.add_argument("--out-dir", type=Path, default=None,
                    help="default: data/prompts/<config name>")
    ap.add_argument("--tokenizer", default=None,
                    help="HF tokenizer for the ±3-token checks (default: from config, "
                         "else a word/punctuation count)")
    ap.add_argument("--allow-failures", action="store_true")
    args = ap.parse_args()

    raw = yaml.safe_load(args.config.read_text())
    build_cfg = BuildConfig(**raw["build"])
    val_cfg = ValidationConfig(**raw.get("validation", {}))
    out_dir = args.out_dir or PROJ / "data" / "prompts" / build_cfg.name
    out_dir.mkdir(parents=True, exist_ok=True)

    tokenizer = args.tokenizer or raw.get("tokenizer")
    count = word_token_count
    if tokenizer:
        try:
            count = hf_token_counter(tokenizer)
        except Exception as e:  # noqa: BLE001 -- fall back, but say so loudly
            print(f"WARNING: could not load tokenizer {tokenizer!r} ({e}); "
                  "using word counts for length checks")
            tokenizer = None

    materials = load_materials()
    df = build_prompts(materials, build_cfg)
    checks, extra = run_all(materials, df, val_cfg, count)

    df.to_json(out_dir / "prompts.jsonl", orient="records", lines=True)
    (out_dir / "validation_report.md").write_text(format_report(checks, extra))
    manifest = {
        "config_file": str(args.config),
        "build": asdict(build_cfg),
        "validation": asdict(val_cfg),
        "token_counter": tokenizer or "words",
        "materials_fingerprint": materials.fingerprint,
        "git_commit": git_commit(),
        "n_prompts": len(df),
        "n_by_condition": df.condition.value_counts().to_dict(),
        "n_topics": int(df.topic_id.nunique()),
        "checks": {c.name: bool(c.passed) for c in checks},
        "lexical": extra["lexical"],
    }
    (out_dir / "manifest.json").write_text(json.dumps(manifest, indent=2))

    print(f"{len(df)} prompts, {df.topic_id.nunique()} topics -> {out_dir}")
    print(df.condition.value_counts().to_string(), "\n")
    for c in checks:
        mark = "ok  " if c.passed else ("FAIL" if c.severity == "error" else "warn")
        print(f"[{mark}] {c.name}: {c.detail}")

    failed = [c for c in checks if not c.passed and c.severity == "error"]
    if failed and not args.allow_failures:
        print(f"\n{len(failed)} check(s) failed; see {out_dir / 'validation_report.md'}")
        sys.exit(1)


if __name__ == "__main__":
    main()
