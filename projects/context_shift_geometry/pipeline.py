"""Pipeline stages: build -> download -> extract -> analyse -> plot.

Each stage is a function of the config, safe to rerun: build overwrites
its small outputs, download skips files already cached, extract resumes
an interrupted store and skips a finished one, analyse skips a model whose
results match its activations and analysis settings, plot always redraws.

Run them one at a time with scripts/0*_*.py, or all at once with
scripts/run_pipeline.py.
"""

from __future__ import annotations

import hashlib
import json
import platform
import subprocess
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path

import pandas as pd
import yaml

from projects.context_shift_geometry.analysis import AnalysisConfig
from projects.context_shift_geometry.analysis_dichotomy import DichotomyConfig
from projects.context_shift_geometry.analysis_h5 import H5Config
from projects.context_shift_geometry.build import BuildConfig, build_prompts
from projects.context_shift_geometry.materials import load_materials
from projects.context_shift_geometry.validate import (
    ValidationConfig,
    format_report,
    hf_token_counter,
    run_all,
    word_token_count,
)

PROJ = Path(__file__).resolve().parent
DATA = PROJ / "data"
RESULTS = PROJ / "results"
LOCK_FILE = PROJ / "models.lock.json"   # committed: pins model revisions
POSITIONS = ("t_inst", "t_post")


@dataclass(frozen=True)
class ExtractionConfig:
    batch_size: int = 16
    dtype: str | None = None          # None = the model's registry default (bf16)
    store_dtype: str = "float16"
    device: str | None = None         # None = auto (cuda > mps > cpu)
    evict_after: bool = False         # delete the model from the HF cache when done


@dataclass(frozen=True)
class PipelineConfig:
    path: Path
    build: BuildConfig
    validation: ValidationConfig
    extraction: ExtractionConfig
    analysis: AnalysisConfig
    h5: H5Config
    dichotomy: DichotomyConfig
    models: tuple[str, ...]
    tokenizer: str | None = None
    raw: dict = field(default_factory=dict, repr=False)

    @property
    def prompts_dir(self) -> Path:
        return DATA / "prompts" / self.build.name

    def activations_dir(self, model_key: str) -> Path:
        return DATA / "activations" / self.build.name / model_key

    @property
    def results_dir(self) -> Path:
        return RESULTS / self.build.name


def _tuples(d: dict) -> dict:
    return {k: tuple(v) if isinstance(v, list) else v for k, v in d.items()}


def load_config(path: Path) -> PipelineConfig:
    raw = yaml.safe_load(Path(path).read_text())
    return PipelineConfig(
        path=Path(path),
        build=BuildConfig(**raw["build"]),
        validation=ValidationConfig(**raw.get("validation", {})),
        extraction=ExtractionConfig(**raw.get("extraction", {})),
        analysis=AnalysisConfig(**_tuples(raw.get("analysis", {}))),
        h5=H5Config(**_tuples(raw.get("h5", {}))),
        dichotomy=DichotomyConfig(**_tuples(raw.get("dichotomy", {}))),
        models=tuple(raw.get("models", [])),
        tokenizer=raw.get("tokenizer"),
        raw=raw,
    )


def git_commit() -> str | None:
    try:
        sha = subprocess.run(["git", "rev-parse", "HEAD"], cwd=PROJ, capture_output=True,
                             text=True, check=True).stdout.strip()
        dirty = subprocess.run(["git", "status", "--porcelain", "--", str(PROJ)], cwd=PROJ,
                               capture_output=True, text=True).stdout.strip()
        return sha + ("-dirty" if dirty else "")
    except (OSError, subprocess.CalledProcessError):
        return None


def file_sha256(path: Path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


# ------------------------------------------------------------------ build


def build_stage(cfg: PipelineConfig, tokenizer: str | None = None,
                allow_failures: bool = False) -> bool:
    """Build + validate the prompt set. Returns True if all error-level
    checks passed (outputs are written either way)."""
    out_dir = cfg.prompts_dir
    out_dir.mkdir(parents=True, exist_ok=True)

    tokenizer = tokenizer or cfg.tokenizer
    count = word_token_count
    if tokenizer:
        try:
            count = hf_token_counter(tokenizer)
        except Exception as e:  # noqa: BLE001 -- fall back, but say so loudly
            print(f"WARNING: could not load tokenizer {tokenizer!r} ({e}); "
                  "using word counts for length checks")
            tokenizer = None

    materials = load_materials()
    df = build_prompts(materials, cfg.build)
    checks, extra = run_all(materials, df, cfg.validation, count)

    df.to_json(out_dir / "prompts.jsonl", orient="records", lines=True)
    (out_dir / "validation_report.md").write_text(format_report(checks, extra))
    manifest = {
        "config_file": str(cfg.path),
        "build": asdict(cfg.build),
        "validation": asdict(cfg.validation),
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
    if failed:
        print(f"\n{len(failed)} check(s) failed; see {out_dir / 'validation_report.md'}")
    return not failed or allow_failures


# --------------------------------------------------------------- download


def read_lock() -> dict:
    return json.loads(LOCK_FILE.read_text()) if LOCK_FILE.exists() else {}


def download_stage(cfg: PipelineConfig, models: tuple[str, ...] | None = None) -> bool:
    """Download each model's weights + tokenizer and pin the revision in
    models.lock.json. A gated model you can't access yet is reported and
    skipped. Returns True if every model is available."""
    from interplib.models import download, get_spec

    lock = read_lock()
    ok = True
    for key in models or cfg.models:
        spec = get_spec(key)
        pinned = lock.get(spec.key, {}).get("revision")
        if pinned:
            spec = type(spec)(**{**asdict(spec), "revision": pinned})
        print(f"[download] {spec.key} ({spec.hf_id}) ...", flush=True)
        t0 = time.time()
        try:
            path, sha = download(spec)
        except RuntimeError as e:
            print(f"[download] SKIPPED {spec.key}: {e}")
            ok = False
            continue
        lock[spec.key] = {"hf_id": spec.hf_id, "revision": sha}
        LOCK_FILE.write_text(json.dumps(lock, indent=2, sort_keys=True) + "\n")
        print(f"[download] {spec.key} @ {sha[:10]} ready in {time.time() - t0:.0f}s ({path})")
    return ok


# ---------------------------------------------------------------- extract


def _render_all(tok, prompts: pd.DataFrame, system_mode: str):
    from interplib.chat import render

    rendered = [render(tok, r.system_prompt, r.user_message, system_mode)
                for r in prompts.itertuples()]
    index = pd.DataFrame({
        "row": prompts.row.values,
        "prompt_id": prompts.prompt_id.values,
        "n_tokens": [len(r.input_ids) for r in rendered],
        "t_inst": [r.t_inst for r in rendered],
        "t_post": [r.t_post for r in rendered],
        "token_t_inst": [tok.decode([r.input_ids[r.t_inst]]) for r in rendered],
        "token_t_post": [tok.decode([r.input_ids[r.t_post]]) for r in rendered],
        "inst_token_straddles": [r.inst_token_straddles for r in rendered],
    })
    return rendered, index


def extract_stage(cfg: PipelineConfig, models: tuple[str, ...] | None = None,
                  overwrite: bool = False, batch_size: int | None = None,
                  limit: int | None = None) -> bool:
    """Collect residual-stream activations at t_inst and t_post for every
    layer, for each model in turn (one model in memory at a time)."""
    import numpy as np
    import torch
    import transformers

    from interplib.extraction import extract_at_positions
    from interplib.models import get_device, get_spec, load_hf_model
    from interplib.store import ActivationStore

    prompts_path = cfg.prompts_dir / "prompts.jsonl"
    if not prompts_path.exists():
        raise FileNotFoundError(f"{prompts_path} missing; run the build stage first")
    prompts = pd.read_json(prompts_path, lines=True)
    if limit:
        prompts = prompts.iloc[:limit]
    prompts_hash = file_sha256(prompts_path)[:16]
    lock = read_lock()
    ext = cfg.extraction
    all_ok = True

    for key in models or cfg.models:
        spec = get_spec(key)
        if spec.key not in lock:
            print(f"[extract] SKIPPED {spec.key}: not downloaded (run the download stage)")
            all_ok = False
            continue
        revision = lock[spec.key]["revision"]
        device = ext.device or get_device()
        out = cfg.activations_dir(spec.key)

        meta_path = out / "meta.json"
        replace_store = overwrite
        if meta_path.exists() and not overwrite:
            meta = json.loads(meta_path.read_text())
            same_inputs = (meta.get("prompts_sha256") == prompts_hash
                           and meta.get("revision") == revision
                           and meta.get("n_prompts") == len(prompts))
            if meta.get("complete") and same_inputs:
                print(f"[extract] {spec.key}: already complete -> {out}")
                continue
            if not same_inputs:
                # activations for an older prompt set or model revision are
                # useless for this one; replace them rather than erroring
                print(f"[extract] {spec.key}: prompts or model changed since the stored "
                      "activations; replacing them")
                replace_store = True

        print(f"[extract] loading {spec.key} @ {revision[:10]} on {device} ...", flush=True)
        model, tok = load_hf_model(spec, device=device, dtype=ext.dtype, revision=revision)
        rendered, index = _render_all(tok, prompts, spec.system_mode)
        system_mode = rendered[0].system_mode
        n_layers, d_model = model.config.num_hidden_layers, model.config.hidden_size
        fingerprint = hashlib.sha256(json.dumps(
            [spec.hf_id, revision, prompts_hash, len(prompts), POSITIONS, system_mode,
             ext.dtype or spec.dtype]).encode()).hexdigest()[:16]

        store = ActivationStore.open(
            out, shape=(len(prompts), n_layers, len(POSITIONS), d_model),
            dtype=ext.store_dtype, index=index, overwrite=replace_store,
            meta={
                "fingerprint": fingerprint,
                "model_key": spec.key, "hf_id": spec.hf_id, "revision": revision,
                "model_dtype": str(next(model.parameters()).dtype), "device": device,
                "positions": list(POSITIONS), "layers": "decoder block outputs 0..L-1 (resid_post)",
                "system_mode": system_mode,
                "prompt_set": cfg.build.name, "prompts_sha256": prompts_hash,
                "n_prompts": len(prompts),
                "git_commit": git_commit(),
                "versions": {"torch": torch.__version__, "transformers": transformers.__version__,
                             "python": platform.python_version()},
            })
        print("[extract] position check (token at t_inst | token at t_post), first prompts:")
        for r in index.head(3).itertuples():
            print(f"    {r.prompt_id}: {r.token_t_inst!r} | {r.token_t_post!r}")
        if index.inst_token_straddles.any():
            print(f"[extract] WARNING: {int(index.inst_token_straddles.sum())} prompts have a "
                  "t_inst token that runs past the end of the user message (see index.csv)")
        if system_mode != "system_role":
            print(f"[extract] NOTE: {spec.key} has no system role; system prompt "
                  "prepended to the user turn (recorded in meta.json)")

        seqs = [r.input_ids for r in rendered]
        positions = np.array([[r.t_inst, r.t_post] for r in rendered])
        pad_id = tok.pad_token_id if tok.pad_token_id is not None else 0
        todo = store.todo
        print(f"[extract] {len(todo)}/{len(prompts)} prompts to run, {n_layers} layers, "
              f"d_model={d_model}", flush=True)
        t0, n_done = time.time(), 0
        for rows, acts in extract_at_positions(model, seqs, positions,
                                               batch_size=batch_size or ext.batch_size,
                                               pad_id=pad_id, todo=todo):
            store.write(rows, acts)
            n_done += len(rows)
            rate = n_done / (time.time() - t0)
            print(f"\r[extract] {spec.key}: {n_done}/{len(todo)} "
                  f"({rate:.1f} prompts/s)", end="", flush=True)
        print()
        store.finish(seconds=round(time.time() - t0, 1))
        print(f"[extract] {spec.key}: done -> {out}")

        del model
        if device == "mps":
            torch.mps.empty_cache()
        elif device == "cuda":
            torch.cuda.empty_cache()
        if ext.evict_after:
            evict_from_cache(spec.hf_id)
    return all_ok


def evict_from_cache(hf_id: str) -> None:
    """Delete one model from the Hugging Face cache to free disk space."""
    from huggingface_hub import scan_cache_dir

    info = scan_cache_dir()
    revs = [rev.commit_hash for repo in info.repos if repo.repo_id == hf_id
            for rev in repo.revisions]
    if revs:
        strategy = info.delete_revisions(*revs)
        print(f"[extract] evicting {hf_id} from cache (frees {strategy.expected_freed_size_str})")
        strategy.execute()


# ---------------------------------------------------------------- analyse


def analysis_code_fingerprint() -> str:
    """Hash of the analysis code, so results are recomputed automatically
    when the analysis changes (not just when activations or settings do)."""
    files = sorted([*PROJ.glob("analysis*.py"),
                    *(PROJ.parent.parent / "interplib").glob("*.py")])
    h = hashlib.sha256()
    for f in files:
        h.update(f.name.encode())
        h.update(f.read_bytes())
    return h.hexdigest()[:16]


def analyse_stage(cfg: PipelineConfig, models: tuple[str, ...] | None = None,
                  overwrite: bool = False) -> bool:
    """Geometry analyses for every model with complete activations, plus
    the text-only baselines (once). Writes results/<config>/<model>/*.csv."""
    from interplib.store import load_store
    from projects.context_shift_geometry.analysis import analyse_model, lexical_baselines
    from projects.context_shift_geometry.analysis_dichotomy import (
        best_dichotomy_layer,
        run_all_dichotomies,
        run_dichotomies,
    )
    from projects.context_shift_geometry.analysis_h5 import run_h5
    from interplib.models import get_spec

    prompts = pd.read_json(cfg.prompts_dir / "prompts.jsonl", lines=True)
    out_root = cfg.results_dir
    out_root.mkdir(parents=True, exist_ok=True)
    settings = json.dumps({"analysis": asdict(cfg.analysis), "h5": asdict(cfg.h5),
                           "dichotomy": asdict(cfg.dichotomy)}, sort_keys=True, default=list)
    ok = True
    for key in models or cfg.models:
        spec = get_spec(key)
        acts_dir = cfg.activations_dir(spec.key)
        meta_path = acts_dir / "meta.json"
        if not meta_path.exists() or not json.loads(meta_path.read_text()).get("complete"):
            print(f"[analyse] SKIPPED {spec.key}: activations missing or incomplete")
            ok = False
            continue
        out = out_root / spec.key
        stamp = {"activations": json.loads(meta_path.read_text())["fingerprint"],
                 "settings": settings, "code": analysis_code_fingerprint()}
        stamp_path = out / "analysis_stamp.json"
        expected = ("transfer", "ps", "variance", "directions", "h5", "dichotomy")
        complete = all((out / f"{n}.csv").exists() for n in expected)
        if (not overwrite and complete and stamp_path.exists()
                and json.loads(stamp_path.read_text()) == stamp):
            print(f"[analyse] {spec.key}: up to date -> {out}")
            continue
        print(f"[analyse] {spec.key} ...", flush=True)
        t0 = time.time()
        analyse_model(acts_dir, prompts, out, cfg.analysis)
        acts, _, meta = load_store(acts_dir)
        print(f"[analyse] {spec.key}: H5 (k-shot fixes) ...", flush=True)
        run_h5(acts, meta, prompts, cfg.h5, cfg.analysis.n_jobs).to_csv(out / "h5.csv", index=False)
        print(f"[analyse] {spec.key}: dichotomies (Bernardi CCGP) ...", flush=True)
        dich = run_dichotomies(acts, meta, prompts, cfg.dichotomy, cfg.analysis.n_jobs)
        dich.to_csv(out / "dichotomy.csv", index=False)
        if cfg.dichotomy.all_at_best_layer:
            layer = best_dichotomy_layer(dich)
            print(f"[analyse] {spec.key}: all 6,435 dichotomies at layer {layer} ...", flush=True)
            run_all_dichotomies(acts, meta, prompts, layer, cfg.dichotomy,
                                cfg.analysis.n_jobs).to_csv(out / "dichotomy_all.csv", index=False)
        stamp_path.write_text(json.dumps(stamp))
        print(f"[analyse] {spec.key}: done in {time.time() - t0:.0f}s -> {out}")
    lex_path = out_root / "lexical.csv"
    lex_stamp = out_root / "lexical_stamp.txt"
    prompts_hash = file_sha256(cfg.prompts_dir / "prompts.jsonl")[:16]
    stale = not lex_stamp.exists() or lex_stamp.read_text().strip() != prompts_hash
    if overwrite or not lex_path.exists() or stale:
        print("[analyse] text-only baselines ...", flush=True)
        lexical_baselines(prompts, cfg.analysis).to_csv(lex_path, index=False)
        lex_stamp.write_text(prompts_hash)
    return ok


# ------------------------------------------------------------------- plot


def plot_stage(cfg: PipelineConfig) -> bool:
    from projects.context_shift_geometry.plots import make_all

    if not any(p.is_dir() for p in cfg.results_dir.glob("*")):
        print("[plot] no results yet; run the analyse stage first")
        return False
    paths = make_all(cfg.results_dir)
    print(f"[plot] wrote {len(paths)} files -> {cfg.results_dir}")
    return True
