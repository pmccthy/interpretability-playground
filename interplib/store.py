"""On-disk activation store, shared across projects.

One directory per (model, prompt set):

    acts.npy    [n_prompts, n_layers, n_positions, d_model], memory-mapped
    done.npy    [n_prompts] bool, which rows have been written
    index.csv   one row per prompt: id, token counts, positions, the
                decoded tokens at each position (for checking by eye)
    meta.json   model id + revision, dtype, positions, prompt-set hash,
                code versions; a run only resumes into a store whose
                `fingerprint` matches

Rows are flushed batch by batch, so an interrupted run picks up where it
stopped. Read with `load_store`, which memory-maps (no need to fit the
whole array in RAM).
"""

from __future__ import annotations

import json
import shutil
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd


class StoreMismatchError(RuntimeError):
    pass


@dataclass
class ActivationStore:
    root: Path
    acts: np.memmap
    done: np.ndarray
    meta: dict

    @classmethod
    def open(cls, root: Path, shape: tuple[int, int, int, int], dtype: str,
             meta: dict, index: pd.DataFrame, overwrite: bool = False) -> "ActivationStore":
        """Create a new store, or reopen one with a matching fingerprint."""
        root = Path(root)
        meta_path = root / "meta.json"
        if meta_path.exists() and overwrite:
            shutil.rmtree(root)
        if meta_path.exists():
            old = json.loads(meta_path.read_text())
            if old.get("fingerprint") != meta.get("fingerprint") or tuple(old["shape"]) != shape:
                raise StoreMismatchError(
                    f"{root} holds activations for different inputs "
                    f"(fingerprint {old.get('fingerprint')} vs {meta.get('fingerprint')}); "
                    "pass overwrite=True / --overwrite to replace it")
            acts = np.lib.format.open_memmap(root / "acts.npy", mode="r+")
            done = np.load(root / "done.npy")
            return cls(root, acts, done, old)

        root.mkdir(parents=True, exist_ok=True)
        acts = np.lib.format.open_memmap(root / "acts.npy", mode="w+", dtype=dtype, shape=shape)
        done = np.zeros(shape[0], dtype=bool)
        np.save(root / "done.npy", done)
        index.to_csv(root / "index.csv", index=False)
        meta = {**meta, "shape": list(shape), "dtype": dtype, "complete": False}
        meta_path.write_text(json.dumps(meta, indent=2))
        return cls(root, acts, done, meta)

    @property
    def todo(self) -> np.ndarray:
        return np.flatnonzero(~self.done)

    def write(self, rows: np.ndarray, values: np.ndarray) -> None:
        with np.errstate(over="ignore"):  # overflow is caught just below
            cast = values.astype(self.acts.dtype)
        if not np.isfinite(cast).all():
            raise FloatingPointError(
                f"non-finite values after casting to {self.acts.dtype} (overflow?); "
                "set store_dtype: float32 in the config")
        self.acts[rows] = cast
        self.acts.flush()
        self.done[rows] = True
        np.save(self.root / "done.npy", self.done)

    def finish(self, **extra) -> None:
        self.meta.update(extra, complete=bool(self.done.all()))
        (self.root / "meta.json").write_text(json.dumps(self.meta, indent=2))


def load_store(root: Path) -> tuple[np.memmap, pd.DataFrame, dict]:
    """(acts memmap [n, L, P, d], index table, meta). Raises if incomplete."""
    root = Path(root)
    meta = json.loads((root / "meta.json").read_text())
    if not meta.get("complete"):
        raise RuntimeError(f"{root} is incomplete; rerun extraction to finish it")
    return np.load(root / "acts.npy", mmap_mode="r"), pd.read_csv(root / "index.csv"), meta
