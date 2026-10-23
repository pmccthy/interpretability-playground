# interpretability-playground

A playground for interpretability research projects on LLMs. Each project
lives in `projects/<name>/` and is self-contained (its own dataset code,
analyses, plots, README, `data/` and `results/`). Genuinely reusable
infrastructure lives in `interplib/`.

## Layout

```
interplib/              shared tooling
  activations.py        model loading (TransformerLens) + per-layer
                        residual caching at the final token
  models.py             HF model registry (pinned revisions), download,
                        loading in bf16 on cuda/mps/cpu
  chat.py               chat-template rendering + token positions
                        (end of user message, start of reply)
  extraction.py         residual stream at chosen positions, every layer,
                        via block hooks (plain HF, right-padded batches)
  store.py              resumable on-disk activation store (memmap)
  probes.py             linear-probe utilities: CV accuracy, transfer
                        accuracy, decoder weights, angles
  geometry.py           CCGP, parallelism score, shattering dimensionality
                        (bit-coded binary factorial designs)
  factorial.py          label-based parallelism (incl. noise-corrected) and
                        main-effect / interaction variance split
  transfer.py           why a monitor fails across contexts: rotation /
                        translation / shrinkage decomposition (Design A §9b)
  tests/                pytest interplib/tests (no downloads needed)
projects/
  value_coding/         conjunctive vs factorised value coding (see its README)
  context_shift_geometry/  Design A (truth/deception version): factorial
                        prompt set -> activations -> geometry (see its README)
```

For chat models, prefer `models` + `chat` + `extraction` + `store`. They
apply the chat template and system prompt, which the TransformerLens path
in `activations.py` does not.

## Environment (shared by all projects)

```bash
uv venv interp --python 3.11
source interp/bin/activate
uv pip install -r requirements.txt
uv pip install -e .       # makes interplib + projects importable anywhere
```

Notes:

- **Apple Silicon**: code auto-selects MPS and float16. Gemma-2-2B needs
  ~5 GB RAM; everything else is CPU-light.
- **Gated models**: Gemma-2 requires accepting the licence at
  https://huggingface.co/google/gemma-2-2b then `hf auth login`.
  Use `--model gpt2` for an ungated smoke test.

## Adding a project

1. `mkdir projects/<name>` with an `__init__.py` and a README stating the
   hypothesis and design.
2. Put project-specific dataset/analysis/plot code in the project folder;
   import shared tooling from `interplib`.
3. Keep `data/` and `results/` inside the project folder (gitignored).
4. If a utility is needed by a second project, promote it to `interplib`
   — not before.
