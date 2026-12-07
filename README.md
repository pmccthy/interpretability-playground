# interpretability-playground

A playground for interpretability research projects on LLMs. Each project
lives in `projects/<name>/` and is self-contained: its own dataset code,
analyses, plots, README, `data/` and `results/`. Infrastructure that more
than one project uses lives in `interplib/`.

## Projects

- [`factorised_geometry/`](projects/factorised_geometry/): is a variable
  coded abstractly (one direction across contexts) or recoded per context?
  It applies Bernardi et al.'s (2020) CCGP to three chat models, using a
  factorial prompt set that crosses truth, intent, fictional framing and an
  eval cue. See its README.

## Layout

```
interplib/              shared tooling
  models.py             HF model registry (pinned revisions), download,
                        loading in bf16 on cuda/mps/cpu
  chat.py               chat-template rendering + token positions
                        (end of user message, start of reply)
  extraction.py         residual stream at chosen positions, every layer,
                        via block hooks (plain HF, right-padded batches)
  store.py              resumable on-disk activation store (memmap)
  geometry.py           balanced dichotomies of a binary factorial design
  factorial.py          label-based parallelism (incl. noise-corrected) and
                        main-effect / interaction variance split
  transfer.py           difference-of-means monitors, AUROC, and why a
                        monitor fails across contexts: rotation /
                        translation / shrinkage decomposition
  tests/                pytest interplib/tests (no downloads needed)
projects/
  factorised_geometry/  factorial prompt set -> activations -> geometry
                        (see its README)
```

## Environment (shared by all projects)

```bash
uv venv interp --python 3.11
source interp/bin/activate
uv pip install -r requirements.txt
uv pip install -e .       # makes interplib + projects importable anywhere
```

- **Apple Silicon:** the code auto-selects MPS and float16.
- **Gated models:** some models (e.g. Gemma-2, Llama-3.1) need their
  licences accepted on Hugging Face, then `hf auth login`.

## Tests

```bash
pytest interplib/tests projects/*/tests
```

No model downloads are needed. `interplib/tests/test_extraction.py` needs
torch.

## Adding a project

1. `mkdir projects/<name>` with an `__init__.py` and a README stating the
   hypothesis and design.
2. Put project-specific dataset, analysis and plot code in the project
   folder; import shared tooling from `interplib`.
3. Keep `data/` and `results/` inside the project folder (gitignored).
4. If a utility is needed by a second project, promote it to `interplib`,
   not before.
