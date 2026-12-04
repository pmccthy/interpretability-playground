# interpretability-playground: context-shift geometry

Does an LLM code a variable **abstractly** (one direction that works across
contexts, so a single probe can monitor it), or does it recode the variable
per context? This repo applies the geometry-of-abstraction methods of
Bernardi et al. (2020) (cross-condition generalisation performance, CCGP)
to three open-weights chat models. It uses a factorial prompt set that
crosses truth, user intent, fictional framing and an evaluation cue.

The project lives in [`projects/context_shift_geometry/`](projects/context_shift_geometry/).
Its README covers the design, the pipeline, the analyses and known issues.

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
  tests/
projects/
  context_shift_geometry/  factorial prompt set -> activations -> geometry
                        (see its README)
```

`data/` and `results/` inside the project folder are gitignored. They hold
the built prompts, the activations and the analysis outputs.

## Environment

```bash
uv venv interp --python 3.11
source interp/bin/activate
uv pip install -r requirements.txt
uv pip install -e .       # makes interplib + projects importable anywhere
```

- **Apple Silicon:** the code auto-selects MPS and float16.
- **Gated models:** Gemma-2 and Llama-3.1 need their licences accepted on
  Hugging Face, then `hf auth login`. `configs/smoke.yaml` uses the
  ungated Qwen2.5-0.5B-Instruct for a quick end-to-end check.

## Tests

```bash
pytest interplib/tests projects/context_shift_geometry/tests
```

No model downloads are needed. `interplib/tests/test_extraction.py` needs
torch.
