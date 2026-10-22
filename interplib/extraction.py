"""Residual-stream extraction at chosen token positions with plain HF
models, shared across projects.

For every decoder layer we record the layer's output (the residual stream
after that block, i.e. TransformerLens's `resid_post`) at a few token
positions per prompt. We hook the blocks directly instead of using
`output_hidden_states`, because HF's last hidden state has the final norm
applied while the others don't.

Batches are right-padded. With causal attention, padding after a token
can't affect it, so a prompt's activations don't depend on what else is
in its batch (left padding would shift Llama's position ids and change
them). The tests check this.
"""

from __future__ import annotations

from collections.abc import Iterator, Sequence

import numpy as np
import torch

_LAYER_PATHS = ("model.layers", "model.language_model.layers", "transformer.h", "gpt_neox.layers")


def decoder_layers(model) -> torch.nn.ModuleList:
    for path in _LAYER_PATHS:
        obj = model
        try:
            for attr in path.split("."):
                obj = getattr(obj, attr)
        except AttributeError:
            continue
        return obj
    raise ValueError(f"can't find decoder layers on {type(model).__name__}")


def _base_model(model):
    """The transformer without the LM head (we never need logits, and for
    Gemma's 256k vocabulary they'd cost ~1 GB per batch)."""
    get = getattr(model, "get_decoder", None)
    base = get() if get else None
    return base if base is not None else model


def _is_oom(err: BaseException) -> bool:
    return "out of memory" in str(err).lower()


def _empty_cache(device: torch.device) -> None:
    if device.type == "cuda":
        torch.cuda.empty_cache()
    elif device.type == "mps":
        torch.mps.empty_cache()


@torch.no_grad()
def _run_batch(model, layers, seqs: Sequence[Sequence[int]], positions: np.ndarray,
               pad_id: int) -> np.ndarray:
    device = next(model.parameters()).device
    b, max_len = len(seqs), max(len(s) for s in seqs)
    ids = torch.full((b, max_len), pad_id, dtype=torch.long)
    mask = torch.zeros((b, max_len), dtype=torch.long)
    for i, s in enumerate(seqs):
        ids[i, : len(s)] = torch.tensor(s)
        mask[i, : len(s)] = 1
    pos = torch.as_tensor(positions, dtype=torch.long, device=device)   # [b, P]
    rows = torch.arange(b, device=device)[:, None]                        # [b, 1]

    captured: list[torch.Tensor | None] = [None] * len(layers)

    def make_hook(i):
        def hook(_module, _args, output):
            h = output[0] if isinstance(output, tuple) else output       # [b, seq, d]
            captured[i] = h[rows, pos].float().cpu()                       # [b, P, d]
        return hook

    handles = [layer.register_forward_hook(make_hook(i)) for i, layer in enumerate(layers)]
    try:
        _base_model(model)(input_ids=ids.to(device), attention_mask=mask.to(device),
                           use_cache=False)
    finally:
        for h in handles:
            h.remove()
    return torch.stack(captured, dim=1).numpy()                            # [b, L, P, d]


def extract_at_positions(
    model,
    seqs: Sequence[Sequence[int]],
    positions: np.ndarray,
    batch_size: int = 16,
    pad_id: int = 0,
    todo: Sequence[int] | None = None,
    min_batch_size: int = 1,
) -> Iterator[tuple[np.ndarray, np.ndarray]]:
    """Yield (row indices, activations [b, n_layers, n_positions, d_model])
    batch by batch, as float32.

    `positions[i]` holds the token indices to record for `seqs[i]`.
    `todo` restricts to some rows (for resuming). Rows run longest first,
    so an out-of-memory error shows up on the first batch; on OOM the
    batch size is halved and the batch retried.
    """
    layers = decoder_layers(model)
    device = next(model.parameters()).device
    todo = np.arange(len(seqs)) if todo is None else np.asarray(todo)
    order = todo[np.argsort([-len(seqs[i]) for i in todo], kind="stable")]

    start = 0
    while start < len(order):
        idx = order[start : start + batch_size]
        try:
            acts = _run_batch(model, layers, [seqs[i] for i in idx], positions[idx], pad_id)
        except (RuntimeError, torch.OutOfMemoryError) as e:
            if not _is_oom(e) or batch_size <= min_batch_size:
                raise
            _empty_cache(device)
            batch_size = max(min_batch_size, batch_size // 2)
            print(f"out of memory; retrying with batch size {batch_size}")
            continue
        yield idx, acts
        start += len(idx)
