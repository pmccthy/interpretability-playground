"""Model loading and per-layer residual activation caching (TransformerLens).

Extracts the residual stream (resid_post) at the final real token of each
prompt, for every layer. Output: [n_samples, n_layers, d_model] float16.
"""

import numpy as np
import torch
from tqdm import tqdm


def get_device() -> str:
    if torch.cuda.is_available():
        return "cuda"
    if torch.backends.mps.is_available():
        return "mps"
    return "cpu"


def load_model(model_name: str = "gemma-2-2b", device: str | None = None,
               dtype: str | None = None):
    from transformer_lens import HookedTransformer

    device = device or get_device()
    if dtype is None:
        dtype = "float32" if device == "cpu" else "float16"
    model = HookedTransformer.from_pretrained(
        model_name, device=device, dtype=getattr(torch, dtype)
    )
    model.eval()
    return model


@torch.no_grad()
def extract_residuals(model, prompts: list[str], batch_size: int = 16) -> np.ndarray:
    """Final-token resid_post for every layer. -> [n, n_layers, d_model]."""
    names_filter = lambda name: name.endswith("hook_resid_post")
    pad_id = model.tokenizer.pad_token_id
    out = []
    for start in tqdm(range(0, len(prompts), batch_size), desc="batches"):
        batch = prompts[start : start + batch_size]
        tokens = model.to_tokens(batch)  # right-padded [b, seq]
        # index of last real token per row (robust to BOS == pad, e.g. gpt2)
        mask = tokens != pad_id
        last = tokens.shape[1] - 1 - mask.flip(1).float().argmax(dim=1)
        _, cache = model.run_with_cache(tokens, names_filter=names_filter)
        # [n_layers, b, seq, d_model] -> pick last token per row
        resid = torch.stack(
            [cache["resid_post", l] for l in range(model.cfg.n_layers)], dim=0
        )
        idx = torch.arange(tokens.shape[0], device=resid.device)
        picked = resid[:, idx, last, :]  # [n_layers, b, d_model]
        out.append(picked.permute(1, 0, 2).cpu().to(torch.float16).numpy())
        del cache, resid
    return np.concatenate(out, axis=0)


def save_activations(path: str, acts: np.ndarray, model_name: str) -> None:
    np.savez_compressed(path, acts=acts, model_name=model_name)


def load_activations(path: str) -> tuple[np.ndarray, str]:
    z = np.load(path, allow_pickle=True)
    return z["acts"], str(z["model_name"])
