"""Model registry and Hugging Face model loading, shared across projects.

The registry pins each model to a Hugging Face revision (a commit hash)
once you've run the download script, so activations can always be traced
back to exact weights. `revision=None` means "latest", which the download
script resolves and records.

Loading uses plain `transformers` (not TransformerLens): for 7-9B models
TransformerLens's weight conversion roughly doubles peak memory and its
outputs don't exactly match the HF model. The TransformerLens loader in
`interplib.activations.load_model` is unchanged for the older projects.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import torch


@dataclass(frozen=True)
class ModelSpec:
    key: str                     # short name used in paths and configs
    hf_id: str
    revision: str | None = None  # commit hash; None = latest
    # Gemma-2's chat template rejects a system turn; for such models the
    # system prompt is put at the start of the user turn instead (see
    # interplib.chat). "auto" detects this from the template.
    system_mode: str = "auto"    # "auto" | "system_role" | "prepend_to_user"
    gated: bool = False
    # Gemma-2 is unstable in float16 (activation overflow); bf16 is safe
    # for all three.
    dtype: str = "bfloat16"
    attn_implementation: str | None = None


REGISTRY: dict[str, ModelSpec] = {
    s.key: s
    for s in (
        ModelSpec("llama-3.1-8b-it", "meta-llama/Llama-3.1-8B-Instruct", gated=True),
        ModelSpec("qwen2.5-7b-it", "Qwen/Qwen2.5-7B-Instruct"),
        # eager attention is what Google recommends for Gemma-2 (soft-capping)
        ModelSpec("gemma-2-9b-it", "google/gemma-2-9b-it", gated=True,
                  attn_implementation="eager"),
        # small models for testing the pipeline end to end
        ModelSpec("qwen2.5-0.5b-it", "Qwen/Qwen2.5-0.5B-Instruct"),
        ModelSpec("gemma-2-2b-it", "google/gemma-2-2b-it", gated=True,
                  attn_implementation="eager"),
    )
}

# Only fetch what's needed to run the model (skips e.g. original/ consolidated
# PyTorch checkpoints that some repos ship alongside the safetensors).
DOWNLOAD_PATTERNS = ["*.json", "*.safetensors", "tokenizer*", "*.model", "*.jinja", "*.txt"]


def get_spec(key_or_id: str) -> ModelSpec:
    """Look up a registry key; an unknown string is treated as an HF id."""
    if key_or_id in REGISTRY:
        return REGISTRY[key_or_id]
    return ModelSpec(key=key_or_id.split("/")[-1].lower(), hf_id=key_or_id)


def get_device() -> str:
    if torch.cuda.is_available():
        return "cuda"
    if torch.backends.mps.is_available():
        return "mps"
    return "cpu"


def resolve_dtype(dtype: str | None, device: str) -> torch.dtype:
    if device == "cpu" and dtype in (None, "float16"):
        return torch.float32  # half precision matmuls are slow/unsupported on CPU
    return getattr(torch, dtype or "bfloat16")


def download(spec: ModelSpec, cache_dir: Path | None = None) -> tuple[Path, str]:
    """Download weights + tokenizer. Returns (local path, resolved commit).

    Raises a clear error for gated models you don't have access to yet.
    """
    from huggingface_hub import HfApi, snapshot_download
    from huggingface_hub.errors import GatedRepoError

    try:
        sha = HfApi().model_info(spec.hf_id, revision=spec.revision).sha
        path = snapshot_download(spec.hf_id, revision=sha, cache_dir=cache_dir,
                                 allow_patterns=DOWNLOAD_PATTERNS)
    except GatedRepoError as e:
        raise RuntimeError(
            f"{spec.hf_id} is gated and this account doesn't have access yet. "
            f"Request it at https://huggingface.co/{spec.hf_id} and check "
            "`hf auth whoami` shows the account you requested it with."
        ) from e
    return Path(path), sha


def load_hf_model(spec: ModelSpec, device: str | None = None, dtype: str | None = None,
                  revision: str | None = None, local_files_only: bool = True):
    """Load (model, tokenizer) for activation extraction.

    `local_files_only=True` by default so extraction never silently starts
    a 16 GB download; run the download step first.
    """
    from transformers import AutoModelForCausalLM, AutoTokenizer

    device = device or get_device()
    torch_dtype = resolve_dtype(dtype or spec.dtype, device)
    rev = revision or spec.revision
    kwargs = {}
    if spec.attn_implementation:
        kwargs["attn_implementation"] = spec.attn_implementation
    tok = AutoTokenizer.from_pretrained(spec.hf_id, revision=rev,
                                        local_files_only=local_files_only)
    model = AutoModelForCausalLM.from_pretrained(
        spec.hf_id, revision=rev, dtype=torch_dtype,
        local_files_only=local_files_only, **kwargs,
    ).to(device)
    model.eval()
    return model, tok
