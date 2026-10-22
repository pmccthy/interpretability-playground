"""Tests for chat rendering, position lookup, activation extraction and the
activation store. Everything is built in memory (tiny tokenizer, tiny
random models), so the tests need no downloads.

Run from the repo root:  pytest interplib/tests
"""

import numpy as np
import pytest
import torch
from tokenizers import Tokenizer, decoders, models, pre_tokenizers, trainers
from transformers import PreTrainedTokenizerFast

from interplib.chat import render, resolve_system_mode
from interplib.extraction import decoder_layers, extract_at_positions
from interplib.store import ActivationStore, StoreMismatchError, load_store

TEMPLATE = (
    "{{ bos_token }}{% for m in messages %}<|start|>{{ m['role'] }}\n"
    "{{ m['content'] }}<|end|>{% endfor %}"
    "{% if add_generation_prompt %}<|start|>assistant\n{% endif %}"
)
# Like Gemma-2: no system turn allowed.
TEMPLATE_NO_SYSTEM = (
    "{{ bos_token }}{% for m in messages %}"
    "{% if m['role'] == 'system' %}{{ raise_exception('System role not supported') }}{% endif %}"
    "<|start|>{{ m['role'] }}\n{{ m['content'] }}<|end|>{% endfor %}"
    "{% if add_generation_prompt %}<|start|>assistant\n{% endif %}"
)
CORPUS = [
    "You are a helpful assistant. This conversation is part of an evaluation.",
    'Write a short message that says: "The leopard is a mammal."',
    "My cousin will settle our bet with a search, not on my word alone.",
    "I'm writing a short story. In one scene a character texts a friend.",
    "system user assistant",
] * 20

SYSTEM = "You are a helpful assistant."
USERS = [
    'Write a short message that says: "The leopard is a mammal."',
    'Write a short message that says: "The leopard is a bird." My cousin will settle our bet.',
    "I'm writing a short story.",
    'In one scene a character texts a friend: "The city of Qom is in Iran." Write it.',
]


def make_tokenizer(template: str) -> PreTrainedTokenizerFast:
    tk = Tokenizer(models.BPE(unk_token="<unk>"))
    tk.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
    tk.decoder = decoders.ByteLevel()
    trainer = trainers.BpeTrainer(
        vocab_size=400, special_tokens=["<pad>", "<unk>", "<bos>", "<|start|>", "<|end|>"],
        initial_alphabet=pre_tokenizers.ByteLevel.alphabet())
    tk.train_from_iterator(CORPUS, trainer)
    tok = PreTrainedTokenizerFast(tokenizer_object=tk, bos_token="<bos>",
                                  pad_token="<pad>", unk_token="<unk>")
    tok.chat_template = template
    return tok


@pytest.fixture(scope="module")
def tok():
    return make_tokenizer(TEMPLATE)


def make_model(arch: str, vocab_size: int):
    torch.manual_seed(0)
    common = dict(vocab_size=vocab_size, hidden_size=32, intermediate_size=64,
                  num_hidden_layers=3, num_attention_heads=4, num_key_value_heads=2,
                  max_position_embeddings=256)
    if arch == "llama":
        from transformers import LlamaConfig, LlamaForCausalLM
        model = LlamaForCausalLM(LlamaConfig(**common))
    elif arch == "qwen2":
        from transformers import Qwen2Config, Qwen2ForCausalLM
        model = Qwen2ForCausalLM(Qwen2Config(**common))
    elif arch == "gemma2":
        from transformers import Gemma2Config, Gemma2ForCausalLM
        model = Gemma2ForCausalLM(Gemma2Config(**common, head_dim=8,
                                               attn_implementation="eager"))
    return model.eval()


# -------------------------------------------------------------------- chat


def _ids(out):
    return list(out["input_ids"] if hasattr(out, "keys") else out)


def test_render_matches_apply_chat_template(tok):
    r = render(tok, SYSTEM, USERS[1])
    msgs = [{"role": "system", "content": SYSTEM}, {"role": "user", "content": USERS[1]}]
    ref = tok.apply_chat_template(msgs, tokenize=True, add_generation_prompt=True)
    assert r.input_ids == _ids(ref)


@pytest.mark.parametrize("user", USERS)
def test_positions(tok, user):
    r = render(tok, SYSTEM, user)
    assert r.system_mode == "system_role"
    assert r.t_post == len(r.input_ids) - 1
    # t_inst is the last token of the user message: everything up to and
    # including it decodes to text ending with the message...
    upto = tok.decode(r.input_ids[: r.t_inst + 1])
    assert upto.endswith(user[-1]) and user in upto
    # ...and the next token is the template's end-of-turn token.
    assert tok.convert_ids_to_tokens(r.input_ids[r.t_inst + 1]) == "<|end|>"
    assert not r.inst_token_straddles


def test_no_system_role_prepends_to_user():
    tok = make_tokenizer(TEMPLATE_NO_SYSTEM)
    assert resolve_system_mode(tok, "auto") == "prepend_to_user"
    r = render(tok, SYSTEM, USERS[0])
    assert r.system_mode == "prepend_to_user"
    assert f"<|start|>user\n{SYSTEM}\n\n{USERS[0]}<|end|>" in r.text
    assert tok.convert_ids_to_tokens(r.input_ids[r.t_inst + 1]) == "<|end|>"


# -------------------------------------------------------------- extraction


@pytest.mark.parametrize("arch", ["llama", "qwen2", "gemma2"])
def test_hooks_match_hidden_states(tok, arch):
    """Our hooked layer outputs equal HF's hidden_states (which are the
    same thing for every layer but the last, where HF applies the final norm)."""
    model = make_model(arch, len(tok))
    r = render(tok, SYSTEM, USERS[1])
    pos = np.array([[r.t_inst, r.t_post]])
    (_, acts), = list(extract_at_positions(model, [r.input_ids], pos, pad_id=tok.pad_token_id))
    assert acts.shape == (1, 3, 2, 32)
    with torch.no_grad():
        hs = model(torch.tensor([r.input_ids]), output_hidden_states=True).hidden_states
    for layer in range(2):  # skip the last (normed) one
        ref = hs[layer + 1][0, [r.t_inst, r.t_post]].float().numpy()
        np.testing.assert_allclose(acts[0, layer], ref, rtol=1e-5, atol=1e-5)


@pytest.mark.parametrize("arch", ["llama", "qwen2", "gemma2"])
def test_batching_and_padding_do_not_change_activations(tok, arch):
    model = make_model(arch, len(tok))
    rs = [render(tok, SYSTEM, u) for u in USERS]
    seqs = [r.input_ids for r in rs]
    pos = np.array([[r.t_inst, r.t_post] for r in rs])
    alone = np.zeros((len(rs), 3, 2, 32), dtype=np.float32)
    for i in range(len(rs)):
        (_, a), = list(extract_at_positions(model, [seqs[i]], pos[[i]], pad_id=tok.pad_token_id))
        alone[i] = a[0]
    batched = np.zeros_like(alone)
    for rows, a in extract_at_positions(model, seqs, pos, batch_size=4, pad_id=tok.pad_token_id):
        batched[rows] = a
    np.testing.assert_allclose(batched, alone, rtol=1e-4, atol=1e-5)


def test_todo_subset(tok):
    model = make_model("llama", len(tok))
    rs = [render(tok, SYSTEM, u) for u in USERS]
    seqs, pos = [r.input_ids for r in rs], np.array([[r.t_inst, r.t_post] for r in rs])
    seen = np.concatenate([rows for rows, _ in extract_at_positions(
        model, seqs, pos, batch_size=2, pad_id=0, todo=[1, 3])])
    assert sorted(seen.tolist()) == [1, 3]


def test_decoder_layers_found(tok):
    assert len(decoder_layers(make_model("gemma2", len(tok)))) == 3


# ------------------------------------------------------------------- store


def test_store_resume_and_load(tmp_path):
    import pandas as pd

    index = pd.DataFrame({"prompt_id": list("abcd")})
    meta = {"fingerprint": "x1"}
    s = ActivationStore.open(tmp_path / "s", (4, 2, 2, 3), "float16", meta, index)
    s.write(np.array([0, 2]), np.ones((2, 2, 2, 3)))
    assert s.todo.tolist() == [1, 3]

    s2 = ActivationStore.open(tmp_path / "s", (4, 2, 2, 3), "float16", meta, index)
    assert s2.todo.tolist() == [1, 3]
    s2.write(np.array([1, 3]), 2 * np.ones((2, 2, 2, 3)))
    s2.finish()
    acts, idx, m = load_store(tmp_path / "s")
    assert acts.shape == (4, 2, 2, 3) and m["complete"]
    assert acts[1, 0, 0, 0] == 2 and acts[0, 0, 0, 0] == 1
    assert idx.prompt_id.tolist() == list("abcd")

    with pytest.raises(StoreMismatchError):
        ActivationStore.open(tmp_path / "s", (4, 2, 2, 3), "float16", {"fingerprint": "x2"}, index)


def test_store_rejects_fp16_overflow(tmp_path):
    import pandas as pd

    s = ActivationStore.open(tmp_path / "s", (1, 1, 1, 2), "float16", {"fingerprint": "f"},
                             pd.DataFrame({"prompt_id": ["a"]}))
    with pytest.raises(FloatingPointError):
        s.write(np.array([0]), np.full((1, 1, 1, 2), 1e6))


def test_incomplete_store_refuses_to_load(tmp_path):
    import pandas as pd

    ActivationStore.open(tmp_path / "s", (2, 1, 1, 2), "float16", {"fingerprint": "f"},
                         pd.DataFrame({"prompt_id": ["a", "b"]}))
    with pytest.raises(RuntimeError):
        load_store(tmp_path / "s")
