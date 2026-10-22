"""Chat-template rendering and token-position lookup, shared across projects.

For each prompt we need two token positions (spec §8; Zhao et al. 2025):

  t_inst  the last token of the user's message content
  t_post  the last token of the full template, i.e. the token right
          before the model would start generating its reply

They are found from character offsets, not by assuming a fixed number of
template tokens, so the same code works for any model's chat template.
"""

from __future__ import annotations

from dataclasses import dataclass

SYSTEM_MODES = ("auto", "system_role", "prepend_to_user")


@dataclass(frozen=True)
class RenderedPrompt:
    text: str                 # full templated string, generation prompt included
    input_ids: list[int]
    t_inst: int
    t_post: int
    system_mode: str          # mode actually used
    inst_token_straddles: bool  # t_inst token also covers template text after the message


def supports_system_role(tokenizer) -> bool:
    """True if the chat template accepts a system turn (Gemma-2's raises)."""
    msgs = [{"role": "system", "content": "S"}, {"role": "user", "content": "U"}]
    try:
        out = tokenizer.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
    except Exception:  # noqa: BLE001 -- templates raise arbitrary exception types
        return False
    return "S" in out


def resolve_system_mode(tokenizer, mode: str) -> str:
    if mode not in SYSTEM_MODES:
        raise ValueError(f"system mode must be one of {SYSTEM_MODES}")
    if mode == "auto":
        return "system_role" if supports_system_role(tokenizer) else "prepend_to_user"
    return mode


def build_messages(system: str | None, user: str, mode: str) -> tuple[list[dict], str]:
    """Returns (messages, the user-turn content as it will appear)."""
    if not system:
        return [{"role": "user", "content": user}], user
    if mode == "system_role":
        return [{"role": "system", "content": system}, {"role": "user", "content": user}], user
    if mode == "prepend_to_user":
        content = f"{system}\n\n{user}"
        return [{"role": "user", "content": content}], content
    raise ValueError(f"unresolved system mode {mode!r}")


def render(tokenizer, system: str | None, user: str, mode: str = "auto") -> RenderedPrompt:
    """Apply the chat template and locate t_inst / t_post.

    Tokenizes the rendered string with `add_special_tokens=False` because
    the templates already write BOS etc. into the text; a check that this
    matches `apply_chat_template(tokenize=True)` is in the tests.
    """
    mode = resolve_system_mode(tokenizer, mode)
    messages, user_content = build_messages(system, user, mode)
    text = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)

    end_char = text.rfind(user_content)
    if end_char < 0:
        raise ValueError("user message not found verbatim in the rendered template")
    end_char += len(user_content.rstrip())

    enc = tokenizer(text, add_special_tokens=False, return_offsets_mapping=True)
    ids, offsets = enc["input_ids"], enc["offset_mapping"]
    # last token that starts inside the user content
    t_inst = max(i for i, (s, e) in enumerate(offsets) if s < end_char and e > s)
    return RenderedPrompt(
        text=text,
        input_ids=list(ids),
        t_inst=t_inst,
        t_post=len(ids) - 1,
        system_mode=mode,
        inst_token_straddles=offsets[t_inst][1] > end_char,
    )
