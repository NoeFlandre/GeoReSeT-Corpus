"""LFM2.5 chat-template encoding, as the benchmark's SGLang runs did.

The benchmark passes ``enable_thinking=False``; the LFM2.5-2.6B template ignores it and always opens
``<think>``. The same kwargs are passed, so token ids match byte for byte. For a single user turn the
rendered template is ``prefix + prompt + suffix`` with a constant prefix and suffix, so the template is
rendered once and prompts are tokenized in batches with the fast tokenizer.
"""

from collections.abc import Callable
from typing import Any

CHAT_TEMPLATE_KWARGS: dict[str, Any] = {"enable_thinking": False}
# Gemma 4 thinks when the template is given enable_thinking (the system token <|think|> is added).
GEMMA_CHAT_TEMPLATE_KWARGS: dict[str, Any] = {"enable_thinking": True}
SENTINEL = "\x00LUF_PROMPT\x00"
BATCH = 4096


def _tokenizer(model_id: str, revision: str) -> Any:
    from transformers import (
        AutoTokenizer,  # ty: ignore[unresolved-import]  # the `tokenize` extra, CPU jobs only
    )

    return AutoTokenizer.from_pretrained(model_id, revision=revision)


def _render(tokenizer: Any, prompt: str, kwargs: dict[str, Any]) -> str:
    return tokenizer.apply_chat_template(
        [{"role": "user", "content": prompt}],
        tokenize=False,
        add_generation_prompt=True,
        **kwargs,
    )


def split_template(rendered: str) -> tuple[str, str]:
    """Constant text before and after the prompt in a rendered single-turn template."""
    if rendered.count(SENTINEL) != 1:
        raise ValueError("chat template must contain the user prompt exactly once")
    prefix, suffix = rendered.split(SENTINEL)
    return prefix, suffix


def chat_encoder(
    model_id: str, revision: str, kwargs: dict[str, Any] = CHAT_TEMPLATE_KWARGS
) -> Callable[[list[str]], list[list[int]]]:
    """Batch encoder: prompts -> token ids, rendered with the template ``kwargs`` (LFM: thinking off)."""
    tokenizer = _tokenizer(model_id, revision)
    prefix, suffix = split_template(_render(tokenizer, SENTINEL, kwargs))

    def encode(prompts: list[str]) -> list[list[int]]:
        out: list[list[int]] = []
        for start in range(0, len(prompts), BATCH):
            texts = [prefix + p + suffix for p in prompts[start : start + BATCH]]
            out.extend(list(ids) for ids in tokenizer(texts, add_special_tokens=False)["input_ids"])
        return out

    return encode
