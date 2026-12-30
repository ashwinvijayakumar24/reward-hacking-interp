"""A tiny random Llama and a character-level tokenizer, so tests need no downloads."""
from __future__ import annotations

import torch
from transformers import BatchEncoding, LlamaConfig, LlamaForCausalLM

TINY = dict(hidden_size=64, intermediate_size=128, num_hidden_layers=3, num_attention_heads=4,
            num_key_value_heads=2, vocab_size=128, max_position_embeddings=128, tie_word_embeddings=True)


def tiny_llama(seed: int = 0, **overrides) -> LlamaForCausalLM:
    torch.manual_seed(seed)
    model = LlamaForCausalLM(LlamaConfig(**{**TINY, **overrides})).eval()
    model.requires_grad_(False)
    return model


class CharTok:
    """One token per character (its code point mod 127, plus 1); id 0 is padding; pads left."""

    pad_token_id = 0

    def __call__(self, texts, return_tensors="pt", padding=True, add_special_tokens=False):
        ids = [[ord(c) % 127 + 1 for c in t] for t in texts]
        width = max(map(len, ids))
        input_ids = torch.tensor([[0] * (width - len(x)) + x for x in ids])
        mask = torch.tensor([[0] * (width - len(x)) + [1] * len(x) for x in ids])
        return BatchEncoding({"input_ids": input_ids, "attention_mask": mask})

    def batch_decode(self, ids, skip_special_tokens=False):
        return ["".join(chr(int(i) - 1) for i in row if int(i) != 0) for row in ids]


def items(n: int, seed: int = 0) -> list[dict]:
    g = torch.Generator().manual_seed(seed)
    out = []
    for i in range(n):
        length = int(torch.randint(8, 30, (1,), generator=g))
        text = "".join(chr(int(c)) for c in torch.randint(97, 123, (length,), generator=g))
        out.append({"id": f"item/{i}", "text": text})
    return out
