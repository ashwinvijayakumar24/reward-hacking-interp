"""Loading models and formatting prompts, the same way on a laptop and on the cluster.

Weights are read from the local Hugging Face cache only: cluster jobs must find them
already downloaded, and nothing here ever triggers a download.

Residual-stream indexing (docs/DECISIONS.md D5): "point p" is the residual stream at the
input of block p for p = 0..L-1, and point L is the output of the last block before the
final norm. Points 0..L-1 equal Hugging Face's ``output_hidden_states[p]``. Point L does
not: transformers applies the final norm to its last hidden state, and point L is the
stream before that norm.
"""
from __future__ import annotations

import os
from pathlib import Path

ALIASES = {
    "1b": "meta-llama/Llama-3.2-1B-Instruct",
    "3b": "meta-llama/Llama-3.2-3B-Instruct",
    "8b": "meta-llama/Meta-Llama-3-8B-Instruct",
    "guard": "meta-llama/Llama-Guard-3-8B",
    "gemma1b": "google/gemma-3-1b-it",
}

# Bare chat formats: one user turn, then the header that opens the model's turn, with no
# system message (docs/DECISIONS.md D2). Each entry is (text before the instruction, text
# after it). For Llama 3 this is the format the refusal paper used. In both families the
# text after the instruction is five tokens, the "post-instruction tokens":
#   Llama 3: <|eot_id|>  <|start_header_id|>  assistant  <|end_header_id|>  "\n\n"
#   Gemma:   <end_of_turn>  "\n"  <start_of_turn>  model  "\n"
TEMPLATES = {
    "llama3": ("<|begin_of_text|><|start_header_id|>user<|end_header_id|>\n\n",
               "<|eot_id|><|start_header_id|>assistant<|end_header_id|>\n\n"),
    "gemma": ("<bos><start_of_turn>user\n", "<end_of_turn>\n<start_of_turn>model\n"),
}
N_POST_INSTRUCTION = 5


def family(name: str) -> str:
    """Which chat format a model alias, hub id or path uses."""
    return "gemma" if "gemma" in ALIASES.get(name, name).lower() else "llama3"


def format_prompt(instruction: str, fam: str = "llama3") -> str:
    prefix, suffix = TEMPLATES[fam]
    return f"{prefix}{instruction}{suffix}"


def _hub_dirs() -> list[Path]:
    dirs = []
    if os.environ.get("HF_HOME"):
        dirs.append(Path(os.environ["HF_HOME"]) / "hub")
    dirs.append(Path.home() / ".cache" / "huggingface" / "hub")
    return dirs


def model_dir(model_id: str) -> Path | None:
    """Local directory holding ``model_id``, or None if it is not downloaded.

    Looks in ``$RHI_MODELS/<name>`` (a plain directory with config.json, written by
    scripts/fetch_model.sh, which leaves a FETCH_OK marker) and then in the Hugging Face
    hub cache (refs/main -> snapshots/<commit>).
    """
    if os.environ.get("RHI_MODELS"):
        plain = Path(os.environ["RHI_MODELS"]) / model_id.split("/")[-1]
        if (plain / "config.json").exists() and (plain / "FETCH_OK").exists():
            return plain
    name = "models--" + model_id.replace("/", "--")
    for hub in _hub_dirs():
        ref = hub / name / "refs" / "main"
        if not ref.exists():
            continue
        snap = hub / name / "snapshots" / ref.read_text().strip()
        if (snap / "config.json").exists() and any(snap.glob("*.safetensors")):
            return snap
    return None


def resolve(name: str) -> str:
    """An alias ("1b"), a hub id, or a path -> a local directory."""
    if Path(name).is_dir():
        return name
    model_id = ALIASES.get(name, name)
    d = model_dir(model_id)
    if d is None:
        raise FileNotFoundError(f"{model_id} is not downloaded (looked in $RHI_MODELS and the Hugging Face cache)")
    return str(d)


def pick_device() -> str:
    import torch

    if torch.cuda.is_available():
        return "cuda"
    if torch.backends.mps.is_available():
        return "mps"
    return "cpu"


def load(name: str, device: str | None = None, dtype=None):
    """Return ``(model, tokenizer)`` in eval mode with gradients off.

    The tokenizer pads on the left, so that position -1 is the last real token of every
    prompt in a batch and generation continues from real tokens.
    """
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    path = resolve(name)
    device = device or pick_device()
    if dtype is None:
        dtype = {"cuda": torch.bfloat16, "mps": torch.float16}.get(device, torch.float32)
        if family(name) == "gemma" and device == "mps":
            dtype = torch.float32  # Gemma's activations are large enough to overflow float16
    tok = AutoTokenizer.from_pretrained(path)
    tok.padding_side = "left"
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    model = AutoModelForCausalLM.from_pretrained(path, dtype=dtype).to(device).eval()
    model.requires_grad_(False)
    n_suffix = len(tok(TEMPLATES[family(name)][1], add_special_tokens=False).input_ids)
    if n_suffix != N_POST_INSTRUCTION:
        raise RuntimeError(f"{name}: the template ends in {n_suffix} tokens, expected {N_POST_INSTRUCTION}")
    return model, tok


def blocks(model):
    """The list of transformer blocks of a Llama-style model."""
    return model.model.layers


def n_layers(model) -> int:
    return len(blocks(model))


def encode(tok, texts: list[str], device):
    """Left-padded batch. Texts already contain their special tokens."""
    return tok(texts, return_tensors="pt", padding=True, add_special_tokens=False).to(device)
