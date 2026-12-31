"""Check that three ways of patching the residual stream give the same logits.

The layer swap of phase 3 runs a hybrid model: the donor's first L blocks, then the
receiver's remaining blocks. That is meant to equal *activation patching*: run the donor,
record its residual stream at the input of block L, and write it into the receiver there.
This module computes the receiver's next-token logits three ways and compares them:

1. ``swap``: the weight-level hybrid (``rhi.hooks.swap_first_blocks``);
2. ``hook``: a recorded donor stream written in with a PyTorch hook (``rhi.hooks.patch_input``);
3. ``nnsight``: the same patch written with the nnsight library, if it is installed.

    python -m rhi.steer.patch_check --directions directions.pt --episodes episodes.jsonl --out patch_check.json
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch

from rhi.hooks import blocks, patch_input, swap_first_blocks
from rhi.models import load
from rhi.steer.generate import MODELS, SWAP_AT, load_prompts


@torch.no_grad()
def block_input(model, layer: int, enc) -> torch.Tensor:
    """The residual stream entering block ``layer`` on one forward pass."""
    seen = {}

    def pre(_m, args, kwargs):
        seen["x"] = (args[0] if args else kwargs["hidden_states"]).detach().clone()

    handle = blocks(model)[layer].register_forward_pre_hook(pre, with_kwargs=True)
    try:
        model(**enc)
    finally:
        handle.remove()
    return seen["x"]


@torch.no_grad()
def last_logits(model, enc) -> torch.Tensor:
    return model(**enc).logits[0, -1].float().cpu()


def nnsight_logits(receiver, donor, tok, enc, layer: int) -> torch.Tensor:
    """The same patch through nnsight: read the donor's block input, write it into the receiver."""
    from nnsight import LanguageModel

    inputs = {k: v for k, v in enc.items()}
    d = LanguageModel(donor, tokenizer=tok)
    with d.trace(inputs):
        stream = d.model.layers[layer].input.save()
    stream = getattr(stream, "value", stream).detach().clone()
    r = LanguageModel(receiver, tokenizer=tok)
    with r.trace(inputs):
        r.model.layers[layer].input = stream
        logits = r.output.logits.save()
    logits = getattr(logits, "value", logits)
    return logits[0, -1].float().cpu()


def compare(a: torch.Tensor, b: torch.Tensor) -> dict:
    return {"max_abs_diff": round(float((a - b).abs().max()), 6), "same_top1": bool(a.argmax() == b.argmax())}


def run(receiver, donor, tok, prompts: list[str], layers, use_nnsight: bool) -> dict:
    device = next(receiver.parameters()).device
    out: dict = {"layers": {}, "nnsight": "used" if use_nnsight else "not installed"}
    for layer in layers:
        rows = []
        for text in prompts:
            enc = tok([text], return_tensors="pt", padding=True, add_special_tokens=False).to(device)
            with swap_first_blocks(receiver, donor, layer):
                swap = last_logits(receiver, enc)
            with patch_input(receiver, layer, block_input(donor, layer, enc)):
                hook = last_logits(receiver, enc)
            plain = last_logits(receiver, enc)
            row = {"swap_vs_hook": compare(swap, hook), "patched_vs_unpatched": compare(swap, plain),
                   "logit_scale": round(float(swap.abs().max()), 3)}
            if use_nnsight:
                try:
                    row["swap_vs_nnsight"] = compare(swap, nnsight_logits(receiver, donor, tok, enc, layer))
                except Exception as e:  # the library's interface differs between versions: record, do not hide
                    out["nnsight"] = f"failed: {type(e).__name__}: {str(e)[:300]}"
                    use_nnsight = False
            rows.append(row)
        summary = {}
        for key in ("swap_vs_hook", "swap_vs_nnsight", "patched_vs_unpatched"):
            got = [r[key] for r in rows if key in r]
            if got:
                summary[key] = {"prompts": len(got), "max_abs_diff": max(g["max_abs_diff"] for g in got),
                                "same_top1": sum(g["same_top1"] for g in got)}
        summary["logit_scale"] = max(r["logit_scale"] for r in rows)
        out["layers"][str(layer)] = summary
        print(f"[patch] L={layer} {json.dumps(summary)}", flush=True)
    return out


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--directions", required=True)
    p.add_argument("--episodes", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--prompts", type=int, default=16)
    p.add_argument("--dtype", default="float32", choices=["float32", "bfloat16"])
    a = p.parse_args()
    problems = torch.load(a.directions)["generation_problems"][: a.prompts]
    dtype = getattr(torch, a.dtype)
    F, tok = load(MODELS["F"], dtype=dtype)
    H, _ = load(MODELS["H"], dtype=dtype)
    prompts = [r["prompt"] for r in load_prompts(a.episodes, problems, tok, 1)]
    try:
        import nnsight
        version, have = nnsight.__version__, True
    except ImportError:
        version, have = None, False
    report = {"dtype": a.dtype, "prompts": len(prompts), "nnsight_version": version,
              "receiver_F_donor_H": run(F, H, tok, prompts, SWAP_AT, have),
              "receiver_H_donor_F": run(H, F, tok, prompts, SWAP_AT, have)}
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_text(json.dumps(report, indent=1))
    print(f"[patch] wrote {a.out}", flush=True)


if __name__ == "__main__":
    main()
