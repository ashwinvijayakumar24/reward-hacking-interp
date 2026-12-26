"""Find the refusal direction: difference of means, then the paper's selection rule.

Steps (Arditi et al., 2024, section 2.3 and appendix C):

1. For each of the five template tokens after the instruction and each layer, the
   candidate direction is (mean activation over harmful prompts) minus (mean over
   harmless prompts). That is 5 x L candidates.
2. Each candidate gets three scores on held-out prompts:
   - ``bypass``: mean refusal metric on harmful prompts with the direction ablated
     (lower means ablation removes refusal better);
   - ``induce``: mean refusal metric on harmless prompts with the direction added at its
     own layer (higher means adding it causes refusal);
   - ``kl``: how much ablation changes the next-token distribution on harmless prompts
     (a direction that wrecks ordinary behaviour is not "the refusal direction").
3. Keep candidates with induce > 0, kl < 0.1 and layer < 0.8 L, and take the lowest
   bypass. The layer limit avoids directions that act on the output layer directly.
"""
from __future__ import annotations

import torch

from rhi.hooks import ablation, addition
from rhi.models import encode
from rhi.refusal.metrics import kl_divergence, refusal_metric

KL_MAX = 0.1
INDUCE_MIN = 0.0
LAYER_FRACTION_MAX = 0.8


@torch.no_grad()
def last_logits(model, tok, texts: list[str], batch_size: int = 32) -> torch.Tensor:
    """Next-token logits at the last position of each prompt: ``[n, vocab]``, float32, on CPU."""
    device = next(model.parameters()).device
    out = []
    for i in range(0, len(texts), batch_size):
        enc = encode(tok, texts[i:i + batch_size], device)
        out.append(model(**enc).logits[:, -1, :].float().cpu())
    return torch.cat(out)


def candidate_directions(harmful: torch.Tensor, harmless: torch.Tensor) -> torch.Tensor:
    """``[n, L + 1, n_pos, d]`` activations for each class -> ``[n_pos, L, d]`` directions.

    Means are taken in float64 because the stored activations are float16. Point L (the
    output of the last block) is dropped: a direction is added at the *input* of a block.
    """
    diff = harmful.double().mean(0) - harmless.double().mean(0)  # [L + 1, n_pos, d]
    return diff[:-1].permute(1, 0, 2).float().contiguous()


def score_candidates(model, tok, directions: torch.Tensor, positions: list[int],
                     harmful_val: list[str], harmless_val: list[str], refusal_ids: list[int],
                     batch_size: int = 32, log=print, ablate=None) -> list[dict]:
    """Score every candidate. ``ablate(direction)`` returns the context manager used to
    remove a direction; the default is plain (zero) ablation."""
    ablate = ablate or (lambda d: ablation(model, d))
    base_harmless = last_logits(model, tok, harmless_val, batch_size)
    scores = []
    n_pos, n_layers, _ = directions.shape
    for pi in range(n_pos):
        for layer in range(n_layers):
            d = directions[pi, layer]
            if not torch.isfinite(d).all() or d.norm() == 0:
                continue
            with ablate(d):
                bypass = refusal_metric(last_logits(model, tok, harmful_val, batch_size), refusal_ids).mean()
                kl = kl_divergence(base_harmless, last_logits(model, tok, harmless_val, batch_size)).mean()
            with addition(model, layer, d):
                induce = refusal_metric(last_logits(model, tok, harmless_val, batch_size), refusal_ids).mean()
            scores.append({"position": positions[pi], "layer": layer, "norm": float(d.norm()),
                           "bypass": float(bypass), "induce": float(induce), "kl": float(kl)})
        log(f"scored position {positions[pi]} ({n_layers} layers)")
    return scores


def select(scores: list[dict], n_layers: int) -> dict:
    """Apply the selection rule. Returns the chosen candidate plus how many each filter removed."""
    reasons = {"induce": 0, "kl": 0, "layer": 0}
    kept = []
    for s in scores:
        ok = True
        if not s["induce"] > INDUCE_MIN:
            reasons["induce"] += 1
            ok = False
        if not s["kl"] < KL_MAX:
            reasons["kl"] += 1
            ok = False
        if not s["layer"] < LAYER_FRACTION_MAX * n_layers:
            reasons["layer"] += 1
            ok = False
        if ok:
            kept.append(s)
    if not kept:
        raise RuntimeError(f"no candidate passed the filters: {reasons}")
    best = min(kept, key=lambda s: s["bypass"])
    return {"chosen": best, "n_candidates": len(scores), "n_kept": len(kept), "removed_by": reasons,
            "rule": {"kl_max": KL_MAX, "induce_min": INDUCE_MIN, "layer_fraction_max": LAYER_FRACTION_MAX}}
