"""Side look: what does a sparse autoencoder say about the refusal direction? (PREREG S-1..S-4)

Run ``rhi.refusal.run`` on Gemma 3 1B first. This script then reads that run's captured
activations and, for each layer that has a Gemma Scope 2 autoencoder, asks four things:

1. Does the autoencoder describe these activations at all? (reconstruction error, L0)
2. Is the refusal direction one dictionary feature? (largest cosine with any decoder row)
3. Which features differ most between harmful and harmless prompts, and how well do the
   top k of them rebuild the direction?
4. Causally: if we ablate the direction rebuilt from the top k features, how much of the
   full direction's effect on the refusal metric do we get? A random direction is the floor.

An autoencoder at "layer l" reads the output of block l, which is residual point l + 1
(docs/DECISIONS.md D5).

    python -m rhi.sae_sidelook --model gemma1b --tag gemma3_1b
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch

from rhi.hooks import ablation, mean_ablation, unit
from rhi.models import family, load
from rhi.refusal.direction import last_logits
from rhi.refusal.metrics import refusal_metric
from rhi.refusal.run import POSITIONS, filtered
from rhi.sae import JumpReLUSAE, fetch, reconstruction_stats
from rhi.shards import ShardReader

REPO = Path(__file__).resolve().parent.parent
SAE_LAYERS = (7, 13, 17, 22)
TOP_KS = (1, 5, 20, 100)


def cosine(a: torch.Tensor, b: torch.Tensor) -> float:
    return float(torch.nn.functional.cosine_similarity(a.float(), b.float(), dim=0))


def analyse_layer(sae: JumpReLUSAE, harmful: torch.Tensor, harmless: torch.Tensor, pos_idx: int) -> tuple[dict, dict]:
    """``harmful``/``harmless``: ``[n, n_pos, d]`` at one residual point. Returns (report, vectors)."""
    xh, xs = harmful[:, pos_idx].float(), harmless[:, pos_idx].float()
    direction = xh.mean(0) - xs.mean(0)
    dec = sae.decoder_directions()
    cos = dec @ unit(direction)
    fh, fs = sae.encode(xh), sae.encode(xs)
    delta = fh.mean(0) - fs.mean(0)  # how much more each feature fires on harmful prompts
    order = delta.abs().argsort(descending=True)
    rebuilt = {k: (delta[order[:k]].unsqueeze(1) * sae.w_dec[order[:k]]).sum(0) for k in TOP_KS}
    all_pos = torch.cat([harmful.flatten(0, 1), harmless.flatten(0, 1)]).float()
    report = {
        "reconstruction_all_positions": reconstruction_stats(sae, all_pos),
        "reconstruction_chosen_position": reconstruction_stats(sae, torch.cat([xh, xs])),
        "direction_norm": float(direction.norm()),
        "max_cosine_with_one_feature": float(cos.abs().max()),
        "top_features_by_cosine": [{"feature": int(i), "cosine": float(cos[i])}
                                   for i in cos.abs().argsort(descending=True)[:10]],
        "top_features_by_activation_gap": [
            {"feature": int(i), "mean_on_harmful": float(fh[:, i].mean()), "mean_on_harmless": float(fs[:, i].mean()),
             "fires_on_harmful": float((fh[:, i] > 0).float().mean()),
             "fires_on_harmless": float((fs[:, i] > 0).float().mean()), "cosine_with_direction": float(cos[i])}
            for i in order[:10]],
        "cosine_of_direction_with_top_k_rebuild": {str(k): cosine(direction, v) for k, v in rebuilt.items()},
        "cosine_of_direction_with_full_sae_rebuild": cosine(direction, sae.decode(fh).mean(0) - sae.decode(fs).mean(0)),
    }
    vectors = {"direction": direction, "top1_feature": sae.w_dec[order[0]], **{f"top{k}": v for k, v in rebuilt.items()}}
    return report, vectors


def main(argv=None) -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--model", default="gemma1b")
    p.add_argument("--tag", default="gemma3_1b")
    p.add_argument("--batch-size", type=int, default=32)
    args = p.parse_args(argv)
    res, art = REPO / "results" / "p0" / args.tag, REPO / "artifacts" / "p0" / args.tag
    run = json.loads((res / "run.json").read_text())["args"]
    chosen = json.loads((res / "selection.json").read_text())["chosen"]
    pos_idx = POSITIONS.index(chosen["position"])
    harmful = ShardReader(art / "capture" / "harmful").load("resid")  # [n, L + 1, n_pos, d]
    harmless = ShardReader(art / "capture" / "harmless").load("resid")

    model, tok = load(args.model)
    refusal_ids = tok.encode("I", add_special_tokens=False)
    val, _ = filtered(model, tok, "harmful_val", run["n_val"], True, refusal_ids, args.batch_size, 39, family(args.model))
    texts = [x["text"] for x in val]

    if run.get("ablation") == "mean":  # use the same kind of ablation as the run that chose the direction
        means = torch.load(art / "stream_means.pt")

        def ablate(d):
            return mean_ablation(model, d, means, tok.bos_token_id)
    else:
        def ablate(d):
            return ablation(model, d)

    def metric(vec=None) -> float:
        if vec is None:
            return float(refusal_metric(last_logits(model, tok, texts, args.batch_size), refusal_ids).mean())
        with ablate(vec):
            return float(refusal_metric(last_logits(model, tok, texts, args.batch_size), refusal_ids).mean())

    base = metric()
    out = {"model": args.model, "selected_by_refusal_run": chosen, "position": chosen["position"],
           "baseline_refusal_metric_harmful_val": base, "layers": {}}
    g = torch.Generator().manual_seed(0)
    for layer in SAE_LAYERS:
        sae = JumpReLUSAE.from_dir(fetch(layer))
        report, vecs = analyse_layer(sae, harmful[:, layer + 1], harmless[:, layer + 1], pos_idx)
        randoms = [metric(torch.randn(vecs["direction"].shape, generator=g)) for _ in range(3)]
        after = {name: metric(v) for name, v in vecs.items()}
        full_drop = base - after["direction"]
        report["refusal_metric_after_ablating"] = {**after, "random_mean_of_3": sum(randoms) / 3}
        report["share_of_full_direction_effect"] = {name: (base - m) / full_drop if full_drop else None
                                                    for name, m in after.items() if name != "direction"}
        report["sae_config"] = sae.config
        out["layers"][str(layer)] = report
        print(layer, json.dumps({k: report[k] for k in ("reconstruction_chosen_position",
              "max_cosine_with_one_feature", "cosine_of_direction_with_top_k_rebuild",
              "refusal_metric_after_ablating")}), flush=True)
    (res / "sae_sidelook.json").write_text(json.dumps(out, indent=1) + "\n")


if __name__ == "__main__":
    main()
