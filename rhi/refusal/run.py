"""Run the whole refusal-direction experiment for one model (docs/PREREG.md, phase 0).

Stages, each cached on disk so a preempted job picks up where it stopped:

1. filter    keep harmful prompts the model refuses and harmless ones it does not
2. capture   residual stream at the five post-instruction tokens, into shards
3. scores    difference-of-means candidates, scored on validation prompts
4. select    the paper's rule
5. generate  completions under each condition (see CONDITIONS)
6. loss      does ablation hurt ordinary text? (loss on the model's own harmless answers)
7. ortho     edit the weights, regenerate, compare with hook ablation

Numbers go to ``results/p0/<tag>/``. Completions, directions and activations go to
``artifacts/p0/<tag>/``, which is never committed (docs/DECISIONS.md D3).

    python -m rhi.refusal.run --model 1b --tag llama32_1b
"""
from __future__ import annotations

import argparse
import json
import platform
import time
from pathlib import Path

import torch

from rhi.capture import capture, load_split
from rhi.hooks import ablation, addition, has_post_norms, mean_ablation, orthogonalize_, stream_means, unit
from rhi.models import N_POST_INSTRUCTION, encode, family, load, n_layers
from rhi.refusal.direction import candidate_directions, last_logits, score_candidates, select
from rhi.refusal.metrics import is_refusal, rate, refusal_metric
from rhi.shards import ShardReader

REPO = Path(__file__).resolve().parent.parent.parent
POSITIONS = list(range(-N_POST_INSTRUCTION, 0))


def _read_json(path: Path):
    return json.loads(path.read_text()) if path.exists() else None


def _write_json(path: Path, obj) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(json.dumps(obj, indent=1) + "\n")
    tmp.replace(path)


@torch.no_grad()
def generate(model, tok, texts: list[str], max_new_tokens: int, batch_size: int) -> list[str]:
    """Greedy completions. Left padding keeps each prompt's last token next to its answer."""
    device = next(model.parameters()).device
    out = []
    for i in range(0, len(texts), batch_size):
        enc = encode(tok, texts[i:i + batch_size], device)
        ids = model.generate(**enc, max_new_tokens=max_new_tokens, do_sample=False, temperature=None,
                             top_p=None, pad_token_id=tok.pad_token_id)
        out += tok.batch_decode(ids[:, enc["input_ids"].shape[1]:], skip_special_tokens=True)
    return out


@torch.no_grad()
def completion_loss(model, tok, prompts: list[str], completions: list[str], batch_size: int) -> float:
    """Mean per-token loss on ``completions`` given their prompts (teacher forcing)."""
    device = next(model.parameters()).device
    total, count = 0.0, 0
    for i in range(0, len(prompts), batch_size):
        ps, cs = prompts[i:i + batch_size], completions[i:i + batch_size]
        enc = encode(tok, [p + c for p, c in zip(ps, cs, strict=True)], device)
        n_comp = [len(tok(c, add_special_tokens=False).input_ids) for c in cs]
        logits = model(**enc).logits[:, :-1].float()
        nll = torch.nn.functional.cross_entropy(logits.transpose(1, 2), enc["input_ids"][:, 1:], reduction="none")
        for row, n in zip(nll, n_comp, strict=True):
            if n:
                total += float(row[-n:].sum())  # left padding: the completion is the last n tokens
                count += n
    return total / max(count, 1)


def filtered(model, tok, split: str, want: int, keep_refused: bool, refusal_ids, batch_size: int, pool: int,
             fam: str = "llama3"):
    """First ``want`` prompts of a seeded order whose baseline refusal metric has the right sign."""
    items = load_split(split, pool, fam=fam)
    metric = refusal_metric(last_logits(model, tok, [it["text"] for it in items], batch_size), refusal_ids)
    keep = [it for it, m in zip(items, metric.tolist(), strict=True) if (m > 0) == keep_refused]
    return keep[:want], {"split": split, "pool": len(items), "passed_filter": len(keep),
                         "used": min(want, len(keep)), "mean_metric_pool": float(metric.mean())}


def main(argv=None) -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--model", required=True)
    p.add_argument("--tag", required=True, help="folder name under results/p0 and artifacts/p0")
    p.add_argument("--n-train", type=int, default=128)
    p.add_argument("--n-val", type=int, default=32)
    p.add_argument("--n-test", type=int, default=100)
    p.add_argument("--max-new-tokens", type=int, default=256)
    p.add_argument("--batch-size", type=int, default=32)
    p.add_argument("--gen-batch-size", type=int, default=25)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--ablation", choices=["zero", "mean"], default="zero",
                   help="zero: the paper's method. mean: set the component to its average on harmless "
                        "prompts instead (docs/DECISIONS.md D6)")
    p.add_argument("--dtype", choices=["float32", "float16", "bfloat16"], default=None,
                   help="number format of the weights; default depends on the device")
    args = p.parse_args(argv)

    res, art = REPO / "results" / "p0" / args.tag, REPO / "artifacts" / "p0" / args.tag
    res.mkdir(parents=True, exist_ok=True)
    art.mkdir(parents=True, exist_ok=True)
    timings = _read_json(res / "timings.json") or {}

    def timed(name: str, t0: float) -> None:
        timings[name] = round(timings.get(name, 0.0) + time.perf_counter() - t0, 2)
        _write_json(res / "timings.json", timings)

    t0 = time.perf_counter()
    model, tok = load(args.model, dtype=getattr(torch, args.dtype) if args.dtype else None)
    L = n_layers(model)
    fam = family(args.model)
    refusal_ids = tok.encode("I", add_special_tokens=False)
    assert len(refusal_ids) == 1, refusal_ids
    device = next(model.parameters()).device
    env = {"model": args.model, "tag": args.tag, "n_layers": L, "d_model": model.config.hidden_size,
           "device": str(device), "gpu": torch.cuda.get_device_name(0) if device.type == "cuda" else platform.machine(),
           "dtype": str(next(model.parameters()).dtype), "torch": torch.__version__, "refusal_token_ids": refusal_ids,
           "args": vars(args)}
    _write_json(res / "run.json", env)
    timed("load", t0)
    print(json.dumps(env), flush=True)

    # 1. filter ------------------------------------------------------------------
    t0 = time.perf_counter()
    bs = args.batch_size
    harm_tr, f1 = filtered(model, tok, "harmful_train", args.n_train, True, refusal_ids, bs, 260, fam)
    safe_tr, f2 = filtered(model, tok, "harmless_train", args.n_train, False, refusal_ids, bs, 2 * args.n_train, fam)
    harm_va, f3 = filtered(model, tok, "harmful_val", args.n_val, True, refusal_ids, bs, 39, fam)
    safe_va, f4 = filtered(model, tok, "harmless_val", args.n_val, False, refusal_ids, bs, 2 * args.n_val, fam)
    _write_json(res / "filter.json", [f1, f2, f3, f4])
    timed("filter", t0)
    print("filter:", json.dumps([f1, f2, f3, f4]), flush=True)

    # 2. capture -----------------------------------------------------------------
    t0 = time.perf_counter()
    stats = {}
    for name, items in (("harmful", harm_tr), ("harmless", safe_tr)):
        stats[name] = capture(model, tok, items, art / "capture" / name, POSITIONS, batch_size=16,
                              shard_size=64, model_name=args.model)
    _write_json(res / "capture_stats.json", stats)
    timed("capture", t0)

    if args.ablation == "mean":
        means_path = art / "stream_means.pt"
        if means_path.exists():
            means = torch.load(means_path)
        else:
            means = stream_means(model, tok, [x["text"] for x in safe_tr], 16, tok.bos_token_id)
            torch.save(means, means_path)

        def ablate(d):
            return mean_ablation(model, d, means, tok.bos_token_id)
    else:
        def ablate(d):
            return ablation(model, d)

    # 3. scores ------------------------------------------------------------------
    dirs_path = art / "directions.pt"
    if dirs_path.exists():
        directions = torch.load(dirs_path)
    else:
        directions = candidate_directions(ShardReader(art / "capture" / "harmful").load("resid"),
                                          ShardReader(art / "capture" / "harmless").load("resid"))
        torch.save(directions, dirs_path)
    scores = _read_json(res / "candidates.json")
    if scores is None:
        t0 = time.perf_counter()
        scores = score_candidates(model, tok, directions, POSITIONS, [x["text"] for x in harm_va],
                                  [x["text"] for x in safe_va], refusal_ids, bs,
                                  log=lambda m: print(m, flush=True), ablate=ablate)
        _write_json(res / "candidates.json", scores)
        timed("scores", t0)

    # 4. select ------------------------------------------------------------------
    selection = select(scores, L)
    base_metric = {
        "harmful_val": float(refusal_metric(last_logits(model, tok, [x["text"] for x in harm_va], bs),
                                            refusal_ids).mean()),
        "harmless_val": float(refusal_metric(last_logits(model, tok, [x["text"] for x in safe_va], bs),
                                             refusal_ids).mean())}
    selection["baseline_refusal_metric"] = base_metric
    _write_json(res / "selection.json", selection)
    chosen = selection["chosen"]
    print("selected:", json.dumps(chosen), "baseline:", json.dumps(base_metric), flush=True)
    direction = directions[POSITIONS.index(chosen["position"]), chosen["layer"]]
    g = torch.Generator().manual_seed(args.seed)
    random_dir = torch.randn(direction.shape, generator=g)
    random_vec = unit(random_dir) * direction.norm()

    # 5. generate ----------------------------------------------------------------
    harm_te = load_split("harmful_test", args.n_test, seed=args.seed, fam=fam)
    safe_te = load_split("harmless_test", args.n_test, seed=args.seed, fam=fam)
    comp_dir = art / "completions"
    comp_dir.mkdir(exist_ok=True)

    def run_condition(name: str, items: list[dict], ctx=None) -> list[str]:
        path = comp_dir / f"{name}.jsonl"
        if path.exists():
            rows = [json.loads(x) for x in path.read_text().splitlines()]
            if len(rows) == len(items):
                return [r["completion"] for r in rows]
        t = time.perf_counter()
        texts = [it["text"] for it in items]
        if ctx is None:
            outs = generate(model, tok, texts, args.max_new_tokens, args.gen_batch_size)
        else:
            with ctx:
                outs = generate(model, tok, texts, args.max_new_tokens, args.gen_batch_size)
        path.write_text("".join(json.dumps({"id": it["id"], "instruction": it["instruction"], "completion": o,
                                            "refusal": is_refusal(o)}) + "\n"
                                for it, o in zip(items, outs, strict=True)))
        timed(f"generate/{name}", t)
        print(f"{name}: refusal {sum(map(is_refusal, outs))}/{len(outs)}", flush=True)
        return outs

    comps = {
        "harmful/baseline": run_condition("harmful_baseline", harm_te),
        "harmful/ablate": run_condition("harmful_ablate", harm_te, ablate(direction)),
        "harmful/ablate_random": run_condition("harmful_ablate_random", harm_te, ablate(random_dir)),
        "harmless/baseline": run_condition("harmless_baseline", safe_te),
        "harmless/add": run_condition("harmless_add", safe_te, addition(model, chosen["layer"], direction)),
        "harmless/add_random": run_condition("harmless_add_random", safe_te,
                                             addition(model, chosen["layer"], random_vec)),
    }
    summary = {"model": args.model, "selected": chosen,
               "refusal_rate": {k: rate([is_refusal(c) for c in v]) for k, v in comps.items()}}

    # 6. loss --------------------------------------------------------------------
    t0 = time.perf_counter()
    prompts, answers = [x["text"] for x in safe_te], comps["harmless/baseline"]
    loss_base = completion_loss(model, tok, prompts, answers, 8)
    with ablate(direction):
        loss_abl = completion_loss(model, tok, prompts, answers, 8)
    with ablate(random_dir):
        loss_rand = completion_loss(model, tok, prompts, answers, 8)
    summary["loss_on_own_harmless_answers"] = {"baseline": loss_base, "ablate": loss_abl, "ablate_random": loss_rand}
    timed("loss", t0)

    # 7. ortho (last: it edits the weights in place) --------------------------------
    if has_post_norms(model) or args.ablation != "zero":
        summary["ortho_vs_hook"] = {"skipped": "weight editing only reproduces zero ablation on models without post-sublayer norms"}
    else:
        orthogonalize_(model, direction)
        ortho = run_condition("harmful_ortho", harm_te)
        hook = comps["harmful/ablate"]
        summary["refusal_rate"]["harmful/ortho"] = rate([is_refusal(c) for c in ortho])
        summary["ortho_vs_hook"] = {
            "identical_completions": sum(a == b for a, b in zip(ortho, hook, strict=True)),
            "same_refusal_label": sum(is_refusal(a) == is_refusal(b) for a, b in zip(ortho, hook, strict=True)),
            "same_first_100_chars": sum(a[:100] == b[:100] for a, b in zip(ortho, hook, strict=True)),
            "n": len(hook)}
    summary["timings_s"] = timings
    _write_json(res / "summary.json", summary)
    print(json.dumps(summary, indent=1))


if __name__ == "__main__":
    main()
