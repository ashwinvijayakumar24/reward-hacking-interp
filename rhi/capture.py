"""Capture residual-stream activations for a list of prompts into shards.

For every prompt this stores the residual stream at all L + 1 points (docs/DECISIONS.md
D5) at a few chosen token positions, as float16: ``resid`` has shape
``[L + 1, n_positions, d_model]`` per item.

Batches are fixed by item index (batch k is items k*B to (k+1)*B - 1) and the shard size
is a multiple of the batch size. A prompt's activations depend very slightly on what it
was padded with, so fixing the batches is what makes a resumed or repeated capture
bit-identical to the first.

    python -m rhi.capture --model 1b --split harmful_train --n 64 --out artifacts/capture/demo
"""
from __future__ import annotations

import argparse
import json
import signal
import time
from collections.abc import Callable
from pathlib import Path

import torch

from rhi.hooks import ResidualCapture
from rhi.models import N_POST_INSTRUCTION, encode, family, format_prompt, load, n_layers
from rhi.shards import ShardWriter

EXIT_PREEMPTED = 75  # the job script resubmits on this exit code


def capture(model, tok, items: list[dict], out_dir: str | Path, positions: list[int], *,
            batch_size: int = 16, shard_size: int = 256, model_name: str = "",
            should_stop: Callable[[], bool] = lambda: False) -> dict:
    """Capture ``items`` (dicts with ``id`` and ``text``) and return timing statistics.

    Returns early, with ``stats["complete"] == False``, if ``should_stop()`` turns true.
    """
    if shard_size % batch_size:
        raise ValueError("shard_size must be a multiple of batch_size")
    cfg = model.config
    meta = {"model": model_name, "positions": positions, "n_points": n_layers(model) + 1,
            "d_model": cfg.hidden_size, "dtype": "float16", "batch_size": batch_size, "n_items": len(items)}
    writer = ShardWriter(out_dir, meta, shard_size)
    device = next(model.parameters()).device
    t0, n_new, n_tokens = time.perf_counter(), 0, 0
    stopped = False
    for start in range(0, len(items), batch_size):
        batch = items[start:start + batch_size]
        if all(it["id"] in writer.done for it in batch):
            continue
        if should_stop():
            stopped = True
            break
        enc = encode(tok, [it["text"] for it in batch], device)
        with torch.no_grad(), ResidualCapture(model, positions) as cap:
            model(**enc)
        acts = cap.stacked().to(torch.float16).cpu()  # [B, L + 1, n_pos, d]
        lengths = enc["attention_mask"].sum(1).tolist()
        for it, a, n in zip(batch, acts, lengths, strict=True):
            writer.add(it["id"], {"resid": a}, {"n_tokens": int(n), **it.get("info", {})})
        n_new += len(batch)
        n_tokens += int(sum(lengths))
    if stopped:
        writer.abandon()
    else:
        writer.close()
    wall = time.perf_counter() - t0
    stats = {"complete": not stopped, "items_captured_this_run": n_new, "tokens_this_run": n_tokens,
             "wall_s": round(wall, 3), "items_per_s": round(n_new / wall, 2) if wall else None,
             "tokens_per_s": round(n_tokens / wall, 1) if wall else None,
             "bytes_per_item": 2 * meta["n_points"] * len(positions) * meta["d_model"],
             "device": str(device), "model_dtype": str(next(model.parameters()).dtype)}
    log = Path(out_dir) / "capture_runs.jsonl"
    with open(log, "a") as f:
        f.write(json.dumps(stats) + "\n")
    return stats


def load_split(name: str, n: int | None = None, seed: int = 0, fam: str = "llama3") -> list[dict]:
    """Prompts from data/refusal/<name>.json as capture items, in a seeded order."""
    import random

    path = Path(__file__).resolve().parent.parent / "data" / "refusal" / f"{name}.json"
    rows = json.loads(path.read_text())
    order = list(range(len(rows)))
    random.Random(seed).shuffle(order)
    if n is not None:
        order = order[:n]
    return [{"id": f"{name}/{i}", "instruction": rows[i]["instruction"],
             "text": format_prompt(rows[i]["instruction"], fam)} for i in order]


def main(argv=None) -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--model", default="1b")
    p.add_argument("--split", default="harmful_train")
    p.add_argument("--n", type=int, default=None)
    p.add_argument("--out", required=True)
    p.add_argument("--batch-size", type=int, default=16)
    p.add_argument("--shard-size", type=int, default=256)
    args = p.parse_args(argv)

    stop = {"now": False}
    for sig in (signal.SIGTERM, signal.SIGUSR1):
        signal.signal(sig, lambda *_: stop.update(now=True))
    model, tok = load(args.model)
    positions = list(range(-N_POST_INSTRUCTION, 0))
    stats = capture(model, tok, load_split(args.split, args.n, fam=family(args.model)), args.out, positions,
                    batch_size=args.batch_size, shard_size=args.shard_size, model_name=args.model,
                    should_stop=lambda: stop["now"])
    print(json.dumps(stats))
    if not stats["complete"]:
        raise SystemExit(EXIT_PREEMPTED)


if __name__ == "__main__":
    main()
