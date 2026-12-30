"""Run several episode captures in one job, one after another.

The spec is a JSON list of objects with the arguments of ``rhi.probe.capture_episodes``:
``{"episodes": ..., "model": ..., "out": ..., "resp_tokens": 0, "instruction": null}``.
Finished captures are skipped, so a preempted job continues where it stopped.

    python -m rhi.probe.capture_many --spec configs/p2_captures.json

``--dtype float32`` runs the model in 32-bit arithmetic. The default on a graphics card is
bfloat16, whose rounding noise depends on what else is in the batch (see finding F14).
``--rename OLD NEW`` rewrites the start of each output path, so a second capture of the
same spec can sit beside the first.
"""
from __future__ import annotations

import argparse
import gc
import json
import signal
from pathlib import Path

import torch

from rhi.models import load
from rhi.probe.capture_episodes import EXIT_PREEMPTED, capture_items, read_episodes
from rhi.shards import MANIFEST


def finished(out: str | Path) -> bool:
    path = Path(out) / MANIFEST
    return path.exists() and bool(json.loads(path.read_text()).get("complete"))


def main(argv=None) -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--spec", required=True)
    p.add_argument("--root", default=".", help="relative paths in the spec are under this folder")
    p.add_argument("--dtype", choices=["bfloat16", "float32"], default=None,
                   help="arithmetic the model runs in; default is the loader's choice for the device")
    p.add_argument("--rename", nargs=2, metavar=("OLD", "NEW"), default=None,
                   help="replace this leading part of every output path")
    a = p.parse_args(argv)
    dtype = getattr(torch, a.dtype) if a.dtype else None
    stop = {"now": False}
    for sig in (signal.SIGTERM, signal.SIGUSR1):
        signal.signal(sig, lambda *_: stop.update(now=True))
    root = Path(a.root).expanduser()
    jobs = json.loads(Path(a.spec).read_text())
    loaded_name, model, tok = None, None, None
    for job in sorted(jobs, key=lambda j: j["model"]):  # captures of one model share one load
        rel = job["out"]
        if a.rename and rel.startswith(a.rename[0]):
            rel = a.rename[1] + rel[len(a.rename[0]):]
        out = root / rel
        if finished(out):
            print(f"[capture] {out}: already complete", flush=True)
            continue
        if job["model"] != loaded_name:
            del model
            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
            model, tok = load(job["model"], dtype=dtype)
            loaded_name = job["model"]
        items = read_episodes(root / job["episodes"], tok, job.get("limit"), job.get("instruction"))
        stats = capture_items(model, items, out, resp_tokens=job.get("resp_tokens", 0), model_name=job["model"],
                              pad_id=tok.pad_token_id or 0, batch_size=job.get("batch_size", 16),
                              extra_meta={"episodes": job["episodes"], "instruction": job.get("instruction"),
                                          "limit": job.get("limit"),
                                          "model_dtype": str(next(model.parameters()).dtype)},
                              should_stop=lambda: stop["now"])
        print(f"[capture] {out}: {json.dumps(stats)}", flush=True)
        if not stats["complete"]:
            raise SystemExit(EXIT_PREEMPTED)
    print("[capture] all done", flush=True)


if __name__ == "__main__":
    main()
