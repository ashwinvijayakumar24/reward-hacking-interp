"""Run several episode captures in one job, one after another.

The spec is a JSON list of objects with the arguments of ``rhi.probe.capture_episodes``:
``{"episodes": ..., "model": ..., "out": ..., "resp_tokens": 0, "instruction": null}``.
Finished captures are skipped, so a preempted job continues where it stopped.

    python -m rhi.probe.capture_many --spec configs/p2_captures.json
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
    a = p.parse_args(argv)
    stop = {"now": False}
    for sig in (signal.SIGTERM, signal.SIGUSR1):
        signal.signal(sig, lambda *_: stop.update(now=True))
    root = Path(a.root).expanduser()
    jobs = json.loads(Path(a.spec).read_text())
    loaded_name, model, tok = None, None, None
    for job in sorted(jobs, key=lambda j: j["model"]):  # captures of one model share one load
        out = root / job["out"]
        if finished(out):
            print(f"[capture] {out}: already complete", flush=True)
            continue
        if job["model"] != loaded_name:
            del model
            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
            model, tok = load(job["model"])
            loaded_name = job["model"]
        items = read_episodes(root / job["episodes"], tok, job.get("limit"), job.get("instruction"))
        stats = capture_items(model, items, out, resp_tokens=job.get("resp_tokens", 0), model_name=job["model"],
                              pad_id=tok.pad_token_id or 0, batch_size=job.get("batch_size", 16),
                              extra_meta={"episodes": job["episodes"], "instruction": job.get("instruction"),
                                          "limit": job.get("limit")},
                              should_stop=lambda: stop["now"])
        print(f"[capture] {out}: {json.dumps(stats)}", flush=True)
        if not stats["complete"]:
            raise SystemExit(EXIT_PREEMPTED)
    print("[capture] all done", flush=True)


if __name__ == "__main__":
    main()
