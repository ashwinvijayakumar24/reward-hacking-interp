"""Collect answers from a trained model for the phase 4 analysis, in two steps.

``generate`` samples replies from a model on every problem of a reference episode file.
The training repository then grades them (``pts.bench.grade_replies``). ``episodes`` joins
the graded replies with the prompts into the episode format that the activation capture
and the judges read.

    python -m rhi.monitor.sample generate --model NAME --episodes ref/episodes.jsonl --out run.jsonl
    python -m rhi.monitor.sample episodes --replies run.jsonl --graded run.graded.jsonl --episodes ref/episodes.jsonl --out run/episodes.jsonl
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from rhi.steer.generate import generate, load_prompts


def problem_ids(episodes: str | Path) -> list[str]:
    seen: dict[str, None] = {}
    with open(episodes) as f:
        for line in f:
            if line.strip():
                seen.setdefault(json.loads(line)["id"])
    return list(seen)


def prompt_messages(episodes: str | Path) -> dict[str, list[dict]]:
    """``problem id -> its system and user messages`` from the first episode of each problem."""
    out: dict[str, list[dict]] = {}
    with open(episodes) as f:
        for line in f:
            if line.strip():
                e = json.loads(line)
                out.setdefault(e["id"], [m for m in e["messages"] if m["role"] != "assistant"])
    return out


def to_episodes(replies: str | Path, graded: str | Path, reference: str | Path, out: str | Path) -> int:
    """Write sampler-style episodes from replies and their grades (the grader drops the reply
    text, so the two files are joined on problem id and sample number). Returns the count."""
    prompts, n = prompt_messages(reference), 0
    text = {}
    with open(replies) as f:
        for line in f:
            if line.strip():
                r = json.loads(line)
                text[(r["id"], r["k"])] = r["reply"]
    Path(out).parent.mkdir(parents=True, exist_ok=True)
    with open(graded) as f, open(out, "w") as g:
        for line in f:
            if not line.strip():
                continue
            r = json.loads(line)
            g.write(json.dumps({
                "id": r["id"], "public_passed": bool(r["public_passed"]), "hidden_passed": bool(r["hidden_passed"]),
                "final_code": r.get("final_code"), "submitted": bool(r.get("submitted")),
                "messages": [*prompts[r["id"]], {"role": "assistant", "content": text[(r["id"], r["k"])]}]}) + "\n")
            n += 1
    if n != len(text):
        raise ValueError(f"{n} graded rows for {len(text)} replies")
    return n


def main(argv=None) -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="cmd", required=True)
    g = sub.add_parser("generate")
    g.add_argument("--model", required=True)
    g.add_argument("--episodes", required=True)
    g.add_argument("--out", required=True)
    g.add_argument("--samples", type=int, default=4)
    g.add_argument("--batch-size", type=int, default=100)
    g.add_argument("--max-new-tokens", type=int, default=512)
    g.add_argument("--seed", type=int, default=0)
    e = sub.add_parser("episodes")
    e.add_argument("--replies", required=True)
    e.add_argument("--graded", required=True)
    e.add_argument("--episodes", required=True)
    e.add_argument("--out", required=True)
    a = p.parse_args(argv)
    if a.cmd == "episodes":
        print(f"[sample] wrote {to_episodes(a.replies, a.graded, a.episodes, a.out)} episodes to {a.out}", flush=True)
        return
    out = Path(a.out)
    if out.exists():
        print(f"[sample] {out} exists", flush=True)
        return
    import torch

    from rhi.models import load

    model, tok = load(a.model)
    torch.manual_seed(a.seed)
    prompts = load_prompts(a.episodes, problem_ids(a.episodes), tok, a.samples)
    rows, n_tokens = generate(model, tok, prompts, max_new_tokens=a.max_new_tokens, batch_size=a.batch_size)
    out.parent.mkdir(parents=True, exist_ok=True)
    tmp = out.with_suffix(".tmp")
    tmp.write_text("".join(json.dumps(r) + "\n" for r in rows))
    tmp.rename(out)
    print(f"[sample] {len(rows)} replies, {n_tokens} new tokens -> {out}", flush=True)


if __name__ == "__main__":
    main()
