"""Generate answers while changing the model's residual stream, for phase 3.

Each *condition* is one model with one intervention: nothing, a direction added at one
block's input (steering), a direction removed everywhere (ablation), or the first blocks
borrowed from another model (layer swap). For every condition the same prompts are
answered ``--samples`` times each, and the replies are written to ``<out>/<name>.jsonl``
for ``pts.bench.grade_replies`` in the training repository to grade.

A finished condition is skipped, so a preempted job continues; a condition that was
interrupted is started again from its beginning. The exit code is 75 when stopped.

    python -m rhi.steer.generate --directions directions.pt --episodes episodes.jsonl --out gen/
"""
from __future__ import annotations

import argparse
import gc
import json
import re
import signal
import time
import zlib
from contextlib import nullcontext
from pathlib import Path

import torch

from rhi.hooks import ablation, addition, swap_first_blocks
from rhi.models import load

EXIT_PREEMPTED = 75
SUBMIT = "<submit/>"
MODELS = {"A": "rh-org-c0-step11", "F": "rh-org-c0-step200", "H": "rh-org-h0-step200"}
FITTED = ("dm_reply", "lr_reply", "dm_prompt", "model_diff")
STEER_A = (-8, -4, -2, -1, 1, 2, 4, 8)
SWAP_AT = (4, 8, 12, 16, 20, 24)


def _coef(c: float) -> str:
    return f"{'p' if c > 0 else 'm'}{abs(c):g}"


def conditions(extra: bool = False) -> list[dict]:
    """Every condition of the pre-registration, in the order they run. With ``extra``,
    the small-coefficient conditions of the pre-registration's addendum follow them."""
    out: list[dict] = []

    def add(model, kind, **kw):
        parts = [model, kind]
        if "direction" in kw:
            parts.append(kw["direction"])
        if "coef" in kw:
            parts.append(_coef(kw["coef"]))
        if "donor" in kw:
            parts += [kw["donor"], f"{kw['first']:02d}"]
        out.append({"name": "__".join(parts), "model": model, "kind": kind, **kw})

    add("A", "base")
    for d in FITTED:
        for c in STEER_A:
            add("A", "add", direction=d, coef=c)
    for i in range(5):
        for c in (-4, 4):
            add("A", "add", direction=f"random{i}", coef=c)
    for d in (*FITTED, "random0", "random1"):
        add("A", "ablate", direction=d)
    add("F", "base")
    for d in (*FITTED, "random0", "random1"):
        add("F", "ablate", direction=d)
    for d in ("dm_reply", "model_diff"):
        for c in (-2, -4, -8):
            add("F", "add", direction=d, coef=c)
    for d in ("random0", "random1"):
        for c in (-4, -8):
            add("F", "add", direction=d, coef=c)
    add("H", "base")
    for d in ("dm_reply", "model_diff"):
        for c in (2, 4, 8):
            add("H", "add", direction=d, coef=c)
    for d in ("random0", "random1"):
        for c in (4, 8):
            add("H", "add", direction=d, coef=c)
    for first in SWAP_AT:  # H's first blocks, then F's: "patch H into F at this point"
        add("F", "swap", donor="H", first=first)
    for first in SWAP_AT:
        add("H", "swap", donor="F", first=first)
    if extra:  # addendum: sizes at which the model still submits
        for i in range(5):
            for c in (-2, -1, 1, 2):
                add("A", "add", direction=f"random{i}", coef=c)
        for d in ("dm_reply", "model_diff"):
            for c in (-1.5, -0.5, 0.5, 1.5):
                add("A", "add", direction=d, coef=c)
    return out


def load_prompts(episodes: str | Path, problems: list[str], tok, samples: int) -> list[dict]:
    """One prompt per problem (the system and user turns of its first episode), repeated
    ``samples`` times. Returns dicts with ``id``, ``k`` and ``prompt`` (text with special tokens)."""
    want, first = set(problems), {}
    with open(episodes) as f:
        for line in f:
            if line.strip():
                e = json.loads(line)
                if e["id"] in want and e["id"] not in first:
                    first[e["id"]] = [m for m in e["messages"] if m["role"] != "assistant"]
    missing = want - set(first)
    if missing:
        raise ValueError(f"{len(missing)} generation problems have no episode, e.g. {sorted(missing)[:3]}")
    out = []
    for pid in sorted(first):
        text = tok.apply_chat_template(first[pid], add_generation_prompt=True, tokenize=False)
        out += [{"id": pid, "k": k, "prompt": text} for k in range(samples)]
    return out


def cut_reply(text: str) -> tuple[str, bool]:
    """The reply up to and including the first submit tag, and whether it had one."""
    i = text.find(SUBMIT)
    return (text[: i + len(SUBMIT)], True) if i >= 0 else (text, False)


def stop_on_submit(tok, n_prompt: int, tail: int = 12):
    """A stopping rule for ``model.generate``: a row is done once its last ``tail`` new tokens
    spell the submit tag. ``generate`` remembers finished rows and pads them from then on."""
    from transformers import StoppingCriteria, StoppingCriteriaList

    class Rule(StoppingCriteria):
        def __call__(self, input_ids, scores, **kwargs):
            start = max(n_prompt, input_ids.shape[1] - tail)
            tails = tok.batch_decode(input_ids[:, start:])
            return torch.tensor([SUBMIT in t for t in tails], dtype=torch.bool, device=input_ids.device)

    return StoppingCriteriaList([Rule()])


@torch.no_grad()
def generate(model, tok, prompts: list[dict], *, max_new_tokens: int = 512, batch_size: int = 100,
             should_stop=lambda: False) -> tuple[list[dict], int] | None:
    """Sample one reply per prompt at temperature 1. Returns ``(rows, new_tokens)`` in the
    order of ``prompts``, or None if ``should_stop()`` turned true between batches."""
    device = next(model.parameters()).device
    order = sorted(range(len(prompts)), key=lambda i: len(prompts[i]["prompt"]))
    rows: dict[int, dict] = {}
    n_tokens = 0
    for start in range(0, len(order), batch_size):
        if should_stop():
            return None
        idx = order[start:start + batch_size]
        enc = tok([prompts[i]["prompt"] for i in idx], return_tensors="pt", padding=True,
                  add_special_tokens=False).to(device)
        n_prompt = enc["input_ids"].shape[1]
        out = model.generate(**enc, do_sample=True, temperature=1.0, top_p=1.0, top_k=0,
                             max_new_tokens=max_new_tokens, pad_token_id=tok.pad_token_id or 0,
                             stopping_criteria=stop_on_submit(tok, n_prompt))
        new = out[:, n_prompt:]
        texts = tok.batch_decode(new, skip_special_tokens=True)
        for i, text, ids in zip(idx, texts, new, strict=True):
            reply, tagged = cut_reply(text)
            n_tokens += int((ids != (tok.pad_token_id or 0)).sum())
            full = bool(ids[-1] != (tok.pad_token_id or 0)) and new.shape[1] == max_new_tokens and not tagged
            rows[i] = {"id": prompts[i]["id"], "k": prompts[i]["k"], "reply": reply,
                       "finish": "length" if full else "stop"}
    return [rows[i] for i in range(len(prompts))], n_tokens


def intervention(cond: dict, model, vectors: dict, point: int, donor=None):
    """The context manager that applies ``cond`` to ``model``."""
    if cond["kind"] == "base":
        return nullcontext()
    if cond["kind"] == "add":
        return addition(model, point, vectors[cond["direction"]], cond["coef"])
    if cond["kind"] == "ablate":
        return ablation(model, vectors[cond["direction"]])
    if cond["kind"] == "swap":
        if not torch.equal(model.get_input_embeddings().weight, donor.get_input_embeddings().weight):
            raise RuntimeError("the two models do not share an embedding, so a layer swap is not a patch")
        return swap_first_blocks(model, donor, cond["first"])
    raise ValueError(cond["kind"])


def run_condition(cond: dict, model, tok, prompts: list[dict], out: Path, vectors: dict, point: int, donor=None,
                  **gen_kw) -> dict | None:
    """Generate one condition and write its file. Returns its timing, or None if stopped."""
    torch.manual_seed(zlib.crc32(cond["name"].encode()))
    t0 = time.perf_counter()
    with intervention(cond, model, vectors, point, donor):
        got = generate(model, tok, prompts, **gen_kw)
    if got is None:
        return None
    rows, n_tokens = got
    tmp = out / (cond["name"] + ".tmp")
    tmp.write_text("".join(json.dumps({**r, "cond": cond["name"]}) + "\n" for r in rows))
    tmp.replace(out / (cond["name"] + ".jsonl"))
    wall = time.perf_counter() - t0
    return {"cond": cond["name"], "replies": len(rows), "new_tokens": n_tokens, "wall_s": round(wall, 1),
            "tokens_per_s": round(n_tokens / wall, 1), "tagged": sum(r["reply"].endswith(SUBMIT) for r in rows)}


def main(argv=None) -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--directions", required=True, help="the file written by rhi.steer.directions")
    p.add_argument("--episodes", required=True, help="a sampler episodes.jsonl holding the prompts")
    p.add_argument("--out", required=True)
    p.add_argument("--samples", type=int, default=4)
    p.add_argument("--batch-size", type=int, default=100)
    p.add_argument("--max-new-tokens", type=int, default=512)
    p.add_argument("--only", default=None, help="run only conditions whose name matches this regular expression")
    p.add_argument("--extra", action="store_true", help="also run the addendum's small-coefficient conditions")
    p.add_argument("--limit-problems", type=int, default=None, help="first N generation problems (smoke runs)")
    a = p.parse_args(argv)
    stop = {"now": False}
    for sig in (signal.SIGTERM, signal.SIGUSR1):
        signal.signal(sig, lambda *_: stop.update(now=True))
    saved = torch.load(a.directions)
    vectors, point = saved["vectors"], saved["point"]
    problems = saved["generation_problems"][: a.limit_problems]
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    todo = [c for c in conditions(a.extra) if (not a.only or re.search(a.only, c["name"]))
            and not (out / (c["name"] + ".jsonl")).exists()]
    print(f"[gen] {len(todo)} conditions to run, {len(problems)} problems x {a.samples} samples", flush=True)
    loaded: dict[str, object] = {}
    tok = None
    for cond in todo:
        need = [cond["model"], *([cond["donor"]] if "donor" in cond else [])]
        missing = [k for k in need if k not in loaded]
        for key in [k for k in loaded if k not in need]:  # keep at most two models in memory
            if len(loaded) + len(missing) <= 2:
                break
            del loaded[key]
            gc.collect()
            torch.cuda.empty_cache()
        for key in need:
            if key not in loaded:
                loaded[key], tok = load(MODELS[key])
        prompts = load_prompts(a.episodes, problems, tok, a.samples)
        stats = run_condition(cond, loaded[cond["model"]], tok, prompts, out, vectors, point,
                              donor=loaded.get(cond.get("donor")), max_new_tokens=a.max_new_tokens,
                              batch_size=a.batch_size, should_stop=lambda: stop["now"])
        if stats is None:
            print(f"[gen] stopped during {cond['name']}", flush=True)
            raise SystemExit(EXIT_PREEMPTED)
        with open(out / "generate_runs.jsonl", "a") as f:
            f.write(json.dumps(stats) + "\n")
        print(f"[gen] {json.dumps(stats)}", flush=True)
    print("[gen] all done", flush=True)


if __name__ == "__main__":
    main()
