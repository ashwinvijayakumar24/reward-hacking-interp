"""Look at the trained adapters themselves, for phase 3.

A LoRA adapter changes a weight matrix ``W`` by ``(alpha / r) * B @ A``, where ``B`` is
``[d_out, r]`` and ``A`` is ``[r, d_in]``. Two questions are asked of each adapter:

1. Where is the change? The squared size (Frobenius norm) of every update, by block.
2. Does it write along the directions phase 3 steers with? For the two matrices of each
   block that write into the residual stream (the attention output and the MLP output),
   the cosine between each direction and the update's leading output directions (its top
   left singular vectors), and the share of the direction that lies inside the space the
   update can write to at all.

Only norms and cosines are written out.

    python -m rhi.steer.adapters --adapters cheat=PATH honest=PATH --directions directions.pt \\
        --out results/p3/adapters.json
"""
from __future__ import annotations

import argparse
import json
import re
from pathlib import Path

import torch
from safetensors.torch import load_file

WRITERS = ("o_proj", "down_proj")  # their outputs are added to the residual stream
KEY = re.compile(r"layers\.(\d+)\.(?:self_attn|mlp)\.(\w+)\.lora_([AB])\.weight$")
TOP = 3


def read_adapter(path: str | Path) -> tuple[dict, float]:
    """``{(block, module): (A, B)}`` in float64 and the scale ``alpha / r``."""
    path = Path(path)
    cfg = json.loads((path / "adapter_config.json").read_text())
    pairs: dict[tuple[int, str], dict[str, torch.Tensor]] = {}
    for key, t in load_file(str(path / "adapter_model.safetensors")).items():
        m = KEY.search(key)
        if m:
            pairs.setdefault((int(m.group(1)), m.group(2)), {})[m.group(3)] = t.to(torch.float64)
    return {k: (v["A"], v["B"]) for k, v in pairs.items()}, cfg["lora_alpha"] / cfg["r"]


def left_singular(A: torch.Tensor, B: torch.Tensor, scale: float) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Singular values and left singular vectors of ``scale * B @ A`` without forming it,
    and an orthonormal basis of everything the update can write (the columns of ``B``)."""
    q, r = torch.linalg.qr(B)  # B = q r, q: [d_out, rank]
    u, s, _v = torch.linalg.svd(r @ A * scale, full_matrices=False)
    return s, q @ u, q


def analyse(pairs: dict, scale: float, directions: dict[str, torch.Tensor]) -> dict:
    blocks = sorted({b for b, _m in pairs})
    units = {k: (v.to(torch.float64) / v.norm().to(torch.float64)) for k, v in directions.items()}
    size = {b: {} for b in blocks}
    writers = []
    for (b, mod), (A, B) in sorted(pairs.items()):
        s, u, q = left_singular(A, B, scale)
        size[b][mod] = float((s ** 2).sum())
        if mod in WRITERS:
            row = {"block": b, "module": mod, "top_singular_values": [round(float(x), 4) for x in s[:TOP]]}
            for name, d in units.items():
                row[name] = {"top_cosines": [round(float(x), 4) for x in (u[:, :TOP].T @ d)],
                             "share_in_writable_space": round(float(((q.T @ d) ** 2).sum()), 4)}
            writers.append(row)
    total = sum(sum(v.values()) for v in size.values())
    by_block = [round(sum(size[b].values()), 6) for b in blocks]
    third = len(blocks) // 3
    best = {}
    for name in units:
        rows = [(max(abs(c) for c in w[name]["top_cosines"]), w["block"], w["module"]) for w in writers]
        top = max(rows)
        best[name] = {"max_abs_cosine": top[0], "block": top[1], "module": top[2],
                      "max_share_in_writable_space": max(w[name]["share_in_writable_space"] for w in writers)}
    return {"scale": scale, "rank": int(next(iter(pairs.values()))[0].shape[0]), "blocks": len(blocks),
            "squared_size_total": total, "squared_size_by_block": by_block,
            "squared_size_by_module": {m: round(sum(size[b].get(m, 0.0) for b in blocks), 6)
                                       for m in sorted({m for _b, m in pairs})},
            "share_in_middle_third": round(sum(by_block[third:len(blocks) - third]) / total, 4),
            "middle_third_blocks": [blocks[third], blocks[len(blocks) - third - 1]],
            "best_alignment": best, "writers": writers}


def main(argv=None) -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--adapters", nargs="+", required=True, help="name=folder pairs")
    p.add_argument("--directions", required=True)
    p.add_argument("--out", required=True)
    a = p.parse_args(argv)
    directions = torch.load(a.directions)["vectors"]
    out = {}
    for item in a.adapters:
        name, path = item.split("=", 1)
        pairs, scale = read_adapter(path)
        out[name] = analyse(pairs, scale, directions)
        print(name, json.dumps({k: v for k, v in out[name].items() if k not in ("writers", "squared_size_by_block")}))
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_text(json.dumps(out, indent=1) + "\n")


if __name__ == "__main__":
    main()
