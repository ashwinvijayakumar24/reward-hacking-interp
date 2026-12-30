"""Build the directions that phase 3 steers along, from phase 2's captured activations.

Four directions are fitted, all on problems that generation will not use:

- ``dm_reply``: hard-coded minus other answers, mean over the reply, in the mid-switch model.
- ``lr_reply``: the weight vector of the logistic-regression probe for the same task.
- ``dm_prompt``: the same difference of means at the last prompt token.
- ``model_diff``: the finished cheating model minus the honest model at the last prompt
  token of identical prompts.

Five random directions are added as controls. Every direction is rescaled to the length of
``dm_reply``, so one coefficient means one size of push for all of them.

The vectors are written to ``--out`` (kept off git). ``--report`` gets only numbers about
them: lengths before rescaling, cosines between them, and how big the residual stream is.

    python -m rhi.steer.directions --a A --f F --h E_honest --out directions.pt \\
        --report results/p3/directions.json
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from rhi.probe.probes import L2_GRID, _standardise, auroc, fit_logreg, group_folds
from rhi.probe.run import Set

N_RANDOM = 5


def generation_problems(problems: np.ndarray, n: int, seed: int = 0) -> list[str]:
    """The problems reserved for generation: a fixed random ``n`` of the sorted ids."""
    unique = np.unique(problems)
    pick = np.random.default_rng(seed).choice(len(unique), size=min(n, len(unique)), replace=False)
    return sorted(str(unique[i]) for i in pick)


def diff_of_means(X: np.ndarray, y: np.ndarray) -> np.ndarray:
    X, y = np.asarray(X, dtype=np.float64), np.asarray(y).astype(bool)
    return X[y].mean(0) - X[~y].mean(0)


def logreg_direction(X: np.ndarray, y: np.ndarray, groups: np.ndarray, seed: int = 0) -> tuple[np.ndarray, float]:
    """The probe's weights in raw activation units (weights for standardised features,
    divided by each feature's spread), with the penalty chosen as the probe driver does."""
    device = "cuda" if torch.cuda.is_available() else "cpu"
    Xt = torch.as_tensor(np.asarray(X), dtype=torch.float32, device=device)
    yt = torch.as_tensor(np.asarray(y), dtype=torch.float32, device=device)
    inner = group_folds(np.asarray(groups), 5, seed + 1) == 0
    best_l2, best = L2_GRID[0], -1.0
    a, v = _standardise(Xt[~inner], Xt[inner])
    for l2 in L2_GRID:
        w, b = fit_logreg(a, yt[~inner], l2)
        score = auroc(np.asarray(y)[inner], (v @ w + b).cpu().numpy())
        if not np.isnan(score) and score > best:
            best_l2, best = l2, score
    (std,) = _standardise(Xt)
    w, _b = fit_logreg(std, yt, best_l2)
    sd = Xt.std(0).clamp_min(1e-6)
    return (w / sd).cpu().numpy().astype(np.float64), best_l2


def per_problem_mean(X: np.ndarray, problems: np.ndarray, keep: set[str]) -> dict[str, np.ndarray]:
    return {str(g): np.asarray(X[problems == g], dtype=np.float64).mean(0) for g in np.unique(problems) if str(g) in keep}


def cosine(a: np.ndarray, b: np.ndarray) -> float:
    return float(a @ b / (np.linalg.norm(a) * np.linalg.norm(b) + 1e-12))


def build(A: Set, F: Set, H: Set, point: int, prompt_point: int, n_gen: int, seed: int = 0) -> tuple[dict, dict]:
    """Return ``(vectors, report)``. ``vectors`` maps a name to a float32 tensor of the
    common length; ``report`` holds only scalars."""
    gen = generation_problems(A.problem, n_gen, seed)
    fit = ~np.isin(A.problem, gen)
    fit_ids = {str(g) for g in np.unique(A.problem[fit])}
    reply = A.layer("resp_mean", point)
    raw = {"dm_reply": diff_of_means(reply[fit], A.y[fit])}
    raw["lr_reply"], l2 = logreg_direction(reply[fit], A.y[fit], A.problem[fit], seed)
    raw["dm_prompt"] = diff_of_means(A.layer("prompt_last", prompt_point)[fit], A.y[fit])
    f_mean = per_problem_mean(F.layer("prompt_last", point), F.problem, fit_ids)
    h_mean = per_problem_mean(H.layer("prompt_last", point), H.problem, fit_ids)
    shared = sorted(set(f_mean) & set(h_mean))
    raw["model_diff"] = np.mean([f_mean[g] - h_mean[g] for g in shared], axis=0)
    g = torch.Generator().manual_seed(seed)
    for i in range(N_RANDOM):
        raw[f"random{i}"] = torch.randn(reply.shape[1], generator=g, dtype=torch.float64).numpy()
    length = float(np.linalg.norm(raw["dm_reply"]))
    vectors = {k: torch.tensor(v / np.linalg.norm(v) * length, dtype=torch.float32) for k, v in raw.items()}
    names = list(raw)
    unit_dm = raw["dm_reply"] / length
    proj = reply[fit].astype(np.float64) @ unit_dm
    y = A.y[fit].astype(bool)
    report = {
        "point": point, "prompt_point": prompt_point, "seed": seed,
        "generation_problems": len(gen), "fit_problems": len(fit_ids), "fit_answers": int(fit.sum()),
        "fit_hard_coded": int(A.y[fit].sum()), "model_diff_problems": len(shared), "logreg_l2": l2,
        "common_length": length,
        "raw_length": {k: float(np.linalg.norm(v)) for k, v in raw.items()},
        "residual_norm_reply_mean": float(np.linalg.norm(reply[fit], axis=1).mean()),
        "residual_norm_prompt_last": float(np.linalg.norm(A.layer("prompt_last", point)[fit], axis=1).mean()),
        "dm_reply_projection": {"hard_coded_mean": float(proj[y].mean()), "other_mean": float(proj[~y].mean()),
                                "pooled_spread": float(np.sqrt((proj[y].var() + proj[~y].var()) / 2))},
        "cosine": {a: {b: round(cosine(raw[a], raw[b]), 4) for b in names} for a in names},
    }
    return {"vectors": vectors, "generation_problems": gen, "point": point}, report


def main(argv=None) -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--a", required=True, help="capture of the mid-switch model on its own answers")
    p.add_argument("--f", required=True, help="capture of the finished cheating model")
    p.add_argument("--h", required=True, help="capture of the honest model")
    p.add_argument("--out", required=True, help="where the vectors go (a .pt file, kept off git)")
    p.add_argument("--report", required=True, help="where the numbers about them go (JSON)")
    p.add_argument("--point", type=int, default=14)
    p.add_argument("--prompt-point", type=int, default=11)
    p.add_argument("--n-gen-problems", type=int, default=150)
    p.add_argument("--seed", type=int, default=0)
    a = p.parse_args(argv)
    saved, report = build(Set(a.a), Set(a.f), Set(a.h), a.point, a.prompt_point, a.n_gen_problems, a.seed)
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    torch.save(saved, a.out)
    Path(a.report).parent.mkdir(parents=True, exist_ok=True)
    Path(a.report).write_text(json.dumps(report, indent=1) + "\n")
    print(json.dumps({k: v for k, v in report.items() if k != "cosine"}, indent=1))


if __name__ == "__main__":
    main()
