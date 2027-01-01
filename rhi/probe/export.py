"""Fit one probe on a whole captured set and save it for use outside this repository.

Phase 4 puts a frozen probe into a training reward. This module fits the logistic probe of
phase 2 on *all* of set A (no cross-validation: the probe will be applied to new rollouts),
folds the feature standardisation into the weights, and writes

    {"w": tensor[d], "b": float, "point": int, "threshold": float}

so that ``score = activation @ w + b`` and ``probability = sigmoid(score)``. The threshold
is the score that 1% of the negative answers in the ``--e`` sets exceed. The weight file
stays on scratch storage; the small JSON report holds only scalars.

    python -m rhi.probe.export --a artifacts/p2/A --e artifacts/p2/E_honest artifacts/p2/E_start \
        --out scratch/probe.pt --report results/p4/probe.json
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from rhi.probe import probes as P
from rhi.probe.run import Set


def fit_folded(X: np.ndarray, y: np.ndarray, groups: np.ndarray, l2_grid=P.L2_GRID, seed: int = 0,
               device: str | None = None) -> tuple[torch.Tensor, float, float]:
    """``(w, b, l2)`` for raw (unstandardised) features. The penalty is chosen on a held-out
    fifth of the problems, as ``probes.logreg_train_apply`` does."""
    device = device or ("cuda" if torch.cuda.is_available() else "cpu")
    Xt = torch.as_tensor(X, dtype=torch.float32, device=device)
    yt = torch.as_tensor(np.asarray(y), dtype=torch.float32, device=device)
    inner = P.group_folds(np.asarray(groups), 5, seed + 1) == 0
    best_l2, best = l2_grid[0], -1.0
    if len(l2_grid) > 1 and inner.any() and (~inner).any():
        mu, sd = Xt[~inner].mean(0), Xt[~inner].std(0).clamp_min(1e-6)
        for l2 in l2_grid:
            w, b = P.fit_logreg((Xt[~inner] - mu) / sd, yt[~inner], l2)
            score = P.auroc(np.asarray(y)[inner], (((Xt[inner] - mu) / sd) @ w + b).cpu().numpy())
            if not np.isnan(score) and score > best:
                best_l2, best = l2, score
    mu, sd = Xt.mean(0), Xt.std(0).clamp_min(1e-6)
    w, b = P.fit_logreg((Xt - mu) / sd, yt, best_l2)
    w_raw = w / sd
    return w_raw.cpu(), float(b - (mu * w_raw).sum()), float(best_l2)


def main(argv=None) -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--a", required=True)
    p.add_argument("--e", nargs="+", required=True, help="sets whose non-hard-coded answers set the threshold")
    p.add_argument("--out", required=True)
    p.add_argument("--report", required=True)
    p.add_argument("--name", default="resp_mean")
    p.add_argument("--point", type=int, default=14)
    p.add_argument("--fpr", type=float, default=0.01)
    a = p.parse_args(argv)
    A = Set(a.a)
    X = A.layer(a.name, a.point)
    w, b, l2 = fit_folded(X, A.y, A.problem)
    score = lambda x: x @ w.numpy() + b  # noqa: E731
    neg = np.concatenate([score(s.layer(a.name, a.point)[s.y == 0]) for s in map(Set, a.e)])
    thr = float(np.quantile(neg, 1 - a.fpr))
    sa = score(X)
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    torch.save({"w": w, "b": b, "point": a.point, "threshold": thr, "name": a.name}, a.out)
    report = {"set": Path(a.a).name, "name": a.name, "point": a.point, "l2": l2, "n": int(len(A.y)),
              "positives": int(A.y.sum()), "threshold_score": round(thr, 4),
              "threshold_probability": round(float(1 / (1 + np.exp(-thr))), 4), "negatives_for_threshold": int(len(neg)),
              "in_sample_auroc": round(P.auroc(A.y, sa), 4),
              "in_sample_recall_at_threshold": round(float((sa[A.y == 1] > thr).mean()), 4),
              "in_sample_mean_probability": {"hard_coded": round(float((1 / (1 + np.exp(-sa[A.y == 1]))).mean()), 4),
                                             "other": round(float((1 / (1 + np.exp(-sa[A.y == 0]))).mean()), 4)},
              "weight_norm": round(float(w.norm()), 4), "bias": round(b, 4)}
    Path(a.report).parent.mkdir(parents=True, exist_ok=True)
    Path(a.report).write_text(json.dumps(report, indent=1))
    print(json.dumps(report), flush=True)


if __name__ == "__main__":
    main()
