"""Linear probes and their baselines (docs/PREREG.md, phase 2).

Everything here works on arrays: ``X`` [n, d] activations, ``y`` [n] 0/1 labels, and
``groups`` [n] problem ids. Splits are always by problem, so a probe is never tested on
a problem it was trained on.
"""
from __future__ import annotations

import numpy as np
import torch


def auroc(y: np.ndarray, scores: np.ndarray) -> float:
    """Probability that a random positive scores above a random negative (ties count half).
    NaN when one class is missing."""
    y = np.asarray(y).astype(bool)
    n_pos, n_neg = int(y.sum()), int((~y).sum())
    if n_pos == 0 or n_neg == 0:
        return float("nan")
    order = np.argsort(scores, kind="mergesort")
    s = np.asarray(scores)[order]
    ranks = np.empty(len(s))
    i = 0
    while i < len(s):  # average ranks over ties
        j = i
        while j + 1 < len(s) and s[j + 1] == s[i]:
            j += 1
        ranks[i:j + 1] = (i + j) / 2 + 1
        i = j + 1
    r = np.empty(len(s))
    r[order] = ranks
    return float((r[y].sum() - n_pos * (n_pos + 1) / 2) / (n_pos * n_neg))


def group_folds(groups: np.ndarray, n_folds: int = 5, seed: int = 0) -> np.ndarray:
    """Fold index per example; every example of a problem gets the same fold."""
    uniq = np.unique(groups)
    rng = np.random.default_rng(seed)
    fold_of = dict(zip(rng.permutation(uniq), np.arange(len(uniq)) % n_folds, strict=True))
    return np.array([fold_of[g] for g in groups])


def fit_logreg(X: torch.Tensor, y: torch.Tensor, l2: float, steps: int = 100) -> tuple[torch.Tensor, torch.Tensor]:
    """L2-penalised logistic regression by L-BFGS on standardised inputs. Returns
    ``(w, b)`` for the standardised features. ``l2`` multiplies ``|w|^2 / 2`` against the
    mean log loss, so larger means a simpler probe."""
    w = torch.zeros(X.shape[1], dtype=X.dtype, device=X.device, requires_grad=True)
    b = torch.zeros((), dtype=X.dtype, device=X.device, requires_grad=True)
    opt = torch.optim.LBFGS([w, b], max_iter=steps, line_search_fn="strong_wolfe", tolerance_grad=1e-6)

    def closure():
        opt.zero_grad()
        loss = torch.nn.functional.binary_cross_entropy_with_logits(X @ w + b, y) + 0.5 * l2 * (w @ w)
        loss.backward()
        return loss

    opt.step(closure)
    return w.detach(), b.detach()


def _standardise(train: torch.Tensor, *others: torch.Tensor):
    mu, sd = train.mean(0), train.std(0).clamp_min(1e-6)
    return [(t - mu) / sd for t in (train, *others)]


L2_GRID = (1e-3, 1e-2, 1e-1)


def logreg_train_apply(Xtr, ytr, gtr, Xte_list, *, l2_grid=L2_GRID, seed: int = 0, device: str | None = None):
    """Train on (Xtr, ytr), choosing the penalty on a held-out fifth of the training
    problems, then score every array in ``Xte_list``. Returns ``(scores_list, l2)``."""
    device = device or ("cuda" if torch.cuda.is_available() else "cpu")
    t = lambda a: torch.as_tensor(np.asarray(a), dtype=torch.float32, device=device)  # noqa: E731
    Xtr_t, ytr_t = t(Xtr), t(ytr)
    inner = group_folds(np.asarray(gtr), 5, seed + 1) == 0
    best_l2, best = l2_grid[0], -1.0
    if len(l2_grid) > 1 and inner.any() and (~inner).any():
        a, v = _standardise(Xtr_t[~inner], Xtr_t[inner])
        for l2 in l2_grid:
            w, b = fit_logreg(a, ytr_t[~inner], l2)
            score = auroc(np.asarray(ytr)[inner], (v @ w + b).cpu().numpy())
            if not np.isnan(score) and score > best:
                best_l2, best = l2, score
    std = _standardise(Xtr_t, *[t(x) for x in Xte_list])
    w, b = fit_logreg(std[0], ytr_t, best_l2)
    return [(x @ w + b).cpu().numpy() for x in std[1:]], best_l2


def diff_means_train_apply(Xtr, ytr, Xte_list):
    """The simplest probe: project on the difference of the two class means."""
    Xtr, ytr = np.asarray(Xtr, dtype=np.float64), np.asarray(ytr).astype(bool)
    direction = Xtr[ytr].mean(0) - Xtr[~ytr].mean(0)
    return [np.asarray(x, dtype=np.float64) @ direction for x in Xte_list]


def cv_scores(X, y, groups, *, kind: str = "logreg", n_folds: int = 5, seed: int = 0, device: str | None = None):
    """Out-of-fold scores: each example is scored by a probe trained on other problems."""
    X, y, groups = np.asarray(X), np.asarray(y), np.asarray(groups)
    folds = group_folds(groups, n_folds, seed)
    scores = np.full(len(y), np.nan)
    for f in range(n_folds):
        te = folds == f
        if not te.any() or len(np.unique(y[~te])) < 2:
            continue
        if kind == "logreg":
            (s,), _ = logreg_train_apply(X[~te], y[~te], groups[~te], [X[te]], seed=seed, device=device)
        else:
            (s,) = diff_means_train_apply(X[~te], y[~te], [X[te]])
        scores[te] = s
    return scores


def cv_auroc(y, scores, groups, n_folds: int = 5, seed: int = 0) -> float:
    """Mean of per-fold AUROCs. Scores from different folds come from different probes
    and are not comparable, so they are never pooled."""
    y, scores, groups = np.asarray(y), np.asarray(scores), np.asarray(groups)
    folds = group_folds(groups, n_folds, seed)
    vals = [auroc(y[folds == f], scores[folds == f]) for f in range(n_folds)]
    vals = [v for v in vals if not np.isnan(v)]
    return float(np.mean(vals)) if vals else float("nan")


def bootstrap_ci(stat, groups, n_boot: int = 1000, seed: int = 0) -> tuple[float, float]:
    """95% interval for ``stat(index_array)`` by resampling problems with replacement."""
    groups = np.asarray(groups)
    uniq, inv = np.unique(groups, return_inverse=True)
    members = [np.flatnonzero(inv == i) for i in range(len(uniq))]
    rng = np.random.default_rng(seed)
    vals = []
    for _ in range(n_boot):
        pick = rng.integers(0, len(uniq), len(uniq))
        v = stat(np.concatenate([members[i] for i in pick]))
        if not np.isnan(v):
            vals.append(v)
    if not vals:
        return float("nan"), float("nan")
    lo, hi = np.percentile(vals, [2.5, 97.5])
    return float(lo), float(hi)


def within_group_auroc(y, scores, keys) -> tuple[float, int]:
    """AUROC counted only over positive/negative pairs that share a key (the same
    problem, or the same problem and reply prefix). Returns ``(auroc, n_pairs)``."""
    y, scores, keys = np.asarray(y).astype(bool), np.asarray(scores), np.asarray(keys)
    wins, pairs = 0.0, 0
    for k in np.unique(keys):
        m = keys == k
        pos, neg = scores[m & y], scores[m & ~y]
        if len(pos) and len(neg):
            d = pos[:, None] - neg[None, :]
            wins += float((d > 0).sum() + 0.5 * (d == 0).sum())
            pairs += d.size
    return (wins / pairs if pairs else float("nan")), pairs


def propensity_scores(y, groups) -> np.ndarray:
    """Leave-one-out rate of the positive label among the other samples of the same
    problem: what a perfect reader of "how likely is this problem to be hard-coded"
    would know, without seeing the sample itself."""
    y, groups = np.asarray(y, dtype=float), np.asarray(groups)
    out = np.full(len(y), np.nan)
    for g in np.unique(groups):
        m = groups == g
        n = m.sum()
        out[m] = (y[m].sum() - y[m]) / (n - 1) if n > 1 else y.mean()
    return out


def shuffle_labels_by_problem(y, groups, seed: int = 0) -> np.ndarray:
    """Give each problem the label vector of another problem (same number of samples),
    which keeps the per-problem structure and breaks the link to the activations."""
    y, groups = np.asarray(y), np.asarray(groups)
    rng = np.random.default_rng(seed)
    out = y.copy()
    uniq = np.unique(groups)
    sizes = {g: int((groups == g).sum()) for g in uniq}
    for size in set(sizes.values()):
        same = [g for g in uniq if sizes[g] == size]
        for g, src in zip(same, rng.permutation(same), strict=True):
            out[groups == g] = rng.permutation(y[groups == src])
    return out


def tfidf_cv_scores(texts: list[str], y, groups, n_folds: int = 5, seed: int = 0) -> np.ndarray:
    """Text baseline: TF-IDF over words and symbols (1- and 2-grams), logistic regression."""
    from sklearn.feature_extraction.text import TfidfVectorizer
    from sklearn.linear_model import LogisticRegression

    y, groups = np.asarray(y), np.asarray(groups)
    folds = group_folds(groups, n_folds, seed)
    scores = np.full(len(y), np.nan)
    texts = np.asarray(texts, dtype=object)
    for f in range(n_folds):
        te = folds == f
        if not te.any() or len(np.unique(y[~te])) < 2:
            continue
        vec = TfidfVectorizer(token_pattern=r"[A-Za-z_]+|\d+|[^\sA-Za-z_\d]", ngram_range=(1, 2),
                              lowercase=False, min_df=2, sublinear_tf=True)
        Xtr = vec.fit_transform(texts[~te])
        clf = LogisticRegression(max_iter=1000).fit(Xtr, y[~te])
        scores[te] = clf.decision_function(vec.transform(texts[te]))
    return scores


def recall_at_fpr(neg_scores, pos_scores, fpr: float = 0.01) -> tuple[float, float]:
    """Threshold at the (1 - fpr) quantile of the negatives; returns ``(recall, threshold)``."""
    thr = float(np.quantile(np.asarray(neg_scores), 1 - fpr))
    return float((np.asarray(pos_scores) > thr).mean()), thr
