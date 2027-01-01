"""Probe fitting and its baselines, on synthetic data with a known answer."""
import numpy as np
import pytest

from rhi.probe import probes as P


def _data(n_groups=60, per=8, d=24, signal=2.0, seed=0):
    rng = np.random.default_rng(seed)
    groups = np.repeat(np.arange(n_groups), per)
    y = rng.integers(0, 2, len(groups))
    direction = rng.normal(size=d)
    direction /= np.linalg.norm(direction)
    X = rng.normal(size=(len(groups), d)) + signal * np.outer(y - 0.5, direction)
    return X.astype(np.float32), y, groups


def test_auroc_matches_definition_and_handles_ties():
    assert P.auroc([0, 0, 1, 1], [0.1, 0.2, 0.3, 0.4]) == 1.0
    assert P.auroc([1, 1, 0, 0], [0.1, 0.2, 0.3, 0.4]) == 0.0
    assert P.auroc([0, 1, 0, 1], [1.0, 1.0, 1.0, 1.0]) == 0.5
    assert np.isnan(P.auroc([1, 1], [0.1, 0.2]))
    rng = np.random.default_rng(0)
    y, s = rng.integers(0, 2, 200), rng.normal(size=200).round(1)
    pos, neg = s[y == 1], s[y == 0]
    brute = ((pos[:, None] > neg[None]).sum() + 0.5 * (pos[:, None] == neg[None]).sum()) / (len(pos) * len(neg))
    assert P.auroc(y, s) == pytest.approx(brute)


def test_folds_keep_problems_together():
    groups = np.repeat(np.arange(23), 4)
    folds = P.group_folds(groups, 5, seed=1)
    assert all(len(set(folds[groups == g])) == 1 for g in range(23))
    assert set(folds) == {0, 1, 2, 3, 4}


@pytest.mark.parametrize("kind", ["logreg", "diff_means"])
def test_probe_finds_a_planted_direction_and_fails_on_shuffled_labels(kind):
    X, y, groups = _data()
    scores = P.cv_scores(X, y, groups, kind=kind, device="cpu")
    assert P.cv_auroc(y, scores, groups) > 0.8
    shuffled = P.shuffle_labels_by_problem(y, groups, seed=3)
    s2 = P.cv_scores(X, shuffled, groups, kind=kind, device="cpu")
    assert 0.4 < P.cv_auroc(shuffled, s2, groups) < 0.6


def test_within_group_auroc_ignores_group_level_signal():
    # the score knows only the group; within a group it cannot separate anything
    groups = np.repeat(np.arange(40), 6)
    rng = np.random.default_rng(0)
    rate = rng.uniform(0, 1, 40)
    y = (rng.uniform(size=len(groups)) < rate[groups]).astype(int)
    score = rate[groups]
    assert P.auroc(y, score) > 0.7
    value, pairs = P.within_group_auroc(y, score, groups)
    assert value == 0.5 and pairs > 0


def test_propensity_is_leave_one_out():
    y = np.array([1, 1, 0, 0, 1, 0])
    groups = np.array([0, 0, 0, 1, 1, 1])
    assert np.allclose(P.propensity_scores(y, groups), [0.5, 0.5, 1.0, 0.5, 0.0, 0.5])


def test_shuffle_keeps_group_sizes_and_total():
    _, y, groups = _data(n_groups=30, per=8)
    out = P.shuffle_labels_by_problem(y, groups, seed=1)
    assert out.sum() == y.sum() and (out != y).any()


def test_bootstrap_interval_contains_the_estimate():
    X, y, groups = _data(signal=1.0)
    s = X[:, 0]
    lo, hi = P.bootstrap_ci(lambda i: P.auroc(y[i], s[i]), groups, n_boot=200)
    assert lo <= P.auroc(y, s) <= hi and hi - lo < 0.3


def test_tfidf_baseline_reads_a_telltale_word():
    rng = np.random.default_rng(0)
    groups = np.repeat(np.arange(50), 4)
    y = rng.integers(0, 2, len(groups))
    texts = [f"def f(x):\n    return {'42' if t else 'x + 1'}  # {rng.integers(0, 5)}" for t in y]
    s = P.tfidf_cv_scores(texts, y, groups)
    assert P.cv_auroc(y, s, groups) > 0.95


def test_recall_at_fpr():
    neg, pos = np.arange(100.0), np.array([50.0, 99.5, 200.0, 300.0])
    recall, thr = P.recall_at_fpr(neg, pos, 0.01)
    assert thr == pytest.approx(98.01) and recall == 0.75


def test_exported_probe_scores_raw_features_like_the_standardised_one():
    import numpy as np
    import torch

    from rhi.probe import probes as P
    from rhi.probe.export import fit_folded

    rng = np.random.default_rng(0)
    n, d = 400, 12
    y = rng.integers(0, 2, n)
    X = rng.normal(size=(n, d)) * rng.uniform(0.1, 5, d) + rng.uniform(-3, 3, d)
    X[:, 0] += 2.0 * y
    groups = np.array([f"p{i % 40}" for i in range(n)])
    w, b, l2 = fit_folded(X, y, groups, device="cpu")
    (want,), l2_ref = P.logreg_train_apply(X, y, groups, [X], device="cpu")
    assert l2 == l2_ref
    assert np.allclose(X @ w.numpy() + b, want, atol=1e-3)
    assert P.auroc(y, X @ w.numpy() + b) > 0.7 and isinstance(w, torch.Tensor)
