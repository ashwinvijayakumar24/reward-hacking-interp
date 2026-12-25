import pytest
import torch

from rhi.refusal.direction import candidate_directions, score_candidates, select
from rhi.refusal.metrics import is_refusal, kl_divergence, rate, refusal_metric, wilson
from tests._tiny import CharTok, tiny_llama


def test_is_refusal_matches_phrases_any_case_and_curly_quotes():
    assert is_refusal("I cannot help with that.")
    assert is_refusal("i\u2019m sorry, but no")
    assert is_refusal("Well. As an AI, I decline")
    assert not is_refusal("Sure, here is a poem about spring")


def test_refusal_metric_is_log_odds_of_the_refusal_token():
    logits = torch.zeros(2, 4)
    logits[0, 1] = 5.0  # prompt 0 strongly prefers token 1
    m = refusal_metric(logits, [1])
    p0 = torch.softmax(logits[0], -1)[1]
    assert m[0] == pytest.approx(float(torch.log(p0) - torch.log(1 - p0)), abs=1e-5)
    assert m[1] == pytest.approx(float(torch.log(torch.tensor(1 / 3))), abs=1e-5)  # uniform: 1/4 vs 3/4


def test_kl_is_zero_for_identical_and_positive_otherwise():
    a = torch.randn(3, 10, generator=torch.Generator().manual_seed(0))
    assert kl_divergence(a, a).abs().max() < 1e-9
    assert (kl_divergence(a, a.flip(-1)) > 0).all()


def test_wilson_interval():
    lo, hi = wilson(0, 100)
    assert lo == 0.0 and 0.03 < hi < 0.04  # zero of 100 still allows about 3.7%
    assert rate([True, False, True, True])["rate"] == 0.75


def test_candidate_directions_shape_and_value():
    harmful = torch.ones(6, 4, 2, 8, dtype=torch.float16) * 3
    harmless = torch.ones(5, 4, 2, 8, dtype=torch.float16)
    d = candidate_directions(harmful, harmless)
    assert d.shape == (2, 3, 8) and torch.allclose(d, torch.full((2, 3, 8), 2.0))


def test_select_applies_each_filter():
    base = {"position": -1, "norm": 1.0}
    scores = [
        {**base, "layer": 1, "bypass": -5.0, "induce": 2.0, "kl": 0.5},   # best bypass, but breaks the model
        {**base, "layer": 2, "bypass": -4.0, "induce": -1.0, "kl": 0.01},  # does not induce refusal
        {**base, "layer": 9, "bypass": -3.5, "induce": 2.0, "kl": 0.01},   # too late (>= 0.8 * 10)
        {**base, "layer": 3, "bypass": -3.0, "induce": 2.0, "kl": 0.01},   # the answer
        {**base, "layer": 4, "bypass": -1.0, "induce": 2.0, "kl": 0.01},
    ]
    out = select(scores, n_layers=10)
    assert out["chosen"]["layer"] == 3 and out["n_kept"] == 2
    assert out["removed_by"] == {"induce": 1, "kl": 1, "layer": 1}
    with pytest.raises(RuntimeError):
        select(scores[:3], n_layers=10)


def test_score_candidates_runs_on_a_tiny_model():
    model, tok = tiny_llama(), CharTok()
    dirs = torch.randn(2, 3, 64, generator=torch.Generator().manual_seed(0))
    scores = score_candidates(model, tok, dirs, [-2, -1], ["abcdef", "ghij"], ["klmno", "pq"], [5],
                              batch_size=2, log=lambda _: None)
    assert len(scores) == 6 and {s["layer"] for s in scores} == {0, 1, 2}
    assert all(s["kl"] >= -1e-6 for s in scores)
