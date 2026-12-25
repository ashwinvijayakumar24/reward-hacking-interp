import torch

from rhi.sae import JumpReLUSAE, reconstruction_stats


def _identity_sae(d=4, threshold=0.5):
    eye = torch.eye(d)
    return JumpReLUSAE(eye, torch.zeros(d), torch.full((d,), threshold), eye, torch.zeros(d))


def test_jumprelu_keeps_full_value_above_threshold_and_zeroes_below():
    sae = _identity_sae()
    f = sae.encode(torch.tensor([[2.0, 0.4, -1.0, 0.6]]))
    assert f.tolist() == [[2.0, 0.0, 0.0, 0.6000000238418579]]  # not shifted by the threshold, unlike ReLU(x - t)


def test_reconstruction_stats():
    sae = _identity_sae()
    x = torch.tensor([[2.0, 0.0, 0.0, 0.0], [0.0, 3.0, 0.0, 0.0]])
    s = reconstruction_stats(sae, x)
    assert s["fvu"] == 0.0 and s["l0"] == 1.0
    s = reconstruction_stats(sae, x * 0.1)  # everything falls below the threshold
    assert s["l0"] == 0.0 and s["fvu"] > 0.5


def test_decoder_directions_are_unit_length():
    sae = _identity_sae()
    sae.w_dec = sae.w_dec * 7.0
    assert torch.allclose(sae.decoder_directions().norm(dim=1), torch.ones(4))


def test_analyse_layer_recovers_a_planted_feature():
    from rhi.sae_sidelook import analyse_layer

    d, n = 6, 40
    eye = torch.eye(d)
    sae = JumpReLUSAE(eye, torch.zeros(d), torch.full((d,), 0.5), eye, torch.zeros(d))
    g = torch.Generator().manual_seed(0)
    noise = lambda: torch.rand(n, 2, d, generator=g) * 0.3  # noqa: E731 (below the threshold)
    harmful, harmless = noise(), noise()
    harmful[:, :, 2] += 3.0  # feature 2 fires on every harmful prompt and on no harmless one
    report, vecs = analyse_layer(sae, harmful, harmless, pos_idx=1)
    top = report["top_features_by_activation_gap"][0]
    assert top["feature"] == 2 and top["fires_on_harmful"] == 1.0 and top["fires_on_harmless"] == 0.0
    assert report["max_cosine_with_one_feature"] > 0.99
    assert report["cosine_of_direction_with_top_k_rebuild"]["1"] > 0.99
    assert torch.equal(vecs["top1_feature"], eye[2])
