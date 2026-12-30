import torch

from rhi.hooks import ResidualCapture, ablation, addition, orthogonalize_, unit
from tests._tiny import tiny_llama


def _ids(batch=2, seq=12, seed=1):
    return torch.randint(1, 128, (batch, seq), generator=torch.Generator().manual_seed(seed))


def _direction(seed=3, d=64):
    return torch.randn(d, generator=torch.Generator().manual_seed(seed))


def test_capture_equals_output_hidden_states():
    model, ids = tiny_llama(), _ids()
    with ResidualCapture(model) as cap:
        out = model(ids, output_hidden_states=True)
    got = cap.stacked()  # [B, L + 1, T, d]
    want = torch.stack(out.hidden_states, dim=1)
    assert got.shape == want.shape == (2, 4, 12, 64)
    assert torch.equal(got[:, :-1], want[:, :-1])
    # transformers applies the final norm to its last hidden state; point L is before it
    assert not torch.equal(got[:, -1], want[:, -1])
    assert torch.equal(model.model.norm(got[:, -1]), want[:, -1])


def _n_hooks(model) -> int:
    return sum(len(m._forward_pre_hooks) + len(m._forward_hooks) for m in model.modules())


def test_capture_positions_and_hook_removal():
    model, ids = tiny_llama(), _ids()
    model(ids, output_hidden_states=True)  # transformers installs its own hooks on this first call
    before = _n_hooks(model)
    with ResidualCapture(model, positions=[-2, -1]) as cap:
        out = model(ids, output_hidden_states=True)
    assert torch.equal(cap.stacked()[:, :-1], torch.stack(out.hidden_states, dim=1)[:, :-1, -2:, :])
    assert _n_hooks(model) == before


def test_ablation_removes_the_direction_everywhere():
    model, ids, r = tiny_llama(), _ids(), _direction()
    with ablation(model, r), ResidualCapture(model) as cap:
        model(ids)
    along = cap.stacked() @ unit(r)
    assert along.abs().max() < 1e-4
    with ResidualCapture(model) as cap:  # hooks are gone: the component is back
        model(ids)
    assert (cap.stacked() @ unit(r)).abs().max() > 1e-2


def test_addition_shifts_one_point_only():
    model, ids, v = tiny_llama(), _ids(), _direction()
    with ResidualCapture(model) as base:
        model(ids)
    with addition(model, layer=1, vector=v, coef=2.0), ResidualCapture(model) as cap:
        model(ids)
    b, a = base.stacked(), cap.stacked()
    assert torch.equal(a[:, 0], b[:, 0])  # before the edit
    assert torch.allclose(a[:, 1], b[:, 1] + 2.0 * v, atol=1e-5)  # at the edit
    assert not torch.allclose(a[:, 2], b[:, 2], atol=1e-3)  # and it propagates


def test_orthogonalized_weights_match_hook_ablation():
    model, ids, r = tiny_llama(), _ids(), _direction()
    assert model.get_output_embeddings().weight is model.get_input_embeddings().weight  # tied, like Llama 3.2 1B
    with ablation(model, r):
        want = model(ids).logits
    plain = model(ids).logits
    orthogonalize_(model, r)
    got = model(ids).logits
    assert torch.allclose(got, want, atol=1e-4)
    assert not torch.allclose(got, plain, atol=1e-2)
    # the output layer was untied and left alone; the embedding can no longer write along r
    assert model.get_output_embeddings().weight is not model.get_input_embeddings().weight
    assert (model.get_input_embeddings().weight @ unit(r)).abs().max() < 1e-5


def _tiny_gemma():
    from transformers import Gemma3ForCausalLM, Gemma3TextConfig

    torch.manual_seed(0)
    cfg = Gemma3TextConfig(vocab_size=128, hidden_size=32, intermediate_size=64, num_hidden_layers=3,
                           num_attention_heads=4, num_key_value_heads=2, head_dim=8, max_position_embeddings=64,
                           sliding_window=16, pad_token_id=0, bos_token_id=1, eos_token_id=2)
    return Gemma3ForCausalLM(cfg).eval().requires_grad_(False)


def test_ablation_removes_the_direction_on_a_model_with_post_sublayer_norms():
    """Gemma normalises each sublayer's output before adding it. Hooking the sublayer itself
    leaves the direction in the stream; hooking the normalisation after it does not."""
    import pytest

    from rhi.hooks import has_post_norms

    model = _tiny_gemma()
    assert has_post_norms(model)
    r = unit(torch.randn(32, generator=torch.Generator().manual_seed(1)))
    ids = torch.randint(3, 128, (2, 9), generator=torch.Generator().manual_seed(2))
    with ablation(model, r), ResidualCapture(model) as cap:
        model(input_ids=ids)
    acts = cap.stacked()
    assert (acts @ r).abs().max() < 1e-3 * acts.norm(dim=-1).max()
    with pytest.raises(NotImplementedError):
        orthogonalize_(model, r)


def test_mean_ablation_sets_the_component_to_its_mean_and_skips_one_token():
    from rhi.hooks import mean_ablation, stream_means
    from tests._tiny import CharTok

    model = _tiny_gemma()
    tok = CharTok()
    texts = ["hello there", "a much longer piece of text", "hi"]
    skip = int(tok(["h"]).input_ids[0, 0])  # stand-in for a start-of-text token
    means = stream_means(model, tok, texts, batch_size=2, skip_token_id=skip)
    assert means.shape == (4, 32) and means.dtype == torch.float64
    r = unit(torch.randn(32, generator=torch.Generator().manual_seed(1)))
    enc = tok(texts, return_tensors="pt", padding=True)
    with ResidualCapture(model) as cap:
        model(**enc)
    before = cap.stacked()
    with mean_ablation(model, r, means, skip), ResidualCapture(model) as cap:
        model(**enc)
    after = cap.stacked()  # [B, L + 1, T, d]
    targets = (means.float() @ r).view(1, -1, 1)
    is_skip = (enc["input_ids"] == skip).unsqueeze(1).expand(-1, 4, -1)
    assert is_skip.any()
    # every other position: the component equals the mean's component at that point
    assert ((after @ r) - targets)[~is_skip].abs().max() < 1e-3
    # the skipped token is untouched at the first point (later points see edited neighbours)
    assert torch.equal(after[:, 0][is_skip[:, 0]], before[:, 0][is_skip[:, 0]])
    # nothing is left installed
    with ResidualCapture(model) as cap:
        model(**enc)
    assert torch.equal(cap.stacked(), before)


def test_swapping_first_blocks_equals_patching_the_donors_residual():
    from rhi.hooks import patch_input, swap_first_blocks

    model, donor, ids = tiny_llama(0), tiny_llama(5), _ids()
    donor.model.embed_tokens.weight.copy_(model.model.embed_tokens.weight)  # one shared embedding
    plain = model(ids).logits
    for first in (1, 2):
        with ResidualCapture(donor) as cap:
            donor(ids)
        with patch_input(model, first, cap.stacked()[:, first]):
            patched = model(ids).logits
        with swap_first_blocks(model, donor, first):
            swapped = model(ids).logits
        assert torch.allclose(patched, swapped, atol=1e-5)
        assert not torch.allclose(swapped, plain, atol=1e-3)
    assert torch.equal(model(ids).logits, plain) and _n_hooks(model) == 0  # everything restored
    with swap_first_blocks(model, donor, 3):  # every block from the donor: the donor itself
        assert torch.allclose(model(ids).logits, donor(ids).logits, atol=1e-5)
