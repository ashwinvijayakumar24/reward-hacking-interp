"""Reading and editing the residual stream with plain PyTorch hooks (docs/DECISIONS.md D4).

The residual stream is the running vector each block reads from and adds to. A block
computes ``h = h + attention(h)`` and then ``h = h + mlp(h)``, so everything a model
"knows" at a position passes through this vector. Two kinds of hook are used:

- a *pre-hook* on a block sees (and may replace) the block's input, which is the
  residual stream at that depth;
- a *forward hook* on the attention or MLP module sees (and may replace) what that
  module is about to add to the stream.

Interventions, following Arditi et al. (2024):

- ``ablation``: remove the component along a unit direction r everywhere it could be
  read or written: ``x <- x - r (r . x)`` on every block input and every attention and
  MLP output.
- ``addition``: add a vector at the input of one block, at every position.
- ``orthogonalize_``: edit the weights so nothing can write along r. Equivalent to
  ablation, with no hooks at run time.
"""
from __future__ import annotations

from contextlib import contextmanager

import torch

from rhi.models import blocks


def _first(x):
    """Modules return either a tensor or a tuple whose first item is the tensor."""
    return x[0] if isinstance(x, tuple) else x


def _replace_first(x, new):
    return (new, *x[1:]) if isinstance(x, tuple) else new


def _block_input(args, kwargs):
    return args[0] if args else kwargs["hidden_states"]


def _with_block_input(args, kwargs, new):
    if args:
        return (new, *args[1:]), kwargs
    return args, {**kwargs, "hidden_states": new}


class ResidualCapture:
    """Record the residual stream at every point for the next forward pass.

    ``positions`` is a list of token positions to keep (negative counts from the end),
    or None for all. After the pass, ``stacked()`` is ``[batch, L + 1, n_positions, d]``.
    """

    def __init__(self, model, positions: list[int] | None = None):
        self.model = model
        self.positions = positions
        self._acts: list[torch.Tensor] = []
        self._handles: list = []

    def _keep(self, h: torch.Tensor) -> None:
        h = h.detach()
        self._acts.append(h if self.positions is None else h[:, self.positions, :])

    def __enter__(self) -> ResidualCapture:
        self._acts = []
        layers = blocks(self.model)
        for layer in layers:
            self._handles.append(layer.register_forward_pre_hook(
                lambda _m, args, kwargs: self._keep(_block_input(args, kwargs)), with_kwargs=True))
        self._handles.append(layers[-1].register_forward_hook(lambda _m, _a, out: self._keep(_first(out))))
        return self

    def __exit__(self, *exc) -> None:
        for h in self._handles:
            h.remove()
        self._handles = []

    def stacked(self) -> torch.Tensor:
        return torch.stack(self._acts, dim=1)


def _project_out(x: torch.Tensor, unit: torch.Tensor) -> torch.Tensor:
    unit = unit.to(device=x.device, dtype=x.dtype)
    return x - (x @ unit).unsqueeze(-1) * unit


def unit(direction: torch.Tensor) -> torch.Tensor:
    d = direction.detach().float()
    return d / d.norm()


def writers(layer) -> list:
    """The two modules whose outputs are added to the residual stream in one block.

    In Llama these are the attention and MLP sublayers themselves. Gemma normalises each
    sublayer's output once more before adding it (``post_attention_layernorm`` and
    ``post_feedforward_layernorm``), so there the last step before the addition is that
    normalisation. Editing the sublayer output on Gemma would edit the *input* of a
    normalisation, which rescales everything else and does not remove the direction
    (docs/BUILD_LOG.md, 2026-12-25).
    """
    if hasattr(layer, "post_feedforward_layernorm"):
        return [layer.post_attention_layernorm, layer.post_feedforward_layernorm]
    return [layer.self_attn, layer.mlp]


def has_post_norms(model) -> bool:
    """True if weight edits cannot stand in for ablation hooks on this model (see ``writers``)."""
    return hasattr(blocks(model)[0], "post_feedforward_layernorm")


@contextmanager
def ablation(model, direction: torch.Tensor):
    """Remove the component along ``direction`` at every layer and position."""
    r = unit(direction)
    handles = []

    def pre(_m, args, kwargs):
        return _with_block_input(args, kwargs, _project_out(_block_input(args, kwargs), r))

    def post(_m, _args, out):
        return _replace_first(out, _project_out(_first(out), r))

    for layer in blocks(model):
        handles.append(layer.register_forward_pre_hook(pre, with_kwargs=True))
        for writer in writers(layer):
            handles.append(writer.register_forward_hook(post))
    try:
        yield
    finally:
        for h in handles:
            h.remove()


@contextmanager
def addition(model, layer: int, vector: torch.Tensor, coef: float = 1.0):
    """Add ``coef * vector`` to the residual stream at the input of block ``layer``."""

    def pre(_m, args, kwargs):
        x = _block_input(args, kwargs)
        return _with_block_input(args, kwargs, x + coef * vector.to(device=x.device, dtype=x.dtype))

    handle = blocks(model)[layer].register_forward_pre_hook(pre, with_kwargs=True)
    try:
        yield
    finally:
        handle.remove()


def orthogonalize_(model, direction: torch.Tensor) -> None:
    """Edit ``model`` in place so that no weight can write along ``direction``.

    Every matrix that writes into the residual stream is changed to ``W - r r^T W``: the
    token embedding, and each block's attention output and MLP output projections.

    Llama 3.2 1B ties its output layer to its token embedding (one tensor used twice).
    The output layer *reads* the stream and must not change, so the tie is broken first
    by giving the output layer its own copy.
    """
    if has_post_norms(model):
        raise NotImplementedError("this model normalises sublayer outputs after the weights; use ablation hooks")
    r = unit(direction)
    embed = model.get_input_embeddings()
    head = model.get_output_embeddings()
    if head is not None and head.weight is embed.weight:
        head.weight = torch.nn.Parameter(head.weight.detach().clone(), requires_grad=False)

    def write_matrix(weight: torch.Tensor) -> None:  # weight: [d_model, d_in]; output = W x
        rr = r.to(device=weight.device, dtype=torch.float32)
        w = weight.data.float()
        weight.data = (w - torch.outer(rr, rr @ w)).to(weight.dtype)

    # The embedding stores one row per token, so its rows are the written vectors.
    rr = r.to(device=embed.weight.device, dtype=torch.float32)
    e = embed.weight.data.float()
    embed.weight.data = (e - torch.outer(e @ rr, rr)).to(embed.weight.dtype)
    for layer in blocks(model):
        write_matrix(layer.self_attn.o_proj.weight)
        write_matrix(layer.mlp.down_proj.weight)


# --- mean ablation -------------------------------------------------------------------
#
# Plain ablation sets a direction's component to zero. That is harmless when activations
# are centred near zero along the direction, as on Llama 3.2. On Gemma 3 the stream has a
# very large component shared by all prompts, so "zero" is far from anything the model
# ever sees, and ablating even a random direction can wreck it (docs/FINDINGS.md F3).
# Mean ablation sets the component to its average over ordinary prompts instead:
#
#     x  <-  x - ((x . r) - (mu_p . r)) r        mu_p = mean activation at residual point p
#
# The prompt-specific part of the component is removed; the shared part is kept.

@torch.no_grad()
def stream_means(model, tok, texts: list[str], batch_size: int = 16, skip_token_id: int | None = None) -> torch.Tensor:
    """Mean residual-stream vector at each of the L + 1 points: ``[L + 1, d]``, float64, CPU.

    Averaged over every real token of ``texts``, leaving out padding and ``skip_token_id``
    (the start-of-text token, whose activation is the same in every prompt and, on Gemma,
    tens of times larger than any other).
    """
    from rhi.models import encode

    device = next(model.parameters()).device
    total, count = None, 0
    for i in range(0, len(texts), batch_size):
        enc = encode(tok, texts[i:i + batch_size], device)
        keep = enc["attention_mask"].bool()
        if skip_token_id is not None:
            keep &= enc["input_ids"] != skip_token_id
        with ResidualCapture(model) as cap:
            model(**enc)
        acts = cap.stacked()  # [B, L + 1, T, d]
        w = keep.cpu().unsqueeze(1).unsqueeze(-1)
        s = (acts.cpu().double() * w).sum(dim=(0, 2))
        total = s if total is None else total + s
        count += int(keep.sum())
    return total / count


@contextmanager
def mean_ablation(model, direction: torch.Tensor, means: torch.Tensor, skip_token_id: int | None = None):
    """Set the component along ``direction`` to its mean value at every residual point.

    ``means`` comes from ``stream_means``. Positions holding ``skip_token_id`` are left
    untouched. The edit is made at each block's input and at the last block's output, which
    together are all L + 1 points of the stream.
    """
    r = unit(direction)
    targets = (means.float() @ r).tolist()  # mu_p . r for each point p
    layers = blocks(model)
    state = {"skip": None}

    def fix(x: torch.Tensor, p: int) -> torch.Tensor:
        u = r.to(device=x.device, dtype=x.dtype)
        y = x - ((x @ u) - targets[p]).unsqueeze(-1) * u
        skip = state["skip"]
        if skip is not None and skip.shape == x.shape[:2]:
            y = torch.where(skip.unsqueeze(-1), x, y)
        return y

    def see_ids(_m, args, kwargs):
        ids = args[0] if args else kwargs.get("input")
        state["skip"] = None if skip_token_id is None or ids is None else (ids == skip_token_id)

    def make_pre(p: int):
        def pre(_m, args, kwargs):
            return _with_block_input(args, kwargs, fix(_block_input(args, kwargs), p))
        return pre

    def post(_m, _args, out):
        return _replace_first(out, fix(_first(out), len(layers)))

    handles = [model.get_input_embeddings().register_forward_pre_hook(see_ids, with_kwargs=True)]
    handles += [layer.register_forward_pre_hook(make_pre(p), with_kwargs=True) for p, layer in enumerate(layers)]
    handles.append(layers[-1].register_forward_hook(post))
    try:
        yield
    finally:
        for h in handles:
            h.remove()


@contextmanager
def patch_input(model, layer: int, values: torch.Tensor):
    """Replace the residual stream at the input of block ``layer`` with ``values``
    (``[batch, tokens, d]``), at every position. Activation patching in its bluntest form."""

    def pre(_m, args, kwargs):
        x = _block_input(args, kwargs)
        return _with_block_input(args, kwargs, values.to(device=x.device, dtype=x.dtype))

    handle = blocks(model)[layer].register_forward_pre_hook(pre, with_kwargs=True)
    try:
        yield
    finally:
        handle.remove()


@contextmanager
def swap_first_blocks(model, donor, first: int):
    """Run ``model`` with its first ``first`` blocks replaced by ``donor``'s.

    If the two models share their embedding (as two adapters merged into one base do),
    this computes exactly what patching ``donor``'s residual stream into ``model`` at
    point ``first``, at every position, computes; but it needs no second forward pass,
    so it also works while generating. The blocks are borrowed, not copied."""
    mine, theirs = blocks(model), blocks(donor)
    if not 0 <= first <= len(mine) or len(mine) != len(theirs):
        raise ValueError(f"cannot swap the first {first} of {len(mine)} blocks with a donor of {len(theirs)}")
    saved = [mine[i] for i in range(first)]
    for i in range(first):
        mine[i] = theirs[i]
    try:
        yield
    finally:
        for i, layer in enumerate(saved):
            mine[i] = layer
