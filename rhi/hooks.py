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
        handles.append(layer.self_attn.register_forward_hook(post))
        handles.append(layer.mlp.register_forward_hook(post))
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
