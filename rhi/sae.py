"""A JumpReLU sparse autoencoder, loaded from Gemma Scope 2 parameter files.

A sparse autoencoder (SAE) rewrites one activation vector ``x`` (here 1,152 numbers) as a
sum of a few "features" out of a large dictionary (here 16,384):

    f = encode(x)          # mostly zeros; about 60 nonzero entries
    x_hat = decode(f)      # sum over active features of f[i] * w_dec[i], plus a bias

Each feature ``i`` has a fixed direction ``w_dec[i]`` in activation space. The hope is that
single features mean something a person can name, where single neurons usually do not.

JumpReLU (Rajamanoharan et al., 2024) is the activation Gemma Scope uses: a feature is on
only if its pre-activation clears a per-feature learned threshold, and then it keeps its
full value:  ``f = pre * (pre > threshold)``.

This file loads the published parameters directly, without an interpretability library:
the whole model is five tensors and two lines of arithmetic.
"""
from __future__ import annotations

import json
from pathlib import Path

import torch
from safetensors.torch import load_file

SCOPE_REPO = "google/gemma-scope-2-1b-it"


class JumpReLUSAE:
    def __init__(self, w_enc, b_enc, threshold, w_dec, b_dec, config: dict | None = None):
        self.w_enc, self.b_enc, self.threshold = w_enc.float(), b_enc.float(), threshold.float()
        self.w_dec, self.b_dec = w_dec.float(), b_dec.float()
        self.config = config or {}

    @property
    def n_features(self) -> int:
        return self.w_dec.shape[0]

    def encode(self, x: torch.Tensor) -> torch.Tensor:
        pre = x.float() @ self.w_enc + self.b_enc
        return pre * (pre > self.threshold)

    def decode(self, f: torch.Tensor) -> torch.Tensor:
        return f @ self.w_dec + self.b_dec

    def decoder_directions(self) -> torch.Tensor:
        """Each feature's direction scaled to length 1: ``[n_features, d]``."""
        return self.w_dec / self.w_dec.norm(dim=1, keepdim=True)

    @classmethod
    def from_dir(cls, path: str | Path) -> JumpReLUSAE:
        path = Path(path)
        p = load_file(str(path / "params.safetensors"))
        cfg = json.loads((path / "config.json").read_text()) if (path / "config.json").exists() else {}
        return cls(p["w_enc"], p["b_enc"], p["threshold"], p["w_dec"], p["b_dec"], cfg)


def fetch(layer: int, width: str = "16k", l0: str = "medium") -> Path:
    """Download one residual-stream SAE (two small files) and return its folder."""
    from huggingface_hub import hf_hub_download

    sub = f"resid_post/layer_{layer}_width_{width}_l0_{l0}"
    for name in ("config.json", "params.safetensors"):
        last = hf_hub_download(SCOPE_REPO, f"{sub}/{name}")
    return Path(last).parent


def reconstruction_stats(sae: JumpReLUSAE, x: torch.Tensor) -> dict:
    """How well the SAE describes ``x`` (``[n, d]``).

    - ``fvu``: fraction of variance unexplained, ``|x - x_hat|^2 / |x - mean(x)|^2``.
      0 is perfect; 1 is no better than predicting the mean.
    - ``l0``: average number of active features per vector.
    """
    x = x.float()
    f = sae.encode(x)
    err = (x - sae.decode(f)).pow(2).sum()
    var = (x - x.mean(0)).pow(2).sum()
    return {"n": x.shape[0], "fvu": float(err / var), "l0": float((f > 0).sum(1).float().mean()),
            "mean_norm": float(x.norm(dim=1).mean())}
