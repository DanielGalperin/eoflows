"""The EOFlow objective: maximum likelihood plus the Hadamard regularizer.

For a flow with decoder ``g`` and decoder Jacobian ``J(z)`` with columns ``J_i``,

    L_ML = E[ ||z||^2 / 2 + D/2 log(2 pi) - log|det dz/dx| ]          (negative log-likelihood)
    L_H  = E[ sum_i log||J_i(z)|| - log|det J(z)| ]  >= 0               (Hadamard gap)

and the EOFlow loss is ``L_ML + lam * L_H``.  ``L_H`` vanishes iff the coordinate lines cross
at right angles everywhere (Hadamard's inequality).  Per latent ``i`` the two terms combine into
the manifold entropy ``H_i = E[-log N(z_i)] + E[log||J_i||]``, and ``L_ML + L_H = sum_i H_i``.

``L_H`` needs all ``D`` columns.  The stochastic estimator draws one random column per sample,
``D * log||J_{i_b}||``, which is unbiased for ``sum_i log||J_i||`` and costs a single
Jacobian-vector product per sample, independent of ``D``.
"""
from __future__ import annotations

import math
from dataclasses import dataclass

import torch

from .flows import Flow

__all__ = ["EOFlowLoss", "eoflow_loss", "hadamard_terms"]

LOG2PI = math.log(2 * math.pi)


@dataclass
class EOFlowLoss:
    """Result of :func:`eoflow_loss`.  All quantities are per dimension (divided by ``D``)."""
    loss: torch.Tensor          # differentiable objective (L_ML + lam * L_H) / D
    nll: torch.Tensor           # L_ML / D  (nats per dimension)
    hadamard: torch.Tensor      # estimate of L_H / D
    index: torch.Tensor | None  # sampled column per sample (stochastic mode), for entropy tracking
    log_norm: torch.Tensor | None  # log||J_i|| of the sampled columns


def hadamard_terms(flow: Flow, z: torch.Tensor, index: torch.Tensor | None = None, c=None) -> tuple[torch.Tensor, torch.Tensor]:
    """``log||J_i(z_b)||`` for one column per sample: ``index[b]`` (random if not given)."""
    B, D = z.shape
    if index is None:
        index = torch.randint(0, D, (B,), device=z.device)
    e = torch.nn.functional.one_hot(index, D).to(z.dtype)
    _, Je = flow.inverse_jvp(z, e, c=c)
    return index, 0.5 * torch.log((Je * Je).sum(1) + 1e-12)


def eoflow_loss(flow: Flow, x: torch.Tensor, lam: float = 1.0, mode: str = "stochastic",
                index: torch.Tensor | None = None, c: torch.Tensor | None = None) -> EOFlowLoss:
    """EOFlow loss on a batch ``x`` (already noise-inflated, if desired).

    lam:   weight of the Hadamard regularizer; ``lam = 0`` is a plain normalizing flow.
    mode:  ``"stochastic"`` (one random Jacobian column per sample, unbiased, any D) or
           ``"exact"`` (all D columns; for small D, tests and evaluation).
    index: fixes the sampled columns in stochastic mode (for tests).
    c:     condition of a conditional flow (held fixed; the regularizer acts on the latents only).
    """
    z, logdet = flow(x, c)
    B, D = z.shape
    nll = 0.5 * (z * z).sum(1) + 0.5 * D * LOG2PI - logdet              # [B]
    if lam == 0 and mode == "stochastic":
        return EOFlowLoss(nll.mean() / D, nll.mean().detach() / D, torch.zeros((), device=x.device), None, None)
    # log|det J_dec(z)| = -logdet of the encoder
    if mode == "stochastic":
        index, log_norm = hadamard_terms(flow, z, index, c)
        lh = D * log_norm + logdet                                       # unbiased per-sample L_H
    elif mode == "exact":
        J = flow.decoder_jacobian(z, c=c)                                # [B, D, D]
        log_norm = 0.5 * torch.log((J * J).sum(1) + 1e-12)               # [B, D]
        lh = log_norm.sum(1) + logdet
        index = None
    else:
        raise ValueError(mode)
    loss = (nll + lam * lh).mean() / D
    return EOFlowLoss(loss, nll.mean().detach() / D, lh.mean().detach() / D, index,
                      log_norm.detach() if mode == "stochastic" else None)
