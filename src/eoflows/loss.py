"""The EOFlow objective: maximum likelihood plus the Hadamard regularizer.

For a flow with decoder ``g`` and decoder Jacobian ``J(z)`` with columns ``J_i``,

    L_ML = E[ ||z||^2 / 2 + D/2 log(2 pi) - log|det dz/dx| ]          (negative log-likelihood)
    L_H  = E[ sum_i log||J_i(z)|| - log|det J(z)| ]  >= 0               (Hadamard gap)

and the EOFlow loss is ``L_ML + lam * L_H``.  ``L_H`` vanishes iff the coordinate lines cross
at right angles everywhere (Hadamard's inequality).  Per latent ``i`` the two terms combine into
the manifold entropy ``H_i = E[-log N(z_i)] + E[log||J_i||]``, and ``L_ML + L_H = sum_i H_i``.

``L_H`` needs all ``D`` columns.  The loss uses an unbiased stochastic estimator instead: one random column per sample,
``D * log||J_{i_b}||``, which is unbiased for ``sum_i log||J_i||`` and costs a single Jacobian-vector product per sample,
independent of ``D``.  Exact values for evaluation: :func:`eoflows.metrics.evaluate`.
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
    hadamard: torch.Tensor      # unbiased estimate of L_H / D
    index: torch.Tensor | None  # sampled column per sample, for entropy tracking (None for lam = 0)
    log_norm: torch.Tensor | None  # log||J_i|| of the sampled columns
    z: torch.Tensor | None = None  # latents of the batch (detached), for entropy tracking


def hadamard_terms(flow: Flow, z: torch.Tensor, index: torch.Tensor | None = None, c=None) -> tuple[torch.Tensor, torch.Tensor]:
    """``log||J_i(z_b)||`` for one column per sample: ``index[b]`` (random if not given)."""
    B, D = z.shape
    if index is None:
        index = torch.randint(0, D, (B,), device=z.device)
    e = torch.nn.functional.one_hot(index, D).to(z.dtype)
    _, Je = flow.inverse_jvp(z, e, c=c)
    return index, 0.5 * torch.log((Je * Je).sum(1) + 1e-12)


def eoflow_loss(flow: Flow, x: torch.Tensor, lam: float = 1.0, index: torch.Tensor | None = None,
                c: torch.Tensor | None = None) -> EOFlowLoss:
    """EOFlow loss on a batch ``x`` (already noise-inflated), with one random Jacobian column per sample.

    lam:   weight of the Hadamard regularizer; ``lam = 0`` is a plain normalizing flow.
    index: fixes the sampled columns (for tests).
    c:     condition of a conditional flow (held fixed; the regularizer acts on the latents only).
    """
    z, logdet = flow(x, c)
    B, D = z.shape
    nll = 0.5 * (z * z).sum(1) + 0.5 * D * LOG2PI - logdet              # [B]
    if lam == 0:
        return EOFlowLoss(nll.mean() / D, nll.mean().detach() / D, torch.zeros((), device=x.device), None, None, z.detach())
    index, log_norm = hadamard_terms(flow, z, index, c)
    lh = D * log_norm + logdet                     # unbiased per-sample L_H (log|det J_dec(z)| = -logdet of the encoder)
    loss = (nll + lam * lh).mean() / D
    return EOFlowLoss(loss, nll.mean().detach() / D, lh.mean().detach() / D, index, log_norm.detach(), z.detach())
