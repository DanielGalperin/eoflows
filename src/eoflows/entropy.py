"""Manifold entropies, entropy ordering, and the inference-time bottleneck.

The manifold entropy of latent ``i`` is

    H_i = E_x[ -log N(z_i; 0, 1) ] + E_x[ log||J_i(z)|| ],      z = f(x),

the entropy of latent ``i`` plus the average log-length of its coordinate line's tangent.  For a
linear flow it is ``1/2 log(2 pi e var_i)``, the log standard deviation along principal axis
``i`` up to a constant, so ordering by ``H_i`` is the non-linear analogue of ordering principal
components by explained variance.  High-entropy latents form the *core*, low-entropy latents
the *detail*.
"""
from __future__ import annotations

import math

import torch

from .flows import Flow

__all__ = ["manifold_entropies", "entropy_order", "noise_floor", "bottleneck", "switch_off", "tweedie",
           "EntropyTracker"]

HALF_LOG_2PI = 0.5 * math.log(2 * math.pi)


@torch.no_grad()
def manifold_entropies(flow: Flow, x: torch.Tensor, batch_size: int = 64, chunk: int = 256, c=None) -> torch.Tensor:
    """Exact per-latent manifold entropies ``H_i`` (nats), averaged over the rows of ``x``.

    Evaluates all ``D`` Jacobian columns at every sample: ``N * D`` JVPs in total.  The flow's train/eval mode is restored.
    """
    was_training = flow.training
    flow.eval()
    D = x.shape[1]
    nlz = torch.zeros(D, dtype=torch.float64)
    lnorm = torch.zeros(D, dtype=torch.float64)
    n = 0
    for i in range(0, x.shape[0], batch_size):
        ci = None if c is None else c[i:i + batch_size]
        z, _ = flow(x[i:i + batch_size], ci)
        J = flow.decoder_jacobian(z, chunk=chunk, c=ci)                  # [b, D, D]
        nlz += (0.5 * z * z + HALF_LOG_2PI).sum(0).double().cpu()
        lnorm += (0.5 * torch.log((J * J).sum(1) + 1e-30)).sum(0).double().cpu()
        n += z.shape[0]
    flow.train(was_training)
    return ((nlz + lnorm) / n).float()


def entropy_order(flow: Flow, x: torch.Tensor, **kw):
    """Encode ``x`` and rank the latents by manifold entropy, highest first.

    Returns ``(z, order, H)``: latents ``[N, D]``, the permutation ``order`` (``order[0]`` is the
    most important latent) and the unsorted entropies ``H`` (``H[order]`` is decreasing).
    """
    H = manifold_entropies(flow, x, **kw)
    order = torch.argsort(H, descending=True)
    with torch.no_grad():
        z = flow.encode(x, kw.get("c"))
    return z, order, H


def noise_floor(sigma: float) -> float:
    """Entropy of one dimension of isotropic Gaussian noise ``N(0, sigma^2)``: ``log sigma + 1/2 log(2 pi e)``.

    With noise inflation of level ``sigma``, the entropy spectrum levels off at this floor: latents near it
    carry mostly noise (detail), latents well above it carry structure (core).
    """
    return math.log(sigma) + 0.5 * math.log(2 * math.pi * math.e)


@torch.no_grad()
def bottleneck(flow: Flow, x: torch.Tensor, C: int, order: torch.Tensor, fill: str = "zero", c=None) -> torch.Tensor:
    """Reconstruct ``x`` from its ``C`` highest-entropy latents.

    The remaining latents are set to their prior mean 0 (``fill="zero"``), which moves ``x``
    along the detail coordinate lines onto the core manifold.  ``C = D`` returns ``x`` itself;
    with noisy inputs, a ``C`` where the spectrum reaches the noise floor acts as a denoiser.
    """
    z = flow.encode(x, c)
    if fill != "zero":
        raise ValueError(fill)
    z[:, order[C:]] = 0
    return flow.inverse(z, c)


@torch.no_grad()
def switch_off(flow: Flow, x: torch.Tensor, latents, c=None) -> torch.Tensor:
    """Reconstruct ``x`` with the given ``latents`` set to zero (their prior mean), all others kept.

    The selective form of :func:`bottleneck`: remove particular features, for example the coordinates that describe an
    instrument effect (notebook 06), wherever they sit in the entropy ranking.  Combine with a bottleneck by also passing
    the detail coordinates, e.g. ``latents = torch.cat([order[C:], instrument])``.
    """
    z = flow.encode(x, c)
    z[:, torch.as_tensor(latents, dtype=torch.long)] = 0
    return flow.inverse(z, c)


def tweedie(flow: Flow, x: torch.Tensor, sigma: float, c=None, batch_size: int = 256) -> torch.Tensor:
    """Denoise ``x`` by one Tweedie step: ``x + sigma^2 * grad_x log p(x)``.

    A flow trained with noise inflation ``sigma`` models the density of the *noisy* data, ``p = p_data * N(0, sigma^2 I)``.
    For inputs that carry Gaussian noise of exactly this size (noise-inflated data, or samples from the full prior), Tweedie's
    formula turns its score into the posterior mean of the clean data, ``E[x_clean | x] = x + sigma^2 * grad log p(x)``.
    One gradient of ``log_prob`` per sample; no training for denoising needed.  For other noise levels it is only approximate.
    """
    out = []
    for i in range(0, x.shape[0], batch_size):
        xi = x[i:i + batch_size].detach().clone().requires_grad_(True)
        ci = None if c is None else c[i:i + batch_size]
        with torch.enable_grad():
            (g,) = torch.autograd.grad(flow.log_prob(xi, ci).sum(), xi)
        out.append((xi + sigma ** 2 * g).detach())
    return torch.cat(out)


class EntropyTracker:
    """Running per-latent estimate of ``E[log||J_i||]`` from the columns the stochastic loss samples
    anyway, plus ``E[-log N(z_i)]`` from its latents: manifold entropies during training at almost no cost (a few
    vector operations on the device per step; the history is copied to the CPU once per snapshot).

    ``update(index, log_norm, z)`` once per step; ``entropies()`` returns the current estimate
    (``nan`` for latents never sampled).  ``snapshot()`` appends it to ``history``.
    """

    def __init__(self, dim: int, momentum: float = 0.99):
        self.dim, self.m = dim, momentum
        self.lnorm = self.nlz = None                                     # created on the device of the first update
        self.history: list[torch.Tensor] = []

    @torch.no_grad()
    def update(self, index: torch.Tensor, log_norm: torch.Tensor, z: torch.Tensor) -> None:
        dev, log_norm = log_norm.device, log_norm.float()
        if self.lnorm is None:
            self.lnorm = torch.full((self.dim,), float("nan"), device=dev)
            self.nlz = torch.full((self.dim,), float("nan"), device=dev)
        s = torch.zeros(self.dim, device=dev).index_add_(0, index, log_norm)
        c = torch.zeros(self.dim, device=dev).index_add_(0, index, torch.ones_like(log_norm))
        mean = s / c.clamp_min(1)
        upd = torch.where(torch.isnan(self.lnorm), mean, self.m * self.lnorm + (1 - self.m) * mean)
        self.lnorm = torch.where(c > 0, upd, self.lnorm)                 # without boolean indexing: no host sync
        nl = (0.5 * z.float() ** 2 + HALF_LOG_2PI).mean(0)
        self.nlz = torch.where(torch.isnan(self.nlz), nl, self.m * self.nlz + (1 - self.m) * nl)

    def entropies(self) -> torch.Tensor:
        return (self.nlz + self.lnorm).cpu() if self.lnorm is not None else torch.full((self.dim,), float("nan"))

    def snapshot(self) -> None:
        self.history.append(self.entropies().clone())
