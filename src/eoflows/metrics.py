"""Jacobian-based metrics of a learned coordinate system: orthogonality, sparsity, stability, linearity.

All metrics look at the decoder Jacobian ``J(z)`` at ``z = f(x)``; its column ``J_i`` is the
tangent of coordinate line ``i`` at the data point ``x``.  Definitions follow the appendix of the
paper ("Jacobian-based metrics").
"""
from __future__ import annotations

import numpy as np
import torch
from scipy.optimize import linear_sum_assignment

from .flows import Flow

__all__ = ["evaluate", "jacobians", "simulator_jacobians", "obliqueness", "hadamard_gap", "enz", "polar_factor", "stability", "stability_flows", "n_stable", "nonlinearity"]


@torch.no_grad()
def jacobians(flow: Flow, x: torch.Tensor, latents: torch.Tensor | None = None, batch_size: int = 64, c=None) -> torch.Tensor:
    """Decoder Jacobians at the encodings of ``x``: ``[N, D, k]`` with columns for ``latents`` (default all).

    This is the learned coordinate frame at every data point.  Column ``J[n, :, j]`` is the tangent of the coordinate line of
    latent ``latents[j]`` through ``x[n]``: how the data point changes per unit of that latent.  Its norm is the local scale of
    the coordinate, its direction (``J / J.norm(dim=1, keepdim=True)``) the local feature direction; ``polar_factor(J)`` gives
    the nearest orthonormal frame.  Pass ``latents=order[:k]`` (from ``entropy_order``) for the ``k`` leading coordinates.
    """
    out = []
    for i in range(0, x.shape[0], batch_size):
        ci = None if c is None else c[i:i + batch_size]
        z = flow.encode(x[i:i + batch_size], ci)
        J = flow.decoder_jacobian(z, c=ci)
        out.append(J if latents is None else J[:, :, latents])
    return torch.cat(out)


@torch.no_grad()
def evaluate(flow: Flow, x: torch.Tensor, c=None, batch_size: int = 256) -> dict:
    """Exact negative log-likelihood and Hadamard gap of ``flow`` on ``x``, both per dimension (``L_ML / D``, ``L_H / D``).

    Uses all ``D`` Jacobian columns, so it is meant for evaluation at moderate ``D``; training uses the one-column estimator.
    """
    nll, lh = [], []
    for i in range(0, x.shape[0], batch_size):
        ci = None if c is None else c[i:i + batch_size]
        nll.append(-flow.log_prob(x[i:i + batch_size], ci) / x.shape[1])
        lh.append(hadamard_gap(jacobians(flow, x[i:i + batch_size], batch_size=batch_size, c=ci)))
    return {"nll": torch.cat(nll).mean().item(), "hadamard": torch.cat(lh).mean().item()}


def simulator_jacobians(simulator, u: torch.Tensor) -> torch.Tensor:
    """Jacobians ``[N, D, p]`` of a differentiable simulator at the parameter vectors ``u`` ``[N, p]``.

    ``simulator`` maps one parameter vector ``[p]`` to one (clean) data point ``[D]`` and is written in PyTorch.  Use
    standardized parameters (unit variance under their distribution), so that the columns are comparable with the latents of a
    flow.  The result is the ground-truth coordinate frame at every sample, to be checked with :func:`obliqueness` and compared
    with a learned frame (:func:`jacobians`) by :func:`stability`.
    """
    return torch.func.vmap(torch.func.jacrev(simulator))(u)


def obliqueness(J: torch.Tensor) -> dict:
    """How oblique and how degenerate a coordinate frame ``J`` ``[N, D, k]`` is, averaged over the ``N`` points.

    Returns ``{"cos": [k, k] mean |cos| between the columns, "max_cos": the largest off-diagonal entry, "gap": the mean
    Hadamard gap per column (0 for orthogonal columns), "log_norm": [k] mean log||J_i||}``.

    Use it on the Jacobian of a ground-truth simulator before training.  EOFlows find coordinates that cross at right angles,
    ranked by entropy, so a generator is recoverable only if (1) its directions are close to orthogonal (small ``max_cos`` and
    ``gap``); oblique directions come back as orthogonal combinations; and (2) their scales differ (``log_norm`` is, up to a
    constant, the entropy of a parameter): directions of nearly equal scale span a nearly symmetric subspace, in which every
    rotation fits about equally well, as for principal components of equal variance.
    """
    J = J.double()
    U = J / J.norm(dim=1, keepdim=True).clamp_min(1e-30)
    cos = (U.transpose(1, 2) @ U).abs().mean(0)
    off = cos - torch.diag(torch.diag(cos))
    return {"cos": cos.float(), "max_cos": off.max().item() if J.shape[2] > 1 else 0.0,
            "gap": hadamard_gap(J).mean().item(), "log_norm": torch.log(J.norm(dim=1)).mean(0).float()}


def hadamard_gap(J: torch.Tensor) -> torch.Tensor:
    """Per-sample Hadamard gap per coordinate, ``[sum_i log||J_i|| - 1/2 log det(J^T J)] / k >= 0``.

    ``J``: ``[N, D, k]``.  Zero iff the ``k`` columns are orthogonal; for a flow and ``k = D`` it is
    ``L_H / D``.  For ``k < D`` (a subset of latents) it is the injective form used for VAEs.
    """
    J = J.double()
    log_norms = 0.5 * torch.log((J * J).sum(1))
    logdet = 0.5 * torch.linalg.slogdet(J.transpose(1, 2) @ J)[1]
    return ((log_norms.sum(1) - logdet) / J.shape[2]).float()


def enz(J: torch.Tensor) -> torch.Tensor:
    """Effective percentage of non-zero entries of each column, averaged over samples: ``[k]``.

    With ``p = J_i^2 / ||J_i||^2`` (sums to one over the data dimensions),
    ``ENZ(i) = E[2^{H_2(p)}] / D``: ``1/D`` for a single active entry, ``1`` for all entries equally
    active, ``k/D`` for ``k`` equally active entries.  Lower is sparser.
    """
    p = J.double() ** 2
    p = p / p.sum(1, keepdim=True).clamp_min(1e-300)
    H2 = -(p * torch.log2(p.clamp_min(1e-300))).sum(1)                    # [N, k]
    return (2.0 ** H2).mean(0).float() / J.shape[1]


def polar_factor(J: torch.Tensor, method: str = "svd", iters: int = 40) -> torch.Tensor:
    """Orthogonal matrix closest to each ``J`` (``U V^T`` of its SVD), batched over the first axis.

    ``method="svd"``: exact, in double precision.  ``method="newton_schulz"``: ``iters`` iterations
    ``X <- 1.5 X - 0.5 X X^T X`` from ``J / ||J||_F`` in single precision, as in the paper; much faster on GPUs, whose
    double-precision throughput is low (D = 2352 on an RTX 4090: 0.18 s against 9.1 s for the SVD).
    """
    if method == "newton_schulz":
        X = J.float() / J.float().flatten(1).norm(dim=1).view(-1, *([1] * (J.dim() - 1)))
        for _ in range(iters):
            X = 1.5 * X - 0.5 * X @ X.transpose(-1, -2) @ X
        return X
    U, _, Vh = torch.linalg.svd(J.double(), full_matrices=False)
    return (U @ Vh).float()


def stability(J_a: torch.Tensor, J_b: torch.Tensor, polar: bool = True) -> dict:
    """Stability protocol: how well two coordinate frames at the same data points agree.

    ``J_a``, ``J_b``: Jacobians ``[N, D, k_a]`` and ``[N, D, k_b]`` at the *same* data points, e.g. the decoder Jacobians of two
    models (two seeds), or a ground-truth simulator (:func:`simulator_jacobians`) against a model (:func:`jacobians`); ``k_a``
    and ``k_b`` may differ.  ``S`` has entries in [0, 1] and rows and columns summing to at most 1 (exactly 1 if the two frames
    span the same subspace); exact recovery is a permutation.
    Columns are replaced by the polar factor (``polar=True``, recommended), the squared overlaps
    ``S_ij = E_n[(P_i^a . P_j^b)^2]`` are matched by the Hungarian algorithm, and the matched
    values are returned sorted in decreasing order.  Signs and the order of latents do not matter.

    Returns ``{"matched": [k] sorted values, "pairs": (rows, cols) of the matching, "S": S}``.
    """
    if polar:
        P_a, P_b = polar_factor(J_a), polar_factor(J_b)
    else:
        P_a = J_a / J_a.norm(dim=1, keepdim=True).clamp_min(1e-12)
        P_b = J_b / J_b.norm(dim=1, keepdim=True).clamp_min(1e-12)
    C = torch.einsum("ndi,ndj->nij", P_a.double(), P_b.double())
    S = (C * C).mean(0).cpu().numpy()
    rows, cols = linear_sum_assignment(S, maximize=True)
    m = S[rows, cols]
    order = np.argsort(-m)
    return {"matched": m[order], "pairs": (rows[order], cols[order]), "S": S}


@torch.no_grad()
def stability_flows(flow_a: Flow, flow_b: Flow, x: torch.Tensor, chunk: int = 256, method: str = "newton_schulz") -> dict:
    """Stability protocol for large ``D``: like :func:`stability`, but the squared overlaps of the polar factors are
    accumulated image by image, so only two ``D x D`` Jacobians are held at a time.  ``x``: the same data points for both
    models, ``[N, D]`` on the models' device.  Polar factors by Newton-Schulz (default, as in the paper) or ``"svd"``."""
    S = None
    for xi in x:
        P = [polar_factor(f.decoder_jacobian(f.encode(xi[None]), chunk=chunk), method)[0].double() for f in (flow_a, flow_b)]
        C = (P[0].t() @ P[1]) ** 2
        S = C if S is None else S + C
    S = (S / len(x)).cpu().numpy()
    rows, cols = linear_sum_assignment(S, maximize=True)
    m = S[rows, cols]
    order = np.argsort(-m)
    return {"matched": m[order], "pairs": (rows[order], cols[order]), "S": S}


def n_stable(matched: np.ndarray, threshold: float = 0.5) -> int:
    """Number of matched latents with stability of at least ``threshold`` (the paper uses 0.5)."""
    return int((np.asarray(matched) >= threshold).sum())


def nonlinearity(J: torch.Tensor) -> torch.Tensor:
    """Per coordinate, ``1 - ||E[u_i]||^2`` with the unit tangent ``u_i = J_i / ||J_i||``: ``[k]``.

    Zero iff coordinate ``i`` points in the same direction at every sample (a straight, linear
    coordinate as in PCA); close to one for unrelated directions.  Signs matter: use it on
    coordinates whose orientation is consistent across samples (the same flow).
    """
    u = J / J.norm(dim=1, keepdim=True).clamp_min(1e-12)
    return 1 - (u.mean(0) ** 2).sum(0)
