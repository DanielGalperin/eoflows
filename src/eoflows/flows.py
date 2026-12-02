"""Invertible building blocks and flow builders, in plain PyTorch.

Conventions
-----------
* Data and latents are flat row vectors of shape ``[batch, dim]``.
* ``flow(x)`` is the *encoder*: it returns ``(z, logdet)`` with ``logdet = log|det dz/dx|``.
* ``flow.inverse(z)`` is the *decoder* ``x = g(z)``.
* ``flow.inverse_jvp(z, v)`` returns ``(g(z), J_g(z) v)``: the decoder and its Jacobian-vector
  product in one pass, in closed form.  ``J_g(z) e_i`` is the tangent of the i-th coordinate
  line, the quantity every EOFlow loss and metric is built on.

Every layer implements these three methods, so a :class:`Flow` is just a list of layers.
"""
from __future__ import annotations

import math

import torch
import torch.nn as nn
import torch.nn.functional as F

__all__ = [
    "ActNorm", "Permute", "QLUMixing", "DenseMixing", "AffineCoupling", "Flow",
    "fc_flow", "linear_flow", "random_orthogonal",
]


def random_orthogonal(dim: int, generator: torch.Generator | None = None) -> torch.Tensor:
    """Haar-random orthogonal matrix (QR of a Gaussian matrix with the sign fix)."""
    A = torch.randn(dim, dim, generator=generator, dtype=torch.float64)
    Q, R = torch.linalg.qr(A)
    Q = Q * torch.sign(torch.diagonal(R)).unsqueeze(0)
    return Q.float()


# --------------------------------------------------------------------------------------- layers
class ActNorm(nn.Module):
    """Per-dimension affine normalisation ``z = (x - loc) / exp(log_scale)``.

    Initialised from the first batch it sees (zero mean, unit variance per dimension),
    as in Glow.  Call :func:`eoflows.init_actnorm` or let :func:`eoflows.fit` do it.
    """

    def __init__(self, dim: int):
        super().__init__()
        self.log_scale = nn.Parameter(torch.zeros(dim))
        self.loc = nn.Parameter(torch.zeros(dim))
        self.register_buffer("initialized", torch.tensor(False))

    @torch.no_grad()
    def initialize(self, x: torch.Tensor) -> None:
        self.loc.copy_(x.mean(0))
        self.log_scale.copy_(torch.log(x.std(0).clamp_min(1e-6)))
        self.initialized.fill_(True)

    def forward(self, x):
        z = (x - self.loc) * torch.exp(-self.log_scale)
        return z, (-self.log_scale.sum()).expand(x.shape[0])

    def inverse(self, z):
        return z * torch.exp(self.log_scale) + self.loc

    def inverse_jvp(self, z, v):
        s = torch.exp(self.log_scale)
        return z * s + self.loc, v * s


class Permute(nn.Module):
    """Fixed random permutation of the dimensions."""

    def __init__(self, dim: int, generator: torch.Generator | None = None):
        super().__init__()
        perm = torch.randperm(dim, generator=generator)
        self.register_buffer("perm", perm)
        self.register_buffer("perm_inv", torch.argsort(perm))

    def forward(self, x):
        return x[:, self.perm], x.new_zeros(x.shape[0])

    def inverse(self, z):
        return z[:, self.perm_inv]

    def inverse_jvp(self, z, v):
        return z[:, self.perm_inv], v[:, self.perm_inv]


class QLUMixing(nn.Module):
    """Learnable invertible linear map ``y = x W + b`` with ``W = Q L U``.

    ``Q`` is a fixed random orthogonal matrix, ``L`` is unit lower triangular and ``U`` is upper
    triangular with diagonal ``exp(logs)``.  ``L`` and ``U`` start at the identity, so the layer
    starts as the random rotation ``Q`` with well-conditioned learnable factors.
    ``log|det W| = sum(logs)``; the inverse takes two triangular solves.
    With ``fixed=True`` the layer stays the rotation ``Q`` (no parameters are trained).
    """

    def __init__(self, dim: int, generator: torch.Generator | None = None, fixed: bool = False,
                 Q: torch.Tensor | None = None):
        super().__init__()
        self.register_buffer("Q", random_orthogonal(dim, generator) if Q is None else Q.clone().float())
        self._q_dtype = self.Q.dtype                    # re-orthogonalised only when the precision changes (_apply)
        req = not fixed
        self.L = nn.Parameter(torch.zeros(dim, dim), requires_grad=req)
        self.U = nn.Parameter(torch.zeros(dim, dim), requires_grad=req)
        self.logs = nn.Parameter(torch.zeros(dim), requires_grad=req)
        self.b = nn.Parameter(torch.zeros(dim), requires_grad=req)
        self.fixed = fixed

    def _apply(self, fn, *args, **kwargs):
        """After a change of precision, make Q orthogonal to that precision again (the inverse uses Q^T)."""
        out = super()._apply(fn, *args, **kwargs)
        if self.Q.dtype != getattr(self, "_q_dtype", None):
            with torch.no_grad():
                U, _, Vh = torch.linalg.svd(self.Q.double())
                self.Q.copy_((U @ Vh).to(self.Q.dtype))
            self._q_dtype = self.Q.dtype
        return out

    def factors(self):
        eye = torch.eye(self.L.shape[0], device=self.L.device, dtype=self.L.dtype)
        L = torch.tril(self.L, -1) + eye
        U = torch.triu(self.U, 1) + torch.diag(torch.exp(self.logs))
        return L, U

    def weight(self) -> torch.Tensor:
        L, U = self.factors()
        return self.Q @ L @ U

    def forward(self, x):
        if self.fixed:
            return x @ self.Q + self.b, x.new_zeros(x.shape[0])
        return x @ self.weight() + self.b, self.logs.sum().expand(x.shape[0])

    def _solve(self, y):                      # y W^-1 = y U^-1 L^-1 Q^T
        if self.fixed:
            return y @ self.Q.t()
        L, U = self.factors()
        w = torch.linalg.solve_triangular(U, y, upper=True, left=False)
        w = torch.linalg.solve_triangular(L, w, upper=False, left=False, unitriangular=True)
        return w @ self.Q.t()

    def inverse(self, z):
        return self._solve(z - self.b)

    def inverse_jvp(self, z, v):
        B = z.shape[0]
        out = self._solve(torch.cat([z - self.b, v]))
        return out[:B], out[B:]


class DenseMixing(nn.Module):
    """Learnable dense linear map ``y = x W + b`` (log-determinant by ``slogdet``).

    Slower than :class:`QLUMixing` for large ``dim``; kept for small problems and for loading
    checkpoints of the original implementation.
    """

    def __init__(self, dim: int, W: torch.Tensor | None = None, generator: torch.Generator | None = None):
        super().__init__()
        self.W = nn.Parameter(random_orthogonal(dim, generator) if W is None else W.clone().float())
        self.b = nn.Parameter(torch.zeros(dim))

    def forward(self, x):
        return x @ self.W + self.b, torch.linalg.slogdet(self.W)[1].expand(x.shape[0])

    def inverse(self, z):
        return torch.linalg.solve(self.W, (z - self.b), left=False)

    def inverse_jvp(self, z, v):
        B = z.shape[0]
        out = torch.linalg.solve(self.W, torch.cat([z - self.b, v]), left=False)
        return out[:B], out[B:]


def _mlp(d_in: int, d_out: int, width: int, hidden_layers: int, activation: str) -> nn.Sequential:
    act = {"relu": nn.ReLU, "tanh": nn.Tanh, "silu": nn.SiLU}[activation]
    layers, d = [], d_in
    for _ in range(hidden_layers):
        layers += [nn.Linear(d, width), act()]
        d = width
    last = nn.Linear(d, d_out)
    nn.init.zeros_(last.weight)                   # every coupling starts as the identity
    nn.init.zeros_(last.bias)
    layers.append(last)
    return nn.Sequential(*layers)


def _mlp_jvp(net: nn.Sequential, x, v):
    """(net(x), J_net(x) v) for Linear / ReLU / Tanh / SiLU stacks, primal and tangent in one matmul."""
    B = x.shape[0]
    for m in net:
        if isinstance(m, nn.Linear):
            o = F.linear(torch.cat([x, v]), m.weight)
            x, v = o[:B] + m.bias, o[B:]
        elif isinstance(m, nn.ReLU):
            v = v * (x > 0).to(v.dtype)
            x = F.relu(x)
        elif isinstance(m, nn.Tanh):
            x = torch.tanh(x)
            v = v * (1 - x * x)
        elif isinstance(m, nn.SiLU):
            s = torch.sigmoid(x)
            v = v * s * (1 + x * (1 - s))
            x = x * s
        else:
            raise NotImplementedError(type(m).__name__)
    return x, v


class AffineCoupling(nn.Module):
    """Two-sided affine coupling (the Glow / RealNVP block), both halves updated:

        y1 = x1 * exp(s2(x2)) + t2(x2)
        y2 = x2 * exp(s1(y1)) + t1(y1)

    with ``s = clamp * 0.636 * atan(raw)`` (soft clamp to ``|s| < clamp``).  The scale and shift
    come from fully connected MLPs whose last layer is zero-initialised.
    """

    def __init__(self, dim: int, width: int = 256, hidden_layers: int = 2, clamp: float = 2.0,
                 activation: str = "relu", cond_dim: int = 0):
        super().__init__()
        self.d1 = dim // 2
        self.d2 = dim - self.d1
        self.clamp = clamp
        self.cond_dim = cond_dim                     # conditioning vector c is appended to the input of both networks
        self.net1 = _mlp(self.d1 + cond_dim, 2 * self.d2, width, hidden_layers, activation)   # y1 -> (s1, t1) for x2
        self.net2 = _mlp(self.d2 + cond_dim, 2 * self.d1, width, hidden_layers, activation)   # x2 -> (s2, t2) for x1

    def _in(self, u, c):
        if self.cond_dim == 0:
            return u
        if c is None:
            raise ValueError("this coupling is conditional: pass c")
        return torch.cat([u, c], 1)

    def _st(self, net, u, n, c=None):
        a = net(self._in(u, c))
        return self.clamp * 0.636 * torch.atan(a[:, :n]), a[:, n:]

    def forward(self, x, c=None):
        x1, x2 = x[:, :self.d1], x[:, self.d1:]
        s2, t2 = self._st(self.net2, x2, self.d1, c)
        y1 = x1 * torch.exp(s2) + t2
        s1, t1 = self._st(self.net1, y1, self.d2, c)
        y2 = x2 * torch.exp(s1) + t1
        return torch.cat([y1, y2], 1), s1.sum(1) + s2.sum(1)

    def inverse(self, z, c=None):
        y1, y2 = z[:, :self.d1], z[:, self.d1:]
        s1, t1 = self._st(self.net1, y1, self.d2, c)
        x2 = (y2 - t1) * torch.exp(-s1)
        s2, t2 = self._st(self.net2, x2, self.d1, c)
        x1 = (y1 - t2) * torch.exp(-s2)
        return torch.cat([x1, x2], 1)

    def _half_jvp(self, net, n, u, du, y, dy, c=None):
        """o = (y - t(u)) exp(-s(u)) and its tangent; the condition c is held fixed (zero tangent)."""
        if self.cond_dim:
            u, du = self._in(u, c), torch.cat([du, torch.zeros_like(c)], 1)
        a, da = _mlp_jvp(net, u, du)
        raw, t, draw, dt = a[:, :n], a[:, n:], da[:, :n], da[:, n:]
        s = self.clamp * 0.636 * torch.atan(raw)
        ds = self.clamp * 0.636 * draw / (1 + raw * raw)
        o = (y - t) * torch.exp(-s)
        return o, (dy - dt) * torch.exp(-s) - o * ds

    def inverse_jvp(self, z, v, c=None):
        y1, y2, v1, v2 = z[:, :self.d1], z[:, self.d1:], v[:, :self.d1], v[:, self.d1:]
        x2, dx2 = self._half_jvp(self.net1, self.d2, y1, v1, y2, v2, c)
        x1, dx1 = self._half_jvp(self.net2, self.d1, x2, dx2, y1, v1, c)
        return torch.cat([x1, x2], 1), torch.cat([dx1, dx2], 1)


# ----------------------------------------------------------------------------------------- flow
class Flow(nn.Module):
    """A sequence of invertible layers.  ``flow(x) -> (z, logdet)``, ``flow.inverse(z) -> x``.

    Conditional flows (built with ``cond_dim > 0``) take a condition ``c`` of shape ``[batch, cond_dim]`` in every method;
    it enters the coupling networks and is held fixed in all Jacobians, which are taken with respect to ``z`` only.
    """

    def __init__(self, layers):
        super().__init__()
        self.layers = nn.ModuleList(layers)

    @property
    def dim(self) -> int:
        for m in self.modules():
            if isinstance(m, ActNorm):
                return m.loc.shape[0]
            if isinstance(m, (QLUMixing, DenseMixing)):
                return m.b.shape[0]
        raise AttributeError("dimension unknown")

    @staticmethod
    def _call(m, fn, *a, c=None):
        return getattr(m, fn)(*a, c=c) if isinstance(m, AffineCoupling) else getattr(m, fn)(*a)

    def forward(self, x, c=None):
        logdet = x.new_zeros(x.shape[0])
        for m in self.layers:
            x, ld = m(x, c=c) if isinstance(m, AffineCoupling) else m(x)
            logdet = logdet + ld
        return x, logdet

    def encode(self, x, c=None):
        return self(x, c)[0]

    def inverse(self, z, c=None):
        for m in reversed(self.layers):
            z = self._call(m, "inverse", z, c=c)
        return z

    decode = inverse

    def inverse_jvp(self, z, v, c=None):
        """``(g(z), J_g(z) v)`` for the decoder ``g``; ``z`` and ``v`` of shape ``[batch, dim]``."""
        for m in reversed(self.layers):
            z, v = self._call(m, "inverse_jvp", z, v, c=c)
        return z, v

    def log_prob(self, x, c=None):
        """Log-density of ``x`` under a standard normal latent distribution."""
        z, logdet = self(x, c)
        return -0.5 * (z * z).sum(1) - 0.5 * z.shape[1] * math.log(2 * math.pi) + logdet

    def decoder_jacobian(self, z, chunk: int = 256, c=None) -> torch.Tensor:
        """Full decoder Jacobian ``J[b] = dg/dz`` at each row of ``z``; shape ``[batch, D, D]``,
        column ``J[b, :, i]`` is the tangent of coordinate line i.  Costs ``D`` JVPs per sample."""
        B, D = z.shape
        cols = []
        eye = torch.eye(D, device=z.device, dtype=z.dtype)
        for i0 in range(0, D, chunk):
            e = eye[i0:i0 + chunk]                               # [k, D]
            k = e.shape[0]
            zz = z.repeat_interleave(k, 0)                       # [B*k, D]
            cc = None if c is None else c.repeat_interleave(k, 0)
            _, Jv = self.inverse_jvp(zz, e.repeat(B, 1), c=cc)
            cols.append(Jv.view(B, k, D))
        return torch.cat(cols, 1).transpose(1, 2)               # [B, D(data), D(latent)]


# ------------------------------------------------------------------------------------- builders
def fc_flow(dim: int, blocks: int = 12, width: int = 1024, hidden_layers: int = 2, clamp: float = 2.0,
            mixing: str = "qlu", activation: str = "relu", seed: int | None = None, cond_dim: int = 0,
            final_mixings: int = 4) -> Flow:
    """The fully connected EOFlow architecture of the paper.

    ActNorm, then ``blocks`` x [affine coupling, random permutation, ActNorm, mixing]; the last
    block has no mixing of its own and ``final_mixings`` maps follow it.

    mixing: maps between the blocks: ``"qlu"`` (learnable, default), ``"fixed"`` (random rotations, not trained),
            ``"dense"`` (learnable dense matrices) or ``"none"`` (permutations only).
    cond_dim: size of an optional condition vector (e.g. a one-hot class label) fed to every coupling network.
    final_mixings: number of stacked maps at the latent end, of the same kind as ``mixing`` (learnable QLU maps with random
            Q for ``"qlu"`` and ``"none"``, fixed rotations for ``"fixed"``, dense maps for ``"dense"``).  Four (default) gave a better
            likelihood than one on CelebA and MNIST; the paper's CelebA models use ``final_mixings=1``.  ``mixing="none",
            final_mixings=4`` (permutations between blocks, four final maps) matched or beat the paper's architecture
            on CelebA (better NLL and stability, 36 % fewer parameters, 1.7x faster).
    """
    g = torch.Generator().manual_seed(seed) if seed is not None else None
    if seed is not None:
        torch.manual_seed(seed)

    def mix():
        if mixing == "qlu":
            return [QLUMixing(dim, g)]
        if mixing == "fixed":
            return [QLUMixing(dim, g, fixed=True)]
        if mixing == "dense":
            return [DenseMixing(dim, generator=g)]
        if mixing == "none":
            return []
        raise ValueError(mixing)

    layers = [ActNorm(dim)]
    for k in range(blocks):
        layers += [AffineCoupling(dim, width, hidden_layers, clamp, activation, cond_dim), Permute(dim, g), ActNorm(dim)]
        if k < blocks - 1:
            layers += mix()
    for _ in range(final_mixings):
        layers += mix() if mixing != "none" else [QLUMixing(dim, g)]
    return Flow(layers)


def linear_flow(dim: int, mixings: int = 1, seed: int | None = None) -> Flow:
    """A linear flow ``z = x W + b``: the regime in which the EOFlow objective recovers PCA.

    Several stacked mixings represent the same function class as one, but optimise faster.
    """
    g = torch.Generator().manual_seed(seed) if seed is not None else None
    return Flow([QLUMixing(dim, g) for _ in range(mixings)])


@torch.no_grad()
def init_actnorm(flow: Flow, x: torch.Tensor, c: torch.Tensor | None = None) -> None:
    """Data-dependent initialisation: every ActNorm normalises its input on the batch ``x``."""
    for m in flow.layers:
        if isinstance(m, ActNorm) and not bool(m.initialized):
            m.initialize(x)
        x, _ = m(x, c=c) if isinstance(m, AffineCoupling) else m(x)


__all__.append("init_actnorm")
