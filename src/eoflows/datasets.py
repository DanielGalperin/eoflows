"""Small datasets for examples and tests (generated in memory; only `mnist` downloads)."""
from __future__ import annotations

import math

import torch

__all__ = ["two_moons", "rings", "pinwheel", "banana", "sheared_gaussian", "gaussian_bed", "mnist"]


def _g(seed):
    return torch.Generator().manual_seed(seed)


def two_moons(n: int = 4000, noise: float = 0.08, seed: int = 0) -> torch.Tensor:
    """Two interleaving half circles, centred."""
    g = _g(seed)
    t = math.pi * torch.rand(n, generator=g)
    upper = torch.rand(n, generator=g) < 0.5
    x = torch.where(upper, torch.cos(t), 1 - torch.cos(t))
    y = torch.where(upper, torch.sin(t), 0.5 - torch.sin(t))
    X = torch.stack([x - 0.5, y - 0.25], 1)
    return X + noise * torch.randn(n, 2, generator=g)


def rings(n: int = 4000, radii=(1.0, 2.0), noise: float = 0.08, seed: int = 0) -> torch.Tensor:
    """Concentric rings (a topology no flow from a Gaussian can match exactly)."""
    g = _g(seed)
    r = torch.tensor(radii)[torch.randint(0, len(radii), (n,), generator=g)]
    t = 2 * math.pi * torch.rand(n, generator=g)
    X = torch.stack([r * torch.cos(t), r * torch.sin(t)], 1)
    return X + noise * torch.randn(n, 2, generator=g)


def pinwheel(n: int = 4000, arms: int = 5, seed: int = 0) -> torch.Tensor:
    g = _g(seed)
    k = torch.randint(0, arms, (n,), generator=g)
    f = torch.randn(n, 2, generator=g) * torch.tensor([0.3, 0.05]) + torch.tensor([1.0, 0.0])
    ang = 2 * math.pi * k / arms + 0.25 * torch.exp(f[:, 0])
    c, s = torch.cos(ang), torch.sin(ang)
    return torch.stack([c * f[:, 0] - s * f[:, 1], s * f[:, 0] + c * f[:, 1]], 1) * 1.5


def banana(n: int = 4000, seed: int = 0) -> torch.Tensor:
    """A curved Gaussian: x = z1, y = 0.5 z2 + 0.3 z1^2 - 1 (right angles fail along the bend)."""
    z = torch.randn(n, 2, generator=_g(seed))
    return torch.stack([z[:, 0], 0.5 * z[:, 1] + 0.3 * z[:, 0] ** 2 - 1.0], 1)


def sheared_gaussian(n: int = 4000, seed: int = 0) -> torch.Tensor:
    """A correlated 2D Gaussian (principal axes at about 30 degrees)."""
    z = torch.randn(n, 2, generator=_g(seed))
    A = torch.tensor([[1.6, 0.0], [0.9, 0.5]])
    return z @ A.t()


def gaussian_bed(n: int = 10000, dim: int = 10, spectrum=None, seed: int = 0):
    """Gaussian data with known principal axes: returns ``(X, axes, variances)``.

    ``X = z diag(sqrt(var)) axes^T`` with a random orthogonal ``axes`` (columns) and, by default, a
    geometrically decaying spectrum ``var_i = 2^-i``.  The ground truth for the linear regime.
    """
    g = _g(seed)
    var = torch.tensor(spectrum, dtype=torch.float32) if spectrum is not None else 2.0 ** -torch.arange(dim).float()
    Q, R = torch.linalg.qr(torch.randn(dim, dim, generator=g, dtype=torch.float64))
    axes = (Q * torch.sign(torch.diagonal(R))).float()
    X = (torch.randn(n, dim, generator=g) * var.sqrt()) @ axes.t()
    return X, axes, var


def mnist(root: str = "data", train: bool = True, download: bool = True, labels: bool = False):
    """MNIST digits as a float tensor ``[N, 784]`` in [0, 1] (needs torchvision; downloads to ``root`` on first use).
    With ``labels=True`` also returns the one-hot labels ``[N, 10]``, e.g. as the condition of a conditional flow."""
    from torchvision.datasets import MNIST
    ds = MNIST(root, train=train, download=download)
    X = ds.data.reshape(len(ds.data), -1).float() / 255.0
    return (X, torch.nn.functional.one_hot(ds.targets, 10).float()) if labels else X
