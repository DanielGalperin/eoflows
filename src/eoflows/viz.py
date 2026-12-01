"""Plotting helpers (matplotlib).  Colours: z1 lines orange, z2 lines violet, densities in blue."""
from __future__ import annotations

import math

import numpy as np
import torch

from .flows import Flow

__all__ = ["COLORS", "coordinate_lines_2d", "density_2d", "entropy_spectrum", "traversals"]

COLORS = {"z1": "#eb6834", "z2": "#6250d6", "ink": "#0b0b0b", "muted": "#77766f", "density": "Blues"}


@torch.no_grad()
def coordinate_lines_2d(flow: Flow, ax, zlim: float = 3.0, n_lines: int = 13, n_points: int = 300,
                        lw: float = 1.0, alpha: float = 0.9):
    """Draw the images of the latent grid lines ``z1 = const`` and ``z2 = const`` of a 2D flow."""
    flow.eval()
    levels = torch.linspace(-zlim, zlim, n_lines)
    t = torch.linspace(-zlim, zlim, n_points)
    for dim, color in ((0, COLORS["z1"]), (1, COLORS["z2"])):
        for c in levels:
            z = torch.zeros(n_points, 2)
            z[:, dim] = t                      # line of z_dim: the other latent is fixed
            z[:, 1 - dim] = c
            x = flow.inverse(z.to(next(flow.parameters()).device)).cpu().numpy()
            ax.plot(x[:, 0], x[:, 1], color=color, lw=lw, alpha=alpha)
    ax.set_aspect("equal")


@torch.no_grad()
def density_2d(flow: Flow, ax, xlim=(-3, 3), ylim=(-3, 3), res: int = 200, log: bool = False, **kw):
    """Model density ``p(x)`` of a 2D flow on a regular grid, as an image."""
    flow.eval()
    xs, ys = torch.linspace(*xlim, res), torch.linspace(*ylim, res)
    X, Y = torch.meshgrid(xs, ys, indexing="xy")
    pts = torch.stack([X.reshape(-1), Y.reshape(-1)], 1).to(next(flow.parameters()).device)
    lp = flow.log_prob(pts).cpu().reshape(res, res)
    img = lp if log else lp.exp()
    ax.imshow(img.numpy(), origin="lower", extent=(*xlim, *ylim), cmap=kw.pop("cmap", COLORS["density"]), **kw)
    ax.set_aspect("equal")
    return img


def entropy_spectrum(H: torch.Tensor, ax, sigma: float | None = None, label: str | None = None, **kw):
    """Sorted manifold entropies against their rank; with ``sigma``, the noise floor as a line."""
    from .entropy import noise_floor
    Hs = torch.sort(torch.as_tensor(H), descending=True).values.numpy()
    ax.plot(np.arange(1, len(Hs) + 1), Hs, label=label, **kw)
    if sigma is not None:
        ax.axhline(noise_floor(sigma), color=COLORS["muted"], ls="--", lw=1)
        ax.text(len(Hs), noise_floor(sigma), " noise floor", va="bottom", ha="right", color=COLORS["muted"], fontsize=9)
    ax.set_xlabel("rank (by entropy)")
    ax.set_ylabel("manifold entropy $H_i$ (nats)")


@torch.no_grad()
def traversals(flow: Flow, x: torch.Tensor, latents, steps=np.linspace(-3, 3, 7)) -> torch.Tensor:
    """Decode ``x`` with one latent at a time set to each value in ``steps``: ``[len(latents), len(steps), D]``."""
    z0 = flow.encode(x[None] if x.dim() == 1 else x[:1])
    rows = []
    for i in latents:
        z = z0.repeat(len(steps), 1)
        z[:, i] = torch.as_tensor(steps, dtype=z.dtype, device=z.device)
        rows.append(flow.inverse(z))
    return torch.stack(rows)
