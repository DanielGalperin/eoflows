"""Linearized, the EOFlow objective recovers PCA (paper, appendix 'Linearized Normalizing Flows and PCA')."""
import math

import torch

import eoflows as eo


def _decoder_columns(flow):
    return flow.decoder_jacobian(torch.zeros(1, flow.dim))[0]          # [D, D], constant for a linear flow


def test_linear_eoflow_recovers_pca():
    torch.manual_seed(0)
    X, axes, var = eo.datasets.gaussian_bed(n=20000, dim=6, spectrum=[4.0, 2.0, 1.0, 0.5, 0.25, 0.125], seed=0)
    flow = eo.linear_flow(6, mixings=2, seed=1)
    eo.fit(flow, X, lam=1.0, sigma=0.0, epochs=40, batch_size=500, lr=3e-2, warmup=20, mode="exact", seed=0)
    J = _decoder_columns(flow)
    cos = (axes.t() @ (J / J.norm(dim=0))).abs()                        # [axis, column]
    assert (cos.max(1).values > 0.99).all(), cos
    H = eo.manifold_entropies(flow, X[:2000])
    H_pca = 0.5 * torch.log(2 * math.pi * math.e * var)
    assert torch.allclose(torch.sort(H, descending=True).values, H_pca, atol=0.05)


def test_ml_alone_does_not_pick_the_axes():
    X, axes, var = eo.datasets.gaussian_bed(n=20000, dim=6, spectrum=[4.0, 2.0, 1.0, 0.5, 0.25, 0.125], seed=0)
    flow = eo.linear_flow(6, mixings=2, seed=1)
    eo.fit(flow, X, lam=0.0, sigma=0.0, epochs=40, batch_size=500, lr=3e-2, warmup=20, seed=0)
    out = eo.eoflow_loss(flow, X[:2000], mode="exact")
    assert out.hadamard > 0.05            # same likelihood class, but oblique coordinate lines
