import numpy as np
import torch

import eoflows as eo
from eoflows import metrics


def test_enz_extremes():
    D = 50
    one_hot = torch.zeros(3, D, 1); one_hot[:, 7, 0] = 2.0
    flat = torch.ones(3, D, 1)
    assert torch.allclose(metrics.enz(one_hot), torch.tensor([1 / D]))
    assert torch.allclose(metrics.enz(flat), torch.tensor([1.0]))


def test_stability_invariances():
    torch.manual_seed(0)
    J = torch.randn(10, 8, 8)
    perm = torch.randperm(8)
    signs = torch.tensor([1., -1, 1, 1, -1, -1, 1, -1])
    same = metrics.stability(J, J)["matched"]
    shuffled = metrics.stability(J, J[:, :, perm] * signs)["matched"]
    assert np.allclose(same, 1) and np.allclose(shuffled, 1)
    other = metrics.stability(J, torch.randn(10, 8, 8))["matched"]
    assert metrics.n_stable(other) < 3


def test_gap_and_nonlinearity_of_linear_maps():
    Q = eo.random_orthogonal(5)
    J = (Q * torch.tensor([3.0, 2, 1, 0.5, 0.1])).expand(4, 5, 5)
    assert torch.allclose(metrics.hadamard_gap(J), torch.zeros(4), atol=1e-6)
    assert torch.allclose(metrics.nonlinearity(J), torch.zeros(5), atol=1e-6)


def test_newton_schulz_polar_matches_svd():
    torch.manual_seed(1)
    J = torch.randn(3, 20, 20) @ torch.diag(torch.linspace(0.3, 3, 20))      # moderately conditioned
    P_svd, P_ns = metrics.polar_factor(J), metrics.polar_factor(J, "newton_schulz")
    assert torch.allclose(P_ns, P_svd, atol=1e-4)
    assert torch.allclose(P_ns @ P_ns.transpose(1, 2), torch.eye(20).expand(3, 20, 20), atol=1e-4)
