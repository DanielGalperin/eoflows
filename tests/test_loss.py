import math

import torch

import eoflows as eo


def exact_loss(flow, x, lam=1.0, c=None):
    """Differentiable exact EOFlow loss with all D Jacobian columns: (loss, nll, hadamard), per dimension."""
    z, logdet = flow(x, c)
    D = z.shape[1]
    nll = 0.5 * (z * z).sum(1) + 0.5 * D * math.log(2 * math.pi) - logdet
    J = flow.decoder_jacobian(z, c=c)
    lh = 0.5 * torch.log((J * J).sum(1)).sum(1) + logdet
    return (nll + lam * lh).mean() / D, nll.mean() / D, lh.mean() / D


def test_stochastic_estimator_is_unbiased(small_flow):
    """Averaged over every column choice, the one-column estimator equals the exact loss, value and gradient."""
    flow = small_flow
    x = torch.randn(6, 5, dtype=torch.float64)
    exact = exact_loss(flow, x, lam=0.7)[0]
    g_exact = torch.autograd.grad(exact, list(flow.parameters()), allow_unused=True)
    D = 5
    total, grads = 0.0, None
    for i in range(D):
        out = eo.eoflow_loss(flow, x, lam=0.7, index=torch.full((6,), i))
        g = torch.autograd.grad(out.loss, list(flow.parameters()), allow_unused=True)
        total = total + out.loss.detach() / D
        grads = g if grads is None else [None if a is None else a + b for a, b in zip(grads, g)]
    assert torch.allclose(total, exact.detach(), atol=1e-12)
    for a, b in zip(grads, g_exact):
        if b is not None:
            assert torch.allclose(a / D, b, atol=1e-10)


def test_hadamard_gap_properties():
    # orthogonal linear map: L_H = 0; a sheared one: L_H = -log sin(angle) > 0
    flow = eo.linear_flow(2, seed=0).double()
    x = torch.randn(8, 2, dtype=torch.float64)
    assert abs(exact_loss(flow, x)[2].item()) < 1e-6                                # Q is generated in float32
    shear = eo.Flow([eo.DenseMixing(2, W=torch.tensor([[1.0, 0.0], [1.0, 1.0]]))]).double()
    lh = exact_loss(shear, x)[2]
    Jd = torch.linalg.inv(torch.tensor([[1.0, 0.0], [1.0, 1.0]], dtype=torch.float64)).t()   # decoder columns
    c = (Jd[:, 0] @ Jd[:, 1]) / Jd[:, 0].norm() / Jd[:, 1].norm()
    assert torch.allclose(lh * 2, -0.5 * torch.log(1 - c ** 2), atol=1e-12)
    assert abs(eo.metrics.evaluate(shear, x)["hadamard"] - lh.item()) < 1e-6


def test_ml_plus_hadamard_is_sum_of_entropies(small_flow):
    x = torch.randn(64, 5, dtype=torch.float64)
    _, nll, lh = exact_loss(small_flow, x)
    H = eo.manifold_entropies(small_flow, x)
    assert torch.allclose((nll + lh) * 5, H.double().sum(), atol=1e-4)


def test_conditional_estimator_is_unbiased():
    from conftest import perturb
    flow = perturb(eo.fc_flow(dim=4, blocks=2, width=8, cond_dim=2, seed=3).double(), seed=5)
    x = torch.randn(5, 4, dtype=torch.float64); c = torch.randn(5, 2, dtype=torch.float64)
    exact = exact_loss(flow, x, lam=0.5, c=c)[0]
    avg = sum(eo.eoflow_loss(flow, x, lam=0.5, index=torch.full((5,), i), c=c).loss for i in range(4)) / 4
    assert torch.allclose(avg, exact, atol=1e-12)
