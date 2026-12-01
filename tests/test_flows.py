import pytest
import torch

import eoflows as eo
from conftest import perturb


def _jac(fn, x):
    return torch.stack([torch.autograd.functional.jacobian(lambda v: fn(v[None])[0], xi) for xi in x])


@pytest.mark.parametrize("mixing,final", [("qlu", 1), ("fixed", 1), ("dense", 1), ("none", 1), ("none", 4), ("qlu", 3)])
@pytest.mark.parametrize("dim", [2, 5])
def test_roundtrip_logdet_jvp(mixing, final, dim):
    flow = perturb(eo.fc_flow(dim=dim, blocks=3, width=16, mixing=mixing, final_mixings=final, seed=1).double(), seed=dim)
    x = torch.randn(4, dim, dtype=torch.float64)
    z, logdet = flow(x)
    assert torch.allclose(flow.inverse(z), x, atol=1e-10)
    # log-determinant against autograd
    J_enc = _jac(lambda v: flow(v)[0], x)
    assert torch.allclose(logdet, torch.linalg.slogdet(J_enc)[1], atol=1e-9)
    # closed-form decoder JVP against forward-mode autodiff
    v = torch.randn_like(z)
    x2, Jv = flow.inverse_jvp(z, v)
    _, Jv_ref = torch.func.jvp(flow.inverse, (z,), (v,))
    assert torch.allclose(x2, x, atol=1e-10)
    assert torch.allclose(Jv, Jv_ref, atol=1e-10)
    # full decoder Jacobian = inverse of the encoder Jacobian
    J_dec = flow.decoder_jacobian(z, chunk=2)
    assert torch.allclose(J_dec, torch.linalg.inv(J_enc), atol=1e-8)


def test_activations_jvp():
    for act in ["tanh", "silu"]:
        flow = perturb(eo.fc_flow(dim=4, blocks=2, width=8, activation=act, seed=2).double())
        z, v = torch.randn(3, 4, dtype=torch.float64), torch.randn(3, 4, dtype=torch.float64)
        _, Jv = flow.inverse_jvp(z, v)
        _, ref = torch.func.jvp(flow.inverse, (z,), (v,))
        assert torch.allclose(Jv, ref, atol=1e-10)


def test_actnorm_init_standardises():
    flow = eo.fc_flow(dim=3, blocks=2, width=8, mixing="none", final_mixings=0, seed=0)
    x = torch.randn(2000, 3) * torch.tensor([5.0, 0.1, 2.0]) + 7
    eo.init_actnorm(flow, x)
    z = flow.encode(x)
    assert torch.allclose(z.mean(0), torch.zeros(3), atol=1e-4)
    assert torch.allclose(z.std(0), torch.ones(3), atol=1e-3)


def test_qlu_starts_as_rotation():
    m = eo.QLUMixing(6, torch.Generator().manual_seed(0))
    W = m.weight()
    assert torch.allclose(W @ W.t(), torch.eye(6), atol=1e-5)


def test_conditional_flow():
    flow = perturb(eo.fc_flow(dim=5, blocks=3, width=16, cond_dim=3, seed=4).double(), seed=9)
    x = torch.randn(4, 5, dtype=torch.float64)
    c = torch.nn.functional.one_hot(torch.tensor([0, 1, 2, 1]), 3).double()
    z, logdet = flow(x, c)
    assert torch.allclose(flow.inverse(z, c), x, atol=1e-10)
    J_enc = torch.stack([torch.autograd.functional.jacobian(lambda v: flow(v[None], ci[None])[0][0], xi) for xi, ci in zip(x, c)])
    assert torch.allclose(logdet, torch.linalg.slogdet(J_enc)[1], atol=1e-9)
    v = torch.randn_like(z)
    _, Jv = flow.inverse_jvp(z, v, c=c)
    _, ref = torch.func.jvp(lambda zz: flow.inverse(zz, c), (z,), (v,))
    assert torch.allclose(Jv, ref, atol=1e-10)
    other = torch.nn.functional.one_hot(torch.tensor([2, 2, 0, 0]), 3).double()
    assert not torch.allclose(flow.inverse(z, other), x)            # the condition matters
