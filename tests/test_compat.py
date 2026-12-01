"""Converter from the original FrEIA implementation; skipped where FrEIA or the original QLU layer is missing."""
import os
import sys

import pytest
import torch

import eoflows as eo
from eoflows.compat import from_freia

Fm = pytest.importorskip("FrEIA.modules")
Ff = pytest.importorskip("FrEIA.framework")
ORIG = os.environ.get("EOFLOWS_ORIG_SRC")          # directory holding the original lulinear.py


def _subnet(c_in, c_out):
    net = torch.nn.Sequential(torch.nn.Linear(c_in, 16), torch.nn.ReLU(), torch.nn.Linear(16, 16), torch.nn.ReLU(),
                              torch.nn.Linear(16, c_out))
    return net


@pytest.mark.skipif(ORIG is None, reason="set EOFLOWS_ORIG_SRC to the original source directory")
def test_from_freia_matches_original():
    sys.path.insert(0, ORIG)
    from lulinear import QLULinear
    D = 6
    torch.manual_seed(0)
    inn = Ff.SequenceINN(D)
    inn.append(Fm.ActNorm)
    for k in range(3):
        inn.append(Fm.GLOWCouplingBlock, subnet_constructor=_subnet, clamp=2.0)
        inn.append(Fm.PermuteRandom)
        inn.append(Fm.ActNorm)
        inn.append(QLULinear, M=eo.random_orthogonal(D).t())
    x = torch.randn(256, D) * 2 + 1
    inn(x)                                               # FrEIA initialises its ActNorms on the first batch
    with torch.no_grad():
        for p in inn.parameters():
            if p.is_floating_point():
                p.add_(0.05 * torch.randn_like(p))
    flow = from_freia(inn)
    x = torch.randn(8, D)
    z_ref, ld_ref = inn(x)
    z, ld = flow(x)
    assert torch.allclose(z, z_ref, atol=1e-5) and torch.allclose(ld, ld_ref, atol=1e-4)
    x_ref, _ = inn(z_ref, rev=True)
    assert torch.allclose(flow.inverse(z), x_ref, atol=1e-4)
