import torch
import pytest

import eoflows as eo


def perturb(flow, scale=0.1, seed=0):
    """Random non-trivial weights (the zero-initialised couplings would otherwise be the identity)."""
    g = torch.Generator().manual_seed(seed)
    with torch.no_grad():
        for p in flow.parameters():
            if p.requires_grad:
                p.add_(scale * torch.randn(p.shape, generator=g, dtype=p.dtype))
    return flow


@pytest.fixture
def small_flow():
    torch.manual_seed(0)
    f = eo.fc_flow(dim=5, blocks=3, width=16, seed=0).double()
    return perturb(f)
