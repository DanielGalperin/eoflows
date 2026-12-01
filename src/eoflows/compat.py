"""Load flows trained with the original FrEIA-based implementation.

``from_freia(seq_inn)`` converts a flat ``FrEIA.framework.SequenceINN`` made of ActNorm,
PermuteRandom, GLOWCouplingBlock (fully connected subnets, atan clamp) and the QLU / dense mixing
layers of the original code into an equivalent :class:`eoflows.Flow` with copied weights.
FrEIA is only needed to unpickle the original model, not by this function itself.
"""
from __future__ import annotations

import torch
import torch.nn as nn

from .flows import ActNorm, AffineCoupling, DenseMixing, Flow, Permute, QLUMixing

__all__ = ["from_freia"]


def _activation(net: nn.Sequential) -> str:
    for m in net:
        if isinstance(m, nn.ReLU):
            return "relu"
        if isinstance(m, nn.Tanh):
            return "tanh"
        if isinstance(m, nn.SiLU):
            return "silu"
    return "relu"


@torch.no_grad()
def from_freia(seq_inn) -> Flow:
    layers = []
    for m in seq_inn.module_list:
        name = type(m).__name__
        if name == "ActNorm":
            dim = m.loc.numel()
            a = ActNorm(dim)
            a.loc.copy_(m.loc.reshape(-1)); a.log_scale.copy_(m.log_scale.reshape(-1)); a.initialized.fill_(True)
            layers.append(a)
        elif name == "PermuteRandom":
            p = Permute(len(m.perm))
            p.perm.copy_(torch.as_tensor(m.perm)); p.perm_inv.copy_(torch.as_tensor(m.perm_inv))
            layers.append(p)
        elif name == "GLOWCouplingBlock":
            probe = torch.tensor([0.5, -2.0])
            if not torch.allclose(m.f_clamp(probe), 0.636 * torch.atan(probe)):
                raise NotImplementedError("only the atan clamp of FrEIA is supported")
            d1, d2 = m.split_len1, m.split_len2
            lin = [l for l in m.subnet1 if isinstance(l, nn.Linear)]
            c = AffineCoupling(d1 + d2, width=lin[0].out_features, hidden_layers=len(lin) - 1, clamp=m.clamp,
                               activation=_activation(m.subnet1))
            assert (c.d1, c.d2) == (d1, d2)
            c.net1.load_state_dict(m.subnet1.state_dict())   # subnet1: first half -> (s, t) of the second half
            c.net2.load_state_dict(m.subnet2.state_dict())
            layers.append(c)
        elif name == "QLULinear":
            D = m.Q.shape[0]
            q = QLUMixing(D, Q=m.Q, fixed=bool(getattr(m, "fixed", False)))
            q.L.copy_(m.L); q.U.copy_(m.U); q.logs.copy_(m.logs); q.b.copy_(m.b.reshape(-1).expand(D))
            layers.append(q)
        elif name == "LearnableLinearTransform":
            D = m.M.shape[0]
            d = DenseMixing(D, W=m.M.detach())
            d.b.copy_(m.b.reshape(-1).expand(D))
            layers.append(d)
        else:
            raise NotImplementedError(f"FrEIA module {name}")
    return Flow(layers)
