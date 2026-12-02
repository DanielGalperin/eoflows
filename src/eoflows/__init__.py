"""EOFlows: entropy-ordered normalizing flows for unsupervised feature discovery.

Quick start::

    import eoflows as eo
    flow = eo.fc_flow(dim=X.shape[1], blocks=8, width=256, seed=0)   # seed: initial weights
    eo.fit(flow, X, lam=1.0, sigma=0.05, epochs=200, seed=0)         # seed: batches and noise
    z, order, H = eo.entropy_order(flow, X[:1000])      # latents ranked by manifold entropy
    print(H[order], eo.noise_floor(0.05))               # entropy spectrum: choose C where it levels off at the noise floor
    X_core = eo.bottleneck(flow, X[:16], 10, order)     # reconstruction from the top C = 10 latents
"""
from . import datasets, metrics, viz
from .entropy import EntropyTracker, bottleneck, entropy_order, manifold_entropies, noise_floor, switch_off, tweedie
from .flows import (ActNorm, AffineCoupling, DenseMixing, Flow, Permute, QLUMixing, fc_flow, init_actnorm,
                    linear_flow, random_orthogonal)
from .loss import EOFlowLoss, eoflow_loss
from .train import fit, fit_cached

__version__ = "0.1.0"

__all__ = [
    "ActNorm", "AffineCoupling", "DenseMixing", "Flow", "Permute", "QLUMixing", "fc_flow", "linear_flow",
    "init_actnorm", "random_orthogonal", "eoflow_loss", "EOFlowLoss", "fit", "fit_cached", "manifold_entropies",
    "entropy_order", "noise_floor", "bottleneck", "switch_off", "tweedie", "EntropyTracker",
    "datasets", "metrics", "viz",
]
