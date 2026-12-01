# EOFlows: entropy-ordered normalizing flows

EOFlows learn a curved coordinate system for data, without supervision. Their coordinates
cross at right angles and are ranked by importance (manifold entropy), as in a non-linear PCA.

* **Interactive introduction:** <https://danielgalperin.github.io/eoflows/> (source: [`docs/index.html`](docs/index.html))
* **Paper:** Daniel Galperin and Ullrich Köthe, *From Core to Detail: Unsupervised Disentanglement with Entropy-Ordered Flows*,
  [arXiv:2602.06940](https://arxiv.org/abs/2602.06940)

## Install

```bash
pip install git+https://github.com/DanielGalperin/eoflows      # the package only

git clone https://github.com/DanielGalperin/eoflows && cd eoflows
pip install -e .            # needs torch, numpy, scipy, matplotlib, schedulefree
pip install -e ".[test]"    # + pytest
```

## Quick start

```python
import eoflows as eo

X = eo.datasets.two_moons(8000)                      # any float tensor [N, D]
flow = eo.fc_flow(dim=X.shape[1], blocks=8, width=64)
eo.fit(flow, X, lam=1.0, sigma=0.02, epochs=60)      # EOFlow loss: -log-likelihood + lam * Hadamard gap

z, order, H = eo.entropy_order(flow, X[:2000])       # latents ranked by manifold entropy (core first)
print(H[order], eo.noise_floor(0.02))                # entropy spectrum and the noise floor it levels off at
X_core = eo.bottleneck(flow, X[:16], 1, order)       # reconstruction from the top latent (the core)
```

| | |
|---|---|
| `lam` | weight of the orthogonality penalty: 0 is a plain flow, ~1 is the usual choice, large values approach PCA |
| `sigma` | noise inflation: Gaussian noise added to every batch, at about the precision you care about |
| `mode` | `"stochastic"` (one Jacobian column per sample, any dimension) or `"exact"` (all columns, small D) |
| `cond` / `cond_dim` | condition the flow on known variables (e.g. one-hot labels); the coordinates then describe what remains |

## Contents

| path | |
|---|---|
| `src/eoflows/flows.py` | coupling flow, QLU mixings, closed-form decoder Jacobian-vector products |
| `src/eoflows/loss.py` | EOFlow objective with the unbiased one-column estimator of the Hadamard gap |
| `src/eoflows/entropy.py` | manifold entropies, ordering, noise floor, inference-time bottleneck |
| `src/eoflows/metrics.py` | orthogonality, sparsity (ENZ), stability across seeds, linearity |
| `src/eoflows/compat.py` | load models trained with the original FrEIA-based code |
| `notebooks/` | 01 quickstart in 2D · 02 rotation ambiguity and seed stability · 03 the linear limit: PCA and the noise floor · 04 a conditional EOFlow on MNIST · 05 your own data: spectra with hidden physical parameters · 06 the stability protocol |
| `docs/` | the interactive page; `docs/build/` regenerates its models |
| `paper/` | reproduction of the CelebA experiments (data preparation, training, evaluation) |
| `tests/` | `pytest` (CPU, ~15 s) |

## Citation

```bibtex
@article{galperin2026eoflows,
  title   = {From Core to Detail: Unsupervised Disentanglement with Entropy-Ordered Flows},
  author  = {Galperin, Daniel and K{\"o}the, Ullrich},
  journal = {arXiv preprint arXiv:2602.06940},
  year    = {2026}
}
```

## Licence

MIT, see [LICENSE](LICENSE). Copyright 2026 Daniel Galperin.
