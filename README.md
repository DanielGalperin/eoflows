# EOFlows: entropy-ordered normalizing flows

EOFlows learn a curved coordinate system for data, without supervision. Their coordinates cross at right angles and are
ranked by importance (manifold entropy), as in a non-linear PCA.

<p align="center"><img src="docs/assets/readme/fig2_coordinates.png" width="820" alt="A Gaussian latent pushed forward by linear and non-linear decoders"></p>

A flow maps a standard normal latent onto the data, and the latent axes become coordinate lines in data space. Many decoders fit the
same distribution equally well. PCA picks the linear one whose coordinate lines are orthogonal; EOFlows pick the non-linear one.

<p align="center"><img src="docs/assets/readme/fig1_archetypes.png" width="820" alt="Archetypes of EOFlow features on CelebA, ordered by entropy"></p>

On faces, the coordinates ordered by entropy run from global features (skin tone, head pose, smile) over local ones (glasses, gaze)
to generic patterns and, at the end, pure noise. The same features come back when the model is trained again from another seed.

* **Interactive introduction:** <https://danielgalperin.github.io/eoflows/>
* **Applying EOFlows to your own data:** [step-by-step guide](GUIDE.md), with notebook 05 as the worked example
* **Paper:** Daniel Galperin and Ullrich Köthe, *From Core to Detail: Unsupervised Disentanglement with Entropy-Ordered Flows*,
  [arXiv:2602.06940](https://arxiv.org/abs/2602.06940)

## Install

```bash
pip install git+https://github.com/DanielGalperin/eoflows      # the package only

git clone https://github.com/DanielGalperin/eoflows && cd eoflows
pip install -e .            # needs torch, numpy, scipy, matplotlib, schedulefree
pip install -e ".[test]"    # + pytest
pip install -r requirements.txt   # everything for the notebooks (adds jupyter and torchvision)
```

## Quick start

```python
import eoflows as eo

X = eo.datasets.two_moons(8000)                      # any float tensor [N, D]
flow = eo.fc_flow(dim=X.shape[1], blocks=8, width=64, seed=0)      # seed: initial weights
eo.fit(flow, X, lam=1.0, sigma=0.02, epochs=60, seed=0)             # seed: batches and noise; loss: -log-lik. + lam * Hadamard gap

z, order, H = eo.entropy_order(flow, X[:2000])       # latents ranked by manifold entropy (core first)
print(H[order], eo.noise_floor(0.02))                # entropy spectrum and the noise floor it levels off at
X_core = eo.bottleneck(flow, X[:16], 1, order)       # reconstruction from the top latent (the core)
```

For your own data, follow the [step-by-step guide](GUIDE.md): scaling, choosing σ and λ, reading the spectrum, the learned
coordinate frame at every point (`eo.metrics.jacobians`), and the comparison with a ground-truth simulator.

## Guide on λ and σ

**σ, the noise inflation (`sigma`).** Every training batch gets fresh Gaussian noise of standard deviation σ. During training, the
entropy of each latent slowly falls and converges to a minimum, at least to the **noise floor** `eo.noise_floor(sigma)`. If σ is set too
small, training does not converge well and some dimensions get stuck. Use the following recipe:

1. Scale the data so that typical values are of order one (for images, pixels in [0, 1]).
2. Start with σ as large as possible, e.g. 0.2, train, and count how many latents end up clearly above the noise floor.
3. Lower σ step by step (for example, halve it), train again, and check whether similar features are learned (`eo.metrics.stability_flows`).

For reference, the paper uses σ = 0.05 for faces, the MNIST notebook 0.1. Noise removes some curvature from the data, and structure finer
than σ is lost. But it is a powerful bias against overfitting: without it, a flow trained by maximum likelihood on finite data concentrates
its density on the training points. And much of the noise can be removed again after training, with the inference-time bottleneck
(`eo.bottleneck`) or one Tweedie denoising step (`eo.tweedie`, notebook 04).

**λ, the orthogonality weight (`lam`).** The loss is `−log-likelihood + λ · Hadamard gap`, so λ trades likelihood against orthogonality.
The Hadamard gap is zero exactly when the coordinate lines cross at right angles everywhere but in practice this is never achieved exactly.

* λ = 1 is the sweet spot: on CelebA it learns the most stable and the sparsest features.
* Above 1, performance degrades drastically, and the expressivity of the model approaches that of PCA.
* Lower values (for example 0.1) still give well-orthogonal, interpretable coordinates. Below about 0.01 the model becomes a plain
  normalizing flow, and its coordinates are no longer interpretable.
* Data on lower-dimensional manifolds, and training with a small σ, usually need a large λ.
* Check: train a second seed and compare the coordinates (`eo.metrics.stability_flows`). Trust coordinates that are reproducible.

Known variables (for example class labels) can be given to the flow as a condition (`cond_dim`, notebook 04).

## Contents

| path | |
|---|---|
| `src/eoflows/flows.py` | coupling flow, QLU mixings, closed-form decoder Jacobian-vector products |
| `src/eoflows/loss.py` | EOFlow objective with the unbiased one-column estimator of the Hadamard gap |
| `src/eoflows/entropy.py` | manifold entropies, ordering, noise floor, inference-time bottleneck, switching off features, Tweedie denoising |
| `src/eoflows/metrics.py` | exact NLL and Hadamard gap for evaluation, orthogonality, sparsity (ENZ), stability across seeds, linearity |
| `src/eoflows/compat.py` | load models trained with the original FrEIA-based code |
| `notebooks/` | 01 quickstart in 2D · 02 rotation ambiguity and seed stability · 03 the linear limit: PCA and the noise floor · 04 a conditional EOFlow on MNIST · 05 your own data: spectra with hidden physical parameters and an instrument effect you can switch off. 01–03 run in a few minutes on a CPU, 04 and 05 in about 12 minutes each on a GPU (05 trains two small models) |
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
