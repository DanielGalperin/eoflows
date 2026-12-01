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
flow = eo.fc_flow(dim=X.shape[1], blocks=8, width=64)
eo.fit(flow, X, lam=1.0, sigma=0.02, epochs=60)      # EOFlow loss: -log-likelihood + lam * Hadamard gap

z, order, H = eo.entropy_order(flow, X[:2000])       # latents ranked by manifold entropy (core first)
print(H[order], eo.noise_floor(0.02))                # entropy spectrum and the noise floor it levels off at
X_core = eo.bottleneck(flow, X[:16], 1, order)       # reconstruction from the top latent (the core)
```

## The two knobs: λ and σ

Everything else (architecture, optimizer, learning rate) can stay at its default. These two settings decide what the coordinates mean.

**σ, the noise inflation (`sigma`).** Every training batch gets fresh Gaussian noise of standard deviation σ. A flow trained by maximum
likelihood on finite data can raise its likelihood without bound by concentrating its density on the training points, and data on a
lower-dimensional manifold have no density at all. The noise blurs every point into a ball of size σ, so the flow describes the data only
at scales above σ. σ is therefore the resolution of the model, and it sets the **noise floor** `eo.noise_floor(sigma)`: coordinates whose
entropy has levelled off at the floor describe noise (detail), those well above it describe structure (core).

* Scale the data first, so that typical values are of order one (for images, pixels in [0, 1]).
* Set σ to the measurement noise, if you know it, or to the smallest difference you care about. The paper uses 0.05 for faces, the
  MNIST notebook 0.1.
* Too small: the flow fits individual samples, the held-out likelihood falls behind the training likelihood, and the features change from
  seed to seed. Too large: structure finer than σ is lost, fewer coordinates rise above the floor, and curved structure is straightened
  out (chapter "Noise inflation" of the interactive page).
* Check: the entropy spectrum should level off at the noise floor. The coordinates clearly above it are the features resolved at this σ.

**λ, the orthogonality weight (`lam`).** The loss is `−log-likelihood + λ · Hadamard gap`. The Hadamard gap is zero exactly when the
coordinate lines cross at right angles everywhere; λ sets how much likelihood the model may give up for that.

* λ = 0 is a plain normalizing flow: a good density model, but its coordinates are arbitrary and not reproducible.
* λ = 1 is the default and the sweet spot on faces: the most reproducible and sparsest features, at a small cost in likelihood.
  Already λ = 0.1 gives interpretable features with almost no cost in sample quality.
* Large λ (10 and more) straightens the coordinate lines towards PCA, the linear limit, and the features become less useful.
* Check: train a second seed and compare the coordinates (`eo.metrics.stability_flows`). Coordinates that come back are the ones to trust.

Known variables (for example class labels) can be given to the flow as a condition (`cond_dim`, notebook 04); the coordinates then
describe only what the condition does not explain.

## Contents

| path | |
|---|---|
| `src/eoflows/flows.py` | coupling flow, QLU mixings, closed-form decoder Jacobian-vector products |
| `src/eoflows/loss.py` | EOFlow objective with the unbiased one-column estimator of the Hadamard gap |
| `src/eoflows/entropy.py` | manifold entropies, ordering, noise floor, inference-time bottleneck |
| `src/eoflows/metrics.py` | exact NLL and Hadamard gap for evaluation, orthogonality, sparsity (ENZ), stability across seeds, linearity |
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
