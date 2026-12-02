# Applying EOFlows to new data: a step-by-step guide

This guide walks through an analysis of your own data. Notebook `05_your_own_data.ipynb` is the worked example: spectra generated
from four hidden physical parameters plus an instrument fringe, with a differentiable simulator for comparison.

```python
import torch
import eoflows as eo
from eoflows import metrics
```

## 1. Prepare the data

EOFlows take a float tensor `X` of shape `[N, D]`, one row per sample.

* **Scale** the data so that typical values are of order one. For measurements in one unit (spectra, images), use a single scale for
  all dimensions so that their relative sizes are kept. For heterogeneous features in different units, standardize each feature.
* Keep a **held-out** part of the data for checks.
* **Known variables** (class labels, experimental settings) can be given to the flow as a condition (`cond_dim` in `fc_flow`,
  `cond` in `fit`; notebook 04). The coordinates then describe only what the condition does not explain.

```python
mu, scale = X.mean(0), X.std(0).mean()          # one scale for all dimensions
Xs = (X - mu) / scale
```

## 2. If you have a simulator: check identifiability first

EOFlows find coordinates that cross at right angles and rank them by entropy. A ground-truth generator can only be recovered if

1. its directions of change are close to **orthogonal**: oblique directions come back as orthogonal combinations, and
2. their **scales differ**: directions of nearly equal scale span a nearly symmetric subspace, in which every rotation fits about
   equally well, as for principal components of equal variance.

If the data come from a differentiable simulator written in PyTorch, check both before training. Write the simulator as a function of
*standardized* parameters `u` (unit variance under their distribution), so that its directions are comparable with the latents of a
flow.

```python
def simulator(u):                     # one standardized parameter vector [p] -> one clean data point [D]
    ...

U_par = torch.randn(2000, p)                                  # or the standardized parameters of your samples
J_true = metrics.simulator_jacobians(simulator, U_par)        # [2000, D, p]: the true frame at every sample
check = metrics.obliqueness(J_true)
check["cos"], check["max_cos"]     # mean |cos| between the true directions (0: orthogonal)
check["gap"]                       # Hadamard gap per direction (0: orthogonal)
check["log_norm"]                  # mean log-scale of each direction: similar values mean a near-symmetric subspace
```

If some parameters are strongly oblique or have nearly equal scales, expect them to come back as mixtures. That is a property of the
data, not a failure of training. In notebook 05, the Doppler shift and an instrument fringe have distinct scales and come back
as coordinates of their own; line width, line ratio and continuum slope have similar scales and come back as mixtures.

## 3. Choose σ and λ

These two settings decide what the coordinates mean; everything else can stay at its default.

**σ (`sigma`), the noise inflation.** Every batch gets fresh Gaussian noise of standard deviation σ. If the measurement noise of the
data is known and white, use it (in the scaled units). Otherwise:

1. start with σ as large as possible (e.g. 0.2), train, and count the coordinates clearly above the noise floor (step 5);
2. halve σ, train again, and check whether similar features are learned (step 7).

If σ is too small, training converges badly and some coordinates get stuck. Noise inflation is a strong bias against overfitting, and
much of the noise can be removed after training (step 6).

**λ (`lam`), the orthogonality weight.** λ = 1 is the sweet spot. Above 1 the model approaches PCA. Around 0.1 the coordinates are
still interpretable, and below about 0.01 the model is a plain normalizing flow. Data on lower-dimensional manifolds and small σ may
need a larger λ.

## 4. Train

```python
flow = eo.fc_flow(dim=Xs.shape[1], blocks=8, width=256, seed=0)       # width: a few times D for small D
hist = eo.fit_cached(flow, Xs, "checkpoints/my_eoflow.pt", lam=1.0, sigma=SIGMA, epochs=100, seed=0, log_every=10)
```

* `fit_cached` saves the model and loads it on later runs with the same settings.
* Watch `hist["nll"]` and `hist["hadamard"]`: both should level off. The Hadamard gap (`L_H/D`) should end up small, a few
  hundredths of a nat per dimension or less.
* `hist["entropy"]` holds the running entropy of every latent during training. They start high and fall; the core settles first,
  the detail later, at the noise floor.
* On small problems, Adam with a cosine schedule (`optimizer="adam"`) can converge more reliably than the default schedule-free
  optimizer (notebook 05).

## 5. Read the entropy spectrum

```python
z, order, H = eo.entropy_order(flow, Xs_heldout[:2000])    # order[0] is the most important coordinate
floor = eo.noise_floor(SIGMA)
eo.viz.entropy_spectrum(H, ax, sigma=SIGMA)
```

Coordinates well above the noise floor carry structure (the **core**). Those that have levelled off at the floor describe noise
(**detail**). A clear gap tells you how many effective parameters the data have at this noise level. Exact held-out likelihood and
Hadamard gap: `metrics.evaluate(flow, Xs_heldout)`.

## 6. Use the bottleneck and denoising

```python
X_core = eo.bottleneck(flow, X_noisy, C, order)     # keep the top C coordinates, set the others to zero, decode
X_clean = eo.tweedie(flow, X_noisy, SIGMA)          # one Tweedie step: removes noise of exactly the training level
```

The bottleneck size `C` is chosen after training: from the spectrum, or by the error on held-out data. Powers of two
(16, 32, 64, ...) are a practical grid. To remove particular features instead, such as the coordinates of an instrument effect,
set exactly those to zero (notebook 05, section 4):

```python
X_corrected = eo.switch_off(flow, X_noisy, torch.cat([order[C:], instrument_coords]))
```

## 7. Interpret the coordinates

**Traversals.** Change one coordinate, keep the others at zero, and decode:

```python
zt = torch.zeros(5, D); zt[:, order[k]] = torch.linspace(-2, 2, 5)
X_traversal = flow.inverse(zt) * scale + mu
```

**The frame at a data point.** The decoder Jacobian at `x` is the learned coordinate frame there. Its column `j` is the tangent of
coordinate line `order[j]` through `x`: how the data point changes per unit of that coordinate.

```python
J = metrics.jacobians(flow, x, latents=order[:k])   # [n, D, k], at every row of x
scales = J.norm(dim=1)                              # local scale of each coordinate
directions = J / J.norm(dim=1, keepdim=True)        # local feature directions
P = metrics.polar_factor(J)                         # the nearest orthonormal frame
```

**Against a ground truth.** At the same data points, compare the learned frame with the simulator's:

```python
J_true = metrics.simulator_jacobians(simulator, standardize(params_heldout))     # [n, D, p]
res = metrics.stability(J_true, metrics.jacobians(flow, Xs_heldout, latents=order[:K]))
res["S"]         # [p, K]: mean squared cosines of the polar factors, rows and columns sum to at most 1
res["matched"]   # best one-to-one matching; exact recovery gives a permutation in S
```

A row sum close to 1 within the first `p` coordinates means that the parameter's effect lies in the core. A row spread over many
columns means that it is not represented by single coordinates.

**Reproducibility.** Train a second seed and compare the two frames at the same data points:

```python
res = metrics.stability_flows(flow_a, flow_b, Xs_heldout[:256])
metrics.n_stable(res["matched"])                    # coordinates reproduced with squared overlap >= 0.5
```

Coordinates that come back in every seed are the ones worth interpreting. Notebook 02 shows the protocol in two dimensions.

## Limits

* A flow maps a Gaussian onto the data. Data with holes or separate clusters are fitted only approximately; condition on known classes.
* Oblique or equal-scale factors are returned as orthogonal combinations (step 2).
* Fully connected flows scale to a few thousand dimensions; beyond that, convolutional flows are needed.
