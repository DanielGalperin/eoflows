"""Chapter 8 of the page: the best coordinate frame of the arc family for noise-inflated samples of the arc.

The arc is the push-forward of N(0, I) through polarK(z1, z2; k, a, b) (curvature k, radial length a, arc length b, anchored so that
g(0) = (0, 0), see index.html) with k = 1/2, a = 0.22, b = 0.72.  For each noise level sigma we fit (k, a, b) by maximum likelihood
to the arc's samples plus N(0, sigma^2 I) noise.  At sigma = 0 this recovers the ground truth; with growing noise the curvature
falls monotonically and both lengths grow.  (Letting the frame also shift along the symmetry axis gains at most 0.001 nats but makes
k trade off against the shift.)  The page interpolates the printed table linearly in sigma.
"""
import numpy as np
from scipy.optimize import minimize

R0, SR, SP, PHI0 = 2.0, 0.22, 0.36, np.pi / 2
rng = np.random.default_rng(0)
Z, E = rng.standard_normal((100000, 2)), rng.standard_normal((100000, 2))


def polar(z1, z2, k, a, b):
    ph, r = PHI0 + k * b * z2, 1 / k + a * z1
    return np.stack([r * np.cos(ph), r * np.sin(ph) - 1 / k], 1)


def nll(p, X):
    k, a, b = p
    x, y = X[:, 0], X[:, 1]
    if k < 1e-6:
        z1, z2, logdet = y / a, -x / b, np.log(a * b) + 0 * x
    else:
        Y = y + 1 / k; r = np.hypot(x, Y)
        dph = np.angle(np.exp(1j * (np.arctan2(Y, x) - PHI0)))
        z1, z2, logdet = (r - 1 / k) / a, dph / (k * b), np.log(a * b * k * r)
    return np.mean(0.5 * (z1 ** 2 + z2 ** 2) + np.log(2 * np.pi) + logdet)


if __name__ == "__main__":
    rows, p = [], np.array([1 / R0, SR, R0 * SP])
    for s in np.round(np.arange(0, 1.0001, 0.025), 3):
        X = polar(Z[:, 0], Z[:, 1], 1 / R0, SR, R0 * SP) + s * E
        best = None
        for k0 in (p[0], 0.5, 0.25, 0.1, 1e-3):                   # several starts in the curvature
            r = minimize(nll, [k0, *p[1:]], args=(X,), method="L-BFGS-B", bounds=[(0, 2), (0.01, 3), (0.01, 3)],
                         options=dict(ftol=1e-12, gtol=1e-9, maxiter=2000))
            best = r if best is None or r.fun < best.fun else best
        p = best.x; rows.append([s, *np.round(p, 4)])
        print(f"sigma {s:.3f}: k {p[0]:.3f} a {p[1]:.3f} b {p[2]:.3f}  nll {best.fun:.4f}")
    print("const NOISE_FIT = " + str([[float(v) for v in r] for r in rows]).replace(" ", "") + ";   // [sigma, k, a, b]")
