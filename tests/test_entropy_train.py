import math

import torch

import eoflows as eo


def test_bottleneck_full_is_identity(small_flow):
    x = torch.randn(4, 5, dtype=torch.float64)
    assert torch.allclose(eo.bottleneck(small_flow, x, 5, torch.arange(5)), x, atol=1e-10)


def test_noise_floor_linear():
    assert abs(eo.noise_floor(1.0) - 0.5 * math.log(2 * math.pi * math.e)) < 1e-12
    assert abs(eo.noise_floor(0.1) - (math.log(0.1) + 0.5 * math.log(2 * math.pi * math.e))) < 1e-12


def test_fit_two_moons_and_tracker():
    X = eo.datasets.two_moons(2000, seed=0)
    flow = eo.fc_flow(2, blocks=4, width=32, seed=0)
    # Adam: the tracker follows the training weights, which after 15 epochs differ from the schedule-free average
    hist = eo.fit(flow, X, lam=1.0, sigma=0.02, epochs=15, batch_size=128, lr=2e-3, seed=0, optimizer="adam")
    assert hist["nll"][-1] < 0.85 and hist["nll"][-1] < hist["nll"][0]     # untrained ~1.2, exact ~0.27
    assert hist["entropy"].shape == (15, 2)
    H = eo.manifold_entropies(flow, X[:500])
    assert torch.allclose(hist["entropy"][-1], H, atol=0.15)    # running estimate tracks the exact entropies


def test_fit_with_constant_pixels():
    """Constant input dimensions (e.g. empty image borders) must not blow up the ActNorm initialisation."""
    X = torch.cat([eo.datasets.two_moons(1000, seed=1), torch.zeros(1000, 2)], 1)
    flow = eo.fc_flow(4, blocks=2, width=16, seed=0)
    hist = eo.fit(flow, X, lam=1.0, sigma=0.05, epochs=3, batch_size=100, seed=0)
    assert all(abs(v) < 10 for v in hist["nll"])


def test_fit_cached_saves_and_loads(tmp_path):
    X = eo.datasets.two_moons(500, seed=0)
    path = str(tmp_path / "ck" / "moons.pt")
    f1 = eo.fc_flow(2, blocks=2, width=8, seed=0)
    eo.fit_cached(f1, X, path, lam=1.0, sigma=0.05, epochs=2, batch_size=100, seed=0)
    f2 = eo.fc_flow(2, blocks=2, width=8, seed=5)                    # different initialisation, same architecture
    eo.fit_cached(f2, X, path, lam=1.0, sigma=0.05, epochs=2, batch_size=100, seed=0)
    assert all(torch.equal(a, b) for a, b in zip(f1.state_dict().values(), f2.state_dict().values()))
    f3 = eo.fc_flow(2, blocks=2, width=8, seed=5)                    # other settings: trains again
    eo.fit_cached(f3, X, path, lam=1.0, sigma=0.05, epochs=3, batch_size=100, seed=0)
    assert torch.load(path, weights_only=False)["settings"]["epochs"] == 3


def test_tweedie_is_the_wiener_filter_for_a_linear_flow():
    """Linear flow z = M x: log p(x) = -|Mx|^2 / 2 + const, so the Tweedie step is x - sigma^2 M^T M x."""
    flow = eo.Flow([eo.DenseMixing(3, W=torch.tensor([[1.0, 0.0, 0.0], [0.5, 2.0, 0.0], [0.0, -1.0, 0.7]]))]).double()
    x, s = torch.randn(10, 3, dtype=torch.float64), 0.3
    M = torch.autograd.functional.jacobian(lambda v: flow.encode(v[None])[0], torch.zeros(3, dtype=torch.float64))
    assert torch.allclose(eo.tweedie(flow, x, s), x - s ** 2 * x @ (M.t() @ M).t(), atol=1e-10)
    assert all(p.grad is None for p in flow.parameters())             # no parameter gradients accumulated


def test_switch_off_generalizes_the_bottleneck(small_flow):
    x, order = torch.randn(4, 5, dtype=torch.float64), torch.tensor([3, 0, 4, 1, 2])
    assert torch.allclose(eo.switch_off(small_flow, x, []), x, atol=1e-10)
    assert torch.allclose(eo.switch_off(small_flow, x, order[2:]), eo.bottleneck(small_flow, x, 2, order), atol=1e-12)
