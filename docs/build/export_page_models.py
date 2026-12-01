"""Train (or load) the trained 2D example of the explainer page (two moons, lambda = 0, 0.1, 1) and export it to
docs/assets/models.js.  The running example of the page (a Gaussian in polar coordinates) is analytic and lives in index.html.

Usage:  python export_page_models.py [--retrain]

Exported per model: density on a grid (uint8), finely sampled grid lines and a hover mesh with decoder Jacobians (float32,
base64), the test NLL next to the exact NLL of the data distribution, and the Hadamard gap.  The browser draws these as they are.
"""
import base64, json, math, os, sys
import numpy as np
import torch
import eoflows as eo

HERE = os.path.dirname(os.path.abspath(__file__))
CACHE = os.path.join(HERE, "cache"); os.makedirs(CACHE, exist_ok=True)
VIEW = dict(x0=-2.2, x1=2.2, y0=-1.5, y1=1.5)
RES = (330, 225)
CFG = dict(blocks=12, width=128, activation="silu", epochs=300, lr=1e-3, n=16000, batch_size=256, sigma=0.02)   # see RESULTS: convergence
NOISE = 0.06
LAMS = [("0", 0.0), ("0.1", 0.1), ("1", 1.0)]
LEVELS = np.arange(-2.5, 2.501, 0.5); NPTS, TMAX, RMAX = 600, 3.0, 2.6
torch.set_num_threads(min(8, os.cpu_count()))
X = eo.datasets.two_moons(CFG["n"], noise=NOISE, seed=0)
X_TEST = eo.datasets.two_moons(20000, noise=NOISE, seed=123)


def make():
    return eo.fc_flow(2, blocks=CFG["blocks"], width=CFG["width"], activation=CFG["activation"], seed=0, final_mixings=1)


def train(key, lam):
    path = os.path.join(CACHE, f"moons_{key}.pt")
    f = make()
    if os.path.exists(path) and "--retrain" not in sys.argv:
        f.load_state_dict(torch.load(path)); return f.eval()
    eo.fit(f, X, lam=lam, sigma=CFG["sigma"], epochs=CFG["epochs"], batch_size=CFG["batch_size"], lr=CFG["lr"], seed=0,
           optimizer="adam", grad_clip=1.0)                       # the recipe the page models were trained with
    torch.save(f.state_dict(), path)
    return f.eval()


def exact_nll(x, s):
    """Exact NLL per dimension of the two moons convolved with N(0, s^2 I): average of Gaussians along both curves."""
    t = torch.linspace(0, math.pi, 4001)[:-1] + math.pi / 8000
    C = torch.cat([torch.stack([torch.cos(t) - 0.5, torch.sin(t) - 0.25], 1), torch.stack([0.5 - torch.cos(t), 0.25 - torch.sin(t)], 1)])
    out = []
    for i in range(0, len(x), 2000):
        d2 = ((x[i:i + 2000, None] - C[None]) ** 2).sum(-1)
        out.append(-(torch.logsumexp(-d2 / (2 * s * s), 1) - math.log(len(C)) - math.log(2 * math.pi * s * s)))
    return torch.cat(out).mean().item() / 2


def b64(a):
    return base64.b64encode(np.ascontiguousarray(a, dtype=np.float32).tobytes()).decode()


@torch.no_grad()
def density_u8(f):
    xs = torch.linspace(VIEW["x0"], VIEW["x1"], RES[0]); ys = torch.linspace(VIEW["y1"], VIEW["y0"], RES[1])
    Y, Xg = torch.meshgrid(ys, xs, indexing="ij")
    p = f.log_prob(torch.stack([Xg.reshape(-1), Y.reshape(-1)], 1)).exp().reshape(RES[1], RES[0])
    pmax = float(torch.quantile(p.reshape(-1), 0.998))
    return base64.b64encode((p / pmax).clamp(0, 1).mul(255).round().to(torch.uint8).numpy().tobytes()).decode()


@torch.no_grad()
def grid_lines(f, max_seg=0.01, rounds=14):
    """Two float32 arrays (fam 0 = lines of z1, fam 1 = lines of z2), lines separated by NaN.  Each line starts with NPTS
    uniform latent samples inside the disk |z| <= RMAX and is refined adaptively: wherever two neighbours are more than
    max_seg apart in data space (strongly stretched regions between the moons), the latent step is halved."""
    fams = []
    for fam in (0, 1):
        parts = []
        for lv in LEVELS:
            h = math.sqrt(max(RMAX ** 2 - lv ** 2, 0.0))
            t = torch.linspace(-min(h, TMAX), min(h, TMAX), NPTS, dtype=torch.float64)
            for _ in range(rounds):
                z = torch.stack([t, torch.full_like(t, float(lv))], 1) if fam == 0 else torch.stack([torch.full_like(t, float(lv)), t], 1)
                x = f.inverse(z.float()).double()
                long = ((x[1:] - x[:-1]) ** 2).sum(1).sqrt() > max_seg
                if not long.any() or len(t) > 40000:
                    break
                mid = 0.5 * (t[:-1] + t[1:])[long]
                t = torch.sort(torch.cat([t, mid])).values
            parts += [x.float().numpy(), np.full((1, 2), np.nan, dtype=np.float32)]
        fams.append(np.concatenate(parts))
    return fams


@torch.no_grad()
def hover_mesh(f, n=81):
    a = torch.linspace(-2.5, 2.5, n)
    Z = torch.stack(torch.meshgrid(a, a, indexing="ij"), -1).reshape(-1, 2)
    Z = Z[(Z ** 2).sum(1) <= RMAX ** 2]
    x = f.inverse(Z); J = f.decoder_jacobian(Z)                       # J[:, :, i] = tangent of line i
    return torch.cat([x, J[:, :, 0], J[:, :, 1]], 1).numpy()         # rows (x, y, J11, J21, J12, J22)


models = {}
s_eff = math.hypot(NOISE, CFG["sigma"])
Xn = X_TEST + CFG["sigma"] * torch.randn(X_TEST.shape, generator=torch.Generator().manual_seed(7))
nll_exact = exact_nll(Xn, s_eff)
for key, lam in LAMS:
    f = train(key, lam)
    with torch.no_grad():
        nll = (-f.log_prob(Xn)).mean().item() / 2
    lh = eo.eoflow_loss(f, Xn[:4000], mode="exact").hadamard.item()
    lines = grid_lines(f)
    models[key] = {"lam": lam, "density": density_u8(f), "lines": [b64(l) for l in lines],
                   "mesh": b64(hover_mesh(f)), "nll": round(nll, 4), "lh": round(lh, 4)}
    print(f"lambda {lam}: {sum(len(l) for l in lines)} line points, test NLL/D {nll:.4f} (exact {nll_exact:.4f}, gap {nll - nll_exact:.4f}), L_H/D {lh:.4f}")

info = (f"Affine-coupling flows ({CFG['blocks']} blocks, width {CFG['width']}, SiLU), {CFG['epochs']} epochs on {CFG['n']} points, "
        f"noise inflation σ = {CFG['sigma']}. The exact negative log-likelihood of the data distribution is {nll_exact:.3f}.")
payload = {"view": VIEW, "res": RES, "models": models, "trainInfo": info, "nllExact": round(nll_exact, 4)}
with open(os.path.join(HERE, "..", "assets", "models.js"), "w") as fh:
    fh.write("// generated by docs/build/export_page_models.py\nwindow.EO_PAGE = " + json.dumps(payload, separators=(",", ":")) + ";\n")
print("wrote models.js", os.path.getsize(os.path.join(HERE, "..", "assets", "models.js")) // 1024, "KB")
