"""Page assets for chapters 7 and 9 from the paper's CelebA checkpoints (lambda = 1, 300 epochs, seeds 103/105/106).

Needs the original FrEIA checkpoints and training code, which are not part of this repository; writes docs/assets/celeba_*.png and
celeba.json.  Usage: EOFLOWS_ORIG_SRC=... EOFLOWS_CELEBA_RUNS=... EOFLOWS_CELEBA_DATA=... python export_celeba_assets.py cuda:0
"""
import json, os, sys, time
import numpy as np, torch
from PIL import Image
REV = os.environ["EOFLOWS_ORIG_SRC"]                          # original training code (sfavg)
sys.path.insert(0, REV)
import sfavg
import eoflows as eo
from eoflows import metrics
from eoflows.compat import from_freia

dev = torch.device(sys.argv[1]); torch.backends.cuda.matmul.allow_tf32 = False
ROOT = os.environ["EOFLOWS_CELEBA_RUNS"]                      # the paper's CelebA runs
RUNS = {103: "qlu_lam1.0_s103/20260905_230545/snapshots/epoch_300.pt", 105: "qlu_lam1.0_s105/20260905_230545/snapshots/helix_ep300.pt",
        106: "qlu_lam1.0_s106/20260905_230545/snapshots/helix_ep300.pt"}
DATA = os.environ["EOFLOWS_CELEBA_DATA"]                      # celeba28_*_uint8.npy (paper/prepare_celeba.py)
OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "assets")
SIG = 0.05
t0 = time.time()
flows = {}
for s, rel in RUNS.items():
    run = os.path.join(ROOT, rel.split("/snapshots")[0])
    _, inn, _ = sfavg.load_averaged(run, torch.device("cpu"), snapshot=os.path.join(ROOT, rel))
    flows[s] = from_freia(inn).to(dev).eval(); del inn
print("loaded", round(time.time() - t0), "s", flush=True)
Xv = torch.from_numpy(np.load(os.path.join(DATA, "celeba28_val_uint8.npy"), mmap_mode="r")[:64].copy()).float().div(255).to(dev)
Xtr = torch.from_numpy(np.load(os.path.join(DATA, "celeba28_train_uint8.npy"), mmap_mode="r")[:20000].copy()).float().div(255)
g = torch.Generator().manual_seed(0)
Xn = (Xv + SIG * torch.randn(Xv.shape, generator=g).to(dev))
orders, Hs = {}, {}
for s, f in flows.items():
    _, orders[s], Hs[s] = eo.entropy_order(f, Xn, batch_size=8)
print("entropies", round(time.time() - t0), "s", flush=True)
# ---------------- chapter 9: features stable in all three seeds
st = {b: metrics.stability_flows(flows[103], flows[b], Xn) for b in (105, 106)}
match = {}
for b, r in st.items():
    rows, cols = r["pairs"]; m = r["matched"]
    match[b] = {int(i): (int(j), float(v)) for i, j, v in zip(rows, cols, m)}
    print(f"103 vs {b}: stable >= 0.5: {metrics.n_stable(m)}", flush=True)
rank103 = {int(l): k for k, l in enumerate(orders[103].tolist())}
stable = [i for i in match[105] if match[105][i][1] >= 0.5 and match[106][i][1] >= 0.5]
stable.sort(key=lambda i: rank103[i])
feats = stable[:8]
vals = torch.tensor([-3.0, 3.0])


@torch.no_grad()
def archetypes(f, i):
    z = torch.zeros(len(vals), 2352, device=dev); z[:, i] = vals.to(dev)
    return f.inverse(z).clamp(0, 1).reshape(len(vals), 3, 28, 28)


tiles, info = [], []
for i in feats:
    row, ref = [], None
    for s, li in ((103, i), (105, match[105][i][0]), (106, match[106][i][0])):
        a = archetypes(flows[s], li)
        d = (a[-1] - a[0]).reshape(-1)
        if ref is None: ref = d
        elif (d @ ref) < 0: a = a.flip(0)                   # align the sign with seed 103
        row.append(a)
    tiles.append(torch.stack(row))                            # [3 seeds, 3 values, 3, 28, 28]
    info.append(dict(latent103=i, entropy_rank103=rank103[i] + 1, matched105=round(match[105][i][1], 3), matched106=round(match[106][i][1], 3)))
T = torch.stack(tiles).cpu().numpy()                          # [8 features, 3 seeds, 2 values (-3, +3), 3, 28, 28]
with torch.no_grad():                                         # the mean face (z = 0) of each seed, shown once on top
    mean = {s: f.inverse(torch.zeros(1, 2352, device=dev)).clamp(0, 1).reshape(3, 28, 28).cpu().numpy() for s, f in flows.items()}
GAP, BW = 8, 2 * 28                                           # transparent gaps between the seeds and below the mean faces
img = np.zeros((28 + GAP + 8 * 28, 3 * BW + 2 * GAP, 4))
for k, s in enumerate((103, 105, 106)):
    x0 = k * (BW + GAP)
    img[:28, x0 + 14:x0 + 42, :3] = mean[s].transpose(1, 2, 0); img[:28, x0 + 14:x0 + 42, 3] = 1
    for r in range(8):
        for v in range(2):
            img[28 + GAP + r * 28:28 + GAP + (r + 1) * 28, x0 + v * 28:x0 + (v + 1) * 28, :3] = T[r, k, v].transpose(1, 2, 0)
            img[28 + GAP + r * 28:28 + GAP + (r + 1) * 28, x0 + v * 28:x0 + (v + 1) * 28, 3] = 1
Image.fromarray((img * 255).round().astype(np.uint8), "RGBA").save(os.path.join(OUT, "celeba_stable.png"))
# ---------------- chapter 7: bottleneck reconstructions and denoising, EOFlow (s105) vs PCA
f, order = flows[105], orders[105]
mu = Xtr.mean(0); U = torch.linalg.eigh(torch.cov((Xtr - mu).t()))[1].flip(1).to(dev); mu = mu.to(dev)
Cs = [10, 30, 100, 300, 2352]
sel = Xv[[1, 5, 9, 14, 22, 30]]; noisy = (sel + 0.1 * torch.randn(sel.shape, generator=torch.Generator().manual_seed(3)).to(dev))
rows = {}
with torch.no_grad():
    for name, xin in (("clean", sel), ("noisy", noisy)):
        rows[name + "_eo"] = [eo.bottleneck(f, xin, c, order) for c in Cs]
        rows[name + "_pca"] = [mu + (xin - mu) @ U[:, :c] @ U[:, :c].t() for c in Cs]
def strip(xs):                                                # one image per C, 6 faces stacked vertically
    return torch.cat([x.clamp(0, 1).reshape(-1, 3, 28, 28).permute(0, 2, 3, 1).reshape(-1, 28, 3) for x in xs], 1)
for name in ("clean", "noisy"):
    src = sel if name == "clean" else noisy
    grid = torch.cat([strip([src]), torch.ones(6 * 28, 4, 3, device=dev), strip(rows[name + "_eo"]), torch.ones(6 * 28, 4, 3, device=dev), strip(rows[name + "_pca"])], 1)
    Image.fromarray((grid.cpu().numpy() * 255).round().astype(np.uint8)).save(os.path.join(OUT, f"celeba_bottleneck_{name}.png"))
mse = {k: [round(((r - (sel if k.startswith("clean") else sel)) ** 2).mean().item(), 5) for r in v] for k, v in rows.items()}
json.dump(dict(features=info, C=Cs, mse_vs_clean=mse,
               n_stable={str(b): metrics.n_stable(r["matched"]) for b, r in st.items()},
               matched_curve={str(b): r["matched"][:300].round(4).tolist() for b, r in st.items()}),
          open(os.path.join(OUT, "celeba.json"), "w"))
print("done", round(time.time() - t0), "s", flush=True)
