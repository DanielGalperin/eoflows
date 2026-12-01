"""Page assets for the chapter "EOFlows on faces": data samples, entropy spectra for several lambda, archetypes.

Needs the original FrEIA checkpoints and training code, which are not part of this repository.
Usage: EOFLOWS_ORIG_SRC=... EOFLOWS_CELEBA_RUNS=... EOFLOWS_CELEBA_DATA=... python export_celeba_faces.py cuda:0
Writes docs/assets/celeba_samples.png, celeba_archetypes.png and celeba_spectra.json.
"""
import glob, json, math, os, sys, time
import numpy as np, torch
from PIL import Image
sys.path.insert(0, os.environ["EOFLOWS_ORIG_SRC"])
import sfavg
import eoflows as eo
from eoflows.compat import from_freia

dev = torch.device(sys.argv[1]); torch.backends.cuda.matmul.allow_tf32 = False
ROOT, DATA = os.environ["EOFLOWS_CELEBA_RUNS"], os.environ["EOFLOWS_CELEBA_DATA"]
OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "assets")
SIG = 0.05
MODELS = {"0": "qlu_nf_s103", "0.1": "qlu_lam0.1_s103", "1": "qlu_lam1.0_s103", "10": "qlu_lam10.0_s103"}   # seed 103, 300 epochs
t0 = time.time()


def load(name):
    run = glob.glob(os.path.join(ROOT, name, "*"))[0]
    snap = os.path.join(run, "snapshots", "epoch_300.pt")
    _, inn, _ = sfavg.load_averaged(run, torch.device("cpu"), snapshot=snap if os.path.exists(snap) else None)
    return from_freia(inn).to(dev).eval()


Xv = torch.from_numpy(np.load(os.path.join(DATA, "celeba28_val_uint8.npy"), mmap_mode="r")[:256].copy()).float().div(255)
Xtr = torch.from_numpy(np.load(os.path.join(DATA, "celeba28_train_uint8.npy"), mmap_mode="r")[:20000].copy()).float().div(255)
g = torch.Generator().manual_seed(0)
Xn = Xv + SIG * torch.randn(Xv.shape, generator=g)


def to_img(x):                                                   # [3, 28, 28] in [0, 1] -> HWC uint8 (clipped for display only)
    return (x.clamp(0, 1).permute(1, 2, 0).numpy() * 255).round().astype(np.uint8)


# ---------------- data samples: clean and noise-inflated
idx = [0, 3, 5, 9, 14, 17, 22, 25, 30, 33, 41, 47]
top = np.concatenate([to_img(Xv[i].reshape(3, 28, 28)) for i in idx], 1)
bot = np.concatenate([to_img(Xn[i].reshape(3, 28, 28)) for i in idx], 1)
gap = np.zeros((6, top.shape[1], 4), np.uint8)
rgba = lambda a: np.concatenate([a, np.full(a.shape[:2] + (1,), 255, np.uint8)], 2)
Image.fromarray(np.concatenate([rgba(top), gap, rgba(bot)], 0), "RGBA").save(os.path.join(OUT, "celeba_samples.png"))

# ---------------- entropy spectra (sorted), log-spaced ranks, plus PCA of the noise-inflated data
ranks = np.unique(np.round(np.logspace(0, math.log10(2352), 260)).astype(int))
spectra = {}
for lam, name in MODELS.items():
    f = load(name)
    _, order, H = eo.entropy_order(f, Xn[:64].to(dev), batch_size=8)
    Hs = torch.sort(H.cpu(), descending=True).values.numpy()
    spectra[lam] = [round(float(Hs[r - 1]), 4) for r in ranks]
    print("lambda", lam, "H[0] %.2f H[99] %.2f H[-1] %.2f" % (Hs[0], Hs[99], Hs[-1]), round(time.time() - t0), "s", flush=True)
    if lam == "1":
        f1, order1, H1 = f, order, H
    else:
        del f; torch.cuda.empty_cache()
Xtn = Xtr + SIG * torch.randn(Xtr.shape, generator=g)
ev = torch.linalg.eigvalsh(torch.cov(Xtn.t().double())).flip(0).clamp_min(1e-12)
Hp = (0.5 * torch.log(2 * math.pi * math.e * ev)).numpy()
spectra["pca"] = [round(float(Hp[r - 1]), 4) for r in ranks]
json.dump({"ranks": ranks.tolist(), "spectra": spectra, "floor": round(eo.noise_floor(SIG), 4), "sigma": SIG},
          open(os.path.join(OUT, "celeba_spectra.json"), "w"))

# ---------------- archetypes of the 16 highest-entropy coordinates of lambda = 1: z = -3, +3, difference
K, PER_ROW, GAP = 16, 4, 6
blocks = []
with torch.no_grad():
    for k in range(K):
        i = order1[k].item()
        z = torch.zeros(2, 2352, device=dev); z[0, i] = -3.0; z[1, i] = 3.0
        x = f1.inverse(z).reshape(2, 3, 28, 28).cpu()
        d = x[1] - x[0]; d = 0.5 + d / (2 * d.abs().max())
        blocks.append(np.concatenate([to_img(x[0]), to_img(x[1]), to_img(d)], 1))
rows = []
for r in range(K // PER_ROW):
    parts = []
    for b in blocks[r * PER_ROW:(r + 1) * PER_ROW]:
        parts += [rgba(b), np.zeros((28, GAP, 4), np.uint8)]
    rows += [np.concatenate(parts[:-1], 1), np.zeros((GAP, sum(p.shape[1] for p in parts[:-1]), 4), np.uint8)]
Image.fromarray(np.concatenate(rows[:-1], 0), "RGBA").save(os.path.join(OUT, "celeba_archetypes.png"))
json.dump({"archetype_entropies": [round(float(H1[order1[k]]), 3) for k in range(K)]}, open(os.path.join(OUT, "celeba_archetypes.json"), "w"))
print("done", round(time.time() - t0), "s", flush=True)
