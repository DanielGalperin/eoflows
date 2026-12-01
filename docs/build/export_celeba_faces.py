"""Page assets for the chapter "EOFlows on faces": data samples, entropy spectra for several lambda, archetypes.

Needs the original FrEIA checkpoints and training code, which are not part of this repository.
Usage: EOFLOWS_ORIG_SRC=... EOFLOWS_CELEBA_RUNS=... EOFLOWS_CELEBA_DATA=... python export_celeba_faces.py cuda:0
Writes docs/assets/celeba_samples.png, celeba_spectra.json and celeba_traversals.js (the viewer's frames as an inline PNG).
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
MODELS = {"0": "qlu_nf_s103", "1": "qlu_lam1.0_s103"}                     # seed 103, 300 epochs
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
ranks = np.arange(1, 2353)                                       # every coordinate
spectra = {}
for lam, name in MODELS.items():
    f = load(name)
    _, order, H = eo.entropy_order(f, Xn[:256].to(dev), batch_size=8)     # 256 held-out images
    Hs = torch.sort(H.cpu(), descending=True).values.numpy()
    spectra[lam] = [round(float(Hs[r - 1]), 3) for r in ranks]
    print("lambda", lam, "H[0] %.2f H[99] %.2f H[-1] %.2f" % (Hs[0], Hs[99], Hs[-1]), round(time.time() - t0), "s", flush=True)
    if lam == "1":
        f1, order1, H1 = f, order, H
    else:
        del f; torch.cuda.empty_cache()
Xtn = Xtr + SIG * torch.randn(Xtr.shape, generator=g)
ev, U = torch.linalg.eigh(torch.cov(Xtn.t().double())); ev, U = ev.flip(0).clamp_min(1e-12), U.flip(1)
Hp = (0.5 * torch.log(2 * math.pi * math.e * ev)).numpy()
spectra["pca"] = [round(float(Hp[r - 1]), 3) for r in ranks]
json.dump({"ranks": ranks.tolist(), "spectra": spectra, "floor": round(eo.noise_floor(SIG), 4), "sigma": SIG},
          open(os.path.join(OUT, "celeba_spectra.json"), "w"))

# ---------------- traversals of the 200 highest-entropy coordinates of lambda = 1 (viewer): z_i = -4, -3, ..., +4
K, ZS = 200, torch.arange(-4.0, 4.01, 1.0)
rows, ents = [], []
with torch.no_grad():
    for k in range(K):
        i = order1[k].item()
        z = torch.zeros(len(ZS), 2352, device=dev); z[:, i] = ZS.to(dev)
        x = f1.inverse(z).reshape(len(ZS), 3, 28, 28).cpu()
        rows.append(np.concatenate([to_img(t) for t in x], 1))           # one row per coordinate, frames left to right
        ents.append(round(float(H1[i]), 3))
CACHE = os.path.join(os.path.dirname(os.path.abspath(__file__)), "cache"); os.makedirs(CACHE, exist_ok=True)
Image.fromarray(np.concatenate(rows, 0)).save(os.path.join(CACHE, "celeba_traversals.png"), optimize=True)
# PCA tab of the viewer: mean face and the first 200 components c_i = 4 sqrt(lambda_i) u_i (frame at z: mean + z/4 c_i),
# each component stored as 0.5 + c / (2 m_i) in [0, 1] with its scale m_i = max|c_i|
mean = Xtn.mean(0).double()
comps = (4 * ev[:K].sqrt()[None, :] * U[:, :K]).t()                    # [K, 2352]
for i in range(K):                                                      # sign: the component brightens the image on average
    if comps[i].sum() < 0: comps[i] = -comps[i]
m = comps.abs().max(1).values
rows_p = [to_img(mean.float().reshape(3, 28, 28))] + [to_img((0.5 + comps[i] / (2 * m[i])).float().reshape(3, 28, 28)) for i in range(K)]
Image.fromarray(np.concatenate(rows_p, 0)).save(os.path.join(CACHE, "celeba_pca.png"), optimize=True)
pca_ent = [round(float(0.5 * math.log(2 * math.pi * math.e * ev[i])), 3) for i in range(K)]

import base64                                            # the page reads the atlases from a script (works also from file://)
b64 = lambda f: "data:image/png;base64," + base64.b64encode(open(os.path.join(CACHE, f), "rb").read()).decode()
with open(os.path.join(OUT, "celeba_traversals.js"), "w") as fh:
    fh.write("// generated by docs/build/export_celeba_faces.py\nwindow.EO_TRAV = " +
             json.dumps({"z": ZS.tolist(), "entropy": ents, "png": b64("celeba_traversals.png"),
                         "pca": {"entropy": pca_ent, "scale": [round(float(v), 5) for v in m], "png": b64("celeba_pca.png")}},
                        separators=(",", ":")) + ";\n")
print("done", round(time.time() - t0), "s", flush=True)
