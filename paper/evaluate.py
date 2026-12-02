"""Evaluate trained CelebA EOFlows with the metrics of the paper.

    python evaluate.py --data data/ --runs runs/eoflow_lam1_s103 runs/eoflow_lam1_s104 ... [--out eval.json]

Per run: held-out NLL/D and L_H/D on noise-inflated validation images (sigma = 0.05, the density the flow models), and, at
clean training images (the Jacobians at the data points), the manifold-entropy spectrum with the noise floor and the ENZ
sparsity of the 300 highest-entropy coordinates.  For every pair of runs: the stability protocol at the same clean training
images (polar factors of the full decoder Jacobians at 256 images, Hungarian matching, count >= 0.5).  The architecture
(blocks, width, mixing, final_mixings) is read from each run's config.json.
"""
import argparse, itertools, json, os
import numpy as np
import torch
import eoflows as eo
from eoflows import metrics

ap = argparse.ArgumentParser()
ap.add_argument("--data", default="data"); ap.add_argument("--runs", nargs="+", required=True)
ap.add_argument("--sigma", type=float, default=0.05); ap.add_argument("--device", default="cuda"); ap.add_argument("--out", default="eval.json")
ap.add_argument("--n_stability", type=int, default=256); ap.add_argument("--n_entropy", type=int, default=256)
args = ap.parse_args()
dev = torch.device(args.device); torch.backends.cuda.matmul.allow_tf32 = False
g = torch.Generator().manual_seed(4321)
Xv = torch.from_numpy(np.load(os.path.join(args.data, "celeba28_val_uint8.npy"))[:10000]).float() / 255
Xv = (Xv + args.sigma * torch.randn(Xv.shape, generator=g)).to(dev)
Xt = torch.from_numpy(np.load(os.path.join(args.data, "celeba28_train_uint8.npy"), mmap_mode="r")[:512].copy()).float().div(255).to(dev)


def load(run):
    cfg = json.load(open(os.path.join(run, "config.json")))
    f = eo.fc_flow(Xt.shape[1], blocks=cfg["blocks"], width=cfg["width"], mixing=cfg["mixing"], seed=cfg["seed"],
                   final_mixings=cfg.get("final_mixings", 1)).to(dev)            # 1 for runs from before the flag
    f.load_state_dict(torch.load(os.path.join(run, "model.pt"), map_location=dev)); return f.eval()


res, flows = {}, {}
for run in args.runs:
    f = flows[run] = load(run)
    with torch.no_grad():
        nll = torch.cat([-f.log_prob(Xv[i:i + 500]) for i in range(0, len(Xv), 500)]).mean().item() / 2352
    lh = metrics.hadamard_gap(metrics.jacobians(f, Xv[:32], batch_size=4)).mean().item()
    _, order, H = eo.entropy_order(f, Xt[:args.n_entropy], batch_size=8)
    enz = metrics.enz(metrics.jacobians(f, Xt, latents=order[:300], batch_size=8)).mean().item()
    res[run] = dict(nll=nll, lh=lh, noise_floor=eo.noise_floor(args.sigma), enz_top300=enz, H=H.tolist())
    print(run, {k: v for k, v in res[run].items() if k != "H"}, flush=True)
pairs = {}
for a, b in itertools.combinations(args.runs, 2):
    st = metrics.stability_flows(flows[a], flows[b], Xt[:args.n_stability])
    pairs[f"{a} | {b}"] = dict(n_stable=metrics.n_stable(st["matched"]), matched=st["matched"][:500].tolist())
    print("stability", a, b, pairs[f"{a} | {b}"]["n_stable"], flush=True)
json.dump({"runs": res, "pairs": pairs}, open(args.out, "w"))
