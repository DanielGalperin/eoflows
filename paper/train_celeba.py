"""Train an EOFlow on CelebA 28x28 with the recipe of the paper.

    python train_celeba.py --data data/ --lam 1.0 --seed 103 --epochs 100 --out runs/eoflow_lam1_s103

Recipe: fully connected flow (12 affine coupling blocks, MLPs 1176 -> 1024 -> 1024 -> 2352, ReLU, 12 learnable QLU
mixings, 245M parameters), noise inflation sigma = 0.05 on [0, 1] pixels, batch 512, schedule-free AdamW (lr 6e-4,
100 warm-up steps; pip install schedulefree), float32, one random Jacobian column per sample.  The paper reports the
schedule-free *averaged* weights, which this script saves as model.pt.  One epoch takes about 1 min on an RTX 4090
(B = 512: 169 ms per step with the Hadamard term, 7.7 GB).  Resumes from latest.pt in --out.
"""
import argparse, json, math, os, time
import numpy as np
import torch
import eoflows as eo

ap = argparse.ArgumentParser()
ap.add_argument("--data", default="data"); ap.add_argument("--out", required=True)
ap.add_argument("--lam", type=float, default=1.0); ap.add_argument("--sigma", type=float, default=0.05)
ap.add_argument("--epochs", type=int, default=100); ap.add_argument("--seed", type=int, default=103)
ap.add_argument("--batch", type=int, default=512); ap.add_argument("--lr", type=float, default=6e-4)
ap.add_argument("--blocks", type=int, default=12); ap.add_argument("--width", type=int, default=1024)
ap.add_argument("--mixing", default="qlu"); ap.add_argument("--device", default="cuda")
ap.add_argument("--final_mixings", type=int, default=1, help="stacked QLU maps at the latent end (paper: 1; see fc_flow)")
ap.add_argument("--optimizer", default="schedulefree", choices=["schedulefree", "adam"])
args = ap.parse_args()
os.makedirs(args.out, exist_ok=True)
torch.backends.cuda.matmul.allow_tf32 = False          # the Hadamard term needs full float32
torch.manual_seed(args.seed); np.random.seed(args.seed)
dev = torch.device(args.device)
X = torch.from_numpy(np.load(os.path.join(args.data, "celeba28_train_uint8.npy"))).to(dev)      # uint8 on the GPU, 380 MB
N, D = X.shape
flow = eo.fc_flow(D, blocks=args.blocks, width=args.width, mixing=args.mixing, seed=args.seed,
                   final_mixings=args.final_mixings).to(dev)
if args.optimizer == "schedulefree":
    import schedulefree
    opt = schedulefree.AdamWScheduleFree(flow.parameters(), lr=args.lr, warmup_steps=100)
else:
    opt = torch.optim.Adam(flow.parameters(), lr=args.lr)
start, hist = 0, []
ckpt = os.path.join(args.out, "latest.pt")
if os.path.exists(ckpt):
    st = torch.load(ckpt, map_location=dev)
    flow.load_state_dict(st["model"]); opt.load_state_dict(st["opt"]); start, hist = st["epoch"], st["hist"]
    torch.set_rng_state(st["rng"])
    if "cuda_rng" in st and dev.type == "cuda": torch.cuda.set_rng_state(st["cuda_rng"], dev)   # noise and permutations are drawn on the GPU
    print("resumed at epoch", start)
else:
    eo.init_actnorm(flow, X[torch.randperm(N, device=dev)[:4096]].float() / 255 + args.sigma * torch.randn(4096, D, device=dev))
json.dump(vars(args), open(os.path.join(args.out, "config.json"), "w"), indent=1)
steps = N // args.batch
for ep in range(start, args.epochs):
    flow.train()
    if hasattr(opt, "train"): opt.train()
    perm, t0, acc = torch.randperm(N, device=dev), time.time(), torch.zeros(3, device=dev)
    for s in range(steps):
        x = X[perm[s * args.batch:(s + 1) * args.batch]].float() / 255
        x = x + args.sigma * torch.randn_like(x)
        out = eo.eoflow_loss(flow, x, lam=args.lam)
        opt.zero_grad(set_to_none=True); out.loss.backward(); opt.step()
        acc += torch.stack([out.loss.detach(), out.nll, out.hadamard])
    loss, nll, had = (acc / steps).tolist(); hist.append(dict(epoch=ep + 1, loss=loss, nll=nll, hadamard=had, sec=time.time() - t0))
    print(f"epoch {ep + 1}/{args.epochs}  NLL/D {nll:.4f}  L_H/D {had:.4f}  {time.time() - t0:.0f} s", flush=True)
    torch.save({"model": flow.state_dict(), "opt": opt.state_dict(), "epoch": ep + 1, "hist": hist, "rng": torch.get_rng_state(),
                "cuda_rng": torch.cuda.get_rng_state(dev) if dev.type == "cuda" else None}, ckpt)
flow.eval()
if hasattr(opt, "eval"): opt.eval()                     # swap in the schedule-free average
torch.save(flow.state_dict(), os.path.join(args.out, "model.pt"))
json.dump(hist, open(os.path.join(args.out, "history.json"), "w"))
print("saved", os.path.join(args.out, "model.pt"))
