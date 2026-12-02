"""A minimal training loop for EOFlows."""
from __future__ import annotations

import math
import time

import torch

from .entropy import EntropyTracker
from .flows import Flow, init_actnorm
from .loss import eoflow_loss

__all__ = ["fit", "fit_cached"]


def fit(flow: Flow, data: torch.Tensor, lam: float = 1.0, sigma: float = 0.05, epochs: int = 100,
        batch_size: int = 128, lr: float = 1e-3, warmup: int = 100, grad_clip: float | None = None,
        weight_decay: float = 0.0, device: str | torch.device | None = None,
        track_entropy: bool = True, snapshot_every: int = 1, log_every: int = 0, seed: int | None = None,
        callback=None, cond: torch.Tensor | None = None, optimizer: str = "schedulefree", schedule: str = "cosine") -> dict:
    """Train ``flow`` on ``data`` (a tensor ``[N, D]``) with the EOFlow objective.

    lam:      weight of the Hadamard regularizer, expressivity against orthogonality.  1 is the sweet spot; above 1 the
              model approaches PCA, below about 0.01 it is a plain normalizing flow (0 exactly).
    sigma:    noise inflation; every batch gets fresh Gaussian noise of this standard deviation (data scaled to order one).
              Start as large as possible, count the latents above the noise floor, then lower it (e.g. halve it) and check
              that similar features are learned; too small a ``sigma`` lets some latents get stuck in training.
    cond:     conditions ``[N, cond_dim]`` for a conditional flow (e.g. one-hot labels), row-aligned with ``data``.
    seed:     seeds the batches, the noise and the ActNorm initialisation; the initial weights come from ``fc_flow(seed=...)``,
              so pass a seed to both for a reproducible run.
    optimizer: ``"schedulefree"`` (default: schedule-free AdamW with ``warmup`` steps, as in the paper's CelebA runs;
              the averaged weights are swapped in at the end) or ``"adam"`` (with ``schedule``).  On MNIST the
              schedule-free average beat Adam with a cosine schedule and clearly beat Adam at a constant lr.
    schedule: for Adam only, ``"cosine"`` (decay to zero) or ``"constant"`` (full lr), both after ``warmup`` linear steps.
    grad_clip: maximal gradient norm, or ``None`` (default, no clipping).

    Returns a history dict with per-epoch ``loss``, ``nll`` and ``hadamard`` (all per dimension),
    and the running per-latent entropy estimates ``entropy`` [snapshots, D] (``None`` without ``track_entropy`` or for
    ``lam = 0``, where no Jacobian columns are sampled).  All of these are
    measured on the training weights; with schedule-free AdamW the returned (averaged) model can lag behind them early
    in training.
    """
    device = torch.device(device) if device is not None else data.device
    if seed is not None:
        torch.manual_seed(seed)
    flow.to(device)
    data = data.to(device)
    cond = None if cond is None else cond.to(device)
    N, D = data.shape
    i0 = torch.randperm(N, device=device)[:min(N, 4096)]
    x0 = data[i0] + sigma * torch.randn_like(data[i0])     # initialise on noise-inflated data, as it is seen in training
    init_actnorm(flow, x0, None if cond is None else cond[i0])
    params = [p for p in flow.parameters() if p.requires_grad]
    if optimizer == "schedulefree":
        import schedulefree
        opt = schedulefree.AdamWScheduleFree(params, lr=lr, warmup_steps=warmup, weight_decay=weight_decay)
        opt.train()
    elif optimizer == "adam":
        opt = torch.optim.Adam(params, lr=lr, weight_decay=weight_decay)
    else:
        raise ValueError(optimizer)
    steps_per_epoch = max(1, N // batch_size)
    total = epochs * steps_per_epoch

    def lr_factor(step):
        if step < warmup:
            return (step + 1) / warmup
        if schedule == "constant":
            return 1.0
        return 0.5 * (1 + math.cos(math.pi * (step - warmup) / max(1, total - warmup)))

    sched = torch.optim.lr_scheduler.LambdaLR(opt, lr_factor) if optimizer == "adam" else None
    tracker = EntropyTracker(D) if track_entropy and lam != 0 else None
    hist = {"loss": [], "nll": [], "hadamard": [], "entropy": [], "time": []}
    t0 = time.time()
    flow.train()
    for ep in range(epochs):
        perm = torch.randperm(N, device=device)
        sums = torch.zeros(3, device=device)
        for s in range(steps_per_epoch):
            idx = perm[s * batch_size:(s + 1) * batch_size]
            x, c = data[idx], (None if cond is None else cond[idx])
            if sigma > 0:
                x = x + sigma * torch.randn_like(x)
            out = eoflow_loss(flow, x, lam=lam, c=c)
            opt.zero_grad(set_to_none=True)
            out.loss.backward()
            if grad_clip is not None:
                torch.nn.utils.clip_grad_norm_(flow.parameters(), grad_clip)
            opt.step()
            if sched is not None:
                sched.step()
            sums += torch.stack([out.loss.detach(), out.nll, out.hadamard])
            if tracker is not None:
                tracker.update(out.index, out.log_norm, out.z)        # quantities the loss computed anyway, on the device
        loss, nll, had = (sums / steps_per_epoch).tolist()
        hist["loss"].append(loss); hist["nll"].append(nll); hist["hadamard"].append(had)
        hist["time"].append(time.time() - t0)
        if tracker is not None and (ep % snapshot_every == 0 or ep == epochs - 1):
            tracker.snapshot()
        if log_every and (ep % log_every == 0 or ep == epochs - 1):
            print(f"epoch {ep + 1:4d}/{epochs}  loss {loss:.4f}  nll {nll:.4f}  L_H/D {had:.4f}  ({hist['time'][-1]:.0f} s)")
        if callback is not None:
            callback(ep, flow, hist)
    hist["entropy"] = torch.stack(tracker.history) if tracker is not None and tracker.history else None
    if optimizer == "schedulefree":
        opt.eval()                                             # swap in the averaged weights
    flow.eval()
    return hist


def fit_cached(flow: Flow, data: torch.Tensor, path: str, device: str | torch.device | None = None, **kw) -> dict:
    """Like :func:`fit`, but saves the trained weights to ``path`` and loads them instead of training if ``path`` already
    holds a model trained with the same settings and the same architecture.

    The saved file contains the weights, the training settings and the history.  If any setting differs (for example
    ``epochs`` or ``sigma``), the model is trained again and the file overwritten.  The data are not compared: use a new
    ``path`` for new data.  Returns the history.
    """
    import inspect
    import os
    defaults = {k: p.default for k, p in inspect.signature(fit).parameters.items() if p.default is not inspect.Parameter.empty}
    settings = {k: v for k, v in {**defaults, **kw}.items()          # with defaults: a changed default also retrains
                if k != "device" and isinstance(v, (int, float, str, bool, type(None)))}
    arch = [(n, tuple(p.shape)) for n, p in flow.state_dict().items()]
    if os.path.exists(path):
        saved = torch.load(path, map_location="cpu", weights_only=False)
        if saved.get("settings") == settings and saved.get("arch") == arch:
            flow.load_state_dict(saved["state"])
            if device is not None:
                flow.to(device)
            flow.eval()
            print(f"loaded {path} (delete it to train again)")
            return saved["hist"]
        print(f"{path} was trained with other settings: training again")
    hist = fit(flow, data, device=device, **kw)
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    torch.save({"settings": settings, "arch": arch, "hist": hist, "state": {k: v.cpu() for k, v in flow.state_dict().items()}}, path)
    print(f"saved {path}")
    return hist
