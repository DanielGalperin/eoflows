# Reproducing the CelebA experiments

Scripts for the fully connected EOFlows on CelebA at 28 × 28 (D = 2352). They use the `eoflows` package and follow the recipe of
the paper exactly.

## 1. Data

Download aligned CelebA (`img_align_celeba/` and `list_eval_partition.csv`, e.g. from the CelebA website or Kaggle), then

```bash
python prepare_celeba.py --celeba /path/to/celeba --out data/
```

This writes `celeba28_{train,val,test}_uint8.npy`. Preprocessing: center crop 178, a 112 × 112 face crop at (33, 43), Lanczos
resize to 28 × 28, channel-first. It reproduces the arrays used for the paper bit for bit.

## 2. Training

```bash
python train_celeba.py --data data/ --lam 1.0 --seed 103 --epochs 300 --out runs/eoflow_lam1_s103
```

| setting | value |
|---|---|
| flow | 12 affine coupling blocks, MLPs 1176 → 1024 → 1024 → 2352 (ReLU), 12 learnable QLU mixings, 245M parameters |
| objective | `−log-likelihood + λ · L_H`, one random Jacobian column per sample |
| noise inflation | σ = 0.05 on [0, 1] pixels, fresh every batch |
| optimizer | schedule-free AdamW, lr 6·10⁻⁴, 100 warm-up steps, batch 512, float32 (no TF32) |
| saved weights | the schedule-free average (`model.pt`), as in the paper |
| speed | 56 s per epoch on one RTX 4090 (7.7 GB), i.e. about 5 h for 300 epochs |

Runs of the paper: EOFlows at λ ∈ {0.01, 0.1, 1, 3, 10} and the plain flow (λ = 0), seeds 103–108, 100 / 300 / 500 epochs.
A smoke test of this script against the original training run gives the same first two epochs (NLL/D −1.063 and −1.1995
against −1.045 and −1.1994; L_H/D 0.099 and 0.034 against 0.114 and 0.041).

Models trained with the original FrEIA-based code load with `eoflows.compat.from_freia`.

## 3. Evaluation

```bash
python evaluate.py --data data/ --runs runs/eoflow_lam1_s103 runs/eoflow_lam1_s105 runs/eoflow_lam1_s106
```

For each run: held-out NLL/D and Hadamard gap L_H/D on noise-inflated validation images (the density the flow models), and, at
clean training images, the manifold-entropy spectrum with the noise floor and ENZ sparsity of the 300 highest-entropy coordinates.
For each pair of runs: the stability protocol at the same clean training images, that is, polar factors of the full decoder
Jacobians at 256 images, Hungarian matching, and the count of matched values ≥ 0.5. The architecture is read from each run's
`config.json`; `train_celeba.py --final_mixings 4` trains the variant with four final QLU maps (see `fc_flow`). Definitions are in the paper's
appendix "Jacobian-based metrics" and in `eoflows/metrics.py`.

## Not included

The baselines of the paper (nested-dropout flows, β-VAE, β-TCVAE, FactorVAE, DIP-VAE) and the figure scripts are not part of
this folder yet.
