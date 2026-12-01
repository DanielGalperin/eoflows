"""Build the CelebA 28x28 arrays used in the paper from the aligned CelebA images.

    python prepare_celeba.py --celeba /path/to/celeba --out data/

/path/to/celeba must contain img_align_celeba/ and list_eval_partition.csv (or .txt), as distributed by the CelebA
authors (also on Kaggle).  Writes celeba28_{train,val,test}_uint8.npy, each [N, 2352] in channel-first order.
Preprocessing as in the paper: center crop 178, face crop of 112x112 at (33, 43), Lanczos resize to 28x28.
"""
import argparse, os
import numpy as np
from PIL import Image

ap = argparse.ArgumentParser()
ap.add_argument("--celeba", required=True); ap.add_argument("--out", default="data"); ap.add_argument("--res", type=int, default=28)
args = ap.parse_args()
os.makedirs(args.out, exist_ok=True)
csv, txt = os.path.join(args.celeba, "list_eval_partition.csv"), os.path.join(args.celeba, "list_eval_partition.txt")
rows = [l.strip().replace(",", " ").split() for l in open(csv if os.path.exists(csv) else txt)]
rows = [r for r in rows if r and r[0].endswith(".jpg")]


IMG = os.path.join(args.celeba, "img_align_celeba")
subdirs = [d for d in os.listdir(IMG) if os.path.isdir(os.path.join(IMG, d))]
if subdirs and not os.path.exists(os.path.join(IMG, rows[0][0])):    # also accept the ImageFolder layout img_align_celeba/<dir>/
    IMG = os.path.join(IMG, subdirs[0])


def load(name):
    im = Image.open(os.path.join(IMG, name)).convert("RGB")
    w, h = im.size; l, t = (w - 178) // 2, (h - 178) // 2            # torchvision CenterCrop(178)
    im = im.crop((l, t, l + 178, t + 178)).crop((33, 43, 33 + 112, 43 + 112)).resize((args.res, args.res), Image.LANCZOS)
    return np.asarray(im, dtype=np.uint8).transpose(2, 0, 1).reshape(-1)  # channel-first, as T.ToTensor


for split, code in (("train", "0"), ("val", "1"), ("test", "2")):
    names = [r[0] for r in rows if r[1] == code]
    arr = np.stack([load(n) for n in names])
    np.save(os.path.join(args.out, f"celeba{args.res}_{split}_uint8.npy"), arr)
    print(split, arr.shape)
