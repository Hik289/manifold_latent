"""Periodic textures (Brodatz album, USC-SIPI volume 1): inpaint a 128 x 128 patch from a random quarter of its pixels.

Model: 2-D Fourier features with m learnable frequency vectors, read out linearly (2-D harmonic regression, --head
linear) or through a two-layer GELU network (--head mlp).  Score: PSNR (dB) on the held-out pixels.

python experiments/texture.py --image 1.5.02 --opt harp --epochs 2000
"""
from __future__ import annotations

import argparse
import math
import os
import sys

import numpy as np
import torch
import torch.nn as nn
from PIL import Image

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
from harp import HARP, FourierBlock  # noqa: E402
from harp.periodogram import frequency_grid, local_peaks, periodogram  # noqa: E402
from experiments.common import JsonLog, lr_at, make_optimizer, set_lr, set_threads, train_step  # noqa: E402

DATA = os.environ.get("HARP_DATA", os.path.join(os.path.dirname(__file__), "..", "data"))
TEX = os.path.join(DATA, "textures", "textures")


def load_patch(name: str, size: int = 128):
    im = Image.open(os.path.join(TEX, name + ".tiff")).convert("L")
    a = np.asarray(im, dtype=np.float64) / 255.0
    if a.shape[0] >= 1024:                                  # 1024^2 scans: 2x2 average to the 512^2 resolution
        a = a.reshape(a.shape[0] // 2, 2, a.shape[1] // 2, 2).mean((1, 3))
    c0, c1 = (a.shape[0] - size) // 2, (a.shape[1] - size) // 2
    return a[c0:c0 + size, c1:c1 + size]


def make_split(patch, frac: float = 0.25, val: bool = False, split_gen: int = 0):
    H, W = patch.shape
    yy, xx = np.meshgrid(np.linspace(-1, 1, H), np.linspace(-1, 1, W), indexing="ij")
    X = np.stack([yy.ravel(), xx.ravel()], 1)
    Y = patch.ravel()
    Y = (Y - Y.mean()) / (Y.std() + 1e-12)
    rng = np.random.RandomState(777 + split_gen)
    perm = rng.permutation(len(Y))
    k = int(frac * len(Y))
    tr, te = perm[:k], perm[k:]
    if val:                                                  # hold out a quarter of the training pixels
        kk = int(0.75 * k)
        tr, te = tr[:kk], tr[kk:]
    T = lambda a: torch.tensor(a, dtype=torch.float32)
    return (T(X[tr]), T(Y[tr]).unsqueeze(1)), (T(X[te]), T(Y[te]).unsqueeze(1)), (H, W)


class FourierNet(nn.Module):
    def __init__(self, m: int, head: str, width: int, sigma: float):
        super().__init__()
        c = 1 if head == "linear" else width
        self.block = FourierBlock(2, m, c, groups=1, kind="pair", sigma=sigma)
        self.head = None if head == "linear" else nn.Sequential(nn.GELU(), nn.Linear(width, width), nn.GELU(),
                                                                nn.Linear(width, 1))

    def forward(self, x):
        h = self.block(x.unsqueeze(1)).squeeze(1)
        return h if self.head is None else self.head(h)


def psnr(pred, y, peak: float):
    mse = float(((pred - y) ** 2).mean())
    return 10 * math.log10(peak ** 2 / max(mse, 1e-30))


def fft_init(model, x, y, k, nu_max):
    grid = frequency_grid(x, nu_max=nu_max, oversample=1.0, max_points=40000)
    p, _ = periodogram(x, y - y.mean(), grid)
    ray = 2 * math.pi / 2.0
    peaks = local_peaks(p, grid, radius=ray)[:k]
    with torch.no_grad():
        for i, pi in enumerate(peaks.tolist()):
            model.block.weight[0, i] = grid[pi] / model.block.omega0


def run(args):
    set_threads(args.threads)
    patch = load_patch(args.image, args.size)
    (xtr, ytr), (xte, yte), (H, W) = make_split(patch, args.frac, val=bool(args.val))
    peak = float(torch.cat([ytr, yte]).max() - torch.cat([ytr, yte]).min())
    nyq = math.pi * (args.size - 1) / 2.0                     # rad per unit along each axis
    torch.manual_seed(args.init)
    model = FourierNet(args.m, args.head, args.width, sigma=args.sigma * nyq)
    if args.opt in ("adam_fft", "adam_twospeed", "harp_fft"):
        fft_init(model, xtr, ytr, k=min(args.m, args.fft_k), nu_max=nyq)
    kw = {}
    if args.opt in ("harp", "harp_fft"):
        kw = dict(freq_lr=args.freq_lr, trust=args.trust, exit_every=args.exit_every,
                  exit_stop=int(args.exit_until * args.epochs), nu_max=nyq, exit_alpha=args.exit_alpha,
                  park_alpha=args.park_alpha, floor=0.0, nuisance_degree=0, exit_max=args.exit_max,
                  grid_max_points=40000, oversample=1.0,
                  exit_init="ls" if args.head == "linear" else "zero")
    opt = make_optimizer(args.opt, model, args.lr, wd=args.wd, **kw)
    log = JsonLog(args.out)
    for ep in range(args.epochs):
        set_lr(opt, lr_at(ep, args.epochs, args.lr, warmup=args.warmup, schedule=args.schedule), args.lr)
        model.train()

        def loss_fn():
            pred = model(xtr)
            return ((pred - ytr) ** 2).mean(), pred
        loss = train_step(opt, model, loss_fn)
        if not math.isfinite(loss):
            break
        if ep % max(1, args.epochs // 20) == 0 or ep == args.epochs - 1:
            model.eval()
            with torch.no_grad():
                log.add(epoch=ep, train=loss, test_psnr=psnr(model(xte), yte, peak))
    model.eval()
    with torch.no_grad():
        tr, te = psnr(model(xtr), ytr, peak), psnr(model(xte), yte, peak)
    summary = dict(image=args.image, opt=args.opt, head=args.head, lr=args.lr, wd=args.wd, train_psnr=tr,
                   test_psnr=te if math.isfinite(te) else -100.0, val=args.val,
                   exits=opt.fstate[0].get("exits", 0) if isinstance(opt, HARP) else 0)
    log.save(**summary)
    if args.save_pred:                                      # prediction on the full patch, frequencies, amplitudes
        with torch.no_grad():
            yy, xx = np.meshgrid(np.linspace(-1, 1, H), np.linspace(-1, 1, W), indexing="ij")
            full = model(torch.tensor(np.stack([yy.ravel(), xx.ravel()], 1), dtype=torch.float32)).view(H, W)
            b = model.block
            w = b.r_weight.detach()[0]
            amp = (w[: b.m] ** 2 + w[b.m:] ** 2).sum(1).sqrt() if b.kind == "pair" else w.abs().sum(1)
        np.savez(args.save_pred, pred=full.numpy(), freq=b.effective_frequencies()[0].numpy(), amp=amp.numpy(),
                 train_psnr=tr, test_psnr=summary["test_psnr"])
    print(f"{args.image:8s} {args.head:6s} {args.opt:13s} lr={args.lr:g} wd={args.wd:g} train {tr:.2f} dB "
          f"test {te:.2f} dB exits={summary['exits']}")
    return summary


def parser():
    p = argparse.ArgumentParser()
    p.add_argument("--image", default="1.5.02")
    p.add_argument("--opt", default="harp")
    p.add_argument("--head", default="linear", choices=["linear", "mlp"])
    p.add_argument("--epochs", type=int, default=2000)
    p.add_argument("--lr", type=float, default=1e-2)
    p.add_argument("--freq_lr", type=float, default=None)
    p.add_argument("--wd", type=float, default=0.0)
    p.add_argument("--m", type=int, default=128)
    p.add_argument("--width", type=int, default=128)
    p.add_argument("--size", type=int, default=128)
    p.add_argument("--frac", type=float, default=0.25)
    p.add_argument("--sigma", type=float, default=0.1, help="initial frequency std as a fraction of Nyquist")
    p.add_argument("--fft_k", type=int, default=64)
    p.add_argument("--trust", type=float, default=0.25)
    p.add_argument("--exit_every", type=int, default=50)
    p.add_argument("--exit_until", type=float, default=0.75)
    p.add_argument("--exit_alpha", type=float, default=1e-3)
    p.add_argument("--exit_max", type=int, default=16)
    p.add_argument("--park_alpha", type=float, default=0.5)
    p.add_argument("--warmup", type=int, default=0)
    p.add_argument("--schedule", default="cosine")
    p.add_argument("--val", type=int, default=0)
    p.add_argument("--init", type=int, default=0)
    p.add_argument("--threads", type=int, default=1)
    p.add_argument("--save_pred", default=None)
    p.add_argument("--out", default=None)
    return p


if __name__ == "__main__":
    run(parser().parse_args())
