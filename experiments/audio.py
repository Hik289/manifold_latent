"""Coordinate networks for speech: fit a recording from a random half of its samples and predict the other half.

Model (Fourier-feature network): t -> [cos(nu t), sin(nu t)] with m learnable frequencies -> linear -> GELU ->
linear -> GELU -> linear.  Score: signal-to-noise ratio (dB) on the held-out samples.

python experiments/audio.py --clip 0_george_0 --opt harp --epochs 2000
"""
from __future__ import annotations

import argparse
import math
import os
import sys

import numpy as np
import torch
import torch.nn as nn
from scipy.io import wavfile

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
from harp import HARP, FourierBlock  # noqa: E402
from harp.periodogram import frequency_grid, local_peaks, periodogram  # noqa: E402
from experiments.common import JsonLog, lr_at, make_optimizer, set_lr, set_threads, train_step  # noqa: E402

DATA = os.environ.get("HARP_DATA", os.path.join(os.path.dirname(__file__), "..", "data"))
REC = os.path.join(DATA, "audio", "free-spoken-digit-dataset-master", "recordings")


def load_clip(name: str, frac: float = 0.5, val: bool = False, split_gen: int = 0):
    sr, y = wavfile.read(os.path.join(REC, name + ".wav"))
    y = y.astype(np.float64)
    if y.ndim > 1:
        y = y.mean(1)
    y = y / (np.abs(y).max() + 1e-12)
    n = len(y)
    t = np.linspace(-1.0, 1.0, n)
    rng = np.random.RandomState(4321 + split_gen)
    perm = rng.permutation(n)
    k = int(frac * n)
    tr, te = np.sort(perm[:k]), np.sort(perm[k:])
    if val:                                  # hold out a random quarter of the training samples
        perm2 = rng.permutation(len(tr))
        kk = int(0.75 * len(tr))
        tr, te = np.sort(tr[perm2[:kk]]), np.sort(tr[perm2[kk:]])
    T = lambda a: torch.tensor(a, dtype=torch.float32)
    return (T(t[tr]).unsqueeze(1), T(y[tr]).unsqueeze(1)), (T(t[te]).unsqueeze(1), T(y[te]).unsqueeze(1)), n


class FFN(nn.Module):
    def __init__(self, m: int, width: int, sigma: float):
        super().__init__()
        self.block = FourierBlock(1, m, width, groups=1, kind="pair", sigma=sigma)
        self.head = nn.Sequential(nn.GELU(), nn.Linear(width, width), nn.GELU(), nn.Linear(width, 1))

    def forward(self, t):
        return self.head(self.block(t.unsqueeze(1)).squeeze(1))


def snr(pred, y):
    return float(10 * torch.log10((y ** 2).sum() / ((pred - y) ** 2).sum().clamp_min(1e-30)))


def fft_init(model, x, y, k):
    grid = frequency_grid(x, nu_max=math.pi / float((x[1:] - x[:-1]).median()), oversample=2.0)
    p, _ = periodogram(x, y - y.mean(), grid)
    ray = 2 * math.pi / float(x.max() - x.min())
    peaks = local_peaks(p, grid, radius=ray)[:k]
    with torch.no_grad():
        for i, pi in enumerate(peaks.tolist()):
            model.block.weight[0, i] = grid[pi] / model.block.omega0


def run(args):
    set_threads(args.threads)
    (xtr, ytr), (xte, yte), n = load_clip(args.clip, val=bool(args.val))
    nyq = math.pi * (n - 1) / 2.0                    # Nyquist of the full recording, in rad per unit of t
    torch.manual_seed(args.init)
    model = FFN(args.m, args.width, sigma=args.sigma * nyq)
    if args.opt in ("adam_fft", "adam_twospeed"):
        fft_init(model, xtr, ytr, k=min(args.m, args.fft_k))
    kw = {}
    if args.opt == "harp":
        kw = dict(freq_lr=args.freq_lr, trust=args.trust, exit_every=args.exit_every,
                  exit_stop=int(args.exit_until * args.epochs), nu_max=nyq, exit_alpha=args.exit_alpha,
                  park_alpha=args.park_alpha, floor=0.0, nuisance_degree=0, exit_max=args.exit_max,
                  grid_max_points=20000, oversample=2.0)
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
                log.add(epoch=ep, train=loss, test_snr=snr(model(xte), yte))
    model.eval()
    with torch.no_grad():
        tr, te = snr(model(xtr), ytr), snr(model(xte), yte)
    if not math.isfinite(te):
        te = -100.0
    summary = dict(clip=args.clip, opt=args.opt, lr=args.lr, wd=args.wd, train_snr=tr, test_snr=te, val=args.val,
                   exits=opt.fstate[0].get("exits", 0) if isinstance(opt, HARP) else 0)
    log.save(**summary)
    print(f"{args.clip:16s} {args.opt:13s} lr={args.lr:g} wd={args.wd:g} train {tr:.2f} dB  test {te:.2f} dB "
          f"exits={summary['exits']}")
    return summary


def parser():
    p = argparse.ArgumentParser()
    p.add_argument("--clip", default="0_george_0")
    p.add_argument("--opt", default="harp")
    p.add_argument("--epochs", type=int, default=2000)
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--freq_lr", type=float, default=None)
    p.add_argument("--wd", type=float, default=0.0)
    p.add_argument("--m", type=int, default=128)
    p.add_argument("--width", type=int, default=128)
    p.add_argument("--sigma", type=float, default=0.1, help="initial frequency std as a fraction of Nyquist")
    p.add_argument("--fft_k", type=int, default=64)
    p.add_argument("--trust", type=float, default=0.25)
    p.add_argument("--exit_every", type=int, default=50)
    p.add_argument("--exit_until", type=float, default=0.75)
    p.add_argument("--exit_alpha", type=float, default=1e-3)
    p.add_argument("--exit_max", type=int, default=8)
    p.add_argument("--park_alpha", type=float, default=0.5)
    p.add_argument("--warmup", type=int, default=0)
    p.add_argument("--schedule", default="cosine")
    p.add_argument("--val", type=int, default=0)
    p.add_argument("--init", type=int, default=0)
    p.add_argument("--threads", type=int, default=1)
    p.add_argument("--out", default=None)
    return p


if __name__ == "__main__":
    run(parser().parse_args())
