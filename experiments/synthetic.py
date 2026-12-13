"""Synthetic hidden periodicities: a few sinusoids sampled at irregular times, extrapolated beyond the training window.

python experiments/synthetic.py --opt harp --epochs 2000
"""
from __future__ import annotations

import argparse
import math
import os
import sys

import torch

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
from harp import HARP, HarmonicRegression  # noqa: E402
from experiments.common import JsonLog, lr_at, make_optimizer, set_lr, set_threads  # noqa: E402
from harp.periodogram import frequency_grid, periodogram  # noqa: E402


def make_data(n=600, noise=0.1, freqs=(23.0, 57.0, 131.0), amps=(1.0, 0.5, 0.25), split=0.6, gen=0):
    g = torch.Generator().manual_seed(gen)
    t = torch.sort(torch.rand(n, generator=g) * 2 - 1).values
    phases = torch.rand(len(freqs), generator=g) * 2 * math.pi
    y = 0.3 * t.clone()
    for f, a, p in zip(freqs, amps, phases):
        y = y + a * torch.sin(f * t + p)
    y = y + noise * torch.randn(n, generator=g)
    tr = t <= split
    return (t[tr].unsqueeze(1), y[tr].unsqueeze(1)), (t[~tr].unsqueeze(1), y[~tr].unsqueeze(1))


def fft_init(model, x, y, k):
    """Baseline helper: put the first k frequencies at the top periodogram peaks of the (detrended) training data."""
    A = torch.cat([torch.ones_like(x), x], 1)
    coef = torch.linalg.lstsq(A, y).solution
    r = y - A @ coef
    grid = frequency_grid(x, nu_max=math.pi / float((x[1:] - x[:-1]).median()), oversample=4.0)
    p, _ = periodogram(x, r, grid)
    ray = 2 * math.pi / float(x.max() - x.min())
    from harp.periodogram import local_peaks
    peaks = local_peaks(p, grid, radius=ray)[:k]
    with torch.no_grad():
        for i, pi in enumerate(peaks.tolist()):
            model.block.weight[0, i] = grid[pi] / model.block.omega0


def run(args):
    set_threads(args.threads)
    torch.manual_seed(args.init)
    if args.hard:
        (xtr, ytr), (xte, yte) = make_data(noise=args.noise, gen=args.data, freqs=(23.0, 41.0, 57.0, 96.0, 131.0, 207.0),
                                           amps=(1.0, 0.5, 0.3, 0.2, 0.15, 0.1), n=args.n)
    else:
        (xtr, ytr), (xte, yte) = make_data(noise=args.noise, gen=args.data, n=args.n)
    model = HarmonicRegression(1, args.m, out=1, hidden=args.hidden, kind="pair", sigma=args.sigma)
    if args.opt == "adam_fft":
        fft_init(model, xtr, ytr, k=min(args.m, 8))
    kw = {}
    if args.opt == "harp":
        kw = dict(freq_lr=args.freq_lr, mode=args.mode, trust=args.trust, exit_every=args.exit_every,
                  damping=args.damping, exit_stop=int(args.exit_until * args.epochs),
                  centre=bool(args.centre), exit_floor=args.exit_floor, partial=bool(args.partial),
                  floor=args.floor, park_alpha=args.park_alpha)
    opt = make_optimizer(args.opt, model, args.lr, wd=args.wd, **kw)
    opt.debug = bool(args.debug)
    log = JsonLog(args.out)
    for ep in range(args.epochs):
        lr = lr_at(ep, args.epochs, args.lr, warmup=args.warmup, schedule=args.schedule)
        set_lr(opt, lr, args.lr)
        model.train()
        pred = model(xtr)
        loss = ((pred - ytr) ** 2).mean()
        opt.zero_grad(set_to_none=True)
        if isinstance(opt, HARP):
            loss.backward(retain_graph=True)
            opt.probe(pred)
            opt.step()
            if opt.wants_exit():
                opt.exit_scan()
        else:
            loss.backward()
            opt.step()
        if ep % max(1, args.epochs // 20) == 0 or ep == args.epochs - 1:
            model.eval()
            with torch.no_grad():
                te = float(((model(xte) - yte) ** 2).mean())
            log.add(epoch=ep, train=float(loss), test=te)
    model.eval()
    with torch.no_grad():
        te = float(((model(xte) - yte) ** 2).mean())
        tr = float(((model(xtr) - ytr) ** 2).mean())
    fr = model.block.effective_frequencies()[0, :, 0].abs()
    summary = dict(opt=args.opt, train_mse=tr, test_mse=te,
                   exits=opt.fstate[0].get("exits", 0) if isinstance(opt, HARP) else 0,
                   returns=opt.fstate[0].get("returns", 0) if isinstance(opt, HARP) else 0)
    log.save(**summary)
    print(f"{args.opt:14s} train {tr:.4f} test {te:.4f}  freqs(top-amp) ", end="")
    w = model.block.r_weight.detach()[0]
    amp = (w[: args.m] ** 2 + w[args.m:] ** 2).sum(1).sqrt()
    top = torch.argsort(amp, descending=True)[:5]
    print(", ".join(f"{float(fr[i]):.1f}({float(amp[i]):.2f})" for i in top),
          f" live={int((amp > 0).sum())} exits={summary['exits']} returns={summary['returns']}")
    return summary


def parser():
    p = argparse.ArgumentParser()
    p.add_argument("--opt", default="harp")
    p.add_argument("--epochs", type=int, default=2000)
    p.add_argument("--lr", type=float, default=1e-2)
    p.add_argument("--freq_lr", type=float, default=None)
    p.add_argument("--mode", default="adam")
    p.add_argument("--trust", type=float, default=0.25)
    p.add_argument("--damping", type=float, default=1e-2)
    p.add_argument("--exit_every", type=int, default=50)
    p.add_argument("--m", type=int, default=16)
    p.add_argument("--hidden", type=int, default=0)
    p.add_argument("--sigma", type=float, default=10.0)
    p.add_argument("--noise", type=float, default=0.1)
    p.add_argument("--warmup", type=int, default=0)
    p.add_argument("--schedule", default="cosine")
    p.add_argument("--data", type=int, default=0)
    p.add_argument("--init", type=int, default=0)
    p.add_argument("--threads", type=int, default=1)
    p.add_argument("--hard", type=int, default=0)
    p.add_argument("--exit_until", type=float, default=0.75)
    p.add_argument("--centre", type=int, default=1)
    p.add_argument("--wd", type=float, default=0.0)
    p.add_argument("--exit_floor", type=float, default=1.0)
    p.add_argument("--partial", type=int, default=1)
    p.add_argument("--floor", type=float, default=1.0)
    p.add_argument("--park_alpha", type=float, default=0.5)
    p.add_argument("--n", type=int, default=600)
    p.add_argument("--debug", type=int, default=0)
    p.add_argument("--out", default=None)
    return p


if __name__ == "__main__":
    run(parser().parse_args())
