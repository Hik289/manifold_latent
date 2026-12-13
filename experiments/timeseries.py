"""Classic time series: learn the hidden periodicities on the first 80% and extrapolate the last 20%.

The model is a harmonic regression f(t) = trend(t) + head(FourierBlock(t)) with learnable frequencies; every optimizer
trains the same model for the same number of full-batch epochs.

python experiments/timeseries.py --series AirPassengers --opt harp --epochs 2000
"""
from __future__ import annotations

import argparse
import csv
import json
import math
import os
import sys

import torch

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
from harp import HARP, HarmonicRegression  # noqa: E402
from harp.periodogram import frequency_grid, local_peaks, periodogram  # noqa: E402
from experiments.common import JsonLog, lr_at, make_optimizer, set_lr, set_threads, train_step  # noqa: E402

DATA = os.environ.get("HARP_DATA", os.path.join(os.path.dirname(__file__), "..", "data"))

# name: (file, log-transform, period used only for the seasonal-naive reference)
SERIES = {
    "AirPassengers": ("AirPassengers.csv", True, 12),
    "co2": ("co2_mm_mlo.csv", False, 12),
    "nottem": ("nottem.csv", False, 12),
    "sunspots": ("sunspots.csv", False, 132),
    "sunspot.year": ("sunspot.year.csv", False, 11),
    "lynx": ("lynx.csv", True, 10),
    "UKgas": ("UKgas.csv", True, 4),
    "USAccDeaths": ("USAccDeaths.csv", False, 12),
    "ldeaths": ("ldeaths.csv", False, 12),
    "UKDriverDeaths": ("UKDriverDeaths.csv", False, 12),
    "taylor": ("taylor.csv", False, 336),
    "gas": ("gas.csv", True, 12),
    "wineind": ("wineind.csv", False, 12),
    "a10": ("a10.csv", True, 12),
    "h02": ("h02.csv", True, 12),
    "usmelec": ("usmelec.csv", False, 12),
    "ausbeer": ("ausbeer.csv", False, 4),
    "elecequip": ("elecequip.csv", False, 12),
    "qauselec": ("qauselec.csv", True, 4),
    "JohnsonJohnson": ("JohnsonJohnson.csv", True, 4),
}


def load_series(name: str):
    fname, use_log, period = SERIES[name]
    path = os.path.join(DATA, "timeseries", fname)
    t, y = [], []
    with open(path) as f:
        for row in csv.reader(f):
            if not row or row[0].startswith("#") or not row[0].replace(".", "").replace("-", "").isdigit():
                continue
            if name == "co2":
                v = float(row[3])
                if v < 0:
                    continue
                t.append(float(row[2]))
                y.append(v)
            elif name == "taylor":
                t.append(float(row[0]))
                y.append(float(row[1]))
            else:
                t.append(float(row[1]))
                y.append(float(row[2]))
    t = torch.tensor(t, dtype=torch.float32)
    y = torch.tensor(y, dtype=torch.float32)
    if use_log:
        y = torch.log(y.clamp_min(1e-6))
    return t, y, period


def detrend_degree(x, y, max_degree=3):
    """Polynomial trend degree chosen by BIC on the training window (shared by every optimizer)."""
    n = len(x)
    best, best_bic = 1, float("inf")
    for p in range(1, max_degree + 1):
        A = torch.cat([x ** k for k in range(p + 1)], 1).double()
        res = y.double() - A @ torch.linalg.lstsq(A, y.double()).solution
        bic = n * math.log(float((res ** 2).mean())) + (p + 1) * math.log(n)
        if bic < best_bic:
            best, best_bic = p, bic
    return best


def split(t, y, frac=0.8, max_degree=3):
    """Training window -> [-1, 1]; a polynomial trend (degree by BIC) is fitted on the training window and removed
    from the whole series, then the series is standardised by the training residual scale."""
    n = len(t)
    k = int(round(frac * n))
    t0, t1 = float(t[0]), float(t[k - 1])
    mid, half = 0.5 * (t0 + t1), 0.5 * (t1 - t0)
    x = ((t - mid) / half).unsqueeze(1)
    y = y.unsqueeze(1)
    p = detrend_degree(x[:k], y[:k], max_degree) if max_degree > 0 else 0
    if p > 0:
        A = torch.cat([x ** j for j in range(p + 1)], 1).double()
        coef = torch.linalg.lstsq(A[:k], y[:k].double()).solution
        y = (y.double() - A @ coef).float()
    mu, sd = float(y[:k].mean()), float(y[:k].std())
    z = (y - mu) / sd
    return (x[:k], z[:k]), (x[k:], z[k:])


def fft_init(model, x, y, k):
    """Baseline: put the first k frequencies at the top peaks of the detrended training periodogram."""
    A = torch.cat([torch.ones_like(x), x, x ** 2], 1)
    r = y - A @ torch.linalg.lstsq(A, y).solution
    gaps = (x[1:] - x[:-1]).abs()
    numax = math.pi / float(gaps[gaps > 0].median())
    grid = frequency_grid(x, nu_max=numax, oversample=4.0)
    p, _ = periodogram(x, r, grid)
    ray = 2 * math.pi / float(x.max() - x.min())
    peaks = local_peaks(p, grid, radius=ray)[:k]
    with torch.no_grad():
        for i, pi in enumerate(peaks.tolist()):
            model.block.weight[0, i] = grid[pi] / model.block.omega0


def run(args):
    set_threads(args.threads)
    t, y, period = load_series(args.series)
    if args.val:                                   # model selection: the last part of the training window is held out
        k = int(round(args.train_frac * len(t)))
        t, y = t[:k], y[:k]
    (xtr, ytr), (xte, yte) = split(t, y, args.train_frac, args.detrend)
    torch.manual_seed(args.init)
    gaps = (xtr[1:] - xtr[:-1]).abs()
    nyq = math.pi / float(gaps[gaps > 0].median())
    model = HarmonicRegression(1, args.m, out=1, hidden=args.hidden, kind="pair", sigma=args.sigma * nyq,
                               trend_degree=args.trend)
    if args.opt in ("adam_fft", "adam_twospeed", "harp_fft"):
        fft_init(model, xtr, ytr, k=min(args.m, args.fft_k))
    kw = {}
    if args.opt in ("harp", "harp_fft"):
        kw = dict(freq_lr=args.freq_lr, trust=args.trust, exit_every=args.exit_every,
                  exit_stop=int(args.exit_until * args.epochs), nu_max=nyq, exit_alpha=args.exit_alpha,
                  park_alpha=args.park_alpha)
    opt = make_optimizer(args.opt, model, args.lr, wd=args.wd, **kw)
    log = JsonLog(args.out)
    best = None
    for ep in range(args.epochs):
        set_lr(opt, lr_at(ep, args.epochs, args.lr, warmup=args.warmup, schedule=args.schedule), args.lr)
        model.train()

        def loss_fn():
            pred = model(xtr)
            return ((pred - ytr) ** 2).mean(), pred
        loss = train_step(opt, model, loss_fn)
        if not math.isfinite(loss):
            break
        if ep % max(1, args.epochs // 40) == 0 or ep == args.epochs - 1:
            model.eval()
            with torch.no_grad():
                te = float(((model(xte) - yte) ** 2).mean())
            log.add(epoch=ep, train=loss, test=te)
    model.eval()
    with torch.no_grad():
        tr = float(((model(xtr) - ytr) ** 2).mean())
        te = float(((model(xte) - yte) ** 2).mean())
    if not math.isfinite(te):
        te = float("inf")
    if not math.isfinite(tr):
        tr = float("inf")
    live = int(((model.block.r_weight.detach()[0] ** 2).sum(-1).view(2, -1).sum(0) > 0).sum())
    summary = dict(series=args.series, opt=args.opt, lr=args.lr, wd=args.wd, train_mse=tr, test_mse=te,
                   epochs=args.epochs, val=args.val, live=live,
                   exits=opt.fstate[0].get("exits", 0) if isinstance(opt, HARP) else 0)
    log.save(**summary)
    if args.save_pred:                             # data and forecast on the standardised scale, for figures
        with torch.no_grad():
            b = model.block
            w = b.r_weight.detach()[0]
            amp = (w[: b.m] ** 2 + w[b.m:] ** 2).sum(1).sqrt()
            out = dict(summary, x_train=xtr[:, 0].tolist(), y_train=ytr[:, 0].tolist(), x_test=xte[:, 0].tolist(),
                       y_test=yte[:, 0].tolist(), p_train=model(xtr)[:, 0].tolist(), p_test=model(xte)[:, 0].tolist(),
                       freq=b.effective_frequencies()[0, :, 0].abs().tolist(), amp=amp.tolist())
        os.makedirs(os.path.dirname(os.path.abspath(args.save_pred)), exist_ok=True)
        with open(args.save_pred, "w") as f:
            json.dump(out, f)
    print(f"{args.series:15s} {args.opt:14s} lr={args.lr:g} wd={args.wd:g} train {tr:.4f} test {te:.4f} live={live}")
    return summary


def parser():
    p = argparse.ArgumentParser()
    p.add_argument("--series", default="AirPassengers")
    p.add_argument("--opt", default="harp")
    p.add_argument("--epochs", type=int, default=2000)
    p.add_argument("--lr", type=float, default=1e-2)
    p.add_argument("--freq_lr", type=float, default=None)
    p.add_argument("--wd", type=float, default=0.0)
    p.add_argument("--trust", type=float, default=0.25)
    p.add_argument("--exit_every", type=int, default=50)
    p.add_argument("--exit_until", type=float, default=0.75)
    p.add_argument("--exit_alpha", type=float, default=1e-3)
    p.add_argument("--m", type=int, default=32)
    p.add_argument("--hidden", type=int, default=0)
    p.add_argument("--trend", type=int, default=1)
    p.add_argument("--detrend", type=int, default=2, help="max degree of the fixed BIC trend (0 = none)")
    p.add_argument("--park_alpha", type=float, default=0.5)
    p.add_argument("--sigma", type=float, default=0.1, help="initial frequency std as a fraction of Nyquist")
    p.add_argument("--fft_k", type=int, default=8)
    p.add_argument("--train_frac", type=float, default=0.8)
    p.add_argument("--val", type=int, default=0)
    p.add_argument("--warmup", type=int, default=0)
    p.add_argument("--schedule", default="cosine")
    p.add_argument("--init", type=int, default=0)
    p.add_argument("--threads", type=int, default=1)
    p.add_argument("--save_pred", default=None)
    p.add_argument("--out", default=None)
    return p


if __name__ == "__main__":
    run(parser().parse_args())
