"""Controlled experiments on synthetic hidden periodicities (Section 5.1 and Appendix J).

  invariance   same signal in different time units / origins (x -> s x + v): test error of every optimizer
  trajectories frequencies and amplitudes of all units during training (Adam vs HARP)
  efficiency   24 tones in one record: frequency errors in units of their Cramer-Rao standard deviations
  ablation     HARP with one component removed at a time

python experiments/mechanism.py invariance --out runs/mech/invariance.json
"""
from __future__ import annotations

import argparse
import json
import math
import os
import sys

import torch

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
from harp import HARP, HarmonicRegression  # noqa: E402
from experiments.common import lr_at, make_optimizer, set_lr, set_threads, train_step  # noqa: E402
from experiments.synthetic import fft_init  # noqa: E402

HARD = dict(freqs=(23.0, 41.0, 57.0, 96.0, 131.0, 207.0), amps=(1.0, 0.5, 0.3, 0.2, 0.15, 0.1))


def tones(n=600, noise=0.1, freqs=HARD["freqs"], amps=HARD["amps"], split=0.6, trend=0.0, gen=0,
          dtype=torch.float64):
    g = torch.Generator().manual_seed(gen)
    t = torch.sort(torch.rand(n, generator=g, dtype=dtype) * 2 - 1).values
    ph = torch.rand(len(freqs), generator=g, dtype=dtype) * 2 * math.pi
    y = trend * t.clone()
    for f, a, p in zip(freqs, amps, ph):
        y = y + a * torch.sin(f * t + p)
    y = y + noise * torch.randn(n, generator=g, dtype=dtype)
    tr = t <= split
    return (t[tr].unsqueeze(1), y[tr].unsqueeze(1)), (t[~tr].unsqueeze(1), y[~tr].unsqueeze(1))


def harp_kw(epochs, **over):
    kw = dict(trust=0.25, exit_every=50, exit_stop=int(0.75 * epochs))
    kw.update(over)
    return kw


def train(model, opt, x, y, epochs, lr, record=None, every=10):
    for ep in range(epochs):
        set_lr(opt, lr_at(ep, epochs, lr), lr)
        model.train()

        def loss_fn():
            p = model(x)
            return ((p - y) ** 2).mean(), p
        train_step(opt, model, loss_fn)
        if record is not None and (ep % every == 0 or ep == epochs - 1):
            b = model.block
            w = b.r_weight.detach()[0]
            amp = (w[: b.m] ** 2 + w[b.m:] ** 2).sum(1).sqrt()
            record.append(dict(epoch=ep, freq=b.effective_frequencies()[0, :, 0].abs().tolist(), amp=amp.tolist()))


def mse(model, x, y):
    model.eval()
    with torch.no_grad():
        return float(((model(x) - y) ** 2).mean())


def build(m, sigma, trend_degree, init, dtype, standardize_trend=False):
    torch.manual_seed(init)
    model = HarmonicRegression(1, m, out=1, kind="pair", sigma=sigma, trend_degree=trend_degree,
                               standardize_trend=standardize_trend)
    return model.to(dtype)


def transform(model, s, v):
    """Express the same initial function in the time variable x' = s x + v: nu' = nu / s, A' = A exp(-i nu v / s)."""
    b = model.block
    with torch.no_grad():
        nu = b.weight[0, :, 0].clone() * b.omega0
        th = -nu * v / s
        al, be = b.r_weight[0, : b.m].clone(), b.r_weight[0, b.m:].clone()     # A = al - i be
        c, sn = torch.cos(th).unsqueeze(1), torch.sin(th).unsqueeze(1)
        # A e^{i th} = (al - i be)(c + i sn) = (al c + be sn) - i (be c - al sn)
        b.r_weight[0, : b.m] = al * c + be * sn
        b.r_weight[0, b.m:] = be * c - al * sn
        b.weight[0, :, 0] = nu / s / b.omega0


def cmd_invariance(a):
    (xtr, ytr), (xte, yte) = tones(gen=a.data)
    rows = []
    for s, v in [(1.0, 0.0), (0.01, 0.0), (0.1, 0.0), (10.0, 0.0), (100.0, 0.0), (1.0, 10.0), (1.0, 1000.0),
                 (12.0, 1990.0)]:
        for opt_name in a.opts.split(","):
            model = build(16, 10.0, 0, a.init, torch.float64)
            if opt_name == "adam_fft":
                fft_init(model, xtr, ytr, k=8)
            transform(model, s, v)
            xs, xts = xtr * s + v, xte * s + v
            kw = harp_kw(a.epochs) if opt_name == "harp" else {}
            opt = make_optimizer(opt_name, model, a.lr, **kw)
            train(model, opt, xs, ytr, a.epochs, a.lr)
            te = mse(model, xts, yte)
            fr = sorted((model.block.effective_frequencies()[0, :, 0].abs() * s).tolist())
            rows.append(dict(opt=opt_name, scale=s, shift=v, test_mse=te, freqs=fr))
            print(f"s={s:<6g} v={v:<6g} {opt_name:9s} test {te:.5f}", flush=True)
    json.dump(rows, open(a.out, "w"), indent=1)


def cmd_trajectories(a):
    (xtr, ytr), (xte, yte) = tones(gen=a.data, dtype=torch.float32)
    out = {}
    for opt_name in a.opts.split(","):
        model = build(16, 10.0, 1, a.init, torch.float32)
        if opt_name == "adam_fft":
            fft_init(model, xtr, ytr, k=8)
        kw = harp_kw(a.epochs) if opt_name == "harp" else {}
        opt = make_optimizer(opt_name, model, a.lr, **kw)
        rec = []
        train(model, opt, xtr, ytr, a.epochs, a.lr, record=rec)
        out[opt_name] = dict(record=rec, test_mse=mse(model, xte, yte), train_mse=mse(model, xtr, ytr))
        print(opt_name, out[opt_name]["test_mse"], flush=True)
    out["truth"] = HARD
    json.dump(out, open(a.out, "w"))


def cmd_efficiency(a):
    """24 well-separated tones with amplitudes from 1 down to 0.1 in one record of n irregular samples."""
    g = torch.Generator().manual_seed(100 + a.data)
    k, n, noise = 24, a.n, 0.1
    ray = 2 * math.pi / 2.0
    freqs = (20.0 + torch.arange(k, dtype=torch.float64) * 7.3 * ray + torch.rand(k, generator=g,
                                                                                    dtype=torch.float64) * ray)
    amps = torch.logspace(0, -1, k, dtype=torch.float64)
    t = torch.sort(torch.rand(n, generator=g, dtype=torch.float64) * 2 - 1).values
    ph = torch.rand(k, generator=g, dtype=torch.float64) * 2 * math.pi
    y = (amps[None] * torch.sin(t[:, None] * freqs[None] + ph[None])).sum(1) + noise * torch.randn(
        n, generator=g, dtype=torch.float64)
    x, y = t.unsqueeze(1), y.unsqueeze(1)
    crb_sd = torch.sqrt(2 * noise ** 2 / (n * amps ** 2 * float(t.var())))
    rows = {}
    for opt_name in a.opts.split(","):
        model = build(48, 60.0, 0, a.init, torch.float64)
        if opt_name == "adam_fft":
            fft_init(model, x, y, k=32)
        kw = harp_kw(a.epochs, floor=0.0, nuisance_degree=0) if opt_name == "harp" else {}
        opt = make_optimizer(opt_name, model, a.lr, **kw)
        train(model, opt, x, y, a.epochs, a.lr)
        b = model.block
        fr = b.effective_frequencies()[0, :, 0].abs()
        w = b.r_weight.detach()[0]
        amp = (w[: b.m] ** 2 + w[b.m:] ** 2).sum(1).sqrt()
        z, found = [], 0
        for i in range(k):
            d = (fr - freqs[i]).abs()
            d[amp < 0.3 * float(amps[i])] = float("inf")          # a unit must carry the tone
            j = int(torch.argmin(d))
            if float(d[j]) < 0.5 * ray:
                found += 1
                z.append(float((fr[j] - freqs[i]) / crb_sd[i]))
            else:
                z.append(None)
        rows[opt_name] = dict(found=found, z=z, train_mse=mse(model, x, y))
        zz = [v for v in z if v is not None]
        rms = math.sqrt(sum(v * v for v in zz) / max(len(zz), 1))
        print(f"{opt_name:9s} found {found}/{k}  rms z {rms:.2f}", flush=True)
    rows["amps"] = amps.tolist()
    rows["crb_sd"] = crb_sd.tolist()
    json.dump(rows, open(a.out, "w"))


ABLATIONS = {
    "full": {},
    "no_exits": dict(exit_every=0),
    "no_returns": dict(park_alpha=0.0),
    "no_partial": dict(partial=False),
    "no_centring": dict(centre=False),
    "raw_chart": dict(chart="raw"),
    "no_trust": dict(trust=0.0),
    "no_floor": dict(floor=0.0),
}


def cmd_ablation(a):
    rows = []
    cases = [c for c in a.cases.split(",") if c]
    for case in cases:
        s_, v_ = (12.0, 1990.0) if case.endswith("calendar") else (1.0, 0.0)
        dt = torch.float64 if case.endswith("calendar") else torch.float32
        if case.startswith("hard"):
            (xtr, ytr), (xte, yte) = tones(gen=a.data, dtype=dt, trend=0.3)
        else:
            (xtr, ytr), (xte, yte) = tones(gen=a.data, dtype=dt, trend=0.3, freqs=(23.0, 57.0, 131.0),
                                           amps=(1.0, 0.5, 0.25))
        xtr, xte = xtr * s_ + v_, xte * s_ + v_          # same signal in other time units and origin
        for name, over in ABLATIONS.items():
            model = build(16, 10.0, 1, a.init, dt, standardize_trend=True)
            transform(model, s_, v_)
            opt = make_optimizer("harp", model, a.lr, **harp_kw(a.epochs, **over))
            train(model, opt, xtr, ytr, a.epochs, a.lr)
            te = mse(model, xte, yte)
            rows.append(dict(case=case, variant=name, test_mse=te, train_mse=mse(model, xtr, ytr)))
            print(f"{case:5s} {name:12s} test {te:.5f}", flush=True)
    json.dump(rows, open(a.out, "w"), indent=1)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["invariance", "trajectories", "efficiency", "ablation"])
    ap.add_argument("--opts", default="harp,adam,adam_fft,lbfgs")
    ap.add_argument("--cases", default="hard,easy,hard_calendar,easy_calendar", help="ablation cases: hard, easy, hard_calendar, easy_calendar")
    ap.add_argument("--epochs", type=int, default=2000)
    ap.add_argument("--lr", type=float, default=1e-2)
    ap.add_argument("--n", type=int, default=2000)
    ap.add_argument("--data", type=int, default=0)
    ap.add_argument("--init", type=int, default=0)
    ap.add_argument("--threads", type=int, default=2)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    set_threads(a.threads)
    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    {"invariance": cmd_invariance, "trajectories": cmd_trajectories, "efficiency": cmd_efficiency,
     "ablation": cmd_ablation}[a.cmd](a)
