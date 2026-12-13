"""HARP against Adam on six hidden tones sampled at irregular times (CPU, about ten seconds).

The model is a sum of 16 sinusoids with learnable frequencies and amplitudes, trained on 60% of the record and
evaluated on the remaining 40% (extrapolation). Adam keeps its frequencies near their initial values, in side lobes
of the residual periodogram; HARP moves idle units through the apex of the amplitude cone to the periodogram peaks.
"""
import math
import os
import sys

import torch

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
from harp import HARP, HarmonicRegression  # noqa: E402

torch.manual_seed(0)
FREQS, AMPS = (23.0, 41.0, 57.0, 96.0, 131.0, 207.0), (1.0, 0.5, 0.3, 0.2, 0.15, 0.1)
t = torch.sort(torch.rand(600) * 2 - 1).values
y = sum(a * torch.sin(f * t + 2 * math.pi * torch.rand(1)) for f, a in zip(FREQS, AMPS)) + 0.1 * torch.randn(600)
train, test = t <= 0.6, t > 0.6
x_tr, y_tr, x_te, y_te = t[train, None], y[train, None], t[test, None], y[test, None]
EPOCHS, LR = 2000, 1e-2


def cosine(ep):
    return 0.5 * (1 + math.cos(math.pi * ep / EPOCHS))


def fit(name):
    torch.manual_seed(1)
    model = HarmonicRegression(1, 16, out=1, kind="pair", sigma=10.0, trend_degree=0)
    if name == "harp":
        opt = HARP(model, lr=LR, trust=0.25, exit_every=50, exit_stop=int(0.75 * EPOCHS))
    else:
        opt = torch.optim.Adam(model.parameters(), lr=LR)
    for ep in range(EPOCHS):
        for g in opt.param_groups:
            g["lr"] = LR * cosine(ep)
        if name == "harp":
            opt.freq_lr = LR * cosine(ep)
        opt.zero_grad()
        pred = model(x_tr)
        loss = ((pred - y_tr) ** 2).mean()
        if name == "harp":
            loss.backward(retain_graph=True)
            opt.probe(pred)              # one probe of the Gauss-Newton blocks of the oscillatory units
            opt.step()                   # Adam in the base chart (centred phase, Rayleigh units)
            if opt.wants_exit():
                opt.exit_scan()          # merges, returns and exits through the apex of the cone
        else:
            loss.backward()
            opt.step()
    with torch.no_grad():
        test_mse = float(((model(x_te) - y_te) ** 2).mean())
    freqs = sorted(round(v, 1) for v in model.block.effective_frequencies()[0, :, 0].abs().tolist())
    return test_mse, freqs


for name in ("adam", "harp"):
    mse, freqs = fit(name)
    print(f"{name:5s} test MSE {mse:8.4f}   frequencies {freqs}")
