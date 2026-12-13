"""Learnable periodic embeddings of numerical features (PLR: periodic -> linear -> ReLU) in an MLP, on classic tables.

Every numerical feature x_g gets m learnable frequencies; the embedding is ReLU(W_g [cos(nu x_g), sin(nu x_g)] + b_g),
the embeddings and one-hot categorical features feed a two-layer MLP.  Splits are fixed (64/16/20); the reported test
score is taken at the epoch with the best validation score.

python experiments/tabular.py --dataset bike_sharing --opt harp --epochs 2000
"""
from __future__ import annotations

import argparse
import math
import os
import sys

import numpy as np
import pandas as pd
import torch
import torch.nn as nn

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
from harp import HARP, FourierBlock  # noqa: E402
from experiments.common import JsonLog, lr_at, make_optimizer, set_lr, set_threads, train_step  # noqa: E402

DATA = os.environ.get("HARP_DATA", os.path.join(os.path.dirname(__file__), "..", "data"))

# name: (target column, task, columns to drop)
TABLES = {
    "california": ("target", "reg", []),
    "bike_sharing": ("count", "reg", []),
    "house_16H": ("price", "reg", []),
    "elevators": ("Goal", "reg", []),
    "cpu_act": ("usr", "reg", []),
    "adult": ("class", "cls", []),
    "electricity": ("class", "cls", []),
}
LOG_TARGET = {"house_16H", "bike_sharing"}


def load_table(name: str, split_gen: int = 0):
    target, task, drop = TABLES[name]
    df = pd.read_csv(os.path.join(DATA, "tabular", name + ".csv")).drop(columns=drop)
    df = df.dropna(subset=[target])
    y = df.pop(target)
    num_cols = [c for c in df.columns if pd.api.types.is_numeric_dtype(df[c]) and df[c].nunique() > 2]
    cat_cols = [c for c in df.columns if c not in num_cols]
    Xn = df[num_cols].astype(float).fillna(df[num_cols].median()).values
    Xc = pd.get_dummies(df[cat_cols].astype(str), dummy_na=False).values.astype(np.float32) if cat_cols else \
        np.zeros((len(df), 0), np.float32)
    if task == "reg":
        yv = y.astype(float).values
        if name in LOG_TARGET:
            yv = np.log1p(yv)
    else:
        yv = pd.Categorical(y.astype(str)).codes.astype(np.int64)
    rng = np.random.RandomState(1234 + split_gen)
    idx = rng.permutation(len(yv))
    n_te, n_va = int(0.2 * len(idx)), int(0.16 * len(idx))
    te, va, tr = idx[:n_te], idx[n_te:n_te + n_va], idx[n_te + n_va:]
    mu, sd = Xn[tr].mean(0), Xn[tr].std(0) + 1e-12
    Xn = np.clip((Xn - mu) / sd, -10, 10)
    if task == "reg":
        ym, ys = yv[tr].mean(), yv[tr].std()
        yv = (yv - ym) / ys
    out = {}
    for k, ii in (("train", tr), ("val", va), ("test", te)):
        out[k] = (torch.tensor(Xn[ii], dtype=torch.float32), torch.tensor(Xc[ii], dtype=torch.float32),
                  torch.tensor(yv[ii], dtype=torch.float32 if task == "reg" else torch.long))
    n_out = 1 if task == "reg" else int(yv.max()) + 1
    return out, task, n_out


class PLRNet(nn.Module):
    def __init__(self, n_num: int, n_cat: int, n_out: int, m: int = 16, emb: int = 16, width: int = 256,
                 sigma: float = 1.0, dropout: float = 0.1):
        super().__init__()
        self.block = FourierBlock(1, m, emb, groups=n_num, kind="pair", sigma=2 * math.pi * sigma)
        d_in = n_num * emb + n_cat
        self.mlp = nn.Sequential(nn.Linear(d_in, width), nn.ReLU(), nn.Dropout(dropout),
                                 nn.Linear(width, width), nn.ReLU(), nn.Dropout(dropout), nn.Linear(width, n_out))

    def forward(self, xn, xc):
        h = torch.relu(self.block(xn.unsqueeze(-1)))            # (B, G, emb)
        z = torch.cat([h.flatten(1), xc], 1)
        return self.mlp(z)


def evaluate(model, data, task, bs=8192):
    model.eval()
    xn, xc, y = data
    outs = []
    with torch.no_grad():
        for s in range(0, len(y), bs):
            outs.append(model(xn[s:s + bs], xc[s:s + bs]))
    out = torch.cat(outs)
    if task == "reg":
        return -float(((out.squeeze(-1) - y) ** 2).mean().sqrt())        # score = -RMSE (higher is better)
    return float((out.argmax(-1) == y).float().mean())


def run(args):
    set_threads(args.threads)
    data, task, n_out = load_table(args.dataset)
    xn, xc, y = data["train"]
    torch.manual_seed(args.init)
    model = PLRNet(xn.shape[1], xc.shape[1], n_out, m=args.m, emb=args.emb, width=args.width, sigma=args.sigma,
                   dropout=args.dropout)
    kw = {}
    if args.opt == "harp":
        kw = dict(freq_lr=args.freq_lr, trust=args.trust, exit_every=args.exit_every,
                  exit_stop=int(args.exit_until * args.epochs * math.ceil(len(y) / args.bs)),
                  nu_max=2 * math.pi * args.nu_max, floor=0.0, nuisance_degree=0, exit_alpha=args.exit_alpha,
                  park_alpha=args.park_alpha, grid_max_points=4000, exit_init="zero")
    if args.opt in ("adam_fft", "adam_twospeed"):
        raise ValueError("periodogram initialisation is defined for the time-series models only")
    opt = make_optimizer(args.opt, model, args.lr, wd=args.wd, **kw)
    log = JsonLog(args.out)
    steps_per_epoch = math.ceil(len(y) / args.bs)
    total = args.epochs * steps_per_epoch
    lossf = nn.MSELoss() if task == "reg" else nn.CrossEntropyLoss()
    best_val, best_test, best_ep, step = -float("inf"), None, -1, 0
    g = torch.Generator().manual_seed(args.init)
    for ep in range(args.epochs):
        model.train()
        perm = torch.randperm(len(y), generator=g)
        for s in range(0, len(y), args.bs):
            set_lr(opt, lr_at(step, total, args.lr, warmup=args.warmup * steps_per_epoch, schedule=args.schedule),
                   args.lr)
            ii = perm[s:s + args.bs]
            bn, bc, by = xn[ii], xc[ii], y[ii]

            def loss_fn():
                out = model(bn, bc)
                return lossf(out.squeeze(-1) if task == "reg" else out, by), out
            loss = train_step(opt, model, loss_fn, loss_kind="mse" if task == "reg" else "ce")
            step += 1
        if not math.isfinite(loss):
            break
        if ep % args.eval_every == 0 or ep == args.epochs - 1:
            va = evaluate(model, data["val"], task)
            if va > best_val:
                best_val, best_ep = va, ep
                best_test = evaluate(model, data["test"], task)
            log.add(epoch=ep, train_loss=loss, val=va, best_val=best_val, best_test=best_test)
    summary = dict(dataset=args.dataset, opt=args.opt, lr=args.lr, wd=args.wd, sigma=args.sigma, task=task,
                   val_score=best_val, test_score=best_test if best_test is not None else -float("inf"),
                   best_epoch=best_ep, epochs=args.epochs,
                   exits=opt.fstate[0].get("exits", 0) if isinstance(opt, HARP) else 0)
    log.save(**summary)
    print(f"{args.dataset:13s} {args.opt:8s} lr={args.lr:g} wd={args.wd:g} sigma={args.sigma:g} "
          f"val {best_val:.4f} test {summary['test_score']:.4f} (epoch {best_ep}) exits={summary['exits']}")
    return summary


def parser():
    p = argparse.ArgumentParser()
    p.add_argument("--dataset", default="bike_sharing")
    p.add_argument("--opt", default="harp")
    p.add_argument("--epochs", type=int, default=2000)
    p.add_argument("--bs", type=int, default=1024)
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--freq_lr", type=float, default=None)
    p.add_argument("--wd", type=float, default=1e-5)
    p.add_argument("--sigma", type=float, default=1.0)
    p.add_argument("--m", type=int, default=16)
    p.add_argument("--emb", type=int, default=16)
    p.add_argument("--width", type=int, default=256)
    p.add_argument("--dropout", type=float, default=0.1)
    p.add_argument("--trust", type=float, default=0.25)
    p.add_argument("--exit_every", type=int, default=50)
    p.add_argument("--exit_until", type=float, default=0.5)
    p.add_argument("--exit_alpha", type=float, default=1e-3)
    p.add_argument("--park_alpha", type=float, default=0.0)
    p.add_argument("--nu_max", type=float, default=32.0, help="largest exit frequency, in cycles per std")
    p.add_argument("--warmup", type=int, default=0)
    p.add_argument("--schedule", default="cosine")
    p.add_argument("--eval_every", type=int, default=5)
    p.add_argument("--val", type=int, default=0, help="unused (selection is on the validation split)")
    p.add_argument("--init", type=int, default=0)
    p.add_argument("--threads", type=int, default=1)
    p.add_argument("--out", default=None)
    return p


if __name__ == "__main__":
    run(parser().parse_args())
