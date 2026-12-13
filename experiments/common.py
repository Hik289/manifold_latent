"""Shared training utilities: optimizer factory, full-batch / mini-batch loops, JSON logging."""
from __future__ import annotations

import json
import math
import os
import time
from typing import Callable, Dict, Optional

import torch

import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
from harp import HARP, Lion  # noqa: E402


OPTIMIZERS = ("harp", "adam", "rmsprop", "sgdm", "lion", "lbfgs", "adam_fft", "adam_twospeed")


def _split(model):
    """(frequency parameters, other parameters): frequencies are never weight-decayed, for every optimizer."""
    from harp import find_blocks
    blocks = find_blocks(model)
    fid = {id(b.weight) for b in blocks} | {id(b.bias) for b in blocks if b.bias is not None}
    params = [p for p in model.parameters() if p.requires_grad]
    return [p for p in params if id(p) in fid], [p for p in params if id(p) not in fid]


def make_optimizer(name: str, model: torch.nn.Module, lr: float, wd: float = 0.0, **harp_kw):
    """Optimizers compared in the paper. Every optimizer gets the same base step size schedule and the same
    decoupled weight decay on non-frequency parameters (frequencies are never decayed)."""
    freq, rest = _split(model)
    groups = [{"params": rest, "weight_decay": wd}, {"params": freq, "weight_decay": 0.0}]
    if name in ("harp", "harp_fft"):     # harp_fft: HARP from the periodogram initialization of adam_fft
        return HARP(model, lr=lr, weight_decay=wd, **harp_kw)
    if name in ("adam", "adam_fft", "adamw"):
        return torch.optim.AdamW(groups, lr=lr, weight_decay=wd)
    if name == "adam_twospeed":          # frequency-constrained learning: 100x smaller step for frequencies
        return torch.optim.AdamW([{"params": rest, "weight_decay": wd},
                                  {"params": freq, "lr": lr * 0.01, "weight_decay": 0.0}], lr=lr, weight_decay=wd)
    if name == "rmsprop":
        return torch.optim.RMSprop(groups, lr=lr, alpha=0.99)
    if name == "sgdm":
        return torch.optim.SGD(groups, lr=lr, momentum=0.9, nesterov=True)
    if name == "lion":
        return Lion(groups, lr=lr, weight_decay=wd)
    if name == "lbfgs":                  # full-batch quasi-Newton with strong-Wolfe line search; L2 penalty via closure
        opt = torch.optim.LBFGS(freq + rest, lr=1.0, max_iter=1, history_size=20, line_search_fn="strong_wolfe")
        opt.l2_params, opt.l2 = rest, wd
        return opt
    raise ValueError(name)


def train_step(opt, model, loss_fn, loss_kind: str = "mse"):
    """One optimizer step for every optimizer in the paper. ``loss_fn()`` returns (loss, output).

    HARP: backward with the graph kept, one Hutchinson probe of the output Fisher, step, then the apex moves (merges,
    returns, exits) every ``exit_every`` steps.  L-BFGS: closure with the L2 penalty that replaces weight decay.
    """
    if isinstance(opt, HARP):
        opt.zero_grad(set_to_none=True)
        loss, out = loss_fn()
        loss.backward(retain_graph=True)
        opt.probe(out, loss=loss_kind)
        opt.step()
        if opt.wants_exit():
            opt.exit_scan()
        return float(loss)
    if isinstance(opt, torch.optim.LBFGS):
        holder = {}

        def closure():
            opt.zero_grad(set_to_none=True)
            loss, _ = loss_fn()
            holder["loss"] = float(loss)
            if opt.l2:
                loss = loss + 0.5 * opt.l2 * sum((p ** 2).sum() for p in opt.l2_params)
            loss.backward()
            return loss
        opt.step(closure)
        return holder["loss"]
    opt.zero_grad(set_to_none=True)
    loss, _ = loss_fn()
    loss.backward()
    opt.step()
    return float(loss)


def set_threads(n: Optional[int] = None):
    n = n or int(os.environ.get("HARP_THREADS", "1"))
    torch.set_num_threads(n)


class JsonLog:
    def __init__(self, path: Optional[str]):
        self.path, self.rows = path, []
        self.t0 = time.time()

    def add(self, **row):
        row["time"] = round(time.time() - self.t0, 2)
        self.rows.append(row)

    def save(self, **summary):
        if not self.path:
            return
        os.makedirs(os.path.dirname(self.path) or ".", exist_ok=True)
        with open(self.path, "w") as f:
            json.dump({"summary": summary, "curve": self.rows}, f)


def lr_at(step: int, total: int, base: float, warmup: int = 0, schedule: str = "cosine") -> float:
    if warmup and step < warmup:
        return base * (step + 1) / warmup
    if schedule == "constant":
        return base
    p = (step - warmup) / max(1, total - warmup)
    return base * 0.5 * (1 + math.cos(math.pi * min(1.0, p)))


def set_lr(opt, lr: float, base: float):
    if isinstance(opt, torch.optim.LBFGS):       # line search sets the step
        return
    ratio = lr / base
    for g in opt.param_groups:
        g.setdefault("base_lr", g["lr"])
        g["lr"] = g["base_lr"] * ratio
    if isinstance(opt, HARP):
        if not hasattr(opt, "base_freq_lr"):
            opt.base_freq_lr = opt.freq_lr
        opt.freq_lr = opt.base_freq_lr * ratio
