"""Oscillatory layers whose frequencies are optimized by HARP.

A ``FourierBlock`` holds ``groups`` independent banks of ``m`` oscillatory units on ``d``-dimensional inputs.  Unit j of
group g computes the phase  z = w_gj . x_g (+ b_gj)  and emits either the quadrature pair (cos(w0 z), sin(w0 z))
(``kind='pair'``, Fourier features) or sin(w0 z) (``kind='sine'``, SIREN-type).  Each group has its own linear read-out
to ``c`` channels, so the block maps (B, G, d) -> (B, G, c).

During training the block caches the inputs, the phases (still in the autograd graph) and the read-out output, which is
all HARP needs: the phases give the unit-wise Gauss-Newton blocks, the read-out gradient gives the residual
periodogram used to place idle units.
"""
from __future__ import annotations

import math

import torch
import torch.nn as nn


class FourierBlock(nn.Module):
    def __init__(self, d: int, m: int, c: int, groups: int = 1, kind: str = "pair", bias: bool = False,
                 omega0: float = 1.0, sigma: float = 1.0, init: str = "normal"):
        super().__init__()
        assert kind in ("pair", "sine")
        self.d, self.m, self.c, self.groups, self.kind, self.omega0 = d, m, c, groups, kind, float(omega0)
        w = torch.empty(groups, m, d)
        if init == "normal":
            w.normal_(0.0, sigma)
        elif init == "uniform":           # SIREN first-layer rule: U(-1/d, 1/d) before the omega0 factor
            w.uniform_(-sigma, sigma)
        else:
            raise ValueError(init)
        self.weight = nn.Parameter(w)
        self.bias = nn.Parameter(torch.empty(groups, m).uniform_(-math.pi, math.pi) / self.omega0) if bias else None
        fan_in = 2 * m if kind == "pair" else m
        bound = 1.0 / math.sqrt(fan_in)
        self.r_weight = nn.Parameter(torch.empty(groups, fan_in, c).uniform_(-bound, bound))
        self.r_bias = nn.Parameter(torch.zeros(groups, c))
        self._x = self._z = self._h = None
        self.keep_readout_grad = False

    def effective_frequencies(self) -> torch.Tensor:
        return self.omega0 * self.weight.detach()

    def unit_columns(self, j: int):
        return (j, self.m + j) if self.kind == "pair" else (j,)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        z = torch.einsum("bgd,gmd->bgm", x, self.weight)
        if self.bias is not None:
            z = z + self.bias
        ze = self.omega0 * z
        if self.kind == "pair":
            u = torch.cat([torch.cos(ze), torch.sin(ze)], dim=-1)
        else:
            u = torch.sin(ze)
        h = torch.einsum("bgi,gic->bgc", u, self.r_weight) + self.r_bias
        if torch.is_grad_enabled() and self.training:
            self._x, self._z = x.detach(), z
            if self.keep_readout_grad and h.requires_grad:
                h.retain_grad()
            self._h = h
        return h

    def extra_repr(self) -> str:
        return f"d={self.d}, m={self.m}, c={self.c}, groups={self.groups}, kind={self.kind}, omega0={self.omega0}"


class HarmonicRegression(nn.Module):
    """f(x) = trend(x) + head(FourierBlock(x)): a sum-of-sinusoids model with an optional MLP head.

    ``trend`` is a polynomial of degree ``trend_degree`` in the input, so that extrapolation is driven by the learned
    periodicities rather than by an unconstrained network.  With ``standardize_trend=True`` the polynomial is taken in
    the input standardised by the window of the first training batch, which makes the trend, like the oscillatory
    units under HARP, independent of the units and origin of the input.
    """

    def __init__(self, d: int, m: int, out: int = 1, hidden: int = 0, kind: str = "pair", sigma: float = 1.0,
                 trend_degree: int = 1, omega0: float = 1.0, standardize_trend: bool = False):
        super().__init__()
        self.trend_degree = trend_degree
        self.standardize_trend = standardize_trend
        self.register_buffer("x_mean", torch.zeros(d))
        self.register_buffer("x_std", torch.ones(d))
        self._window_set = False
        self.trend = nn.Linear(d * trend_degree, out) if trend_degree > 0 else None
        c = hidden if hidden > 0 else out
        self.block = FourierBlock(d, m, c, groups=1, kind=kind, sigma=sigma, omega0=omega0)
        self.head = nn.Sequential(nn.GELU(), nn.Linear(hidden, out)) if hidden > 0 else None

    def forward(self, x):
        h = self.block(x.unsqueeze(1)).squeeze(1)
        y = self.head(h) if self.head is not None else h
        if self.trend is not None:
            if self.standardize_trend:
                if self.training and not self._window_set:
                    self.x_mean.copy_(x.detach().mean(0))
                    self.x_std.copy_(x.detach().std(0).clamp_min(1e-12))
                    self._window_set = True
                x = (x - self.x_mean) / self.x_std
            feats = torch.cat([x ** k for k in range(1, self.trend_degree + 1)], dim=-1)
            y = y + self.trend(feats)
        return y
