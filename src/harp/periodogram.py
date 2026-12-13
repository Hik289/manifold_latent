"""Residual periodograms, Fisher's g-test and peak picking.

The periodogram of a (back-propagated) residual is the profile likelihood of a new frequency: for a zero-amplitude
oscillatory unit, the steepest first-order decrease of the loss over all (frequency, phase, read-out direction) is

    max_{phase, |e|=1}  E[ e^T delta(x) sin(nu.x + phase) ]  =  || E[ delta(x) exp(-i nu.x) ] ||_2 ,

so the squared norm  P(nu) = || E[delta(x) e^{-i nu.x}] ||^2  is the Riemannian gradient norm at the apex of the
unit's metric cone.  This module evaluates P on a grid, finds its peaks and tests them with Fisher's g statistic.
"""
from __future__ import annotations

import math
from typing import Optional

import torch


def frequency_grid(x: torch.Tensor, nu_max: float, oversample: float = 4.0, max_points: int = 20000,
                   nu_min: Optional[float] = None) -> torch.Tensor:
    """Candidate frequencies (rad per input unit) for inputs ``x`` of shape (n, d), d in {1, 2}.

    The spacing is one Rayleigh unit (2*pi / span) divided by ``oversample``; for d = 2 the grid covers the half-plane
    nu_1 > 0 or (nu_1 = 0, nu_2 > 0) because nu and -nu give the same pair (cos, sin) up to the read-out sign.
    """
    d = x.shape[1]
    span = (x.max(0).values - x.min(0).values).clamp_min(1e-12)
    if d == 1:
        step = float(2 * math.pi / span[0] / oversample)
        lo = step if nu_min is None else max(nu_min, step)
        k = int(min(max_points, max(1, (nu_max - lo) // step + 1)))
        return (lo + step * torch.arange(k, dtype=x.dtype, device=x.device)).unsqueeze(1)
    if d == 2:
        steps = 2 * math.pi / span / oversample
        side = int(min(math.sqrt(2 * max_points), max(2.0, 2 * nu_max / float(steps.min()))))
        k1 = torch.arange(0, side // 2 + 1, dtype=x.dtype, device=x.device) * steps[0]
        k2 = torch.arange(-(side // 2), side // 2 + 1, dtype=x.dtype, device=x.device) * steps[1]
        g1, g2 = torch.meshgrid(k1, k2, indexing="ij")
        grid = torch.stack([g1.reshape(-1), g2.reshape(-1)], 1)
        keep = (grid[:, 0] > 0) | ((grid[:, 0] == 0) & (grid[:, 1] > 0))
        grid = grid[keep]
        grid = grid[grid.norm(dim=1) <= nu_max]
        return grid
    raise ValueError("periodogram grids are implemented for 1-D and 2-D inputs")


@torch.no_grad()
def periodogram(x: torch.Tensor, delta: torch.Tensor, grid: torch.Tensor, chunk: int = 4096):
    """P(nu) = || mean_b delta_b exp(-i nu.x_b) ||^2 for every nu in ``grid``.

    x: (n, d) inputs, delta: (n, c) back-propagated residual (one column per read-out channel), grid: (K, d).
    Returns (power (K,), coefficients (K, c) complex).
    """
    n = x.shape[0]
    out_p, out_c = [], []
    delta = delta.to(x.dtype)
    for s in range(0, grid.shape[0], chunk):
        g = grid[s:s + chunk]
        ang = x @ g.T                                   # (n, k)
        re = torch.cos(ang).T @ delta / n               # (k, c)
        im = -torch.sin(ang).T @ delta / n
        out_p.append((re ** 2 + im ** 2).sum(1))
        out_c.append(torch.complex(re, im))
    return torch.cat(out_p), torch.cat(out_c)


def fisher_g_pvalue(g: float, n: int) -> float:
    """Fisher's (1929) exact p-value for the largest of n periodogram ordinates, g = max / sum."""
    if g <= 0:
        return 1.0
    if g >= 1:
        return 0.0
    n = max(int(n), 2)
    total = 0.0
    for j in range(1, min(n, int(1.0 / g)) + 1):
        if j * g >= 1.0:
            break
        term = math.lgamma(n + 1) - math.lgamma(j + 1) - math.lgamma(n - j + 1) + (n - 1) * math.log1p(-j * g)
        total += (-1) ** (j - 1) * math.exp(term)
        if j > 50:  # the alternating series converges very fast in the tail we care about
            break
    return float(min(max(total, 0.0), 1.0))


def fisher_g_critical(alpha: float, n: int) -> float:
    """Critical value g* with P(g > g*) = alpha under white noise (bisection on the exact distribution)."""
    lo, hi = 0.0, 1.0
    for _ in range(60):
        mid = 0.5 * (lo + hi)
        if fisher_g_pvalue(mid, n) > alpha:
            lo = mid
        else:
            hi = mid
    return hi


def local_peaks(power: torch.Tensor, grid: torch.Tensor, radius: float) -> torch.Tensor:
    """Indices of grid points that are maxima of ``power`` within Euclidean ``radius`` (rad), sorted by power."""
    order = torch.argsort(power, descending=True)
    chosen = []
    taken = torch.zeros(power.shape[0], dtype=torch.bool, device=power.device)
    for idx in order.tolist():
        if taken[idx]:
            continue
        chosen.append(idx)
        near = (grid - grid[idx]).norm(dim=1) < radius
        taken |= near
        if len(chosen) >= 64:
            break
    return torch.tensor(chosen, dtype=torch.long, device=power.device)
