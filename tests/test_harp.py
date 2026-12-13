"""Unit tests of HARP: equivariance to the time unit and origin, the residual periodogram and Fisher's g test,
exits to the periodogram peak, and the shapes of the update on multi-group blocks."""
import math

import pytest
import torch

from harp import HARP, FourierBlock, HarmonicRegression, fisher_g_pvalue, frequency_grid, periodogram


def tones(n=400, freqs=(23.0, 57.0), amps=(1.0, 0.5), noise=0.05, dtype=torch.float64, gen=0):
    g = torch.Generator().manual_seed(gen)
    t = torch.sort(torch.rand(n, generator=g, dtype=dtype) * 2 - 1).values
    y = sum(a * torch.sin(f * t + 0.3 * i) for i, (f, a) in enumerate(zip(freqs, amps)))
    y = y + noise * torch.randn(n, generator=g, dtype=dtype)
    return t.unsqueeze(1), y.unsqueeze(1)


def harp_step(model, opt, x, y):
    opt.zero_grad()
    pred = model(x)
    loss = ((pred - y) ** 2).mean()
    loss.backward(retain_graph=True)
    opt.probe(pred)
    opt.step()
    if opt.wants_exit():
        opt.exit_scan()
    return float(loss)


def express(model, s, v):
    """The same function in the time variable x' = s x + v: nu' = nu / s, A' = A exp(-i nu v / s)."""
    b = model.block
    with torch.no_grad():
        nu = b.weight[0, :, 0].clone() * b.omega0
        th = -nu * v / s
        al, be = b.r_weight[0, : b.m].clone(), b.r_weight[0, b.m:].clone()
        c, sn = torch.cos(th).unsqueeze(1), torch.sin(th).unsqueeze(1)
        b.r_weight[0, : b.m] = al * c + be * sn
        b.r_weight[0, b.m:] = be * c - al * sn
        b.weight[0, :, 0] = nu / s / b.omega0


def build(m=8, sigma=10.0):
    torch.manual_seed(0)
    return HarmonicRegression(1, m, out=1, kind="pair", sigma=sigma, trend_degree=0).double()


@pytest.mark.parametrize("s,v", [(0.1, 0.0), (10.0, 0.0), (1.0, 100.0), (12.0, 1990.0)])
def test_equivariance_to_time_unit_and_origin(s, v):
    x, y = tones()
    ref, new = build(), build()
    express(new, s, v)
    kw = dict(lr=1e-2, trust=0.25, exit_every=25)
    o1, o2 = HARP(ref, **kw), HARP(new, **kw)
    for _ in range(120):
        l1 = harp_step(ref, o1, x, y)
        l2 = harp_step(new, o2, x * s + v, y)
    assert abs(l1 - l2) <= 1e-6 * max(1.0, l1)
    with torch.no_grad():
        p1, p2 = ref(x), new(x * s + v)
    assert torch.allclose(p1, p2, atol=1e-6)
    f1 = torch.sort(ref.block.effective_frequencies()[0, :, 0].abs()).values
    f2 = torch.sort(new.block.effective_frequencies()[0, :, 0].abs() * s).values
    assert torch.allclose(f1, f2, rtol=1e-6, atol=1e-6)


def test_periodogram_peak_and_fisher_g():
    x, y = tones(freqs=(31.0,), amps=(1.0,), noise=0.1)
    grid = frequency_grid(x, nu_max=100.0, oversample=4.0)
    p, _ = periodogram(x, y - y.mean(), grid)
    p = p.reshape(-1)
    assert abs(float(grid.reshape(-1)[p.argmax()]) - 31.0) < 0.5
    n_eff = grid.shape[0] // 4
    g = float(p.max() * 4 / p.sum())
    assert fisher_g_pvalue(g, n_eff) < 1e-6
    noise = torch.randn_like(y)
    q, _ = periodogram(x, noise, grid)
    q = q.reshape(-1)
    assert fisher_g_pvalue(float(q.max() * 4 / q.sum()), n_eff) > 1e-3


def test_exit_finds_a_hidden_tone():
    """Units start far below the tone; Adam cannot climb the side lobes, an exit puts a unit on the tone."""
    x, y = tones(freqs=(150.0,), amps=(1.0,), noise=0.05)
    torch.manual_seed(0)
    model = HarmonicRegression(1, 4, out=1, kind="pair", sigma=1.0, trend_degree=0).double()
    opt = HARP(model, lr=1e-2, trust=0.25, exit_every=25, exit_alpha=1e-2)
    for _ in range(300):
        loss = harp_step(model, opt, x, y)
    f = model.block.effective_frequencies()[0, :, 0].abs()
    assert float((f - 150.0).abs().min()) < 0.5
    assert loss < 0.05


def test_multigroup_block_step_is_finite():
    torch.manual_seed(0)
    blk = FourierBlock(d=2, m=6, c=3, groups=4, kind="pair", sigma=3.0)
    opt = HARP(blk, lr=1e-2, trust=0.25)
    x = torch.randn(64, 4, 2)
    y = torch.randn(64, 4, 3)
    w0 = blk.weight.detach().clone()
    for _ in range(5):
        opt.zero_grad()
        out = blk(x)
        loss = ((out - y) ** 2).mean()
        loss.backward(retain_graph=True)
        opt.probe(out)
        opt.step()
    assert torch.isfinite(blk.weight).all() and torch.isfinite(blk.r_weight).all()
    assert not torch.equal(w0, blk.weight.detach())
    assert blk.weight.shape == (4, 6, 2)
