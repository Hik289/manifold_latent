"""HARP: Adam for frequency parameters in the coordinates of the periodogram cone.

Every oscillatory unit j (phase z = w.x + b, read out downstream) has the Gauss-Newton / Fisher block

    G_j = E_x[ s_j(x) xt xt^T ],   s_j(x) = || d f(x) / d z_j ||^2 ,   xt = (x, 1)

which factorises as  rho_j * Sigma_j  with the unit's *power*  rho_j = E s_j  and the sensitivity-weighted window moment
Sigma_j.  In polar form this is the metric cone  dr^2 + r^2 (d phi_c^2 + d w^T C_j d w)  over the time-frequency base,
r = sqrt(rho_j): frequencies of strong units are measured in Rayleigh units scaled by their amplitude, and the apex
r = 0 is the set of idle units, where all frequencies are at distance zero from each other.

HARP therefore
  1. estimates G_j with one Hutchinson probe of the network output per step (exact in expectation),
  2. runs Adam on the gradient written in a G_j-orthonormal frame (mode='adam'), or a damped natural-gradient step with
     momentum (mode='ngd'),
  3. caps every step by a trust region measured in the base metric (radians of phase across the window), so that a
     frequency never jumps over a main lobe of the periodogram,
  4. periodically moves units through the apex: units closer than half a Rayleigh unit are merged, units whose partial
     power is not significant return to the apex, and idle units exit to significant peaks of the residual periodogram
     (the steepest directions out of the apex), with significance from Fisher's g-test; an exiting unit gets the
     least-squares read-out on its ray (exit_init='ls') or a zero read-out (exit_init='zero').

All other parameters are updated by Adam (or AdamW when weight_decay > 0) exactly as in the baseline.
"""
from __future__ import annotations

import math
from typing import Iterable, List, Optional

import torch
from torch.optim import Optimizer

from .layers import FourierBlock
from .periodogram import fisher_g_critical, fisher_g_pvalue, frequency_grid, local_peaks, periodogram


def find_blocks(model: torch.nn.Module) -> List[FourierBlock]:
    return [m for m in model.modules() if isinstance(m, FourierBlock)]


class HARP(Optimizer):
    def __init__(self, model: torch.nn.Module, lr: float = 1e-3, freq_lr: Optional[float] = None,
                 betas=(0.9, 0.999), eps: float = 1e-8, weight_decay: float = 0.0, mode: str = "adam",
                 gn_beta: float = 0.95, damping: float = 1e-2, trust: float = 0.25,
                 exit_every: int = 0, exit_tau: float = 1.0, exit_max: int = 4, exit_alpha: float = 1e-3,
                 exit_sep: float = 1.0, oversample: float = 4.0, nu_max: Optional[float] = None,
                 probe_every: int = 1, merge_sep: float = 0.5, exit_stop: Optional[int] = None,
                 centre: bool = True, win_beta: float = 0.99, exit_floor: float = 1.0, partial: bool = True,
                 floor: float = 1.0, park_alpha: Optional[float] = 0.5, nuisance_degree: int = 2,
                 grid_max_points: int = 20000, chart: str = "rayleigh",
                 exit_init: str = "ls"):
        self.blocks = find_blocks(model)
        fids = set()
        for b in self.blocks:
            fids.add(id(b.weight))
            if b.bias is not None:
                fids.add(id(b.bias))
        other = [p for p in model.parameters() if id(p) not in fids and p.requires_grad]
        defaults = dict(lr=lr, betas=betas, eps=eps, weight_decay=weight_decay)
        super().__init__([{"params": other}], defaults)
        self.freq_lr = lr if freq_lr is None else freq_lr
        self.mode, self.gn_beta, self.damping, self.trust = mode, gn_beta, damping, trust
        self.exit_every, self.exit_tau, self.exit_max = exit_every, exit_tau, exit_max
        self.exit_alpha, self.exit_sep, self.oversample, self.nu_max = exit_alpha, exit_sep, oversample, nu_max
        self.probe_every = probe_every
        self.merge_sep = merge_sep
        self.exit_stop = exit_stop
        self.centre = centre
        self.win_beta = win_beta
        self.exit_floor, self.partial, self.floor = exit_floor, partial, floor
        self.park_alpha = park_alpha
        self.nuisance_degree, self.grid_max_points = nuisance_degree, grid_max_points
        self.chart = chart
        self.exit_init = exit_init          # "ls": exit to the best amplitude on the ray; "zero": exit with zero read-out
        self._out_hess = None
        self.t = 0
        self.fstate = []
        for b in self.blocks:
            G, m, d = b.weight.shape
            D = d + (1 if b.bias is not None else 0)
            dev, dt = b.weight.device, b.weight.dtype
            self.fstate.append(dict(
                gn=torch.zeros(G, m, D, D, device=dev, dtype=dt), rho=torch.zeros(G, m, device=dev, dtype=dt),
                mom1=torch.zeros(G, m, d, device=dev, dtype=dt),
                gn_steps=0, exp_avg=torch.zeros(G, m, D, device=dev, dtype=dt),
                exp_avg_sq=torch.zeros(G, m, D, device=dev, dtype=dt), grids=[None] * G, exits=0))
        # read-outs of quadrature units: one second moment per complex amplitude (rotation invariant), see _adam_other
        self._pair_readout = {id(b.r_weight): b.m for b in self.blocks if b.kind == "pair"}
        if exit_every:
            for b in self.blocks:
                b.keep_readout_grad = True

    # ------------------------------------------------------------------ Gauss-Newton probe
    @torch.no_grad()
    def _accumulate(self, k: int, s: torch.Tensor):
        b, st = self.blocks[k], self.fstate[k]
        x = b._x                                        # (B, G, d)
        if b.bias is not None:
            x = torch.cat([x, torch.ones_like(x[..., :1])], dim=-1)
        B = x.shape[0]
        gn = torch.einsum("bgm,bgi,bgk->gmik", s, x, x) / B
        rho = s.mean(0)
        beta = self.gn_beta
        st["mom1"].mul_(beta).add_(torch.einsum("bgm,bgi->gmi", s, b._x) / B, alpha=1 - beta)
        st["gn"].mul_(beta).add_(gn, alpha=1 - beta)
        st["rho"].mul_(beta).add_(rho, alpha=1 - beta)
        st["gn_steps"] += 1

    def probe(self, output: torch.Tensor, loss: str = "mse", hess_scale: Optional[float] = None):
        """One Hutchinson probe of the output Fisher. Call after ``loss.backward(retain_graph=True)``.

        loss='mse': eps ~ N(0, hess_scale I) with hess_scale defaulting to 2 / (#outputs per example) (mean squared
        error over channels); loss='ce': eps = onehot(y~p) - p, which has covariance diag(p) - pp^T (softmax Fisher).
        """
        self._snapshot_readout_grads()
        if not self.blocks or (self.t % self.probe_every):
            return
        zs = [b._z for b in self.blocks]
        if loss == "ce":
            self._out_hess = 0.5                       # largest eigenvalue bound of diag(p) - pp^T
            p = torch.softmax(output.detach(), dim=-1)
            ysam = torch.multinomial(p.reshape(-1, p.shape[-1]), 1).reshape(p.shape[:-1])
            eps = torch.nn.functional.one_hot(ysam, p.shape[-1]).to(p.dtype) - p
        else:
            c = output.shape[-1] if output.dim() > 1 else 1
            scale = (2.0 / c) if hess_scale is None else hess_scale
            self._out_hess = scale
            eps = torch.randn_like(output) * math.sqrt(scale)
        grads = torch.autograd.grad(output, zs, grad_outputs=eps, retain_graph=False, allow_unused=True)
        for k, g in enumerate(grads):
            if g is not None:
                self._accumulate(k, g.detach() ** 2)

    def zero_grad(self, set_to_none: bool = True):
        super().zero_grad(set_to_none=set_to_none)
        for b in self.blocks:
            for p in (b.weight, b.bias):
                if p is not None and p.grad is not None:
                    if set_to_none:
                        p.grad = None
                    else:
                        p.grad.zero_()

    def freq_parameters(self):
        for b in self.blocks:
            yield b.weight
            if b.bias is not None:
                yield b.bias

    def _snapshot_readout_grads(self):
        # the probe's autograd.grad call would add its random cotangent to the retained read-out gradient, so keep a
        # copy of the loss gradient (the back-propagated residual) first
        for b in self.blocks:
            if b.keep_readout_grad and b._h is not None and b._h.grad is not None \
                    and getattr(b, "_delta_t", -1) != self.t:
                b._delta = b._h.grad.detach().clone()
                b._delta_t = self.t

    # ------------------------------------------------------------------ step
    @torch.no_grad()
    def step(self, closure=None):
        loss = closure() if closure is not None else None
        self._snapshot_readout_grads()
        self.t += 1
        # gradient of the read-out rotation, from the read-out at which the gradient was computed (before its update)
        with torch.no_grad():
            for b in self.blocks:
                b._gtheta = None
                if b.kind == "pair" and b.r_weight.grad is not None:
                    m = b.m
                    W, Wg = b.r_weight, b.r_weight.grad
                    b._gtheta = (W[:, m:] * Wg[:, :m] - W[:, :m] * Wg[:, m:]).sum(-1)      # (G, m)
        self._adam_other()
        for k in range(len(self.blocks)):
            self._freq_step(k)
        return loss

    def _adam_other(self):
        for group in self.param_groups:
            b1, b2 = group["betas"]
            for p in group["params"]:
                if p.grad is None:
                    continue
                st = self.state[p]
                if not st:
                    st["step"] = 0
                    st["exp_avg"] = torch.zeros_like(p)
                    st["exp_avg_sq"] = torch.zeros_like(p)
                st["step"] += 1
                if group["weight_decay"]:
                    p.mul_(1 - group["lr"] * group["weight_decay"])
                st["exp_avg"].mul_(b1).add_(p.grad, alpha=1 - b1)
                m_pair = self._pair_readout.get(id(p))
                if m_pair is not None:
                    # complex amplitude A = alpha - i beta: the second moment of |dL/dA|^2 / 2 is shared by the
                    # (cos, sin) pair, so a rotation of the phase (a change of time origin) commutes with the update
                    g2 = p.grad * p.grad
                    sh = 0.5 * (g2[:, :m_pair] + g2[:, m_pair:])
                    st["exp_avg_sq"].mul_(b2).add_(torch.cat([sh, sh], 1), alpha=1 - b2)
                else:
                    st["exp_avg_sq"].mul_(b2).addcmul_(p.grad, p.grad, value=1 - b2)
                bc1 = 1 - b1 ** st["step"]
                bc2 = 1 - b2 ** st["step"]
                denom = (st["exp_avg_sq"] / bc2).sqrt_().add_(group["eps"])
                p.addcdiv_(st["exp_avg"], denom, value=-group["lr"] / bc1)

    @torch.no_grad()
    def _window(self, k: int):
        """EMA of the input window of every group: mean (G, d) and second moment (G, d, d)."""
        b, st = self.blocks[k], self.fstate[k]
        x = b._x
        if x is None:
            return
        mu = x.mean(0)
        xc = x - mu
        cov = torch.einsum("bgi,bgk->gik", xc, xc) / x.shape[0]      # centred in the batch: no cancellation
        beta = self.win_beta
        if "win_mu" not in st:
            st["win_mu"], st["win_cov"], st["win_steps"] = torch.zeros_like(mu), torch.zeros_like(cov), 0
        st["win_mu"].mul_(beta).add_(mu, alpha=1 - beta)
        st["win_cov"].mul_(beta).add_(cov, alpha=1 - beta)
        st["win_steps"] += 1

    def _freq_step(self, k: int):
        """Adam in the base chart of the cone: Rayleigh units with the phase measured at the window centre.

        pair units (no phase parameter): coordinates  w~ = S^{1/2} w  with S the centred window covariance, gradient at
        fixed centred amplitude  g_w - xbar g_theta, and phase transport of the read-out after the step;
        sine units (phase parameter b): coordinates  (w, b) whitened by the window moment matrix [[E xx^T, xbar],[xbar^T, 1]],
        which centres the phase implicitly.  mode='ngd' instead takes a damped Gauss-Newton step with the probed blocks.
        """
        b, st = self.blocks[k], self.fstate[k]
        if b.weight.grad is None:
            return
        self._window(k)
        G, m, d = b.weight.shape
        b1, b2 = self.param_groups[0]["betas"]
        eps = self.param_groups[0]["eps"]
        t = self.t
        bcw = 1 - self.win_beta ** max(st.get("win_steps", 1), 1)
        mu = st["win_mu"] / bcw                                  # (G, d)
        cov = st["win_cov"] / bcw                                # (G, d, d)
        cov = 0.5 * (cov + cov.transpose(-1, -2))
        m2 = cov + mu.unsqueeze(-1) * mu.unsqueeze(-2)
        tr = cov.diagonal(dim1=-2, dim2=-1).sum(-1).clamp_min(1e-30) / d
        cov = cov + 1e-6 * tr[:, None, None] * torch.eye(d, device=cov.device, dtype=cov.dtype)
        gw = b.weight.grad
        centred = False
        if b.bias is not None:
            gb = b.bias.grad if b.bias.grad is not None else torch.zeros_like(b.bias)
            g = torch.cat([gw, gb.unsqueeze(-1)], -1)                                # (G, m, d+1)
            M = torch.zeros(G, d + 1, d + 1, device=gw.device, dtype=gw.dtype)
            M[:, :d, :d], M[:, :d, d], M[:, d, :d], M[:, d, d] = m2, mu, mu, 1.0
            M = M + 1e-6 * tr[:, None, None] * torch.eye(d + 1, device=gw.device, dtype=gw.dtype)
            Lw = torch.linalg.cholesky(M)                                            # (G, D, D)
        else:
            g = gw.clone()
            Lw = torch.linalg.cholesky(cov)
            if self.centre and b.kind == "pair" and getattr(b, "_gtheta", None) is not None:
                centred = True
                g = g - b.omega0 * mu.unsqueeze(1) * b._gtheta.unsqueeze(-1)
            elif not self.centre:
                Lw = torch.linalg.cholesky(m2 + 1e-6 * tr[:, None, None] * torch.eye(d, device=gw.device, dtype=gw.dtype))
        Lt = Lw.unsqueeze(1).expand(G, m, *Lw.shape[1:])          # base metric: used by the trust region
        if self.chart == "raw":                      # ablation: Adam on the raw frequencies (no Rayleigh whitening)
            Lw = torch.eye(Lw.shape[-1], device=Lw.device, dtype=Lw.dtype).expand_as(Lw).contiguous()
        Lb = Lw.unsqueeze(1).expand(G, m, *Lw.shape[1:])
        if self.mode == "adam":
            gt = torch.linalg.solve_triangular(Lb, g.unsqueeze(-1), upper=False).squeeze(-1)
            st["exp_avg"].mul_(b1).add_(gt, alpha=1 - b1)
            st["exp_avg_sq"].mul_(b2).addcmul_(gt, gt, value=1 - b2)
            u = (st["exp_avg"] / (1 - b1 ** t)) / ((st["exp_avg_sq"] / (1 - b2 ** t)).sqrt() + eps)
            step = torch.linalg.solve_triangular(Lb.transpose(-1, -2), u.unsqueeze(-1), upper=True).squeeze(-1)
            step = step * self.freq_lr
        elif self.mode == "ngd":
            D = g.shape[-1]
            eye = torch.eye(D, device=g.device, dtype=g.dtype)
            bc = 1 - self.gn_beta ** max(st["gn_steps"], 1)
            gn = st["gn"] / bc
            rho = st["rho"] / bc
            rho_max = rho.max(dim=1, keepdim=True).values.clamp_min(1e-30)
            base = Lb @ Lb.transpose(-1, -2)
            if centred:
                gn = rho[..., None, None] * base
            A = gn + (self.damping * rho_max - rho).clamp_min(0)[..., None, None] * base + 1e-12 * eye
            st["exp_avg"].mul_(b1).add_(g, alpha=1 - b1)
            step = torch.linalg.solve(A, (st["exp_avg"] / (1 - b1 ** t)).unsqueeze(-1)).squeeze(-1) * self.freq_lr
        else:
            raise ValueError(self.mode)
        if self.trust and self.trust > 0:
            # base distance of the step in radians of effective phase (std across the window)
            z = (Lt.transpose(-1, -2) @ step.unsqueeze(-1)).squeeze(-1)
            dist = z.norm(dim=-1) * b.omega0
            scale = (self.trust / dist.clamp_min(1e-30)).clamp(max=1.0)
            step = step * scale.unsqueeze(-1)
        b.weight.sub_(step[..., :d])
        if b.bias is not None:
            b.bias.sub_(step[..., d])
        if self.floor and self.floor > 0:
            # identifiability floor: a frequency whose phase spread across the window is below that of one Rayleigh
            # unit (2 pi / sqrt(12) rad for a uniform window) is confounded with the trend; keep it on the boundary
            Lc = torch.linalg.cholesky(cov)                                          # (G, d, d)
            wf = b.weight * b.omega0                                                 # (G, m, d)
            spread = (wf @ Lc).norm(dim=-1)                                          # (G, m): std of nu.x
            target = self.floor * 2 * math.pi / math.sqrt(12.0)
            low = spread < target
            if bool(low.any()):
                fac = (target / spread.clamp_min(1e-12)).clamp(max=1e6)
                new_w = torch.where(low.unsqueeze(-1), b.weight * fac.unsqueeze(-1), b.weight)
                zero = low & (spread < 1e-9)
                if bool(zero.any()):
                    rnd = torch.randn_like(b.weight)
                    rs = ((rnd * b.omega0) @ Lc).norm(dim=-1, keepdim=True).clamp_min(1e-12)
                    new_w = torch.where(zero.unsqueeze(-1), rnd * target / rs, new_w)
                dw = new_w - b.weight
                b.weight.copy_(new_w)
                step = step.clone()
                step[..., :d] = step[..., :d] - dw                                   # total move, for phase transport
        if centred:
            theta = b.omega0 * (step[..., :d] * mu.unsqueeze(1)).sum(-1)               # (G, m)
            ct, sn = torch.cos(theta).unsqueeze(-1), torch.sin(theta).unsqueeze(-1)
            al, be = b.r_weight[:, :m].clone(), b.r_weight[:, m:].clone()
            b.r_weight[:, :m] = al * ct + be * sn
            b.r_weight[:, m:] = be * ct - al * sn
            rs = self.state.get(b.r_weight, None)
            if rs and "exp_avg" in rs:                      # transport the first moment with the amplitude
                ea = rs["exp_avg"]
                al, be = ea[:, :m].clone(), ea[:, m:].clone()
                ea[:, :m] = al * ct + be * sn
                ea[:, m:] = be * ct - al * sn

    # ------------------------------------------------------------------ apex exits
    def wants_exit(self) -> bool:
        return bool(self.exit_every) and self.t > 0 and self.t % self.exit_every == 0

    @torch.no_grad()
    def exit_scan(self) -> int:
        """Moves between the apex and the rest of the cone, decided by two classical tests.

        Call right after ``step()`` that followed a backward pass (the blocks keep the gradient that reached their
        read-out outputs when ``exit_every > 0``).  For every group of every block:
          1. merge: two quadrature units closer than ``merge_sep`` Rayleigh units are fused (collisions);
          2. return (backward elimination): a unit whose partial power -- the part of its output that the other units
             and a window polynomial cannot reproduce -- is below the level that the largest peak of a white-noise
             periodogram exceeds with probability ``park_alpha`` goes back to the apex; the part of its output that the
             other units can reproduce is handed over to their read-outs, so the block output changes only by the
             partial part;
          3. exit (forward selection): a peak nu* of the residual periodogram (the Riemannian gradient at the apex) is
             taken when Fisher's g-test rejects 'no hidden periodicity' at level ``exit_alpha``, it lies more than
             ``exit_sep`` Rayleigh units from every kept unit, and its gain P(nu*)/2 exceeds (1 + exit_tau) times the
             partial cost of the unit it replaces.  The new unit starts at the best amplitude on the exit ray
             (one Gauss-Newton step for its read-out, ``exit_init='ls'``) or at zero read-out (``'zero'``).
        No exits after ``exit_stop`` steps (merges and returns continue).  Returns the number of exits.
        """
        moved = 0
        for k, b in enumerate(self.blocks):
            if getattr(b, "_delta", None) is None or b._x is None:
                continue
            st = self.fstate[k]
            x_all, delta_all = b._x, b._delta
            G, m, d = b.weight.shape
            if d > 2:
                continue
            Bn = x_all.shape[0]
            bc = 1 - self.gn_beta ** max(st["gn_steps"], 1)
            rho = st["rho"] / bc
            age = st.setdefault("age", torch.full((G, m), 10 ** 9, device=rho.device, dtype=torch.long))
            age += self.exit_every
            for g in range(G):
                x, delta = x_all[:, g, :], delta_all[:, g, :] * Bn      # per-example loss gradient at the read-out
                if st["grids"][g] is None:
                    span = float((x.max(0).values - x.min(0).values).min())
                    numax = self._default_numax(x)
                    if self.nu_max is not None:
                        numax = min(numax, self.nu_max)
                    ray0 = 2 * math.pi / max(span, 1e-12)
                    grid = frequency_grid(x, numax, oversample=self.oversample, nu_min=self.exit_floor * ray0,
                                          max_points=self.grid_max_points)
                    st["grids"][g] = grid[grid.norm(dim=1) >= self.exit_floor * ray0 - 1e-9]
                    st.setdefault("rayleigh", {})[g] = ray0
                grid = st["grids"][g]
                ray = st["rayleigh"][g]
                if b.kind == "pair" and b.bias is None:
                    self._merge(k, g, x, ray, rho[g], age[g])
                power, coef = periodogram(x, delta, grid)
                total = float(power.sum())
                if total <= 0:
                    continue
                dens = self.oversample ** d                    # grid points per independent ordinate
                n_eff = max(int(grid.shape[0] / dens), 2)
                scale = total / dens                           # sum over independent ordinates
                if self.park_alpha is not None and self.park_alpha > 0:
                    p_out = fisher_g_critical(self.park_alpha, n_eff) * scale
                    st["returns"] = st.get("returns", 0) + self._backward(k, g, x, rho[g], age[g], p_out)
                if self.exit_stop is not None and self.t > self.exit_stop:
                    continue                                   # late phase: no new exits
                r = rho[g].clone()
                if self.partial:
                    r = r * self._partial_fraction(b, g, x)
                protected = age[g] < 2 * self.exit_every
                r[protected] = float("inf")
                order = torch.argsort(r)                       # least valuable first
                keep = torch.ones(m, dtype=torch.bool, device=r.device)
                freqs = b.effective_frequencies()[g]
                peaks = local_peaks(power, grid, radius=ray)
                if getattr(self, "debug", False):
                    fr = freqs.norm(dim=1)
                    info = [(round(float(fr[i]), 1), f"{float(rho[g][i]):.3g}", f"{float(r[i]):.3g}")
                            for i in order[:6].tolist()]
                    pk = [(round(float(grid[pi].norm()), 1), f"{float(power[pi]):.3g}",
                           f"{fisher_g_pvalue(float(power[pi]) / scale, n_eff):.2g}") for pi in peaks[:5].tolist()]
                    print(f"[t={self.t}] weakest (freq, rho, cost)={info}\n         peaks (nu, P, p)={pk}")
                used = 0
                for pi in peaks.tolist():
                    if used >= self.exit_max:
                        break
                    pval = fisher_g_pvalue(float(power[pi]) / scale, n_eff)
                    if pval > self.exit_alpha:
                        break                                   # peaks are sorted: the rest are weaker
                    nu = grid[pi]
                    j = int(order[used])
                    if not torch.isfinite(r[j]) or float(power[pi]) <= (1 + self.exit_tau) * float(r[j]):
                        break
                    kept = keep.clone()
                    kept[j] = False
                    if kept.any():
                        f_k = freqs[kept]
                        dmin = torch.minimum((f_k - nu).norm(dim=1), (f_k + nu).norm(dim=1)).min()
                        if float(dmin) < self.exit_sep * ray:
                            continue
                    self._reseed(k, g, j, nu, coef[pi], x, delta)
                    keep[j] = True
                    age[g, j] = 0
                    freqs = b.effective_frequencies()[g]
                    used += 1
                moved += used
            st["exits"] += moved
        return moved

    @torch.no_grad()
    def _unit_features(self, b: FourierBlock, g: int, x: torch.Tensor) -> torch.Tensor:
        z = x @ b.weight[g].T
        if b.bias is not None:
            z = z + b.bias[g]
        z = b.omega0 * z
        return torch.cat([torch.cos(z), torch.sin(z)], 1) if b.kind == "pair" else torch.sin(z)

    def _nuisance(self, x: torch.Tensor) -> torch.Tensor:
        """Columns the rest of the model represents without oscillatory units: the read-out bias (constant) and, for
        harmonic regression with a polynomial trend, the window polynomial up to degree ``nuisance_degree`` (<= 2)."""
        d = x.shape[1]
        cols = [torch.ones_like(x[:, :1])]
        if d <= 2 and self.nuisance_degree >= 1:
            xc = (x - x.mean(0)) / x.std(0).clamp_min(1e-12)
            cols.append(xc)
            if self.nuisance_degree >= 2:
                cols.append(torch.stack([xc[:, i] * xc[:, k] for i in range(d) for k in range(i, d)], 1))
        return torch.cat(cols, 1)

    @torch.no_grad()
    def _backward(self, k: int, g: int, x: torch.Tensor, rho: torch.Tensor, age: torch.Tensor, p_out: float) -> int:
        """Backward elimination on the cone: return insignificant units to the apex, one at a time.

        The partial power of unit j is rho_j times the share of its output that the other unit features and the window
        polynomial cannot reproduce (Schur complement of the feature Gram matrix).  While the smallest partial power
        is below ``p_out`` (the white-noise level of the periodogram maximum), that unit's read-out is regressed on
        the other units' features and the read-out bias, the fitted part is added to their read-outs, and the unit
        returns to the apex with zero read-out.
        """
        b, st = self.blocks[k], self.fstate[k]
        m = b.m
        Fu = self._unit_features(b, g, x).double()                       # (n, fan_in)
        N = self._nuisance(x).double()
        n = Fu.shape[0]
        R = b.r_weight[g]                                                 # (fan_in, c) -- edited in place
        returned = 0
        alive = [j for j in range(m) if float(R[list(b.unit_columns(j))].abs().sum()) > 0]
        while alive:
            cols_alive = [c for j in alive for c in b.unit_columns(j)]
            F = torch.cat([Fu[:, cols_alive], N], 1)
            p = F.shape[1]
            A = F.T @ F / n
            A = A + 1e-8 * A.diagonal().mean() * torch.eye(p, dtype=A.dtype, device=A.device)
            Ai = torch.linalg.inv(A)
            Rd = R.double()
            best, bj, pos = float("inf"), None, 0
            for j in alive:
                cols = list(b.unit_columns(j))
                idx = list(range(pos, pos + len(cols)))
                pos += len(cols)
                if age[j] < 2 * self.exit_every:
                    continue
                rj = Rd[cols]
                tot = float((rj * (A[idx][:, idx] @ rj)).sum())
                part = float((rj * (torch.linalg.inv(Ai[idx][:, idx]) @ rj)).sum())
                cost = float(rho[j]) * part / max(tot, 1e-300)
                if cost < best:
                    best, bj = cost, j
            if bj is None or best >= p_out:
                break
            # hand the reproducible part of unit bj's output to the other units and the read-out bias
            cols = list(b.unit_columns(bj))
            hj = Fu[:, cols] @ Rd[cols]                                    # (n, c)
            others = [c for j in alive if j != bj for c in b.unit_columns(j)]
            Fo = torch.cat([Fu[:, others], torch.ones(n, 1, dtype=Fu.dtype, device=Fu.device)], 1)
            Go = Fo.T @ Fo / n
            Go = Go + 1e-8 * Go.diagonal().mean() * torch.eye(Go.shape[0], dtype=Go.dtype, device=Go.device)
            coef = torch.linalg.solve(Go, Fo.T @ hj / n)                   # (len(others)+1, c)
            R[others] += coef[:-1].to(R.dtype)
            b.r_bias[g] += coef[-1].to(R.dtype)
            self._clear_unit(k, g, bj)
            rho[bj] = 0.0
            age[bj] = 10 ** 9
            alive.remove(bj)
            returned += 1
        return returned

    def _clear_unit(self, k: int, g: int, j: int):
        b, st = self.blocks[k], self.fstate[k]
        rs = self.state.get(b.r_weight, None)
        for col in b.unit_columns(j):
            b.r_weight[g, col].zero_()
            if rs:
                rs["exp_avg"][g, col].zero_()
                rs["exp_avg_sq"][g, col].zero_()
        st["exp_avg"][g, j].zero_()
        st["exp_avg_sq"][g, j].zero_()
        st["gn"][g, j].zero_()
        st["rho"][g, j].zero_()

    def _merge(self, k: int, g: int, x: torch.Tensor, ray: float, rho: torch.Tensor, age: torch.Tensor):
        """Collisions on the cone: two quadrature units closer than ``merge_sep`` Rayleigh units are fused.

        The pair (nu1, A1), (nu2, A2) (complex amplitudes A = alpha - i beta of exp(i nu x)) is replaced by one unit at
        the power-weighted frequency with the amplitude that matches both at the window centre; the other unit returns
        to the apex (zero read-out) and becomes available for a periodogram exit.
        """
        b, st = self.blocks[k], self.fstate[k]
        if self.merge_sep <= 0:
            return
        m = b.m
        W = b.r_weight[g]                                   # (2m, c)
        freqs = b.effective_frequencies()[g]                # (m, d)
        xc = x.mean(0)
        amp2 = (W[:m] ** 2 + W[m:] ** 2).sum(1)
        live = torch.nonzero(amp2 > 0).flatten().tolist()
        done = set()
        for i in live:
            if i in done:
                continue
            for j in live:
                if j <= i or j in done:
                    continue
                dvec = freqs[i] - freqs[j]
                flip = False
                if float((freqs[i] + freqs[j]).norm()) < float(dvec.norm()):
                    dvec, flip = freqs[i] + freqs[j], True
                if float(dvec.norm()) >= self.merge_sep * ray:
                    continue
                wi, wj = float(amp2[i]), float(amp2[j])
                nj = -freqs[j] if flip else freqs[j]
                nu = (wi * freqs[i] + wj * nj) / max(wi + wj, 1e-30)
                Ai = torch.complex(W[i], -W[m + i])
                Aj = torch.complex(W[j], (W[m + j] if flip else -W[m + j]))
                pi_, pj_ = float((freqs[i] - nu) @ xc), float((nj - nu) @ xc)
                A = Ai * complex(math.cos(pi_), math.sin(pi_)) + Aj * complex(math.cos(pj_), math.sin(pj_))
                keep, drop = (i, j) if wi >= wj else (j, i)
                b.weight[g, keep] = nu / b.omega0
                W[keep] = A.real
                W[m + keep] = -A.imag
                W[drop].zero_()
                W[m + drop].zero_()
                for col in (keep, m + keep, drop, m + drop):
                    rs = self.state.get(b.r_weight, None)
                    if rs:
                        rs["exp_avg"][g, col].zero_()
                        rs["exp_avg_sq"][g, col].zero_()
                for u in (keep, drop):
                    st["exp_avg"][g, u].zero_()
                    st["exp_avg_sq"][g, u].zero_()
                st["rho"][g, drop].zero_()
                st["gn"][g, drop].zero_()
                rho[drop] = 0.0
                age[drop] = 10 ** 9
                done.update((i, j))
                break

    @torch.no_grad()
    def _partial_fraction(self, b: FourierBlock, g: int, x: torch.Tensor) -> torch.Tensor:
        """Share of every unit's output power that the other units and a window polynomial cannot reproduce.

        With F = [features of all units, 1, x, x x^T] and the Gram matrix A = F^T F / n, the residual Gram matrix of
        unit j's features after regressing them on all other columns is the Schur complement S_j = (A^{-1}_{jj})^{-1}
        (a Type-III / partial sum of squares).  The unit's partial power is r_j^T S_j r_j against its total power
        r_j^T A_jj r_j, with r_j its read-out.  Units that cancel each other or are aliased with the trend (frequency
        inside the main lobe of zero) have a small partial power and are the first to leave for a periodogram peak.
        """
        m, d = b.m, x.shape[1]
        w = b.weight[g]                                                   # (m, d)
        z = x @ w.T
        if b.bias is not None:
            z = z + b.bias[g]
        z = b.omega0 * z
        feats = [torch.cos(z), torch.sin(z)] if b.kind == "pair" else [torch.sin(z)]
        F = torch.cat(feats + [self._nuisance(x)], 1).double()
        n, p = F.shape
        A = F.T @ F / n
        A = A + 1e-8 * (A.diagonal().mean()) * torch.eye(p, dtype=A.dtype, device=A.device)
        Ai = torch.linalg.inv(A)
        R = b.r_weight[g].double()                                        # (fan_in, c)
        frac = torch.ones(m, dtype=x.dtype, device=x.device)
        for j in range(m):
            cols = list(b.unit_columns(j))
            rj = R[cols]                                                  # (k, c)
            tot = float((rj * (A[cols][:, cols] @ rj)).sum())
            if tot <= 0:
                frac[j] = 0.0
                continue
            Sj = torch.linalg.inv(Ai[cols][:, cols])
            frac[j] = float((rj * (Sj @ rj)).sum()) / tot
        return frac.clamp(0.0, 1.0)

    def _default_numax(self, x: torch.Tensor) -> float:
        # half the median spacing along each axis (Nyquist for regular sampling), capped for very dense inputs
        xs = torch.sort(x[:, 0]).values
        gaps = (xs[1:] - xs[:-1])
        gaps = gaps[gaps > 0]
        med = float(gaps.median()) if gaps.numel() else 1.0
        return math.pi / max(med, 1e-12)

    def _reseed(self, k: int, g: int, j: int, nu: torch.Tensor, c: torch.Tensor, x: torch.Tensor,
                delta: torch.Tensor):
        b, st = self.blocks[k], self.fstate[k]
        b.weight[g, j] = nu / b.omega0
        if b.bias is not None:
            # phase maximising || E[delta sin(nu.x + phi)] ||
            phis = torch.linspace(0, math.pi, 17, device=x.device, dtype=x.dtype)[:-1]
            ang = x @ nu
            best, bphi = -1.0, 0.0
            for phi in phis:
                v = (delta * torch.sin(ang + phi).unsqueeze(1)).mean(0).norm()
                if float(v) > best:
                    best, bphi = float(v), float(phi)
            b.bias[g, j] = bphi / b.omega0
        cols = list(b.unit_columns(j))
        for col in cols:
            b.r_weight[g, col].zero_()
            rs = self.state.get(b.r_weight, None)
            if rs:
                rs["exp_avg"][g, col].zero_()
                rs["exp_avg_sq"][g, col].zero_()
        if self.exit_init == "ls" and self._out_hess:
            # best point on the exit ray: one Gauss-Newton step for the new read-out with the others held fixed,
            # R = -(E f f^T)^{-1} E[f delta^T] / s, the constant column absorbing the mean (it stays with the bias)
            F = self._unit_features(b, g, x)[:, cols] if b.kind == "pair" else self._unit_features(b, g, x)[:, [j]]
            Fa = torch.cat([F, torch.ones_like(F[:, :1])], 1)
            A = Fa.T @ Fa / x.shape[0]
            A = A + 1e-6 * torch.trace(A) / A.shape[0] * torch.eye(A.shape[0], device=A.device, dtype=A.dtype)
            R = -torch.linalg.solve(A, Fa.T @ delta / x.shape[0]) / self._out_hess
            for i, col in enumerate(cols):
                b.r_weight[g, col] = R[i]
        st["exp_avg"][g, j].zero_()
        st["exp_avg_sq"][g, j].zero_()
        st["gn"][g, j].zero_()
        st["rho"][g, j].zero_()


class Lion(Optimizer):
    """Lion (Chen et al., 2023): sign of an interpolated momentum, decoupled weight decay."""

    def __init__(self, params: Iterable, lr: float = 1e-4, betas=(0.9, 0.99), weight_decay: float = 0.0):
        super().__init__(params, dict(lr=lr, betas=betas, weight_decay=weight_decay))

    @torch.no_grad()
    def step(self, closure=None):
        loss = closure() if closure is not None else None
        for group in self.param_groups:
            b1, b2 = group["betas"]
            for p in group["params"]:
                if p.grad is None:
                    continue
                st = self.state[p]
                if not st:
                    st["exp_avg"] = torch.zeros_like(p)
                if group["weight_decay"]:
                    p.mul_(1 - group["lr"] * group["weight_decay"])
                upd = st["exp_avg"].mul(b1).add(p.grad, alpha=1 - b1).sign_()
                p.add_(upd, alpha=-group["lr"])
                st["exp_avg"].mul_(b2).add_(p.grad, alpha=1 - b2)
        return loss
