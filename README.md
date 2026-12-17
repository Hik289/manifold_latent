<div align="center">

<h1>HARP: Optimizing Learnable Frequencies through the Residual Periodogram</h1>

<p>
  <b>Anonymous Authors</b><br>
  <i>Under review at ICML 2027</i>
</p>

<p>
  <a href="#getting-started"><img alt="Python 3.9+" src="https://img.shields.io/badge/Python-3.9%2B-3776AB?logo=python&logoColor=white"></a>
  <a href="#getting-started"><img alt="PyTorch 2.0+" src="https://img.shields.io/badge/PyTorch-2.0%2B-EE4C2C?logo=pytorch&logoColor=white"></a>
  <a href="https://github.com/Hik289/manifold_latent/actions/workflows/ci.yml"><img alt="Tests" src="https://github.com/Hik289/manifold_latent/actions/workflows/ci.yml/badge.svg"></a>
  <a href="LICENSE"><img alt="License: MIT" src="https://img.shields.io/badge/License-MIT-6e7781"></a>
  <a href="#citation"><img alt="ICML 2027" src="https://img.shields.io/badge/ICML-2027-1f6feb"></a>
</p>

<p>
  <a href="#overview"><b>Overview</b></a> &nbsp;·&nbsp;
  <a href="#method"><b>Method</b></a> &nbsp;·&nbsp;
  <a href="#theory"><b>Theory</b></a> &nbsp;·&nbsp;
  <a href="#results"><b>Results</b></a> &nbsp;·&nbsp;
  <a href="#getting-started"><b>Getting Started</b></a> &nbsp;·&nbsp;
  <a href="#reproducing-the-paper"><b>Reproduction</b></a> &nbsp;·&nbsp;
  <a href="#citation"><b>Citation</b></a>
</p>

</div>

<p align="center">
  <img src="assets/harp_overview.png" width="100%" alt="HARP on the frequency-phase cone. A unit is a point of a Euclidean cone with its apex at r = 0, and blue pins on the rim show the residual periodogram P. Step: a teal arrow moves a unit along the rim to the frequency nu plus. One inset shows the trust region of radius Delta = 0.25 that caps the proposal of Adam; another shows phase transport on the phase cylinder, which keeps the centered phase fixed. Return: a dashed blue arrow takes a unit with low partial power to the apex. Exit: a solid purple arrow leaves the apex for the highest peak omega star, found by a scan every K steps in the first 75% of training; if the peak is accepted, the amplitude is refitted.">
</p>
<p align="center"><sub><b>Figure 1. Steps and moves of HARP.</b> A unit is a point of a Euclidean cone: its amplitude <i>r</i> is the distance to the apex; its phase <i>φ<sup>c</sup></i> at the center of the data and its frequency <i>L</i><sup>⊤</sup><i>ν</i> in Rayleigh coordinates give the direction. Pins show the residual periodogram <i>P</i>, the power left unexplained at each frequency. <b>Step</b> (teal, magnified in the insets): Adam moves <i>L</i><sup>⊤</sup><i>ν</i> by at most Δ, and phase transport keeps <i>φ<sup>c</sup></i> fixed. <b>Moves</b> (every <i>K</i> steps): a unit with low partial power (dot on its pin) returns to the apex (dashed), and an idle unit exits along the steepest ray (solid) to the highest peak <i>ω</i><sup>★</sup> if Fisher's <i>g</i> test finds it significant. Steps climb the nearest lobe of <i>P</i>; moves reach the others.</sub></p>

> **TL;DR.** HARP trains the frequencies of oscillatory units (Fourier features, harmonic regression, sinusoidal
> layers) in the Gauss–Newton geometry of a sum of sinusoids. Each unit lives on a Euclidean cone whose apex holds the
> idle units. HARP takes Adam steps in the flat base of the cone, where they do not depend on the time unit or the time
> origin, and moves units through the apex to the significant peaks of the residual periodogram.

<table align="center">
  <tr>
    <td align="center" valign="top" width="25%"><h3>24 / 24</h3><sub>synthetic tones found, with frequency errors at the Cramér–Rao bound</sub></td>
    <td align="center" valign="top" width="25%"><h3>−33%</h3><sub>geometric-mean forecast error against the best of seven baselines on 20 classic series</sub></td>
    <td align="center" valign="top" width="25%"><h3>+3.1 dB</h3><sub>mean PSNR over Adam, from the same initialization, on 15 periodic textures</sub></td>
    <td align="center" valign="top" width="25%"><h3>exact</h3><sub>invariance of the iterates to the unit and the origin of every input coordinate</sub></td>
  </tr>
</table>

## Overview

Many models compute features $`\alpha\cos(\nu^\top x)+\beta\sin(\nu^\top x)`$ with a learnable frequency $`\nu`$:
Fourier-feature networks, sinusoidal representation networks, periodic embeddings of numerical features, spectral
mixture kernels, and the seasonal blocks of harmonic regression and forecasting models. The frequency is usually
trained by Adam on its raw value, and this has three problems.

- **Side lobes.** As a function of one frequency, the loss is the periodogram of the residuals. A window of span
  $`T`$ gives it a side lobe about every Rayleigh unit $`2\pi/T`$, and each side lobe is a local optimum. A unit
  that starts ten Rayleigh units from a hidden periodicity must cross ten local optima to reach it.
- **Units and origins.** The step is measured in the units of $`x`$. Indexing monthly data from 1949–1960 by
  calendar year couples phase and frequency so strongly that their Gauss–Newton block has condition number
  $`1.2\cdot10^{12}`$, and no rescaling of time brings it below $`10^6`$.
- **Idle units.** The gradient of a frequency is proportional to the amplitude of its unit, so a unit whose
  amplitude has shrunk to zero never moves again.

Classical statistics solves the same problem with the periodogram, Fisher's $`g`$ test and least squares. **HARP**
connects these tools with the geometry of the parameter space and wraps Adam:

- **Units and origins do not matter.** Its iterates commute with every rescaling and translation of each input
  coordinate, exactly; the test error does not change when time is measured in other units or from another origin.
- **Out of the side lobes.** Idle units leave the apex at the peaks of the residual periodogram that Fisher's $`g`$
  test finds significant, the steepest directions out of the apex, with their least-squares amplitude.
- **Statistically efficient.** Its fixed points are least-squares fits, whose frequency errors attain the
  Cramér–Rao bound, and a scan on pure noise makes a false exit with probability at most $`\alpha_{\rm in}`$.
- **Drop-in.** One extra probe per step and one periodogram every $`K=50`$ steps; the rest of the model is trained
  by Adam as before.

## Method

**Units.** A block of $`m`$ units maps an input $`x\in\mathbb R^d`$ to

```math
h(x)=b+\sum_{j=1}^m u_j(x),\qquad u_j(x)=\alpha_j\cos(\nu_j^\top x)+\beta_j\sin(\nu_j^\top x)=\mathrm{Re}\bigl(A_je^{i\nu_j^\top x}\bigr),\qquad A_j=\alpha_j-i\beta_j .
```

The *window* is the empirical law of the inputs, with mean $`\bar x`$ and covariance $`\Sigma=LL^\top`$, and the
*residual* $`\delta=\partial\ell/\partial h`$ is the per-example loss gradient at the block output. The
*residual periodogram* is the power of the residual at a frequency $`\nu`$:

```math
P(\nu)=\bigl\Vert\,\mathbb E\,\delta(x)\,e^{-i\nu^\top x}\bigr\Vert^2 .
```

**The cone.** For squared error, the Gauss–Newton metric of one unit with amplitude $`r=|A|`$, centered phase
$`\varphi^c`$ and frequency $`\nu`$ is, up to leakage terms,

```math
ds^2=\tfrac12\Bigl(dr^2+r^2\bigl(d\varphi^{c\,2}+d\tilde\nu^\top d\tilde\nu\bigr)\Bigr),\qquad \tilde\nu=L^\top\nu ,
```

a Euclidean cone over a flat base. Its distance is
$`d^2=\tfrac12\bigl(r_1^2+r_2^2-2r_1r_2\cos\min(d_B,\pi)\bigr)`$, so two units whose base distance exceeds $`\pi`$,
about $`\sqrt3`$ Rayleigh units, are joined only through the apex $`r=0`$, and the steepest way out of the apex, with
slope $`\partial_r\mathcal L=-\sqrt{P(\nu)}`$, leads to the highest peak of the residual periodogram.

**Adam in the base chart.** HARP centers the frequency gradient at the middle of the window, whitens it into
Rayleigh coordinates, and takes an Adam step there:

```math
\begin{aligned}
\text{centered gradient}\qquad & g^c_j=\nabla_{\nu_j}\mathcal L-\bar x\,g_{\theta_j},\qquad
g_{\theta_j}=\textstyle\sum_k\bigl(\beta_{jk}\,\partial_{\alpha_{jk}}\mathcal L-\alpha_{jk}\,\partial_{\beta_{jk}}\mathcal L\bigr)\\[3pt]
\text{step}\qquad & \Delta\nu_j=-\eta\,L^{-\top}\,\mathrm{Adam}\bigl(L^{-1}g^c_j\bigr),\qquad \Vert L^\top\Delta\nu_j\Vert\le\Delta=0.25\ \text{rad}\\[3pt]
\text{phase transport}\qquad & A_j\leftarrow A_j\,e^{-i\Delta\nu_j^\top\bar x}
\end{aligned}
```

The read-outs and all other parameters are updated by Adam, with one second moment per complex amplitude. An
identifiability floor keeps every frequency at least one Rayleigh unit from zero, where the bias and the trend absorb it.

**Moves through the apex.** Every $`K=50`$ steps HARP computes the residual periodogram on a grid and makes three
kinds of moves, a stepwise regression on the cone:

| Move | When | What happens |
| :-- | :-- | :-- |
| **Merge** | two units closer than ½ Rayleigh unit | the units are fused, their amplitudes added |
| **Return** | the partial power of a unit is at the noise level (level $`\alpha_{\rm out}=0.5`$) | the unit goes to the apex; the part of its output the others can reproduce is handed to them |
| **Exit** | Fisher's $`g`$ test finds a periodogram peak significant at level $`\alpha_{\rm in}`$ and it beats the weakest unit by a margin $`\tau=1`$ | an idle unit leaves the apex at the peak, with its least-squares amplitude |

The *partial power* of a unit is the part of its output that the other units and the trend cannot reproduce, the
Type-III sum of squares of stepwise regression. Since $`\alpha_{\rm in}\ll\alpha_{\rm out}`$, exits and returns
cannot cycle when the units are at least one Rayleigh unit apart. No exits are made in the last quarter of training.

## Theory

Every statement is proved in the appendix of the paper, which runs to more than 200 pages.

| | Adam on raw frequencies | Adam from periodogram peaks | **HARP** |
| :-- | :-: | :-: | :-: |
| Iterates independent of the time unit and origin | ✗ | ✗ | ✓ exact |
| Phase–frequency conditioning ($`d=1`$, calendar time) | $`\kappa\ge1+\bar x^2/\sigma_x^2`$ | $`\kappa\ge1+\bar x^2/\sigma_x^2`$ | rate independent of $`\bar x`$, $`\Sigma`$ |
| Leaves a side lobe | crosses about $`k`$ local optima | only at initialization | through the apex |
| Idle units ($`r\to0`$) | frozen | frozen | exit at periodogram peaks |
| False exits on white noise | – | – | at most $`\alpha_{\rm in}`$ per scan of the independent ordinates |
| Frequency error at a fit | – | – | Cramér–Rao bound |

- **The cone.** Under the Gauss–Newton metric, a unit is a point of a Euclidean cone over a flat base; the cone is a
  complete CAT(0) space, and its geodesics between frequencies more than $`\sqrt3`$ Rayleigh units apart pass through
  the apex.
- **The apex.** The slope $`\partial_r\mathcal L`$ along a ray out of the apex is at least $`-\sqrt{P(\nu)}`$, with equality at
  the optimal phase, and the residual periodogram equals the profile-likelihood decrease of a new unit up to terms of
  the size of the window's leakage.
- **Equivariance.** For $`x'=Mx+v`$ with $`M`$ diagonal, the iterates of HARP on $`(x',y)`$ compute the same function
  as those on $`(x,y)`$ at every step; the Cholesky factor transforms as $`L'=MLD`$, $`D=\mathrm{diag}(\mathrm{sign}\,M_{ii})`$.
- **Moves.** An exit that passes the swap test lowers the refitted loss by at least $`\tfrac\tau2\rho_j\pi_j`$; a
  scan of the independent ordinates of Gaussian white noise makes a false exit with probability at most
  $`\alpha_{\rm in}`$; for units at least one Rayleigh unit apart the moves cannot cycle and are finite; for $`k`$
  separated sinusoids, with one exit per scan and an exit level that decreases with $`n`$, the units that remain away
  from the apex converge to the $`k`$ true frequencies.
- **Efficiency.** The least-squares fit is a fixed point of HARP, its frequencies are asymptotically normal with
  covariance $`2\sigma^2\Sigma^{-1}/(na_k^2)`$, the Cramér–Rao bound, and a Gauss–Newton step in the base chart
  contracts at a rate that depends on neither $`\bar x`$ nor $`\Sigma`$.

## Results

> [!NOTE]
> Every configuration is trained once for 2000 epochs. The step size and a second hyperparameter (the weight decay
> for the baselines, the exit level $`\alpha_{\rm in}`$ for HARP) are selected on validation data, and the test
> metric is computed once. A difference counts when it exceeds 3%. The JSON records in [`results/`](results) hold
> every number below.

We compare HARP with seven optimizers on identical models: Adam (AdamW), RMSprop, SGD with Nesterov momentum (SGD-N),
Lion, full-batch L-BFGS, Adam started from the highest peaks of the training periodogram (Adam+P), and Adam+P with a
hundred times smaller step for the frequencies (Adam-2s).

### Controlled experiments

<p align="center">
  <img src="assets/harp_controlled.png" width="100%" alt="Three panels. (a) Test MSE on six hidden tones after a change of time unit (x 0.01 to x 100) or time origin (+10, +1000, calendar months from 1990), log scale: HARP 0.0109 in all eight runs; Adam between 0.78 and 50, Adam with periodogram initialization between 0.046 and 1.8, L-BFGS between 6 and 32,000. (b) Twenty-four tones with amplitudes from 1 to 0.1: frequency errors in units of the Cramer-Rao standard deviation; HARP finds all 24 tones with errors inside the 95% band, root mean square 1.09; Adam with periodogram initialization finds 19, Adam 6 and L-BFGS 5. (c) Ablation of HARP's components on the six tones.">
</p>
<p align="center"><sub><b>Figure 2. Controlled experiments.</b> <b>(a)</b> The same signal in other time units and origins. <b>(b)</b> Frequency errors in units of the Cramér–Rao standard deviation; crosses: tones not found. <b>(c)</b> HARP with one component removed.</sub></p>

| Experiment | HARP | Adam | Adam+P | L‑BFGS |
| :-- | :-: | :-: | :-: | :-: |
| Six tones, test MSE over eight time units and origins | **0.0109** (all eight) | 0.78 – 50 | 0.046 – 1.8 | 6.0 – 3.2·10⁴ |
| Twenty-four tones: tones found | **24 / 24** | 6 / 24 | 19 / 24 | 5 / 24 |
| Twenty-four tones: rms error / Cramér–Rao s.d. | **1.09** | 127 | 13.6 | 59.4 |

### Classic time series

Twenty classic series (R `datasets`, `forecast`, `fpp2`, and the Mauna Loa CO₂ record): the first 80% of each series
trains a harmonic regression with a linear trend and 32 learnable sinusoids, which forecasts the last 20%. Test MSE
on the standardized scale (lower is better).

<p align="center">
  <img src="assets/harp_forecast.png" width="100%" alt="Forecasts of four series in their test windows. Electricity demand, half-hourly: HARP test MSE 0.053, Adam with periodogram initialization 0.134. UK gas consumption, quarterly: HARP 0.562, L-BFGS 2.410. Antidiabetic drug sales, monthly: HARP 0.364, Adam with a slow frequency step 0.767. Nottingham temperature, monthly: HARP 0.056, RMSprop 0.100.">
</p>
<p align="center"><sub><b>Figure 3. Forecasts.</b> HARP (blue) and the best baseline for each series (dashed) in the test window (shaded), with their test MSE.</sub></p>

| | **HARP** | Adam | RMSprop | SGD‑N | Lion | L‑BFGS | Adam+P | Adam‑2s |
| :-- | :-: | :-: | :-: | :-: | :-: | :-: | :-: | :-: |
| Geometric-mean test MSE ↓ | **1.33** | 4.10 | 2.04 | 1.99 | 6.32 | 2.18 | 2.74 | 2.84 |
| Mean rank ↓ | **2.6** | 6.5 | 3.9 | 3.5 | 6.5 | 4.0 | 4.3 | 4.8 |
| Best on (of 20 series) | **8** | 0 | 4 | 0 | 0 | 3 | 4 | 1 |
| HARP better / worse (>3%) | – | 18&nbsp;/&nbsp;2 | 13&nbsp;/&nbsp;6 | 14&nbsp;/&nbsp;4 | 18&nbsp;/&nbsp;2 | 14&nbsp;/&nbsp;5 | 13&nbsp;/&nbsp;7 | 16&nbsp;/&nbsp;4 |

HARP lowers the geometric-mean test MSE by 33% against the best baseline. Its largest gains come on long records
with several periodicities (half-hourly electricity, monthly temperature, quarterly gas); its largest losses on short
records, where the extra units it finds model a change of the seasonal amplitude inside the training window.

Adam+P and Adam-2s start from the highest peaks of the training periodogram; the others, HARP included, start from
random frequencies. [Periodogram start](#periodogram-start) compares the two starts.

<details>
<summary><b>Test MSE on every series</b></summary>
<br>

| Series | **HARP** | Adam | RMSprop | SGD‑N | Lion | L‑BFGS | Adam+P | Adam‑2s | HARP vs. best |
| :-- | :-: | :-: | :-: | :-: | :-: | :-: | :-: | :-: | --: |
| Air passengers | 1.56 | 5.91 | 1.67 | 1.67 | 3.22 | 1.73 | **0.817** | 2.06 | +91% |
| CO₂, Mauna Loa | 0.937 | 2.80 | 2.38 | 2.24 | 2.18 | 2.38 | **0.738** | 1.10 | +27% |
| Nottingham temperature | **0.056** | 2.10 | 0.100 | 0.137 | 4.15 | 0.101 | 2.25 | 0.960 | -44% |
| Sunspots, monthly | **3.27** | 3.50 | 4.51 | 4.46 | 4.02 | 4.51 | 3.79 | 4.44 | -7% |
| Canadian lynx | 0.895 | 10.8 | **0.843** | 0.931 | 44.0 | 1.25 | 2.74 | 1.47 | +6% |
| UK gas | **0.562** | 4.43 | 2.46 | 2.47 | 3.30 | 2.41 | 3.15 | 2.80 | -77% |
| US accidental deaths | **0.727** | 1.03 | 2.18 | 1.00 | 66.2 | 0.902 | 28.8 | 27.1 | -19% |
| UK lung deaths | 3.14 | 1.86 | **0.499** | 0.856 | 2.92 | 1.37 | 2.93 | 5.22 | +528% |
| UK driver deaths | **1.14** | 3.08 | 1.90 | 1.66 | 4.67 | 2.08 | 3.36 | 2.15 | -32% |
| Electricity, half-hourly | **0.053** | 1.35 | 1.17 | 1.16 | 1.15 | 1.18 | 0.134 | 0.151 | -60% |
| Australian gas | 19.4 | 22.1 | 15.5 | 13.6 | 15.2 | **11.5** | 12.0 | 18.1 | +68% |
| Wine sales | 1.44 | 3.57 | 2.37 | 2.31 | 29.4 | 2.33 | **0.889** | 2.62 | +62% |
| Antidiabetic drugs | **0.364** | 4.61 | 1.16 | 1.17 | 5.49 | 2.83 | 0.999 | 0.767 | -53% |
| Corticosteroid drugs | 1.22 | 3.60 | 2.06 | 1.85 | 4.92 | 2.05 | 2.01 | **1.14** | +7% |
| US electricity | 5.21 | 9.46 | 5.29 | 6.95 | 8.20 | 5.15 | **3.98** | 4.78 | +31% |
| Australian beer | **1.49** | 8.24 | 3.05 | 3.35 | 5.23 | 3.14 | 5.73 | 4.87 | -51% |
| Electrical equipment | 6.56 | 11.8 | 13.3 | 6.62 | 13.2 | **6.22** | 10.5 | 10.1 | +5% |
| Australian electricity | 3.68 | 2.37 | 1.89 | 1.96 | 4.24 | **1.72** | 2.29 | 2.73 | +114% |
| Johnson & Johnson | 2.62 | 3.41 | **1.98** | 2.21 | 7.13 | 2.43 | 3.38 | 8.38 | +32% |
| Sunspots, yearly | 2.49 | 3.97 | **2.34** | 2.47 | 2.82 | 5.37 | 8.63 | 2.85 | +7% |

<sub>Test MSE on the standardized scale (lower is better; best in bold). Last column: change of the test MSE of HARP against the best of the seven baselines for the series.</sub>

</details>

### Periodic textures

Fifteen Brodatz textures (USC-SIPI, volume 1): a 128 × 128 patch is inpainted from a random quarter of its pixels
by 128 two-dimensional Fourier features with a linear read-out, a two-dimensional harmonic regression. Each optimizer
uses the one configuration it selects on three tuning textures. PSNR in dB on the held-out pixels (higher is better).

<p align="center">
  <img src="assets/harp_textures.png" width="100%" alt="Two textures in rows, 1.5.02 (a lattice of dark dots) and 1.4.08 (a brick wall). Columns: the observed quarter of the pixels; the reconstructions of Adam (12.4 and 13.9 dB), Adam started from the periodogram (20.5 and 23.0 dB) and HARP (24.0 and 24.1 dB, framed in blue); the full patch; and the log spectrum of the full patch with the live units of HARP as blue dots on its peaks.">
</p>
<p align="center"><sub><b>Figure 4. Periodic textures.</b> Reconstructions from a quarter of the pixels, with their PSNR on the held-out pixels, and the spectrum of each patch with the frequencies of the live units of HARP (area proportional to the amplitude).</sub></p>

| | **HARP** | Adam | RMSprop | SGD‑N | Lion | L‑BFGS | Adam+P | Adam‑2s |
| :-- | :-: | :-: | :-: | :-: | :-: | :-: | :-: | :-: |
| Mean PSNR (dB) ↑ | **19.78** | 16.70 | 16.46 | 15.97 | 16.30 | 16.56 | 19.74 | 18.48 |
| Mean rank ↓ | 2.5 | 4.9 | 5.5 | 7.3 | 6.7 | 4.5 | **1.3** | 3.3 |
| Best on (of 15 textures) | 5 | 0 | 0 | 0 | 0 | 0 | **10** | 0 |
| HARP better / worse (>0.13 dB) | – | 13&nbsp;/&nbsp;2 | 13&nbsp;/&nbsp;2 | 15&nbsp;/&nbsp;0 | 13&nbsp;/&nbsp;0 | 13&nbsp;/&nbsp;2 | 4&nbsp;/&nbsp;8 | 9&nbsp;/&nbsp;0 |

HARP has the highest mean PSNR. It is better than Adam, RMSprop, SGD-N, Lion and L-BFGS on 13 to 15 of the 15
textures, by 3.1 to 3.8 dB on average, and better than Adam-2s on 9 textures and worse on none. Adam+P, which starts
from the 128 highest peaks of the periodogram of the observed pixels, is as good on average and better on 8 textures.
HARP finds its peaks scan by scan in the residual periodogram, where the harmonics it has already fitted no longer
leak through the random mask; it gains most on 1.5.02 (+3.5 dB) and 1.4.08 (+1.1 dB), shown in Figure 4.

<details>
<summary><b>PSNR on every texture</b></summary>
<br>

| Texture | **HARP** | Adam | RMSprop | SGD‑N | Lion | L‑BFGS | Adam+P | Adam‑2s | HARP vs. best |
| :-- | :-: | :-: | :-: | :-: | :-: | :-: | :-: | :-: | --: |
| 1.1.05 | 19.18 | 19.32 | 19.32 | 18.82 | 19.22 | 19.30 | **19.67** | 19.23 | -0.50 dB |
| 1.1.10 | 16.29 | 15.75 | 15.37 | 14.81 | 15.24 | 15.80 | **16.94** | 16.18 | -0.65 dB |
| 1.1.12 | 21.15 | 19.94 | 19.84 | 18.69 | 18.96 | 19.83 | **21.44** | 21.16 | -0.29 dB |
| 1.2.04 | 14.68 | 11.46 | 11.53 | 11.52 | 11.44 | 11.58 | **14.87** | 14.12 | -0.19 dB |
| 1.2.10 | 13.38 | 13.04 | 13.04 | 12.08 | 12.51 | 13.08 | **14.12** | 13.39 | -0.74 dB |
| 1.2.12 | 14.71 | 14.08 | 14.00 | 13.23 | 13.42 | 13.98 | **14.80** | 14.64 | -0.09 dB |
| 1.3.05 | 17.85 | 15.38 | 15.23 | 14.99 | 15.16 | 15.39 | **17.94** | 16.61 | -0.10 dB |
| 1.3.10 | 17.45 | 18.00 | 17.67 | 17.16 | 17.56 | 17.78 | **18.22** | 17.50 | -0.77 dB |
| 1.4.01 | 19.31 | 16.85 | 16.82 | 16.29 | 16.50 | 16.91 | **20.69** | 18.79 | -1.38 dB |
| 1.4.04 | 24.26 | 19.81 | 19.81 | 19.20 | 19.69 | 19.86 | **24.58** | 22.83 | -0.32 dB |
| 1.4.08 | **24.14** | 13.86 | 13.37 | 13.24 | 13.33 | 13.44 | 23.01 | 21.71 | +1.14 dB |
| 1.4.09 | **22.87** | 16.37 | 16.38 | 16.50 | 16.38 | 16.43 | 22.36 | 20.30 | +0.51 dB |
| 1.5.01 | **26.37** | 24.28 | 24.09 | 22.95 | 23.43 | 24.67 | 26.25 | 24.24 | +0.11 dB |
| 1.5.02 | **24.04** | 12.43 | 10.42 | 9.90 | 11.58 | 10.21 | 20.49 | 15.97 | +3.54 dB |
| 1.5.06 | **21.07** | 19.99 | 19.98 | 20.17 | 20.07 | 20.08 | 20.69 | 20.52 | +0.37 dB |

<sub>PSNR in dB on the held-out pixels (higher is better; best in bold). Last column: difference between HARP and the best of the seven baselines for the texture.</sub>

</details>

### Periodogram start

HARP+P is HARP started from the same periodogram peaks as Adam+P; everything else is unchanged.

<table align="center">
  <tr>
    <th rowspan="2"></th>
    <th colspan="2">Classic time series<br><sub>geometric-mean test MSE ↓</sub></th>
    <th colspan="2">Periodic textures<br><sub>mean PSNR (dB) ↑</sub></th>
  </tr>
  <tr>
    <th>random start</th><th>periodogram start</th><th>random start</th><th>periodogram start</th>
  </tr>
  <tr>
    <td>Adam</td><td align="center">4.10</td><td align="center">2.74</td><td align="center">16.70</td><td align="center">19.74</td>
  </tr>
  <tr>
    <td><b>HARP</b></td><td align="center">1.33</td><td align="center"><b>1.14</b></td><td align="center">19.78</td><td align="center"><b>19.93</b></td>
  </tr>
</table>

The start helps Adam far more than HARP, whose exits find the peaks during training: it lowers the geometric-mean
test MSE of Adam by 33% and that of HARP by 14% on the series, and adds 3.0 dB to Adam and 0.15 dB to HARP on the
textures. From the same start, HARP+P is more than 3% better than Adam+P on 13 of the 20 series and worse on 5; on
the textures the two stay close, with HARP+P better on 6 and worse on 7 by more than 0.13 dB.

### Cost

On one CPU thread, the median run takes 56 s on a series and 372 s on a texture with HARP, against 13 s and 40 s with
Adam and 86 s and 224 s with L-BFGS. Most of the extra time goes to the periodogram scans, which evaluate the
periodogram directly so that the inputs may be irregular; on regular samples an FFT would bring a scan to
$`O(n\log n)`$.

## Getting Started

### Installation

```bash
git clone https://github.com/Hik289/manifold_latent.git
cd manifold_latent
python -m venv .venv && source .venv/bin/activate
python -m pip install -e ".[experiments,test]"
```

`pip install -e .` alone installs the optimizer with its two dependencies, PyTorch and NumPy. The `experiments` extra
adds SciPy, scikit-learn, pandas and Pillow for the data sets.

### Quick start

HARP trains every `harp.FourierBlock` of a model (the frequencies with the moves, everything else with Adam). A
training step adds one probe of the output after the backward pass and a scan every `exit_every` steps:

```python
import torch
from harp import HARP, HarmonicRegression

model = HarmonicRegression(d=1, m=16, sigma=10.0, trend_degree=0)    # a sum of 16 sinusoids
opt = HARP(model, lr=1e-2, trust=0.25, exit_every=50)                # Adam in the base chart + moves

for step in range(2000):
    opt.zero_grad()
    pred = model(x)
    loss = ((pred - y) ** 2).mean()
    loss.backward(retain_graph=True)
    opt.probe(pred)              # one probe of the Gauss-Newton blocks of the units
    opt.step()                   # Adam in the centered, whitened base chart, with phase transport
    if opt.wants_exit():
        opt.exit_scan()          # merges, returns and exits through the apex
```

[`examples/quickstart.py`](examples/quickstart.py) fits six hidden tones at irregular times and extrapolates them;
it runs on a CPU in about ten seconds:

```text
adam  test MSE   1.0190   frequencies [0.3, 3.1, 4.2, 4.5, 4.7, 5.1, 6.2, 6.7, 7.9, 8.6, 11.1, ...]
harp  test MSE   0.0079   frequencies [..., 23.0, 40.9, 57.0, 96.1, 131.0, 207.0]
```

For a classifier, call `opt.probe(logits, loss="ce")`. `FourierBlock(d, m, c, groups=G)` holds `G` independent
banks of `m` units on `d`-dimensional inputs; `kind="sine"` gives SIREN-type units.

### Tests

```bash
python -m pytest tests -q
```

The 7 tests run in a few seconds on a CPU. They check that the iterates of HARP are exactly equivariant to the
time unit and origin (losses, predictions and frequencies agree after 120 steps for four transforms, including
calendar months from 1990), that the periodogram peaks at a hidden tone and Fisher's $`g`$ test separates a tone from
noise, that an exit puts an idle unit on a tone that gradient steps cannot reach, and that the update is finite and
moves the frequencies on blocks with several groups.

## Reproducing the Paper

```bash
python scripts/download_data.py timeseries textures     # public data sets -> data/
bash scripts/reproduce_controlled.sh                    # Figure 2: 72 runs
JOBS=8 bash scripts/reproduce_timeseries.sh             # Table 1: 1,480 runs
JOBS=8 bash scripts/reproduce_textures.sh               # Table 2: 318 runs
JOBS=8 bash scripts/reproduce_periodogram_start.sh      # HARP+P: 242 runs
```

All runs use the CPU. [`experiments/sweep.py`](experiments/sweep.py) runs the selection and the final runs of one
benchmark in parallel, identically for every optimizer, and skips every run whose record exists, so an interrupted
sweep resumes where it stopped. The 66 configurations per item are 9 (step size, second axis) pairs for each optimizer
and 3 for L-BFGS, whose step is set by its line search. Every run is also a single command, for example

```bash
python experiments/timeseries.py --series nottem --opt harp --lr 0.03 --exit_alpha 0.001 --out runs/nottem_harp.json
```

| Experiment | Script | Runs | Grid |
| :-- | :-- | --: | :-- |
| Controlled experiments | `experiments/mechanism.py` | 72 | invariance, efficiency, trajectories, ablation |
| Classic time series | `experiments/timeseries.py` | 1,480 | 20 series × 66 configurations, then 20 × 8 final runs |
| Periodic textures | `experiments/texture.py` | 318 | 3 tuning textures × 66 configurations, then 15 × 8 final runs |
| Periodogram start (HARP+P) | both | 242 | 9 configurations per tuning item, then one final run per item |

Data: [`data/DATA.md`](data/DATA.md) lists the sources; nothing is tracked in the repository.

## Repository Structure

```text
.
├── src/harp/
│   ├── optim.py           # HARP: base-chart Adam, probes, trust region, phase transport, merges, returns, exits
│   ├── layers.py          # FourierBlock (cos/sin pairs or sine units), HarmonicRegression
│   └── periodogram.py     # frequency grids, residual periodogram, Fisher's g test, peak picking
├── experiments/
│   ├── sweep.py           # validation and final runs of one benchmark, for every optimizer
│   ├── timeseries.py      # classic time series (harmonic regression, extrapolation)
│   ├── texture.py         # Brodatz textures (2-D Fourier features, inpainting)
│   ├── mechanism.py       # controlled experiments: invariance, efficiency, trajectories, ablation
│   ├── synthetic.py       # synthetic tones
│   ├── tabular.py         # periodic embeddings of tabular features (pilot study)
│   ├── audio.py           # spoken digits (pilot study)
│   └── common.py          # optimizer factory and training step shared by all experiments
├── results/               # JSON records: controlled/, benchmarks/
├── scripts/               # data download and reproduction entry points
├── examples/quickstart.py
├── tests/
├── assets/                # README figures
├── data/DATA.md
├── pyproject.toml
└── requirements.txt
```

## Citation

If you find HARP useful in your research, please cite:

```bibtex
@misc{harp2027,
  title  = {{HARP}: Optimizing Learnable Frequencies through the Residual Periodogram},
  author = {{Anonymous Authors}},
  year   = {2027},
  note   = {Under review at the International Conference on Machine Learning (ICML)}
}
```

## License

This repository is released under the [MIT License](LICENSE).
