"""HARP: optimizing learnable frequencies through the periodogram of the residuals.

HARP trains the frequencies and amplitudes of oscillatory units (Fourier features, harmonic regression, SIREN-type
layers) in the Gauss-Newton geometry of a sum of sinusoids: an Adam step in the whitened base chart of each unit,
plus three moves through the apex of the amplitude cone (merges, returns of idle units, and exits of idle units to
the peak of the residual periodogram).
"""
from .layers import FourierBlock, HarmonicRegression
from .optim import HARP, Lion, find_blocks
from .periodogram import fisher_g_pvalue, frequency_grid, periodogram

__all__ = ["FourierBlock", "HarmonicRegression", "HARP", "Lion", "find_blocks", "fisher_g_pvalue",
           "frequency_grid", "periodogram"]
__version__ = "1.0.0"
