"""mmg — Mandelbrot Market Geometry.

A numpy-first research toolkit for the fractal / multifractal analysis of
financial time series, implementing the estimators, simulators, and tests
described in docs/.

Public API (see individual modules for details):

    fractal_analysis : hurst_rs, hurst_rs_modified, dfa, mfdfa,
                       legendre_spectrum, generalized_hurst

    stable           : pdf, cdf, rvs (CMS simulator), mcculloch_fit,
                       hill_estimator

    fbm              : simulate_fbm (Davies-Harte exact, Hosking)

    mmar             : simulate_mmar (binomial & log-normal cascade x fBm),
                       cascade_measure

    mrw              : simulate_mrw (Bacry-Delour-Muzy)

    msm              : simulate_msm, transition_matrix

    options          : bs_price, bs_implied_vol, stable_option_price (FFT),
                       mmar_implied_vol_smile, breeden_litzenberger_density

    futures          : samuelson_scaling, term_structure_hurst,
                       roll_return_hurst, fractal_calendar_spread

    fundamentals     : mf_cross_correlation, fractional_difference,
                       hurst_filtered_signal

    strategies       : hurst_regime_strategy, tail_risk_hedger,
                       min_scale_portfolio, fractal_pairs_beta,
                       mandelbrot_dashboard

    tests            : lo_modified_rs, gph_estimator,
                       multifractal_shuffle_test, variance_ratio

    plotting         : plot_scaling, plot_hq_spectrum,
                       plot_legendre_spectrum, plot_qq_stable,
                       plot_mandelbrot_dashboard
"""

from . import fractal_analysis
from . import stable
from . import fbm
from . import mmar
from . import mrw
from . import msm
from . import options
from . import futures
from . import fundamentals
from . import strategies
from . import tests
from . import plotting

__all__ = [
    "fractal_analysis",
    "stable",
    "fbm",
    "mmar",
    "mrw",
    "msm",
    "options",
    "futures",
    "fundamentals",
    "strategies",
    "tests",
    "plotting",
]

__version__ = "0.1.0"
