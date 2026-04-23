"""Fractal diagnostics for futures markets.

* Samuelson scaling of ATM implied vol / realised vol versus TTM.
* Term-structure Hurst: cross-sectional scaling of futures-curve changes.
* Roll-return Hurst: long memory of the backwardation / contango signal.
* Fractal calendar-spread beta by minimising spread multifractality.
"""

from __future__ import annotations

import numpy as np

from .fractal_analysis import dfa, generalized_hurst


def samuelson_scaling(ttms: np.ndarray, atm_vols: np.ndarray,
                      ) -> tuple[float, float]:
    """Fit sigma(T) = sigma_0 * T^{H - 1/2} by log-log regression.

    Returns (H_hat, sigma_0_hat).
    """
    ttms = np.asarray(ttms, float)
    atm_vols = np.asarray(atm_vols, float)
    mask = (ttms > 0) & (atm_vols > 0) & np.isfinite(ttms) & np.isfinite(atm_vols)
    slope, intercept = np.polyfit(np.log(ttms[mask]), np.log(atm_vols[mask]), 1)
    return float(slope + 0.5), float(np.exp(intercept))


def term_structure_hurst(curves: np.ndarray) -> float:
    """Cross-sectional term-structure Hurst.

    ``curves`` : (T, M) array of log-futures prices, T time points,
    M maturities ordered by increasing TTM.  At each time, fit
    Var[F(t, T+dT) - F(t, T)] ~ dT^{2 H}; average the H estimates
    across time.
    """
    curves = np.asarray(curves, float)
    T_, M = curves.shape
    Hs = []
    lags = np.arange(1, M // 2)
    for t in range(T_):
        F = curves[t]
        vals = []
        for k in lags:
            diffs = F[k:] - F[:-k]
            vals.append(np.var(diffs))
        vals = np.array(vals)
        mask = vals > 0
        if mask.sum() < 3:
            continue
        slope, _ = np.polyfit(np.log(lags[mask]), np.log(vals[mask]), 1)
        Hs.append(slope / 2)
    return float(np.mean(Hs)) if Hs else np.nan


def roll_return_hurst(front: np.ndarray, second: np.ndarray) -> float:
    """DFA-1 Hurst of the roll-return series log(F1) - log(F2)."""
    f1 = np.log(np.asarray(front, float))
    f2 = np.log(np.asarray(second, float))
    spread = f1 - f2
    H, _, _ = dfa(spread, order=1)
    return H


def fractal_calendar_spread_beta(x: np.ndarray, y: np.ndarray,
                                 q_star: float = 2.0,
                                 grid: np.ndarray | None = None,
                                 ) -> tuple[float, np.ndarray, np.ndarray]:
    """Pair-weight estimator by minimising spread scaling exponent.

    Minimise h(q_star) of the spread x - beta * y over a grid of beta.

    Returns (beta_hat, betas, h_vals).
    """
    x = np.asarray(x, float)
    y = np.asarray(y, float)
    if grid is None:
        grid = np.linspace(-3.0, 3.0, 61)
    hs = np.empty_like(grid)
    for i, b in enumerate(grid):
        Hq, _ = generalized_hurst(np.cumsum(x - b * y),
                                   qs=np.array([q_star]))
        hs[i] = Hq[0]
    i_star = int(np.nanargmin(hs))
    return float(grid[i_star]), grid, hs
