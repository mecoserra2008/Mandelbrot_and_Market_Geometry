"""Trading strategies derived from fractal / multifractal principles.

Prototypes — not production code — matched to docs/09_trading_strategies.md.

* hurst_regime_strategy   : Family A1, persistence/anti-persistence switch.
* tail_risk_hedger        : Family C1, dynamic OTM put sizing.
* min_scale_portfolio     : Family C2, minimum-stable-scale allocation.
* fractal_pairs_beta      : Family D1, fractional cointegration beta.
* mandelbrot_dashboard    : Five-number real-time fractal summary.
"""

from __future__ import annotations

import numpy as np

from .fractal_analysis import dfa, generalized_hurst, mfdfa
from .stable import mcculloch_fit


# ---------------------------------------------------------------------------
# Family A1 — Hurst-regime strategy
# ---------------------------------------------------------------------------

def hurst_regime_strategy(returns: np.ndarray,
                          window: int = 252,
                          band: float = 0.05,
                          ) -> dict:
    """Rolling-Hurst regime switch between momentum and mean reversion.

    Returns dict with keys {H_series, signal, pnl}.  ``returns`` is a 1-D
    array of log returns.  Signal at t uses returns[t-window:t] only.
    """
    r = np.asarray(returns, float).ravel()
    n = r.size
    H_series = np.full(n, np.nan)
    signal = np.zeros(n)
    mu = np.zeros(n)

    for t in range(window, n):
        w = r[t - window:t]
        H, _, _ = dfa(w, order=1)
        H_series[t] = H
        mu_w = w.mean()
        sd_w = w.std(ddof=1)
        if not np.isfinite(H) or sd_w <= 0:
            continue
        if H > 0.5 + band:
            # Persistent: follow last-window drift.
            signal[t] = np.sign(mu_w)
        elif H < 0.5 - band:
            # Anti-persistent: fade recent move.
            signal[t] = -np.sign(r[t - 1])
        # Volatility targeting
        signal[t] *= 0.01 / sd_w
        mu[t] = mu_w

    pnl = np.zeros(n)
    pnl[1:] = signal[:-1] * r[1:]
    return {"H_series": H_series, "signal": signal, "pnl": pnl}


# ---------------------------------------------------------------------------
# Family C1 — Tail-risk hedger
# ---------------------------------------------------------------------------

def tail_risk_hedger(returns: np.ndarray,
                     window: int = 252,
                     gamma: float = 2.0,
                     alpha_median: float | None = None,
                     ) -> dict:
    """Sizing signal for systematic OTM put buying.

    Estimates rolling stable alpha by McCulloch; when alpha falls below
    its median baseline, scale up hedge notional; vice versa.
    """
    r = np.asarray(returns, float).ravel()
    n = r.size
    alpha = np.full(n, np.nan)
    for t in range(window, n):
        w = r[t - window:t]
        try:
            alpha[t] = mcculloch_fit(w)["alpha"]
        except Exception:
            alpha[t] = np.nan
    if alpha_median is None:
        alpha_median = np.nanmedian(alpha)
    with np.errstate(invalid="ignore"):
        notional = (alpha / alpha_median) ** (-gamma)
    notional = np.where(np.isfinite(notional), notional, 0.0)
    return {"alpha": alpha, "notional": notional,
            "alpha_median": float(alpha_median)}


# ---------------------------------------------------------------------------
# Family C2 — Min-stable-scale portfolio (projected gradient on simplex)
# ---------------------------------------------------------------------------

def min_scale_portfolio(returns: np.ndarray,
                        alpha: float = 1.7,
                        n_iter: int = 500,
                        step: float = 0.05,
                        rng: np.random.Generator | None = None,
                        ) -> np.ndarray:
    """Long-only minimum-scale allocation under stable marginals.

    Minimises  [E |w' r|^alpha]^{1/alpha}  on the simplex.
    ``returns`` : (T, d) array of asset returns.
    """
    R = np.asarray(returns, float)
    T_, d = R.shape
    if rng is None:
        rng = np.random.default_rng()
    w = np.ones(d) / d
    for _ in range(n_iter):
        y = R @ w
        ay = np.abs(y) ** (alpha - 1) * np.sign(y)
        grad = R.T @ ay / T_
        w = w - step * grad
        # project on simplex
        w = np.clip(w, 0.0, None)
        if w.sum() == 0:
            w = np.ones(d) / d
        else:
            w /= w.sum()
    return w


# ---------------------------------------------------------------------------
# Family D1 — Fractal pairs beta
# ---------------------------------------------------------------------------

def fractal_pairs_beta(x: np.ndarray, y: np.ndarray,
                       q_star: float = 2.0,
                       grid: np.ndarray | None = None,
                       ) -> tuple[float, np.ndarray, np.ndarray]:
    """Cointegration beta that minimises the generalised Hurst of the spread.

    Returns (beta_hat, grid, h_values).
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


# ---------------------------------------------------------------------------
# The Mandelbrot Dashboard
# ---------------------------------------------------------------------------

def mandelbrot_dashboard(returns: np.ndarray,
                         window: int = 1000,
                         qs: np.ndarray = np.linspace(-3, 3, 13),
                         ) -> dict:
    """Five-number summary of a market's statistical state.

    Keys: alpha_hat, c_hat, H_returns, H_absreturns, spectrum_width.
    """
    r = np.asarray(returns, float).ravel()
    w = r[-window:] if r.size > window else r
    sf = mcculloch_fit(w)
    Hr, _, _ = dfa(w, order=1)
    Habs, _, _ = dfa(np.abs(w), order=1)
    mf = mfdfa(w, qs=qs)
    width = float(np.nanmax(mf["alpha"]) - np.nanmin(mf["alpha"]))
    return {
        "alpha_hat": sf["alpha"],
        "c_hat": sf["c"],
        "H_returns": Hr,
        "H_absreturns": Habs,
        "spectrum_width": width,
    }
