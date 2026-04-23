"""Fractal tools for fundamental analysis.

* Multifractal detrended cross-correlation (Zhou 2008).
* Fractional differencing filter (Hosking 1981).
* Hurst-filtered valuation signal: unit-variance stationary residual
  after removing long-memory component.
"""

from __future__ import annotations

import numpy as np

from .fractal_analysis import _log_spaced_scales, dfa


# ---------------------------------------------------------------------------
# MF-DCCA (Zhou 2008)
# ---------------------------------------------------------------------------

def mf_cross_correlation(x: np.ndarray,
                         y: np.ndarray,
                         qs: np.ndarray = np.linspace(-5, 5, 21),
                         scales: np.ndarray | None = None,
                         order: int = 1,
                         ) -> dict:
    """Multifractal detrended cross-correlation analysis.

    Returns a dict with keys {scales, qs, Fxy, h_xy}.

    Under the null that x and y are independent multifractals with
    individual Hurst h_x(q) and h_y(q), one has h_xy(q) = (h_x + h_y) / 2.
    Departures quantify genuine cross-scaling linkage.
    """
    x = np.asarray(x, float).ravel()
    y = np.asarray(y, float).ravel()
    n = min(x.size, y.size)
    x, y = x[:n], y[:n]
    if scales is None:
        scales = _log_spaced_scales(n, n_scales=18)
    qs = np.atleast_1d(qs).astype(float)

    Yx = np.cumsum(x - x.mean())
    Yy = np.cumsum(y - y.mean())
    Fxy = np.zeros((qs.size, scales.size))

    for j, s in enumerate(scales):
        m = n // s
        if m < 2:
            Fxy[:, j] = np.nan
            continue
        idx = np.arange(s, dtype=float)
        V = np.vander(idx, order + 1)

        segs_x = np.concatenate([Yx[:m * s].reshape(m, s),
                                 Yx[n - m * s:].reshape(m, s)], axis=0)
        segs_y = np.concatenate([Yy[:m * s].reshape(m, s),
                                 Yy[n - m * s:].reshape(m, s)], axis=0)

        cx, *_ = np.linalg.lstsq(V, segs_x.T, rcond=None)
        cy, *_ = np.linalg.lstsq(V, segs_y.T, rcond=None)
        resx = segs_x - (V @ cx).T
        resy = segs_y - (V @ cy).T

        # Covariance fluctuation in each window.
        Fxy2 = np.mean(resx * resy, axis=1)
        abs_Fxy2 = np.abs(Fxy2)
        for i, q in enumerate(qs):
            if np.isclose(q, 0.0):
                Fxy[i, j] = np.exp(0.5 * np.mean(np.log(abs_Fxy2 + 1e-300)))
            else:
                Fxy[i, j] = (np.mean(abs_Fxy2 ** (q / 2.0))) ** (1.0 / q)

    h_xy = np.zeros(qs.size)
    for i in range(qs.size):
        mask = np.isfinite(Fxy[i]) & (Fxy[i] > 0)
        if mask.sum() >= 3:
            h_xy[i], _ = np.polyfit(np.log(scales[mask]),
                                     np.log(Fxy[i, mask]), 1)
        else:
            h_xy[i] = np.nan
    return {"scales": scales, "qs": qs, "Fxy": Fxy, "h_xy": h_xy}


# ---------------------------------------------------------------------------
# Fractional differencing (Hosking 1981)
# ---------------------------------------------------------------------------

def fractional_difference(x: np.ndarray, d: float,
                          truncation: int | None = None,
                          ) -> np.ndarray:
    """Apply (1 - L)^d X_t using the binomial expansion.

    For -1/2 < d < 1/2, the filter weights decay hyperbolically.  The
    `truncation` parameter controls maximum lag.
    """
    x = np.asarray(x, float).ravel()
    n = x.size
    if truncation is None:
        truncation = min(n - 1, 500)
    # weights w_k = (-1)^k * binom(d, k)
    w = np.empty(truncation + 1)
    w[0] = 1.0
    for k in range(1, truncation + 1):
        w[k] = w[k - 1] * (k - 1 - d) / k
    out = np.zeros(n)
    for t in range(n):
        K = min(t, truncation)
        out[t] = np.dot(w[:K + 1], x[t::-1][:K + 1])
    return out


def hurst_filtered_signal(x: np.ndarray,
                          window: int | None = None,
                          ) -> tuple[np.ndarray, float]:
    """Return the fractionally-differenced series at estimated d = H - 1/2.

    Estimates H on the given series by DFA-1 on a rolling window (or on
    the full sample if window is None), applies the fractional-difference
    filter, and normalises to unit variance.
    """
    x = np.asarray(x, float).ravel()
    if window is None:
        H, _, _ = dfa(x, order=1)
    else:
        H, _, _ = dfa(x[-window:], order=1)
    d = float(np.clip(H - 0.5, -0.49, 0.49))
    fdx = fractional_difference(x, d)
    # Drop burn-in (first 50 samples roughly)
    fdx = fdx[max(50, int(0.05 * len(fdx))):]
    sd = fdx.std(ddof=1)
    z = fdx / sd if sd > 0 else fdx
    return z, d
