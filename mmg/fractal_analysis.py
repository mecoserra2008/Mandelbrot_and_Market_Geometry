"""Fractal and multifractal estimators for financial time series.

All functions are numpy-first and return plain numpy arrays.  The
mathematical references follow docs/04_long_memory_hurst.md and
docs/05_multifractal_models.md.

Estimators
----------
* hurst_rs(x)                -- classical rescaled range
* hurst_rs_modified(x, q)    -- Lo (1991) long-run-variance correction
* dfa(x, order, scales)      -- Detrended Fluctuation Analysis
* generalized_hurst(x, qs)   -- q-order generalised Hurst via moments
* mfdfa(x, qs, scales)       -- Multifractal DFA (Kantelhardt 2002)
* legendre_spectrum(q, tau)  -- f(alpha) via Legendre transform
"""

from __future__ import annotations

import numpy as np


# ---------------------------------------------------------------------------
# Classical and modified R/S
# ---------------------------------------------------------------------------

def _log_spaced_scales(n: int, n_scales: int = 20,
                       s_min: int = 8, s_max: int | None = None) -> np.ndarray:
    """Return integer, log-spaced window sizes in [s_min, s_max]."""
    if s_max is None:
        s_max = n // 4
    if s_max <= s_min:
        raise ValueError("series too short for chosen s_min")
    return np.unique(
        np.round(np.logspace(np.log10(s_min), np.log10(s_max), n_scales))
    ).astype(int)


def _rs_single(x: np.ndarray, s: int) -> float:
    """Mean R/S over all non-overlapping windows of length ``s``."""
    n = (x.size // s) * s
    if n == 0:
        return np.nan
    xw = x[:n].reshape(-1, s)
    y = xw - xw.mean(axis=1, keepdims=True)
    z = y.cumsum(axis=1)
    r = z.max(axis=1) - z.min(axis=1)
    sd = xw.std(axis=1, ddof=1)
    mask = sd > 0
    return np.mean(r[mask] / sd[mask]) if mask.any() else np.nan


def hurst_rs(x: np.ndarray,
             scales: np.ndarray | None = None) -> tuple[float, np.ndarray, np.ndarray]:
    """Classical Hurst exponent by rescaled-range analysis.

    Parameters
    ----------
    x       : 1-D array of (stationary) series, e.g. log returns.
    scales  : optional integer scales; default = log-spaced in [8, n/4].

    Returns
    -------
    H       : estimated Hurst exponent.
    scales  : scales used.
    rs      : mean R/S at each scale.
    """
    x = np.asarray(x, dtype=float).ravel()
    if scales is None:
        scales = _log_spaced_scales(x.size)
    rs = np.array([_rs_single(x, s) for s in scales])
    mask = np.isfinite(rs) & (rs > 0)
    if mask.sum() < 3:
        return np.nan, scales, rs
    slope, _ = np.polyfit(np.log(scales[mask]), np.log(rs[mask]), 1)
    return float(slope), scales, rs


def _bartlett_long_run_sd(x: np.ndarray, q: int) -> float:
    """Newey-West Bartlett estimator of the long-run std of ``x``."""
    n = x.size
    xc = x - x.mean()
    gamma0 = np.mean(xc ** 2)
    s = gamma0
    for j in range(1, q + 1):
        gamma_j = np.mean(xc[j:] * xc[:-j])
        w = 1.0 - j / (q + 1)
        s += 2.0 * w * gamma_j
    return float(np.sqrt(max(s, 0.0)))


def hurst_rs_modified(x: np.ndarray, q: int | None = None
                      ) -> tuple[float, float]:
    """Lo (1991) modified rescaled-range statistic.

    Returns (V_n, V_n_full) where
        V_n        = R(n) / [sqrt(n) * sigma_q]
        V_n_full   = R(n) / [sqrt(n) * S(n)]   (classical)

    Reject short-memory null at 5% if V_n not in [0.809, 1.862].
    """
    x = np.asarray(x, dtype=float).ravel()
    n = x.size
    if q is None:
        q = int(4 * (n / 100.0) ** (2.0 / 9.0))
    y = np.cumsum(x - x.mean())
    R = y.max() - y.min()
    sd_cls = x.std(ddof=1)
    sd_nw = _bartlett_long_run_sd(x, q)
    V_mod = R / (np.sqrt(n) * sd_nw) if sd_nw > 0 else np.nan
    V_cls = R / (np.sqrt(n) * sd_cls) if sd_cls > 0 else np.nan
    return float(V_mod), float(V_cls)


# ---------------------------------------------------------------------------
# DFA
# ---------------------------------------------------------------------------

def dfa(x: np.ndarray,
        order: int = 1,
        scales: np.ndarray | None = None,
        ) -> tuple[float, np.ndarray, np.ndarray]:
    """Detrended Fluctuation Analysis (Peng et al. 1994).

    F(s) ~ s^H.  For monofractal signals, H coincides with the Hurst
    exponent.  ``order`` is the detrending polynomial order (1 = linear).
    """
    x = np.asarray(x, dtype=float).ravel()
    n = x.size
    if scales is None:
        scales = _log_spaced_scales(n)
    y = np.cumsum(x - x.mean())
    fluct = np.zeros(scales.size)

    for i, s in enumerate(scales):
        m = n // s
        if m < 2:
            fluct[i] = np.nan
            continue
        segs_fwd = y[: m * s].reshape(m, s)
        segs_bwd = y[n - m * s:].reshape(m, s)  # reverse pass
        segs = np.concatenate([segs_fwd, segs_bwd], axis=0)

        idx = np.arange(s, dtype=float)
        # vandermonde matrix for polynomial fit
        V = np.vander(idx, order + 1)
        coefs, *_ = np.linalg.lstsq(V, segs.T, rcond=None)   # (order+1, 2m)
        trend = (V @ coefs).T                                # (2m, s)
        resid = segs - trend
        fluct[i] = np.sqrt(np.mean(resid ** 2))

    mask = np.isfinite(fluct) & (fluct > 0)
    if mask.sum() < 3:
        return np.nan, scales, fluct
    H, _ = np.polyfit(np.log(scales[mask]), np.log(fluct[mask]), 1)
    return float(H), scales, fluct


# ---------------------------------------------------------------------------
# Generalised Hurst from moments (Di Matteo 2007)
# ---------------------------------------------------------------------------

def generalized_hurst(x: np.ndarray,
                      qs: np.ndarray = np.arange(1, 6),
                      scales: np.ndarray | None = None,
                      ) -> tuple[np.ndarray, dict]:
    """q-order generalised Hurst via direct moment scaling.

    Computes M_q(s) = <|X(t+s) - X(t)|^q> ~ s^{q H(q)}.
    ``x`` is typically the *log-price* series (not returns).
    """
    x = np.asarray(x, dtype=float).ravel()
    n = x.size
    if scales is None:
        scales = _log_spaced_scales(n, n_scales=15, s_min=1, s_max=n // 10)
    qs = np.atleast_1d(qs).astype(float)
    Hq = np.zeros_like(qs)
    info: dict[float, tuple[np.ndarray, np.ndarray]] = {}

    for k, q in enumerate(qs):
        Mq = np.array([
            np.mean(np.abs(x[s:] - x[:-s]) ** q) for s in scales
        ])
        mask = np.isfinite(Mq) & (Mq > 0)
        slope, _ = np.polyfit(np.log(scales[mask]), np.log(Mq[mask]), 1)
        Hq[k] = slope / q
        info[float(q)] = (scales[mask], Mq[mask])

    return Hq, info


# ---------------------------------------------------------------------------
# MF-DFA (Kantelhardt et al. 2002)
# ---------------------------------------------------------------------------

def mfdfa(x: np.ndarray,
          qs: np.ndarray = np.linspace(-5, 5, 21),
          scales: np.ndarray | None = None,
          order: int = 1,
          ) -> dict:
    """Multifractal Detrended Fluctuation Analysis.

    Returns a dict with keys:
        'scales'   : array of scales used
        'qs'       : array of q values
        'Fq'       : (n_qs, n_scales) array of fluctuation functions
        'h'        : generalised Hurst h(q)
        'tau'      : mass exponent tau(q) = q*h(q) - 1
        'alpha'    : Holder exponent, d tau / d q
        'f_alpha'  : Legendre spectrum
    """
    x = np.asarray(x, dtype=float).ravel()
    n = x.size
    if scales is None:
        scales = _log_spaced_scales(n, n_scales=20, s_min=8, s_max=n // 4)
    qs = np.atleast_1d(qs).astype(float)

    y = np.cumsum(x - x.mean())
    Fq = np.zeros((qs.size, scales.size))

    for j, s in enumerate(scales):
        m = n // s
        if m < 2:
            Fq[:, j] = np.nan
            continue
        segs = np.concatenate([
            y[: m * s].reshape(m, s),
            y[n - m * s:].reshape(m, s),
        ], axis=0)
        idx = np.arange(s, dtype=float)
        V = np.vander(idx, order + 1)
        coefs, *_ = np.linalg.lstsq(V, segs.T, rcond=None)
        trend = (V @ coefs).T
        F2 = np.mean((segs - trend) ** 2, axis=1)  # var per window

        for i, q in enumerate(qs):
            if np.isclose(q, 0.0):
                Fq[i, j] = np.exp(0.5 * np.mean(np.log(F2 + 1e-300)))
            else:
                Fq[i, j] = (np.mean(F2 ** (q / 2.0))) ** (1.0 / q)

    h = np.zeros(qs.size)
    for i in range(qs.size):
        mask = np.isfinite(Fq[i]) & (Fq[i] > 0)
        if mask.sum() >= 3:
            h[i], _ = np.polyfit(np.log(scales[mask]), np.log(Fq[i, mask]), 1)
        else:
            h[i] = np.nan

    tau = qs * h - 1.0
    # Holder exponent by numerical derivative
    alpha = np.gradient(tau, qs)
    f_alpha = qs * alpha - tau

    return {
        "scales": scales,
        "qs": qs,
        "Fq": Fq,
        "h": h,
        "tau": tau,
        "alpha": alpha,
        "f_alpha": f_alpha,
    }


def legendre_spectrum(qs: np.ndarray, tau: np.ndarray
                      ) -> tuple[np.ndarray, np.ndarray]:
    """f(alpha) from (q, tau(q)) by Legendre transform.

    Returns (alpha, f_alpha) consistent with numerical differentiation.
    """
    qs = np.asarray(qs, float)
    tau = np.asarray(tau, float)
    alpha = np.gradient(tau, qs)
    return alpha, qs * alpha - tau
