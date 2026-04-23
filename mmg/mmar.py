"""Multifractal Model of Asset Returns (Mandelbrot, Fisher, Calvet 1997).

Construction
------------
1.  Build a multifractal measure theta on [0, T] by a conservative
    multiplicative cascade (binomial or log-normal).
2.  Simulate fBm B_H on [0, theta(T)].
3.  Sample X(t_k) = B_H(theta(t_k)).

Returns the log-price path; differences are log-returns.
"""

from __future__ import annotations

import numpy as np

from .fbm import simulate_fbm


# ---------------------------------------------------------------------------
# Cascade measures
# ---------------------------------------------------------------------------

def binomial_cascade(n_levels: int,
                     m0: float,
                     rng: np.random.Generator | None = None,
                     ) -> np.ndarray:
    """Deterministic binomial cascade (m0 + m1 = 1)."""
    if not (0.0 < m0 < 1.0):
        raise ValueError("m0 must lie in (0, 1)")
    if rng is None:
        rng = np.random.default_rng()
    m1 = 1.0 - m0
    x = np.ones(1)
    for _ in range(n_levels):
        assign = rng.integers(0, 2, x.size)
        left = np.where(assign == 0, m0, m1)
        right = np.where(assign == 0, m1, m0)
        x = np.column_stack([x * left, x * right]).ravel()
    return x


def lognormal_cascade(n_levels: int,
                      lam: float,
                      rng: np.random.Generator | None = None,
                      ) -> np.ndarray:
    """Log-normal conservative multiplicative cascade.

    Multiplier at each generation:  M = 2 * exp(lam*Z - lam^2/2 * ln 2)
    chosen so that E[M] = 1 (mass conservation in expectation).
    Parameter lam controls multifractal intensity; returns the 2**n_levels
    leaf masses.
    """
    if rng is None:
        rng = np.random.default_rng()
    x = np.ones(1)
    for _ in range(n_levels):
        z0 = rng.standard_normal(x.size)
        z1 = rng.standard_normal(x.size)
        m0 = np.exp(lam * z0 - 0.5 * lam ** 2)
        m1 = np.exp(lam * z1 - 0.5 * lam ** 2)
        # Normalise each sibling pair so parent mass is conserved.
        s = m0 + m1
        m0 /= s
        m1 /= s
        x = np.column_stack([x * 2 * m0, x * 2 * m1]).ravel()
    return x


def cascade_measure(n_levels: int,
                    kind: str = "lognormal",
                    lam: float = 0.5,
                    m0: float = 0.6,
                    rng: np.random.Generator | None = None,
                    ) -> np.ndarray:
    """Convenience wrapper: returns a cascade leaf-mass vector."""
    if kind == "binomial":
        return binomial_cascade(n_levels, m0, rng=rng)
    elif kind == "lognormal":
        return lognormal_cascade(n_levels, lam, rng=rng)
    else:
        raise ValueError(f"unknown cascade kind {kind!r}")


# ---------------------------------------------------------------------------
# MMAR simulator
# ---------------------------------------------------------------------------

def simulate_mmar(n_levels: int = 12,
                  H: float = 0.5,
                  lam: float = 0.5,
                  kind: str = "lognormal",
                  sigma: float = 1.0,
                  T: float = 1.0,
                  rng: np.random.Generator | None = None,
                  ) -> tuple[np.ndarray, np.ndarray]:
    """Simulate one MMAR log-price path.

    Parameters
    ----------
    n_levels : dyadic depth (path length is 2**n_levels).
    H        : fBm Hurst (use 0.5 for uncorrelated returns).
    lam      : log-normal cascade intensity.
    kind     : "lognormal" or "binomial".
    sigma    : scale of the underlying fBm.
    T        : physical horizon in [0, T].

    Returns
    -------
    t : physical grid (length 2**n_levels + 1).
    X : log-price path X(t_k) = sigma * B_H(theta(t_k)).
    """
    if rng is None:
        rng = np.random.default_rng()
    n = 2 ** n_levels
    masses = cascade_measure(n_levels, kind=kind, lam=lam, rng=rng)
    # Normalise so total trading time equals T (so B_H lives on [0,T]).
    theta_incr = masses / masses.sum() * T
    theta_cum = np.concatenate([[0.0], np.cumsum(theta_incr)])   # len n+1

    # Simulate fBm on a fine grid of theta-time, then sample at theta(t_k).
    N_fine = max(4 * n, 1024)
    fbm = simulate_fbm(N_fine, H=H, T=T, rng=rng)
    theta_fine = np.linspace(0.0, T, N_fine + 1)
    X_sampled = np.interp(theta_cum, theta_fine, fbm) * sigma

    t = np.linspace(0.0, T, n + 1)
    return t, X_sampled
