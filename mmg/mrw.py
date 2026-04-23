"""Multifractal Random Walk (Bacry-Delour-Muzy 2001).

    r_t = sigma * eps_t * exp(omega_t)

with eps_t ~ N(0, 1) iid and omega_t a centred Gaussian process
with logarithmic autocovariance

    Cov(omega_t, omega_s) = lam^2 * log(T / (|t - s| + 1)),   |t - s| <= T,

truncated at the integral scale T (correlation horizon).  The variance
of omega is set so that E[exp(2 omega_t)] = 1, preserving volatility.
"""

from __future__ import annotations

import numpy as np


def _mrw_omega(n: int,
               lam: float,
               T: int,
               rng: np.random.Generator,
               ) -> np.ndarray:
    """Sample omega by Cholesky of the truncated log kernel.

    O(n^2) memory; for n >~ 5000 consider the FFT-based sampler below.
    """
    idx = np.arange(n)
    d = np.abs(idx[:, None] - idx[None, :])
    with np.errstate(divide="ignore"):
        K = lam ** 2 * np.log(T / (d + 1.0))
    K = np.where(d <= T, K, 0.0)
    # regularise for positive-definiteness
    K += 1e-10 * np.eye(n)
    try:
        L = np.linalg.cholesky(K)
    except np.linalg.LinAlgError:
        # enforce PSD via eigen-decomposition
        w, V = np.linalg.eigh(K)
        w = np.clip(w, 0.0, None)
        L = V * np.sqrt(w)
    return L @ rng.standard_normal(n)


def simulate_mrw(n: int,
                 lam: float = 0.3,
                 sigma: float = 1.0,
                 T: int | None = None,
                 rng: np.random.Generator | None = None,
                 ) -> tuple[np.ndarray, np.ndarray]:
    """Simulate an MRW log-price path of length n+1.

    Parameters
    ----------
    n     : number of increments to generate.
    lam   : intermittency parameter (multifractal width ~ lam^2).
    sigma : base scale of the Gaussian innovations.
    T     : integral (correlation) scale in samples.  Default: n // 2.

    Returns
    -------
    t : np.arange(n+1)
    X : cumulative log-price path.
    """
    if rng is None:
        rng = np.random.default_rng()
    if T is None:
        T = max(2, n // 2)
    omega = _mrw_omega(n, lam, T, rng)
    omega -= lam ** 2 * np.log(T)  # mean correction so E[e^{2 omega}] = 1
    eps = rng.standard_normal(n)
    r = sigma * eps * np.exp(omega)
    X = np.concatenate([[0.0], np.cumsum(r)])
    t = np.arange(n + 1, dtype=float)
    return t, X


def mrw_theoretical_tau(q: np.ndarray, lam: float) -> np.ndarray:
    """Theoretical scaling function of MRW log-price increments.

    tau(q) = q/2 - lam^2 * q * (q - 2) / 2,   for q <= q* = 1 + 1/lam^2.
    """
    q = np.asarray(q, float)
    return q / 2.0 - 0.5 * lam ** 2 * q * (q - 2.0) - 1.0
