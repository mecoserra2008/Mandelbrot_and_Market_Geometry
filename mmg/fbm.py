"""Fractional Brownian motion.

Exact simulation via the Davies-Harte (1987) circulant-embedding method,
with a Hosking (1984) fallback for non-positive-semidefinite embeddings.
"""

from __future__ import annotations

import numpy as np


def _fgn_autocov(n: int, H: float) -> np.ndarray:
    """Autocovariance of fGn at lags 0..n-1."""
    k = np.arange(n, dtype=float)
    return 0.5 * (np.abs(k - 1) ** (2 * H)
                  - 2 * k ** (2 * H)
                  + (k + 1) ** (2 * H))


def simulate_fbm(n: int,
                 H: float,
                 T: float = 1.0,
                 rng: np.random.Generator | None = None,
                 ) -> np.ndarray:
    """Exact simulation of fractional Brownian motion on [0, T].

    Returns array of length n+1 with B_H(0) = 0, sampled at
    t_k = k * T / n.
    """
    if not (0.0 < H < 1.0):
        raise ValueError("H must lie in (0, 1)")
    if rng is None:
        rng = np.random.default_rng()

    # Build circulant first row of length 2n.
    r = _fgn_autocov(n + 1, H)
    c = np.concatenate([r, r[-2:0:-1]])         # length 2n
    lam = np.fft.fft(c).real
    if np.any(lam < -1e-8):
        return _hosking_fbm(n, H, T, rng)
    lam = np.clip(lam, 0.0, None)

    # Generate complex Gaussian with correct variance structure.
    m = c.size
    z = rng.standard_normal(m) + 1j * rng.standard_normal(m)
    z[0] = z[0].real * np.sqrt(2)
    if m % 2 == 0:
        z[m // 2] = z[m // 2].real * np.sqrt(2)
    y = np.fft.fft(np.sqrt(lam / (2 * m)) * z).real[:n]
    fgn = y
    fbm = np.concatenate([[0.0], np.cumsum(fgn)]) * (T / n) ** H
    return fbm


def _hosking_fbm(n: int, H: float, T: float, rng: np.random.Generator
                 ) -> np.ndarray:
    """Hosking (1984) recursive fGn generator; O(n^2) fallback."""
    gam = _fgn_autocov(n + 1, H)
    sigma2 = np.empty(n + 1)
    phi = np.zeros(n + 1)
    y = np.empty(n + 1)
    sigma2[0] = gam[0]
    y[0] = rng.standard_normal() * np.sqrt(sigma2[0])
    d = np.zeros(n + 1)
    for k in range(1, n + 1):
        if k == 1:
            phi_new = gam[1] / gam[0]
            d[:k] = np.array([phi_new])
        else:
            t = gam[k] - np.dot(d[:k - 1], gam[1:k][::-1])
            phi_new = t / sigma2[k - 1]
            prev = d[:k - 1].copy()
            d[:k - 1] = prev - phi_new * prev[::-1]
            d[k - 1] = phi_new
        sigma2[k] = sigma2[k - 1] * (1 - phi_new ** 2)
        mean_k = np.dot(d[:k], y[:k][::-1])
        y[k] = mean_k + np.sqrt(max(sigma2[k], 0.0)) * rng.standard_normal()

    fbm = np.concatenate([[0.0], np.cumsum(y[:n])]) * (T / n) ** H
    return fbm


def simulate_fgn(n: int, H: float, rng: np.random.Generator | None = None
                 ) -> np.ndarray:
    """Fractional Gaussian noise: first differences of fBm at unit scale."""
    b = simulate_fbm(n, H, T=float(n), rng=rng)
    return np.diff(b)
