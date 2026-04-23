"""Alpha-stable (Levy-Paretian) distributions.

Parameterisation follows Nolan (2020) S(alpha, beta, c, mu; 0).

Provided
--------
* rvs(alpha, beta, c, mu, size)     -- Chambers-Mallows-Stuck simulator
* pdf(x, alpha, beta, c, mu)        -- numerical characteristic-fn inversion
* cdf(x, alpha, beta, c, mu)        -- trapezoid integration of pdf
* mcculloch_fit(x)                  -- quantile-based (alpha, beta, c, mu)
* hill_estimator(x, k)              -- right-tail alpha via Hill
"""

from __future__ import annotations

import numpy as np


# ---------------------------------------------------------------------------
# Simulation: Chambers-Mallows-Stuck (1976) / Weron's parameterisation
# ---------------------------------------------------------------------------

def rvs(alpha: float,
        beta: float = 0.0,
        c: float = 1.0,
        mu: float = 0.0,
        size: int | tuple[int, ...] = 1,
        rng: np.random.Generator | None = None,
        ) -> np.ndarray:
    """Draw from S(alpha, beta, c, mu; 0) via the CMS algorithm."""
    if rng is None:
        rng = np.random.default_rng()
    if not (0.0 < alpha <= 2.0):
        raise ValueError("alpha must be in (0, 2]")
    if not (-1.0 <= beta <= 1.0):
        raise ValueError("beta must be in [-1, 1]")

    U = rng.uniform(-np.pi / 2, np.pi / 2, size=size)
    W = rng.exponential(1.0, size=size)

    if np.isclose(alpha, 1.0):
        zeta = 2.0 / np.pi
        X = (1.0 / zeta) * (
            (np.pi / 2 + beta * U) * np.tan(U)
            - beta * np.log(zeta * W * np.cos(U) / (np.pi / 2 + beta * U))
        )
        return c * X + (2.0 / np.pi) * beta * c * np.log(c) + mu

    B = np.arctan(beta * np.tan(np.pi * alpha / 2.0)) / alpha
    S = (1.0 + beta ** 2 * np.tan(np.pi * alpha / 2.0) ** 2) ** (1.0 / (2.0 * alpha))
    X = S * np.sin(alpha * (U + B)) / (np.cos(U)) ** (1.0 / alpha) * (
        np.cos(U - alpha * (U + B)) / W
    ) ** ((1.0 - alpha) / alpha)
    return c * X + mu


# ---------------------------------------------------------------------------
# PDF by numerical inversion of the characteristic function
# ---------------------------------------------------------------------------

def _char_fn(u: np.ndarray,
             alpha: float, beta: float, c: float, mu: float) -> np.ndarray:
    """Nolan's S0 characteristic function."""
    au = np.abs(c * u)
    if np.isclose(alpha, 1.0):
        omega = -(2.0 / np.pi) * np.log(au + 1e-300)
    else:
        omega = np.tan(np.pi * alpha / 2.0)
    return np.exp(
        1j * mu * u - au ** alpha * (1.0 - 1j * beta * np.sign(u) * omega)
    )


def pdf(x: np.ndarray,
        alpha: float, beta: float = 0.0,
        c: float = 1.0, mu: float = 0.0,
        u_max: float = 60.0, n_u: int = 2 ** 13,
        ) -> np.ndarray:
    """PDF by trapezoid inversion of the characteristic function.

    Good for |alpha| in [0.5, 2].  For very small alpha, increase u_max
    and n_u.
    """
    x = np.atleast_1d(np.asarray(x, float))
    u = np.linspace(-u_max, u_max, n_u)
    phi = _char_fn(u, alpha, beta, c, mu)
    # f(x) = (1/(2 pi)) int e^{-i u x} phi(u) du
    # Real part only.
    du = u[1] - u[0]
    f = np.empty_like(x)
    for i, xi in enumerate(x):
        integrand = (phi * np.exp(-1j * u * xi)).real
        f[i] = np.trapz(integrand, dx=du) / (2.0 * np.pi)
    return f


def cdf(x: np.ndarray,
        alpha: float, beta: float = 0.0,
        c: float = 1.0, mu: float = 0.0,
        n_grid: int = 1001,
        ) -> np.ndarray:
    """Stable CDF via trapezoid integration of pdf on a fine grid."""
    x = np.atleast_1d(np.asarray(x, float))
    x_lo = mu - 40 * c
    x_hi = mu + 40 * c
    grid = np.linspace(x_lo, x_hi, n_grid)
    f = pdf(grid, alpha, beta, c, mu)
    F = np.concatenate(([0.0], np.cumsum(0.5 * (f[:-1] + f[1:]) * np.diff(grid))))
    F = np.clip(F, 0.0, F[-1])
    F /= F[-1] if F[-1] > 0 else 1.0
    return np.interp(x, grid, F)


# ---------------------------------------------------------------------------
# McCulloch (1986) quantile estimator
# ---------------------------------------------------------------------------
# Tables for alpha and beta from McCulloch (1986), abbreviated.
_MC_NU_ALPHA = np.array([2.439, 2.500, 2.600, 2.700, 2.800, 3.000, 3.200,
                         3.500, 4.000, 5.000, 6.000, 8.000, 10.000, 15.000,
                         25.000])
_MC_NU_BETA = np.array([0.0, 0.1, 0.2, 0.3, 0.5, 0.7, 1.0])
# alpha lookup table: rows = nu_alpha, cols = nu_beta.
_MC_ALPHA_TAB = np.array([
    [2.000, 2.000, 2.000, 2.000, 2.000, 2.000, 2.000],
    [1.916, 1.924, 1.924, 1.924, 1.924, 1.924, 1.924],
    [1.808, 1.813, 1.829, 1.829, 1.829, 1.829, 1.829],
    [1.729, 1.730, 1.737, 1.745, 1.745, 1.745, 1.745],
    [1.664, 1.663, 1.663, 1.668, 1.676, 1.676, 1.676],
    [1.563, 1.560, 1.553, 1.548, 1.547, 1.547, 1.547],
    [1.484, 1.480, 1.471, 1.460, 1.448, 1.438, 1.438],
    [1.391, 1.386, 1.378, 1.364, 1.337, 1.318, 1.318],
    [1.279, 1.273, 1.266, 1.250, 1.210, 1.184, 1.150],
    [1.128, 1.121, 1.114, 1.101, 1.067, 1.027, 0.973],
    [1.029, 1.021, 1.014, 1.004, 0.974, 0.935, 0.874],
    [0.896, 0.892, 0.884, 0.883, 0.855, 0.823, 0.769],
    [0.818, 0.812, 0.806, 0.801, 0.780, 0.756, 0.691],
    [0.698, 0.695, 0.692, 0.689, 0.676, 0.656, 0.595],
    [0.593, 0.590, 0.588, 0.586, 0.579, 0.563, 0.513],
])
# beta lookup table (|beta|), rows = nu_alpha, cols = nu_beta.
_MC_BETA_TAB = np.array([
    [0.0, 2.16, 1.00, 1.00, 1.00, 1.00, 1.00],
    [0.0, 1.592, 3.390, 1.000, 1.000, 1.000, 1.000],
    [0.0, 0.759, 1.800, 1.048, 1.694, 1.000, 1.000],
    [0.0, 0.482, 1.048, 1.694, 2.229, 1.000, 1.000],
    [0.0, 0.360, 0.760, 1.232, 2.229, 1.000, 1.000],
    [0.0, 0.253, 0.518, 0.823, 1.575, 1.000, 1.000],
    [0.0, 0.203, 0.410, 0.632, 1.244, 1.906, 1.000],
    [0.0, 0.165, 0.332, 0.499, 0.943, 1.560, 1.000],
    [0.0, 0.136, 0.271, 0.404, 0.689, 1.230, 2.195],
    [0.0, 0.109, 0.216, 0.323, 0.539, 0.827, 1.917],
    [0.0, 0.096, 0.190, 0.284, 0.472, 0.693, 1.759],
    [0.0, 0.082, 0.163, 0.243, 0.412, 0.601, 1.596],
    [0.0, 0.074, 0.147, 0.220, 0.377, 0.546, 1.482],
    [0.0, 0.064, 0.128, 0.191, 0.330, 0.478, 1.362],
    [0.0, 0.056, 0.112, 0.167, 0.285, 0.428, 1.274],
])


def mcculloch_fit(x: np.ndarray) -> dict:
    """McCulloch (1986) quantile estimator for (alpha, beta, c, mu).

    Returns a dict with keys 'alpha', 'beta', 'c', 'mu'.
    """
    x = np.asarray(x, float).ravel()
    q = np.quantile(x, [0.05, 0.25, 0.50, 0.75, 0.95])
    q05, q25, q50, q75, q95 = q
    nu_alpha = (q95 - q05) / max(q75 - q25, 1e-12)
    nu_beta = (q95 + q05 - 2.0 * q50) / max(q95 - q05, 1e-12)

    # Bilinear lookup for alpha (symmetric in beta).
    nu_alpha_c = np.clip(nu_alpha, _MC_NU_ALPHA.min(), _MC_NU_ALPHA.max())
    nu_beta_c = np.clip(abs(nu_beta), _MC_NU_BETA.min(), _MC_NU_BETA.max())
    ia = np.searchsorted(_MC_NU_ALPHA, nu_alpha_c) - 1
    ia = np.clip(ia, 0, _MC_NU_ALPHA.size - 2)
    ib = np.searchsorted(_MC_NU_BETA, nu_beta_c) - 1
    ib = np.clip(ib, 0, _MC_NU_BETA.size - 2)
    ta = (nu_alpha_c - _MC_NU_ALPHA[ia]) / (_MC_NU_ALPHA[ia + 1] - _MC_NU_ALPHA[ia])
    tb = (nu_beta_c - _MC_NU_BETA[ib]) / (_MC_NU_BETA[ib + 1] - _MC_NU_BETA[ib])
    a00 = _MC_ALPHA_TAB[ia, ib]
    a01 = _MC_ALPHA_TAB[ia, ib + 1]
    a10 = _MC_ALPHA_TAB[ia + 1, ib]
    a11 = _MC_ALPHA_TAB[ia + 1, ib + 1]
    alpha = (1 - ta) * (1 - tb) * a00 + (1 - ta) * tb * a01 \
            + ta * (1 - tb) * a10 + ta * tb * a11
    alpha = float(np.clip(alpha, 0.5, 2.0))

    b00 = _MC_BETA_TAB[ia, ib]
    b01 = _MC_BETA_TAB[ia, ib + 1]
    b10 = _MC_BETA_TAB[ia + 1, ib]
    b11 = _MC_BETA_TAB[ia + 1, ib + 1]
    beta_abs = (1 - ta) * (1 - tb) * b00 + (1 - ta) * tb * b01 \
               + ta * (1 - tb) * b10 + ta * tb * b11
    beta = float(np.sign(nu_beta) * min(beta_abs, 1.0))

    # Scale c from inter-quartile range, rescaled by Gaussian ratio.
    # For N(0,1), IQR = 2 * 0.6745 = 1.349.
    c = float((q75 - q25) / 1.349)
    # Location mu is the median (approximate for symmetric distributions).
    mu = float(q50)
    return {"alpha": alpha, "beta": beta, "c": c, "mu": mu}


# ---------------------------------------------------------------------------
# Hill tail estimator
# ---------------------------------------------------------------------------

def hill_estimator(x: np.ndarray,
                   k: int | None = None,
                   side: str = "right",
                   ) -> float | tuple[np.ndarray, np.ndarray]:
    """Hill tail-index estimator.

    If ``k`` is given, returns the estimate.  Otherwise returns the
    Hill plot: (k_array, alpha_hat_array).
    """
    x = np.asarray(x, float).ravel()
    if side == "left":
        x = -x
    x = np.sort(np.abs(x))
    n = x.size
    # Upper-order statistics X_{(n-k+1)} ... X_{(n)}
    if k is not None:
        top = x[-(k + 1):]
        return float(1.0 / np.mean(np.log(top[1:] / top[0])))
    ks = np.arange(10, n // 4)
    alphas = np.empty_like(ks, dtype=float)
    for i, kk in enumerate(ks):
        top = x[-(kk + 1):]
        alphas[i] = 1.0 / np.mean(np.log(top[1:] / top[0]))
    return ks, alphas
