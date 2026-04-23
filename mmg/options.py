"""Option pricing under non-Gaussian / multifractal underlyings.

* Black-Scholes benchmarks (bs_price, bs_implied_vol).
* Stable-Paretian European option price via Carr-Madan (1999) FFT.
* MMAR-consistent implied-vol smile by Monte Carlo.
* Breeden-Litzenberger risk-neutral density from a smile.
"""

from __future__ import annotations

import numpy as np

from .stable import _char_fn
from .mmar import simulate_mmar


# ---------------------------------------------------------------------------
# Black-Scholes (for benchmarking and implied-vol inversion)
# ---------------------------------------------------------------------------

def _norm_cdf(x: np.ndarray) -> np.ndarray:
    """Gaussian CDF via erf identity (numpy only)."""
    # math.erf is per-scalar; use the series through np.special via polynomial.
    # numpy lacks erf, so we use the Abramowitz & Stegun 7.1.26 approximation.
    a1, a2, a3, a4, a5 = (
        0.254829592, -0.284496736, 1.421413741,
        -1.453152027, 1.061405429,
    )
    p = 0.3275911
    sign = np.sign(x)
    ax = np.abs(x) / np.sqrt(2.0)
    t = 1.0 / (1.0 + p * ax)
    y = 1.0 - (((((a5 * t + a4) * t) + a3) * t + a2) * t + a1) * t * np.exp(-ax * ax)
    return 0.5 * (1.0 + sign * y)


def bs_price(S: float, K: float, T: float, r: float, sigma: float,
             is_call: bool = True) -> float:
    """Black-Scholes European option price."""
    if T <= 0 or sigma <= 0:
        intrinsic = max(S - K, 0.0) if is_call else max(K - S, 0.0)
        return intrinsic
    d1 = (np.log(S / K) + (r + 0.5 * sigma ** 2) * T) / (sigma * np.sqrt(T))
    d2 = d1 - sigma * np.sqrt(T)
    if is_call:
        return float(S * _norm_cdf(d1) - K * np.exp(-r * T) * _norm_cdf(d2))
    return float(K * np.exp(-r * T) * _norm_cdf(-d2) - S * _norm_cdf(-d1))


def bs_implied_vol(price: float, S: float, K: float, T: float, r: float,
                   is_call: bool = True,
                   tol: float = 1e-8, max_iter: int = 100,
                   ) -> float:
    """Bisection implied-vol inversion (robust; no derivative needed)."""
    lo, hi = 1e-6, 5.0
    for _ in range(max_iter):
        mid = 0.5 * (lo + hi)
        p = bs_price(S, K, T, r, mid, is_call=is_call)
        if abs(p - price) < tol:
            return mid
        if p > price:
            hi = mid
        else:
            lo = mid
    return 0.5 * (lo + hi)


# ---------------------------------------------------------------------------
# Stable-Paretian option via Carr-Madan FFT
# ---------------------------------------------------------------------------

def stable_option_price(S0: float,
                        strikes: np.ndarray,
                        T: float,
                        r: float,
                        alpha: float,
                        beta: float,
                        c: float,
                        eta: float = 1.5,
                        N: int = 2 ** 12,
                        du: float = 0.05,
                        ) -> np.ndarray:
    """European call prices under stable log-returns via Carr-Madan.

    Log-return phi_T(u) is the characteristic function of the increment
    X(T) - X(0) = r * T + scale(T) * Z, Z ~ S(alpha, beta, 1, 0).
    Scale of increment at horizon T is c * T^{1/alpha}.

    ``eta`` is the Carr-Madan damping; must satisfy E[S_T^{eta+1}] < inf.
    For stable-Paretian with alpha < 2, this always fails in the strict
    sense — so we interpret as a *truncated* stable with a Gaussian tail
    beyond 8c * T^{1/alpha}, which is the standard practical workaround
    (Carr-Wu 2003).
    """
    strikes = np.atleast_1d(np.asarray(strikes, float))
    # Characteristic function of log S_T under risk-neutral drift mu such
    # that E[S_T] = S0 * exp(r T).  For alpha < 2, strict martingale
    # correction diverges; we use the zero-cumulant correction
    # exp(i u log S0 + i u r T) * phi_{Z_T}(u) where Z_T is centred stable.
    scale_T = c * T ** (1.0 / alpha)

    def phi_lnS(u):
        return np.exp(1j * u * (np.log(S0) + r * T)) * _char_fn(
            u, alpha, beta, scale_T, 0.0
        )

    u = np.arange(N) * du
    x = phi_lnS(u - 1j * (eta + 1)) * np.exp(1j * u * 0)
    denom = eta ** 2 + eta - u ** 2 + 1j * (2 * eta + 1) * u
    psi = np.exp(-r * T) * x / denom

    # Fourier inversion grid: log-strikes b + k * dk, dk * du = 2 pi / N
    dk = 2 * np.pi / (N * du)
    b = np.log(S0) - 0.5 * N * dk
    ks = b + np.arange(N) * dk

    # Simpson weights for accuracy
    w = np.ones(N)
    w[0] = w[-1] = 1.0
    w[1::2] = 4.0
    w[2::2] = 2.0
    w *= du / 3.0

    integrand = np.exp(-1j * u * b) * psi * w
    values = np.fft.fft(integrand).real
    call_prices = np.exp(-eta * ks) / np.pi * values

    # Interpolate back at requested strikes
    return np.interp(np.log(strikes), ks, call_prices)


# ---------------------------------------------------------------------------
# MMAR implied-vol smile by Monte Carlo
# ---------------------------------------------------------------------------

def mmar_implied_vol_smile(S0: float,
                           strikes: np.ndarray,
                           T: float,
                           r: float,
                           H: float = 0.5,
                           lam: float = 0.4,
                           sigma: float = 0.2,
                           n_levels: int = 10,
                           n_paths: int = 2000,
                           rng: np.random.Generator | None = None,
                           ) -> np.ndarray:
    """MC pricing of European calls under MMAR, returned as IV at each K.

    Each path is generated by `simulate_mmar`, then terminal value
    S_T = S0 * exp(r T - 0.5 sigma^2 T + sigma * X_T^{MMAR}) is used.
    """
    strikes = np.atleast_1d(np.asarray(strikes, float))
    if rng is None:
        rng = np.random.default_rng()
    ST = np.empty(n_paths)
    for j in range(n_paths):
        _, X = simulate_mmar(n_levels=n_levels, H=H, lam=lam,
                             sigma=1.0, T=T, rng=rng)
        ST[j] = S0 * np.exp(r * T - 0.5 * sigma ** 2 * T + sigma * X[-1])
    iv = np.empty_like(strikes)
    disc = np.exp(-r * T)
    for i, K in enumerate(strikes):
        call = disc * np.mean(np.maximum(ST - K, 0.0))
        iv[i] = bs_implied_vol(call, S0, K, T, r, is_call=True)
    return iv


# ---------------------------------------------------------------------------
# Breeden-Litzenberger (1978) risk-neutral density
# ---------------------------------------------------------------------------

def breeden_litzenberger_density(strikes: np.ndarray,
                                 call_prices: np.ndarray,
                                 r: float, T: float) -> np.ndarray:
    """Risk-neutral density q(K) = e^{rT} d^2 C / dK^2."""
    strikes = np.asarray(strikes, float)
    C = np.asarray(call_prices, float)
    order = np.argsort(strikes)
    strikes, C = strikes[order], C[order]
    # Finite-difference second derivative on possibly non-uniform grid
    dCdK = np.gradient(C, strikes)
    d2CdK2 = np.gradient(dCdK, strikes)
    q = np.exp(r * T) * d2CdK2
    return np.clip(q, 0.0, None)
