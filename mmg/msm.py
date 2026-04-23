"""Markov-Switching Multifractal (Calvet-Fisher 2001, 2004, 2008).

A discrete-time multifractal volatility process:

    sigma_t = sigma_bar * prod_{k=1}^{k_bar} sqrt(M_{k,t})
    r_t     = sigma_t * eps_t,    eps_t ~ N(0, 1)

Each M_{k,t} is a Markov state on {m0, m1 = 2 - m0} with switching
probability gamma_k = 1 - (1 - gamma_1)^{b^{k-1}} each period.
"""

from __future__ import annotations

import numpy as np


def _gamma_k(k_bar: int, gamma_1: float, b: float) -> np.ndarray:
    """Switching intensities gamma_k (Calvet-Fisher parameterisation)."""
    k = np.arange(1, k_bar + 1)
    return 1.0 - (1.0 - gamma_1) ** (b ** (k - 1))


def simulate_msm(n: int,
                 k_bar: int = 8,
                 m0: float = 1.5,
                 gamma_1: float = 0.05,
                 b: float = 2.0,
                 sigma_bar: float = 1.0,
                 rng: np.random.Generator | None = None,
                 ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Simulate an MSM return and log-price path.

    Returns (r, sigma, X):
        r     : returns of length n
        sigma : conditional std at each step
        X     : cumulative log-price (length n+1)
    """
    if rng is None:
        rng = np.random.default_rng()
    if not (1.0 <= m0 <= 2.0):
        raise ValueError("m0 must lie in [1, 2]")
    gammas = _gamma_k(k_bar, gamma_1, b)
    m1 = 2.0 - m0

    # Draw initial states independently.
    M = rng.choice([m0, m1], size=k_bar)
    r = np.empty(n)
    sigma = np.empty(n)

    for t in range(n):
        # switch each component independently.
        flip = rng.random(k_bar) < gammas
        M = np.where(flip, rng.choice([m0, m1], size=k_bar), M)
        s_t = sigma_bar * np.sqrt(np.prod(M))
        r[t] = s_t * rng.standard_normal()
        sigma[t] = s_t

    X = np.concatenate([[0.0], np.cumsum(r)])
    return r, sigma, X


def transition_matrix(k_bar: int, gamma_1: float, b: float,
                      m0: float = 1.5) -> tuple[np.ndarray, np.ndarray]:
    """Transition matrix of the joint state on {m0, m1}^{k_bar}.

    Returns (Pi, states) with states an array of shape (2**k_bar, k_bar)
    and Pi a (2**k_bar, 2**k_bar) row-stochastic matrix.

    Useful for MLE via the Hamilton filter; only tractable for small k_bar.
    """
    if k_bar > 10:
        raise ValueError("state space explodes; use k_bar <= 10 for full matrix")
    gammas = _gamma_k(k_bar, gamma_1, b)
    m1 = 2.0 - m0
    bits = np.array(np.meshgrid(*([[0, 1]] * k_bar), indexing="ij")).reshape(k_bar, -1).T
    states = np.where(bits == 0, m0, m1)    # (N, k_bar)
    N = states.shape[0]
    Pi = np.ones((N, N))
    for i in range(N):
        for j in range(N):
            for k in range(k_bar):
                if states[i, k] == states[j, k]:
                    Pi[i, j] *= (1 - gammas[k]) + gammas[k] * 0.5
                else:
                    Pi[i, j] *= gammas[k] * 0.5
    Pi /= Pi.sum(axis=1, keepdims=True)
    return Pi, states


def msm_loglikelihood(r: np.ndarray,
                      k_bar: int,
                      m0: float,
                      gamma_1: float,
                      b: float,
                      sigma_bar: float,
                      ) -> float:
    """Exact log-likelihood of MSM at a given parameter vector.

    Uses the forward (Hamilton) filter; O(T * 4^k_bar).  Use only for
    small k_bar (<= 8).
    """
    r = np.asarray(r, float).ravel()
    Pi, states = transition_matrix(k_bar, gamma_1, b, m0=m0)
    s2 = sigma_bar ** 2 * states.prod(axis=1)  # variance per state
    pi = np.ones(states.shape[0]) / states.shape[0]
    log_lik = 0.0
    inv_sqrt_2pi = 1.0 / np.sqrt(2 * np.pi)
    for rt in r:
        phi = inv_sqrt_2pi / np.sqrt(s2) * np.exp(-0.5 * rt ** 2 / s2)
        pi_pred = pi @ Pi
        un = pi_pred * phi
        c = un.sum()
        if c <= 0:
            return -np.inf
        log_lik += np.log(c)
        pi = un / c
    return float(log_lik)
