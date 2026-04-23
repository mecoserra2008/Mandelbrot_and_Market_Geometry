"""Statistical tests for long memory and multifractality.

* lo_modified_rs(x)          : Lo (1991) modified R/S test.
* gph_estimator(x, bandwidth): log-periodogram estimator of d = H - 1/2.
* variance_ratio(x, q)        : Lo-MacKinlay (1988) variance-ratio test.
* multifractal_shuffle_test   : permutation test for genuine multifractality.
"""

from __future__ import annotations

import numpy as np

from .fractal_analysis import hurst_rs_modified, mfdfa


# Lo (1991) critical values, Table II
LO_95_CONFIDENCE = (0.809, 1.862)
LO_99_CONFIDENCE = (0.721, 2.098)


def lo_modified_rs(x: np.ndarray, q: int | None = None,
                    level: float = 0.05) -> dict:
    """Lo (1991) modified rescaled range test for long memory.

    H0: short memory (no fractional integration).
    Reject when V is outside the Lo tabulated interval.
    """
    V_mod, V_cls = hurst_rs_modified(x, q=q)
    lo, hi = LO_95_CONFIDENCE if level == 0.05 else LO_99_CONFIDENCE
    reject = not (lo <= V_mod <= hi)
    return {
        "V_modified": V_mod,
        "V_classical": V_cls,
        "critical": (lo, hi),
        "reject_short_memory": bool(reject),
    }


def gph_estimator(x: np.ndarray, bandwidth: float = 0.8) -> dict:
    """Geweke-Porter-Hudak (1983) log-periodogram estimator of d.

    log I(lambda_j) = c - 2 d log|lambda_j| + u_j
    using the first m = floor(n^{bandwidth}) frequencies.

    Returns {'d': d_hat, 'H': d_hat + 0.5, 'se': std.err, 'm': bandwidth}.
    """
    x = np.asarray(x, float).ravel()
    n = x.size
    m = int(np.floor(n ** bandwidth))
    m = max(m, 10)

    # Periodogram
    xc = x - x.mean()
    f = np.fft.fft(xc)
    I = np.abs(f) ** 2 / (2 * np.pi * n)
    # Fourier frequencies
    j = np.arange(1, m + 1)
    lam = 2 * np.pi * j / n
    X = -2 * np.log(2 * np.sin(lam / 2))
    Y = np.log(I[1:m + 1])
    # Regression: Y = c + d * X + u
    xbar, ybar = X.mean(), Y.mean()
    sxx = np.sum((X - xbar) ** 2)
    sxy = np.sum((X - xbar) * (Y - ybar))
    d_hat = sxy / sxx
    resid = Y - (ybar + d_hat * (X - xbar))
    s2 = resid.var(ddof=2)
    se = np.sqrt(np.pi ** 2 / (6 * sxx))          # GPH asymptotic SE
    return {
        "d": float(d_hat),
        "H": float(d_hat + 0.5),
        "se": float(se),
        "m": int(m),
    }


def variance_ratio(x: np.ndarray, q: int) -> dict:
    """Lo-MacKinlay (1988) variance-ratio statistic.

    VR(q) = Var(r_t + ... + r_{t-q+1}) / (q * Var(r_t)).
    Under iid Gaussian H0, VR(q) = 1.
    """
    x = np.asarray(x, float).ravel()
    n = x.size
    mu = x.mean()
    sig2 = np.var(x, ddof=1)
    q_sums = np.convolve(x, np.ones(q), mode="valid")
    sig2q = np.var(q_sums, ddof=1) / q
    vr = sig2q / sig2
    phi = 2 * (2 * q - 1) * (q - 1) / (3 * q * n)
    z = (vr - 1.0) / np.sqrt(phi) if phi > 0 else np.inf
    return {"vr": float(vr), "z": float(z), "q": int(q)}


def multifractal_shuffle_test(x: np.ndarray,
                              n_shuffles: int = 50,
                              qs: np.ndarray = np.linspace(-5, 5, 11),
                              rng: np.random.Generator | None = None,
                              ) -> dict:
    """Test whether multifractality is driven by temporal correlations.

    H0: spectrum width Delta_alpha of shuffled data equals that of data.
    Under H0, multifractality arises purely from the heavy-tailed marginal,
    not from temporal order.  Large positive gap => genuine multifractality
    is time-correlation driven.
    """
    if rng is None:
        rng = np.random.default_rng()
    d = mfdfa(x, qs=qs)
    width_data = np.nanmax(d["alpha"]) - np.nanmin(d["alpha"])

    widths_sh = []
    for _ in range(n_shuffles):
        xs = x.copy()
        rng.shuffle(xs)
        ds = mfdfa(xs, qs=qs)
        widths_sh.append(np.nanmax(ds["alpha"]) - np.nanmin(ds["alpha"]))
    widths_sh = np.array(widths_sh)
    mean_sh = np.nanmean(widths_sh)
    std_sh = np.nanstd(widths_sh, ddof=1)
    z = (width_data - mean_sh) / std_sh if std_sh > 0 else np.inf
    return {
        "width_data": float(width_data),
        "widths_shuffled": widths_sh,
        "z": float(z),
    }
