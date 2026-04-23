"""Lightweight numerical sanity tests.

These do NOT verify statistical accuracy of the estimators — that would
require simulation studies — only that every module loads, every public
function executes without exception, and returns shapes are correct.

Run:
    python -m pytest tests/ -q
or simply:
    python tests/test_basic.py
"""

from __future__ import annotations

import numpy as np

import mmg


def test_imports():
    for name in ["fractal_analysis", "stable", "fbm", "mmar", "mrw", "msm",
                 "options", "futures", "fundamentals", "strategies",
                 "tests", "plotting"]:
        assert hasattr(mmg, name), f"missing submodule: {name}"


def test_fbm_shape():
    b = mmg.fbm.simulate_fbm(n=512, H=0.6)
    assert b.shape == (513,)
    assert np.isfinite(b).all()


def test_hurst_roundtrip():
    rng = np.random.default_rng(0)
    fbm = mmg.fbm.simulate_fbm(n=8192, H=0.7, rng=rng)
    H_rs, _, _ = mmg.fractal_analysis.hurst_rs(np.diff(fbm))
    H_dfa, _, _ = mmg.fractal_analysis.dfa(np.diff(fbm), order=1)
    # Very forgiving tolerance; statistical.
    assert 0.55 < H_rs < 0.90
    assert 0.55 < H_dfa < 0.90


def test_stable_cms():
    rng = np.random.default_rng(1)
    x = mmg.stable.rvs(alpha=1.7, beta=-0.2, c=0.02, mu=0.0, size=10_000, rng=rng)
    fit = mmg.stable.mcculloch_fit(x)
    assert 1.3 < fit["alpha"] < 2.0
    assert abs(fit["mu"]) < 0.02


def test_mfdfa_shape():
    rng = np.random.default_rng(2)
    _, X = mmg.mmar.simulate_mmar(n_levels=10, H=0.5, lam=0.3, sigma=0.1,
                                   T=1.0, rng=rng)
    r = np.diff(X)
    d = mmg.fractal_analysis.mfdfa(r, qs=np.linspace(-3, 3, 13))
    assert d["Fq"].shape == (13, d["scales"].size)
    assert d["h"].shape == (13,)
    assert np.isfinite(d["h"]).any()


def test_stable_option_sanity():
    # Stable with alpha~2 should reduce approximately to BS.
    S0, r, T = 100.0, 0.00, 0.25
    K = np.array([100.0])
    c_stable = mmg.options.stable_option_price(S0, K, T, r,
                                                alpha=1.99, beta=0.0, c=0.15)
    c_bs = mmg.options.bs_price(S0, K[0], T, r, sigma=0.15)
    assert abs(c_stable[0] - c_bs) / c_bs < 0.5   # very loose


def test_strategy_dashboard():
    rng = np.random.default_rng(3)
    _, X = mmg.mrw.simulate_mrw(n=1024, lam=0.3, sigma=0.01, T=200, rng=rng)
    r = np.diff(X)
    d = mmg.strategies.mandelbrot_dashboard(r, window=1000,
                                             qs=np.linspace(-2, 2, 9))
    for k in ["alpha_hat", "c_hat", "H_returns", "H_absreturns",
              "spectrum_width"]:
        assert k in d


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_") and callable(fn):
            print(f"running {name} ... ", end="")
            fn()
            print("ok")
    print("all tests pass")
