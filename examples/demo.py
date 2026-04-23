"""End-to-end demo of the Mandelbrot Market Geometry toolkit.

Simulates returns from (a) fractional Brownian motion, (b) the MMAR, and
(c) the MRW; estimates their Hurst / multifractal spectra; prints the
Mandelbrot Dashboard; and prices a stable-Paretian European call.

Run:
    python examples/demo.py
"""

from __future__ import annotations

import numpy as np

import mmg


def section(title: str) -> None:
    print("\n" + "=" * 66)
    print(title)
    print("=" * 66)


def main() -> None:
    rng = np.random.default_rng(42)

    # ------------------------------------------------------------------
    # 1. Simulate three processes: fBm, MMAR, MRW
    # ------------------------------------------------------------------
    section("1. Simulate fBm / MMAR / MRW log-price paths")

    fbm = mmg.fbm.simulate_fbm(n=4096, H=0.7, T=1.0, rng=rng)
    print(f"fBm(H=0.7)  length={fbm.size}   range=[{fbm.min():+.3f}, {fbm.max():+.3f}]")

    _, X_mmar = mmg.mmar.simulate_mmar(n_levels=12, H=0.5, lam=0.4,
                                        kind="lognormal", sigma=0.2, T=1.0, rng=rng)
    r_mmar = np.diff(X_mmar)
    print(f"MMAR (H=0.5, lam=0.4)   T={X_mmar.size-1}   sd(r)={r_mmar.std():.4f}")

    _, X_mrw = mmg.mrw.simulate_mrw(n=4000, lam=0.3, sigma=0.01,
                                     T=500, rng=rng)
    r_mrw = np.diff(X_mrw)
    print(f"MRW  (lam=0.30)         T={X_mrw.size-1}   sd(r)={r_mrw.std():.4f}")

    # ------------------------------------------------------------------
    # 2. Hurst estimation on fBm to sanity-check
    # ------------------------------------------------------------------
    section("2. Hurst estimation on fBm(H=0.7)")

    H_rs, scales, rs = mmg.fractal_analysis.hurst_rs(np.diff(fbm))
    H_dfa, _, _ = mmg.fractal_analysis.dfa(np.diff(fbm), order=1)
    print(f"  R/S Hurst        = {H_rs:.3f}   (true = 0.70)")
    print(f"  DFA-1 Hurst      = {H_dfa:.3f}   (true = 0.70)")

    # Lo test
    lo = mmg.tests.lo_modified_rs(np.diff(fbm))
    print(f"  Lo modified V    = {lo['V_modified']:.3f}, "
          f"critical = {lo['critical']}, "
          f"reject short memory = {lo['reject_short_memory']}")

    # ------------------------------------------------------------------
    # 3. Multifractal spectrum of the MMAR returns
    # ------------------------------------------------------------------
    section("3. Multifractal spectrum of MMAR returns")

    qs = np.linspace(-4, 4, 17)
    d = mmg.fractal_analysis.mfdfa(r_mmar, qs=qs)
    width = np.nanmax(d["alpha"]) - np.nanmin(d["alpha"])
    print(f"  h(2) = {d['h'][qs.searchsorted(2.0)]:.3f}")
    print(f"  Spectrum width  Delta_alpha = {width:.3f}  "
          "(typical SP500 ~ 0.45, GARCH ~ 0.15)")

    # ------------------------------------------------------------------
    # 4. Stable fit on MMAR returns and Hill tail
    # ------------------------------------------------------------------
    section("4. Stable fit and Hill tail on MMAR returns")

    sf = mmg.stable.mcculloch_fit(r_mmar)
    print(f"  McCulloch: alpha={sf['alpha']:.3f}, beta={sf['beta']:+.3f}, "
          f"c={sf['c']:.4f}, mu={sf['mu']:+.5f}")

    alpha_hill = mmg.stable.hill_estimator(r_mmar, k=max(50, r_mmar.size // 40))
    print(f"  Hill alpha (k={max(50, r_mmar.size // 40)}) = {alpha_hill:.3f}")

    # ------------------------------------------------------------------
    # 5. The Mandelbrot Dashboard
    # ------------------------------------------------------------------
    section("5. Mandelbrot Dashboard for MRW returns")

    dash = mmg.strategies.mandelbrot_dashboard(r_mrw,
                                                window=min(1000, r_mrw.size),
                                                qs=np.linspace(-3, 3, 13))
    for k, v in dash.items():
        print(f"  {k:<20s} = {v:.4f}")

    # ------------------------------------------------------------------
    # 6. Stable-Paretian call pricing (Carr-Madan FFT)
    # ------------------------------------------------------------------
    section("6. Stable European call price, alpha=1.7, beta=-0.2")

    S0, r, T = 100.0, 0.02, 0.25
    strikes = np.array([80, 90, 95, 100, 105, 110, 120], float)
    prices = mmg.options.stable_option_price(
        S0=S0, strikes=strikes, T=T, r=r,
        alpha=1.7, beta=-0.2, c=0.012,
    )
    for K, p in zip(strikes, prices):
        iv = mmg.options.bs_implied_vol(p, S0, K, T, r, is_call=True)
        print(f"  K={K:6.2f}   C={p:6.3f}   BS IV={iv*100:5.2f}%")

    # ------------------------------------------------------------------
    # 7. Hurst-regime strategy on MMAR returns
    # ------------------------------------------------------------------
    section("7. Hurst-regime paper strategy on MMAR returns")

    res = mmg.strategies.hurst_regime_strategy(r_mmar, window=252, band=0.05)
    cum = np.nancumsum(res["pnl"])
    print(f"  cumulative pnl (last) = {cum[-1]:+.4f}")
    print(f"  avg |signal|          = {np.nanmean(np.abs(res['signal'])):.4f}")

    print("\nDone.  See docs/ for the accompanying theory.")


if __name__ == "__main__":
    main()
