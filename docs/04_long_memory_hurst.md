# 04 — Long Memory and the Joseph Effect: Hurst, R/S, DFA

## 4.1 The hydrological origin

Harold Edwin Hurst (1880–1978) spent his career measuring Nile flooding in
the Aswan region. To size the storage capacity $R(n)$ of a reservoir fed by
$n$ years of discharge $\{X_t\}_{t=1}^n$, he considered the **rescaled
range**:

$$
\mathrm{R/S}(n) = \frac{R(n)}{S(n)},
$$

where

$$
R(n) = \max_{1\le k\le n}\!\!\left[\sum_{t=1}^k(X_t - \bar X_n)\right]
     - \min_{1\le k\le n}\!\!\left[\sum_{t=1}^k(X_t - \bar X_n)\right],
$$

and $S(n)$ is the sample standard deviation. Hurst's empirical law:

$$
\mathbb{E}[\mathrm{R/S}(n)] \;\sim\; c\,n^H, \qquad n\to\infty,
$$

with $H \approx 0.72$ for Nile minima 622–1469 AD. Under iid Gaussian
innovations one would expect $H = 1/2$ exactly (Feller, 1951). The excess
$0.22$ is the **Hurst phenomenon**: evidence of long-range dependence.

## 4.2 Fractional Brownian motion

Mandelbrot & Van Ness (1968) constructed, via a Riemann–Liouville stochastic
integral, the Gaussian process

$$
B_H(t) = \frac{1}{\Gamma(H+\tfrac12)}\!\int_{-\infty}^{t}\!\!\Bigl[(t-s)^{H-1/2} - (-s)_+^{H-1/2}\Bigr] dW(s),
$$

with $H\in(0,1)$. It is the unique centred Gaussian process with

$$
\mathbb{E}[B_H(t) B_H(s)] = \tfrac12\bigl(|t|^{2H} + |s|^{2H} - |t-s|^{2H}\bigr).
$$

Its increments $r_t = B_H(t) - B_H(t-1)$ are called **fractional Gaussian
noise**. Their autocorrelation

$$
\rho(k) \sim H(2H-1)\,k^{2H-2}, \qquad k\to\infty,
$$

gives long memory iff $H>1/2$ (since then $\sum_k\rho(k)=\infty$). For
$H<1/2$ the process is anti-persistent — rapid mean reversion — and
$\sum_k\rho(k) = 0$ but the series still has non-trivial structure.

## 4.3 Classical R/S: biases and pitfalls

Lo (1991) demonstrated that the classical R/S statistic is **inconsistent**
under short-memory alternatives: an ARMA process with strong autocorrelation
can produce $\hat H > 1/2$ even when the true process has no long memory.
The reason: finite-sample autocorrelation inflates the range.

## 4.4 Lo's modified R/S

Replace $S(n)$ by a consistent estimator of the long-run standard deviation:

$$
\hat{\sigma}_q(n) = \left[\hat\gamma_0 + 2\sum_{j=1}^{q}w_j(q)\hat\gamma_j\right]^{1/2},
\qquad w_j(q) = 1 - \frac{j}{q+1},
$$

the Newey–West Bartlett-kernel estimator. Under the null of short memory,

$$
V_n = \frac{\mathrm{R}(n)}{\sqrt{n}\,\hat\sigma_q(n)} \;\Rightarrow\; V,
$$

a well-characterised limit (Lo, 1991, Table II). Reject short memory at
5% when $V_n \notin [0.809, 1.862]$. In code: `mmg.tests.lo_modified_rs`.

## 4.5 Detrended Fluctuation Analysis (DFA)

Peng et al. (1994). Given $\{x_t\}_{t=1}^N$:

1. Cumulative profile: $Y(k) = \sum_{t=1}^k (x_t - \bar x)$.
2. Split into $\lfloor N/s\rfloor$ non-overlapping windows of length $s$.
3. In each window fit a polynomial $\widehat Y^{(\nu)}(k)$ of order $\nu$
   (DFA-$\nu$; DFA-1 for linear detrending).
4. Fluctuation function

   $$
   F(s) = \left[\frac{1}{N_s}\sum_{\text{windows}}\frac{1}{s}\sum_k\bigl(Y(k)-\widehat Y^{(\nu)}(k)\bigr)^2\right]^{1/2}.
   $$

5. If $F(s) \sim s^{H}$, estimate $H$ from the slope of $\log F$ vs $\log s$.

DFA is *robust to polynomial trends* (up to order $\nu$) in the data and is
now the workhorse estimator in econophysics. For a monofractal signal, $H$
coincides with the Hurst exponent. The multifractal extension MF-DFA
(Kantelhardt et al., 2002) replaces the $L^2$ average with an $L^q$ average
— see essay 05.

## 4.6 The GPH spectral estimator

Geweke & Porter-Hudak (1983). If the spectral density satisfies
$f(\lambda) \sim c\,|\lambda|^{-2d}$ as $\lambda\to 0^+$ with
$d = H - 1/2 \in (-1/2,1/2)$, then the log-periodogram regression

$$
\log I(\lambda_j) = \log c - 2d\,\log|\lambda_j| + u_j,
\qquad j=1,\dots,m_n,
$$

with bandwidth $m_n = \lfloor n^{4/5}\rfloor$ or similar, yields an
asymptotically normal $\hat d$. In code: `mmg.tests.gph_estimator`.

## 4.7 Empirical findings for financial series

| Series | Estimator | $\hat H$ | Source |
|---|---|---|---|
| DJIA daily returns 1896–2000 | Lo R/S | 0.51 | Lo (1991) |
| DJIA daily $|r_t|$ | DFA-1 | 0.78 | Ding–Granger–Engle (1993) |
| S&P 500 5-min $|r_t|$ | MFDFA | $H(2)\approx 0.75$ | Di Matteo et al. (2005) |
| EUR/USD 1-min $|r_t|$ | DFA-2 | 0.68 | Cajueiro–Tabak (2004) |
| WTI crude daily $r_t$ | Lo R/S | 0.58 | Alvarez-Ramirez et al. (2008) |
| Gold daily $r_t$ | GPH | 0.54 | Cheung–Lai (1995) |

The pattern is consistent: **returns** themselves have $H$ near $1/2$
(weakly persistent); **absolute returns / squared returns** have $H$ well
above $1/2$, typically in $[0.7, 0.9]$. This is the empirical signature of
the Joseph effect in volatility, the basis of the entire multifractal
literature.

## 4.8 Connection to fractional integration: ARFIMA

The **ARFIMA($p,d,q$)** model (Granger & Joyeux, 1980; Hosking, 1981)
embeds $H$ into a familiar econometric object:

$$
\Phi(L)(1-L)^d X_t = \Theta(L)\varepsilon_t,
\qquad d \in (-1/2, 1/2),\ d = H - 1/2.
$$

The fractional difference operator

$$
(1-L)^d = \sum_{k=0}^\infty \binom{d}{k}(-L)^k,
\qquad \binom{d}{k} = \frac{\Gamma(d+1)}{\Gamma(k+1)\Gamma(d-k+1)},
$$

yields hyperbolic autocorrelations and a pole in the spectral density at
the origin. ARFIMA is essentially fractional Gaussian noise with short-
memory ARMA contamination added.

## 4.9 Anti-persistence and mean reversion

$H < 1/2$ is often observed in:

- residuals of cointegrated pairs (stat-arb spreads);
- market-making order-flow imbalance;
- calendar-anomaly-aware intraday series.

Anti-persistence is the mathematical handle on **mean reversion**:
strategies that sell strength and buy weakness extract positive expected
reward iff the series' increment autocorrelation is negative, equivalently
$H < 1/2$. See essay 09.

## 4.10 A recipe

For any speculative series, compute in order:

1. `hurst_rs` (classical) — calibration against textbook Gaussian;
2. `lo_modified_rs` — decide whether long memory is real;
3. `dfa` with $\nu=1$ and $\nu=2$ — de-trended verification;
4. `gph_estimator` — spectral cross-check;
5. Apply (1)–(4) also to $|r_t|$ and $r_t^2$ to detect Joseph-in-volatility;
6. Only if signals disagree, escalate to MFDFA (essay 05).

The full pipeline is implemented in `mmg.fractal_analysis` and exposed in
`examples/demo.py`.

## References

Hurst (1951); Feller (1951); Mandelbrot (1972, 1977);
Mandelbrot & Van Ness (1968); Granger & Joyeux (1980); Hosking (1981);
Geweke & Porter-Hudak (1983); Lo (1991); Peng et al. (1994);
Kantelhardt et al. (2002); Di Matteo et al. (2005).
