# 08 — Multifractals and Fundamental Analysis

## 8.1 The usual objection

A common response to the Mandelbrot program is: *fine, prices are fractal
in a statistical sense, but fundamentals are not — earnings, GDP, interest
rates, debt ratios follow tractable short-memory AR(1)-style dynamics.*
This is empirically false.

## 8.2 Long memory and multifractality in macro series

Diebold & Rudebusch (1989) showed that US real GNP has
$d \approx 0.3$ (fractional integration). Subsequent work found long
memory in:

| Series | $\hat d$ | Source |
|---|---|---|
| US real GNP, quarterly | 0.30 | Diebold–Rudebusch (1989) |
| US CPI inflation | 0.45 | Hassler–Wolters (1995) |
| US Fed funds rate | 0.42 | Tsay (2000) |
| UK dividend–price ratio | 0.49 | Caporale–Gil-Alana (2004) |
| Real GDP multifractal spectrum | $\Delta\alpha\approx 0.35$ | Drozdz et al. (2009) |

Nearly every key macro aggregate is long-memory. The consequence for
fundamental analysis is non-trivial: standard VAR-based forecasts assume
$d = 0$, and their confidence intervals are wrong at all non-trivial
horizons.

## 8.3 Multifractal firm fundamentals

Earnings, revenue and cash-flow series for individual firms show, after
removal of deterministic trend and seasonality:

- leptokurtic shock distributions with $\alpha \approx 1.8$;
- long memory in absolute shocks, $H \approx 0.65$;
- a mild but measurable multifractal spectrum.

This is consistent with the view of the firm as a *cascade of opportunity
shocks*: capital allocation decisions compound multiplicatively across
projects, and the multiplicative central limit theorem yields log-normal
aggregates with multifractal volatility.

## 8.4 Multifractal cross-correlation of price and fundamentals

The question "does fundamental information drive prices?" admits a richer
answer in the multifractal framework. Define the **multifractal
cross-correlation** (Podobnik & Stanley 2008; Zhou 2008):

$$
F_{xy}^q(s) = \left[\frac{1}{N_s}\sum_{\mathrm{windows}}\left|\mathrm{cov}_w(x,y) \right|^{q/2}\right]^{1/q} \sim s^{h_{xy}(q)}.
$$

If $x$ (price) and $y$ (fundamentals) are independent multifractals,

$$
h_{xy}(q) = \tfrac12\bigl(h_x(q) + h_y(q)\bigr).
$$

A statistically significant departure signals genuine multifractal
cross-linkage across scales. Matia, Pal, Salunkay & Stanley (2005);
Podobnik et al. (2009). Implemented as `mmg.fundamentals.mf_cross_correlation`.

## 8.5 Valuation ratios as scaling signals

Let $v_t = \log(P_t/E_t)$ be a log-valuation ratio (e.g. Shiller's
CAPE / P10E). Under the present-value identity (Campbell & Shiller 1988),

$$
v_t \approx \mathrm{const} + \sum_{k=0}^\infty \rho^k\bigl(\mathbb{E}_t \Delta d_{t+k+1} - \mathbb{E}_t r_{t+k+1}\bigr).
$$

If the conditional expectations $\mathbb{E}_t \Delta d$ and
$\mathbb{E}_t r$ inherit long memory from their drivers, then $v_t$
itself is long-memory with an $H$ approximately equal to the
*maximum* of the driver $H$'s. Estimated $H$ on US CAPE 1881–2023 is
$\approx 0.85$. This explains why mean reversion of CAPE, while statistically
present, has a *half-life of about 25 years* — a timescale largely
irrelevant for portfolio rebalancing.

The useful corollary: **low-frequency valuation signals should be treated
as covariates with a fractional-integration filter**, not as stationary
AR(1) reversions.

## 8.6 Fundamental trading strategies under a fractal lens

### 8.6.1 Scale-matched value

Rather than a single cutoff "buy when CAPE < 15," use the *Hurst-filtered*
signal:

$$
z_t = \frac{(1 - L)^d v_t}{\hat\sigma_{(1-L)^d v}},
$$

with $d = H - 1/2$ estimated on the rolling window. $z_t$ is approximately
stationary and has usable autocorrelation structure. Portfolio
$w_t = -\mathrm{sgn}(z_t)\cdot f(|z_t|)$ trades against the filtered
deviation.

### 8.6.2 Earnings-momentum in multifractal time

Post-earnings announcement drift (Bernard & Thomas 1989) has a natural
multifractal-time interpretation: in *trading-time* rather than calendar
time, the drift is constant; in calendar time, it decays irregularly
because information flow is bursty. Using a volume-based trading clock
$\theta_V(t) = \int_0^t V(s)\,ds$ re-aligns the drift and produces more
stable regression coefficients.

### 8.6.3 Quality stacking across horizons

Quality signals (gross profitability, accruals, leverage) operate at
different natural horizons. Under the FMH (essay 02), a portfolio that
weights signals by the matching horizon's information ratio can extract
horizon-matched rents:

$$
w_i = \sum_{k=1}^K \eta_k\,\mathrm{IR}_k(\mathrm{sig}_i)\cdot z_i^{(k)},
$$

with $\eta_k$ decaying geometrically across scales $k$ (short horizons
down-weighted due to transaction costs, long horizons down-weighted due
to drift in fundamentals). This is the cross-sectional counterpart of
MRW's logarithmic kernel.

## 8.7 Business-cycle scaling and macro overlays

Drozdz et al. (2009) and more recently Huang–Lin–Zhuang (2020) show that
US business cycles have multifractal spectra whose width varies with the
Fed regime. Wider spectra correspond to *volatile expansions* with larger
tails in recession length. This is actionable in macro trading:
scale-invariance of recession hazard means that a recession of age
$\tau$ has a residual-life expectation scaling as $\tau^{h}$ rather than
as a constant hazard — relevant for long-dated credit-cycle positioning.

## 8.8 Fundamentals, multifractal noise, and signal-to-noise

A practical consequence: if both the numerator (fundamentals) and the
denominator (market price) are long-memory, then the ratio $v_t$ has
long memory — but the *signal component* (true mispricing) and the
*noise component* (common shocks) scale differently. Decomposition via
**multifractal wavelet leader denoising** (Wendt, Roux, Abry 2010) isolates
the mispricing at the investor's target horizon.

## 8.9 Concluding summary

Fundamental analysis in a fractal framework retains its classical core:
estimate intrinsic value, bet against mispricing, wait. What changes:

- *Horizons are explicit.* Each signal carries a natural scale.
- *Mean reversion is fractional.* Half-lives are distributions, not points.
- *Risk is measured by dispersion, not variance.* Stable or multifractal
  risk metrics replace volatility where tails matter.
- *Cross-correlation is multifractal.* The signal–price link has a
  spectrum rather than a single coefficient.

## References

Diebold & Rudebusch (1989); Hassler & Wolters (1995); Tsay (2000);
Caporale & Gil-Alana (2004); Drozdz et al. (2009);
Podobnik & Stanley (2008); Zhou (2008); Bernard & Thomas (1989);
Campbell & Shiller (1988); Shiller (2000).
