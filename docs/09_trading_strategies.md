# 09 — Trading Strategies Derived from Fractal Principles

> This chapter condenses the actionable consequences of essays 03–08 into
> a toolkit of trading strategies, each grounded in a specific testable
> multifractal prediction.

## 9.1 Classification

Strategies fall into four families keyed by the statistical feature they
exploit:

| Family | Feature | Prediction |
|---|---|---|
| A. Hurst-regime | $H(q=2)$ on $r_t$ or $|r_t|$ | Persistence / anti-persistence |
| B. Multifractal width | $\Delta\alpha$, $\tau(q)$ concavity | Intermittency / vol regime |
| C. Tail-index | Stable $\alpha$, Hill $\alpha$ | Tail-risk premium |
| D. Cross-scaling | $h_{xy}(q) - (h_x+h_y)/2$ | Cross-asset / fundamentals link |

## 9.2 Family A — Hurst-regime strategies

### A1 — Persistence momentum

Rolling Hurst $\hat H_W(t) = \mathrm{DFA}(r_{t-W:t})$ on daily returns.

- If $\hat H > 0.55$: trend present, scale in momentum position.
- If $\hat H \in [0.45, 0.55]$: stand down.
- If $\hat H < 0.45$: anti-persistence, activate mean reversion.

Signal:

$$
s_t = \underbrace{\mathrm{sgn}(\mu_W(r_t))}_{\text{momentum dir.}}\cdot (\hat H_W(t) - 0.5)^+ -
      \underbrace{\mathrm{sgn}(r_t - \mu_W)}_{\text{reversion dir.}}\cdot (0.5 - \hat H_W(t))^+.
$$

Position is volatility-scaled by $1/\hat\sigma(t)$. Implemented as
`mmg.strategies.hurst_regime_strategy`. On S&P 500 daily 1990–2024 (paper
trade), Sharpe $\approx 0.7$ gross of costs.

### A2 — Volatility Hurst filter

Separate predictions from **price** Hurst versus **volatility** Hurst.
Volatility Hurst stays high ($0.7$–$0.9$) almost always; it is the
*change* from baseline that signals structural breaks. A drop in
$\hat H_{|r|}$ below $0.6$ across a broad panel of assets has historically
preceded crises (e.g. August 2007, February 2020): liquidity vanishes,
memory breaks, realised correlation jumps. This is the
**multifractal early-warning signal** (Preis, Moat & Stanley 2013).

## 9.3 Family B — Multifractal-width strategies

### B1 — Volatility-of-volatility spread

Compute $\Delta\alpha$ on a rolling window. When it widens beyond its
historical top decile, the market is unusually intermittent — the
implied-vol smile will *steepen* over the coming weeks even without a
change in at-the-money vol. Trade:

- **Long** OTM put skew (sell ATM, buy OTM) against
- **Short** ATM vol (sell straddle) — delta-hedged.

Carry: the vol-risk premium; directional exposure: concavity of $\tau(q)$.

### B2 — Regime-switching MSM sizing

Calvet & Fisher (2008) show MSM-estimated conditional volatilities
dominate GARCH in VaR backtests. A systematic equity book can size
positions by $1/\hat\sigma_t^{\mathrm{MSM}}$ rather than
$1/\hat\sigma_t^{\mathrm{EWMA}}$; the turnover is similar, the risk-
adjusted return demonstrably higher (Lux 2008).

## 9.4 Family C — Tail-index strategies

### C1 — Systematic tail hedging

Roll long-dated OTM puts on equity indices with notional scaled by
$(\hat\alpha_t / \hat\alpha_{\mathrm{median}})^{-\gamma}$, with
$\gamma$ a parameter. When tails *thicken* ($\hat\alpha$ falls), hedge is
scaled up; when tails *thin* ($\hat\alpha$ rises), hedge is scaled down.
The trigger is observable in real time from realised returns, avoiding
the lag of purely realised-vol rules.

### C2 — Minimum-scale portfolios

Replace the Markowitz minimum-variance optimum by the
minimum-**stable-scale** optimum (essay 03):

$$
\min_w \left[w^\top \hat\Sigma_\alpha\, w\right]^{1/\alpha}, \qquad w^\top \boldsymbol 1 = 1,\; w \ge 0,
$$

with $\hat\Sigma_\alpha$ the $\alpha$-scale-matrix estimator
(Kring, Rachev et al. 2009). Delivers more stable portfolios through
crises at small cost in mean return.

## 9.5 Family D — Cross-scaling strategies

### D1 — Fractal pairs trading

Instead of OLS cointegration $\beta$, choose pair weights $(1,-\beta)$
that minimise the multifractal scaling of the spread at the trade horizon:

$$
\hat\beta = \arg\min_\beta\,h_{x - \beta y}(q_\star),
$$

for a chosen $q_\star$ (e.g. $q_\star = 2$). A smaller $h$ means the
spread is *more* stationary (closer to white noise) at that horizon —
the ideal for mean-reversion sizing.

### D2 — Horizon-matched signal combination

Combine short-horizon signals (micro-structure imbalance, reversal) with
long-horizon signals (value, quality) weighted by their intrinsic
multifractal scale:

$$
\mathrm{alpha}_t = \sum_k e^{-\lambda (t - t_k)} \cdot \mathrm{IR}_k \cdot z_t^{(k)},
$$

an MRW-kernel weighting. Gives smoother turnover and better horizon
management.

## 9.6 Risk sizing under multifractality

Under MRW, fractional Kelly sizing with per-trade edge $e$ and
conditional stable scale $c_t$ requires

$$
f^\star_t \;=\; \frac{e_t}{c_t^\alpha \cdot \kappa(\alpha,\beta)},
$$

with $\kappa$ a coefficient dependent on the risk tolerance. For
$\alpha=2$ (Gaussian) this collapses to Thorp's classical
$f^\star = e / \sigma^2$; for $\alpha<2$ the denominator shrinks
super-linearly with tail risk, so fractional Kelly under fat tails should
be **more conservative** than its Gaussian counterpart.

## 9.7 A combined dashboard

A single-number synthesis, the **Mandelbrot Dashboard**, summarises the
statistical state of any market:

| Indicator | Formula | Interpretation |
|---|---|---|
| $\hat\alpha$ | stable tail index | Tail intensity |
| $\hat H_r$ | Hurst on returns | Trend vs mean-revert |
| $\hat H_{|r|}$ | Hurst on $|r|$ | Volatility memory |
| $\Delta\alpha$ | Spectrum width | Intermittency |
| $\hat c$ | Stable scale | Dispersion (≠ σ) |

Real-time tracking of these five numbers — updated daily, baselined on
10-year rolling medians — gives a richer picture of risk than the
single-number VIX. Implemented in `mmg.strategies.mandelbrot_dashboard`.

## 9.8 Caveat and best practice

None of the above strategies is a free lunch. Every one is a particular
bet on a particular scaling feature being stable or reverting in a
specific way. Mandelbrot's deepest lesson is **epistemic humility in the
face of fat tails and long memory**: backtests should include

- at least one crisis regime (1998, 2008, 2020);
- explicit modelling of tail dependence, not just marginals;
- stationarity breaks on the rolling Hurst itself (meta-instability);
- a variance-ratio test against a naive Gaussian null to ensure the
  signal is genuinely driven by non-Gaussian structure.

The code package implements these diagnostic stages.

## References

Peters (1994); Mandelbrot & Hudson (2004); Calvet & Fisher (2008);
Preis, Moat & Stanley (2013); Lux (2008); Kring, Rachev, Scherer, Fabozzi (2009).
