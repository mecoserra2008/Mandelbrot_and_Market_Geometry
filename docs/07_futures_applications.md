# 07 — Applications to the Futures Market

## 7.1 Why futures deserve a separate chapter

Futures markets present three features that make the Mandelbrot machinery
particularly useful:

1. **Term structure.** A continuum of contracts indexed by maturity
   $T_i$ permits *cross-sectional* scaling tests, not only temporal ones.
2. **Storage and convenience yield.** Commodities and bonds carry
   time-varying carry with strong seasonal and scale-dependent structure.
3. **Long memory in roll returns.** Empirical Hurst of commodity spread
   series routinely exceeds $0.7$ (Alvarez-Ramirez et al. 2008; Cheung &
   Lai 1995).

## 7.2 The Samuelson effect, revisited

Samuelson (1965): volatility of a futures contract rises as expiry
approaches. Empirically,

$$
\sigma(T) \approx \sigma_\infty + (\sigma_0 - \sigma_\infty)\,e^{-\kappa T},
$$

an exponential kernel inconsistent with rough volatility. Under a
multifractal subordinator, the correct scaling is a **power law**:

$$
\sigma(T) \sim \sigma_0\,T^{H-1/2}.
$$

For $H < 1/2$ (the rough-vol regime), this reproduces Samuelson with
sharper near-expiry blow-up. For $H>1/2$, one gets an "anti-Samuelson"
effect observed in very long-dated commodity options. Fit $H$ by
log-log regression of ATM implied vol versus $T$; call this the
**term-structure Hurst**.

## 7.3 Cross-sectional scaling: a fractal term structure

Define the log-futures curve $F(t, T) = \log F_t(T)$. Under a Gaussian
affine model (Gibson–Schwartz 1990; Schwartz 1997),

$$
\mathrm{Var}[F(t, T+\Delta T) - F(t, T)] = A + B\,\Delta T + C\,\Delta T^2.
$$

Under a multifractal commodity model (Calvet, Fisher & Thompson 2006),

$$
\mathrm{Var}[F(t, T+\Delta T) - F(t, T)] \sim (\Delta T)^{2H_{\mathrm{ts}}},
\qquad H_{\mathrm{ts}} \in (0,1).
$$

$H_{\mathrm{ts}}$ is a **term-structure Hurst exponent**; fit it by DFA on
the curve slope at each time $t$ and average across time. Estimated values:
WTI $\approx 0.62$, corn $\approx 0.58$, 10-year Treasury $\approx 0.54$.

This leads immediately to a pricing/arbitrage object:
**spread convexity**

$$
\kappa(t, T_1, T_2) = \frac{F(t, T_2) + F(t, T_1) - 2 F\!\left(t, \tfrac{T_1+T_2}{2}\right)}{(T_2-T_1)^{2H_{\mathrm{ts}}}},
$$

which should be mean-stationary under the model. Deviations signal relative-
value opportunities along the curve, independent of level.

## 7.4 Long memory in roll-return series

Commodity total returns are a sum of *spot* and *roll* components. The
roll return

$$
R^{\mathrm{roll}}_t = \log F_{t}(T_1) - \log F_t(T_2), \qquad T_1 < T_2,
$$

measures contango / backwardation. Empirically, $R^{\mathrm{roll}}$ has
*very persistent* autocorrelation: Hurst $\approx 0.85$ on WTI nearby-next
spread, monthly. This persistence is the statistical side of the
**Keynes–Hicks normal-backwardation** story: hedging demand is a long-lived
state variable.

### Strategy: term-structure momentum

Observation: the sign of $R^{\mathrm{roll}}$ at month $t$ predicts the
sign at month $t+k$ for $k=1,\dots,12$ (Erb & Harvey 2006;
Gorton–Hayashi–Rouwenhorst 2013). The information ratio of a long-
backwardation / short-contango portfolio across commodities is
$\approx 0.8$. From the fractal angle, this is merely the Joseph effect in
roll-return space, tradable at monthly frequency.

$$
w_i(t) = \mathrm{sgn}\!\Bigl[R^{\mathrm{roll}}_i(t)\Bigr] \cdot \frac{1}{\hat\sigma_i(t)},\qquad
r_{\mathrm{strat}}(t+1) = \sum_i w_i(t)\,r_i(t+1).
$$

Persistence is quantified by `mmg.futures.roll_return_hurst`.

## 7.5 Multifractal spread analysis

For a calendar spread $S_t = F_t(T_1) - F_t(T_2)$, the mean-reversion
intensity depends on scale. Define

$$
H_S(q) = \mathrm{MFDFA}(S, q),
$$

and watch $H_S(2)$ drop towards or below $1/2$ during *liquidity crises*.
A useful real-time indicator:

$$
\mathrm{RI}(t) = H_S(2;\,t-W:t) - H_S(2;\,t-2W:t-W),
$$

with $W$ the window length (say 500 days). A sharp positive jump warns of
*regime transition* in the mean-reversion structure; a sharp negative jump
warns of *regime break* (the spread has started to trend).

## 7.6 Volatility risk premia in futures options

Apply essay 06 to VIX futures, WTI options, 10-yr Treasury options.
The multifractal implied-surface parametrisation

$$
\sigma_{\mathrm{imp}}(K, T) \approx \sigma_0\,T^{H-1/2}\Phi\!\left(\frac{\log(K/F)}{\sigma_0 T^H}\right),
$$

with $\Phi$ a master function, compresses the surface into two parameters
$(\sigma_0, H)$. Calibrating across SPX, VIX, WTI, gold options shows
remarkably consistent $H \in [0.08, 0.15]$ post-2010 — the rough-vol
regime universally.

## 7.7 Basis-trade risk: carry, convexity, and long memory

A synthetic basis trade (e.g. long physical Treasury versus short futures)
earns carry but is exposed to long-memory dynamics of the basis residual.
Let

$$
b_t = \log P_t^{\text{cash}} - \log(F_t + \text{carry}),
$$

and fit an ARFIMA $(0, d, 0)$ on $b$. Estimated $d$ on 10-yr basis
post-2015 is $\approx 0.25$ ($H=0.75$): strong persistence. The
half-life of deviations under ARFIMA

$$
\tau_{1/2} = \left(\frac{1/2}{C}\right)^{1/(d-1)}
$$

diverges as $d\to 1/2$ — one must size the trade assuming basis shocks
decay very slowly.

## 7.8 Futures-specific strategies derived from fractal principles

1. **Term-structure momentum** — exploit Joseph in roll returns (§7.4).
2. **Curve relative value** — exploit convexity rescaled by $H_{\mathrm{ts}}$ (§7.3).
3. **Vol-term arbitrage** — use rough-vol $T^{H-1/2}$ scaling vs market smile (§7.6).
4. **Anti-persistent intraday mean-reversion in the front contract** —
   for $H<1/2$ on 5-min data, sell strength / buy weakness on fixed
   fractional bands; works on E-mini S&P and WTI, breaks on gold
   (which flips to $H\approx 0.55$ intraday).
5. **Cross-asset multifractal cointegration** — when
   $H_{xy}(q) \ne (H_x(q)+H_y(q))/2$ for broad $q$ range, pairs trade
   with horizon-adjusted weights.

All five are implemented as research prototypes in `mmg.strategies`.

## 7.9 Bottom line for futures

Futures markets have a *two-dimensional* fractal structure: temporal
(returns over time) and cross-sectional (curves across maturities). The
Mandelbrot framework is the natural language to describe the two jointly
via a single exponent or a spectrum.

## References

Samuelson (1965); Gibson & Schwartz (1990); Schwartz (1997);
Erb & Harvey (2006); Gorton, Hayashi & Rouwenhorst (2013);
Calvet, Fisher & Thompson (2006); Alvarez-Ramirez, Alvarez, Rodriguez (2008);
Cheung & Lai (1995); Gatheral, Jaisson & Rosenbaum (2018).
