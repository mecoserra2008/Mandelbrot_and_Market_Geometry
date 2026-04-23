# 02 — The Fractal Market Hypothesis

> *"The Efficient Market Hypothesis gives you the average; the Fractal Market Hypothesis gives you the turbulence."* — paraphrased from Peters (1994).

## 2.1 The EMH in a single paragraph

Fama's Efficient Market Hypothesis (EMH, 1970) postulates that prices fully
reflect the information set $\mathcal{F}_t$, so that returns form a
*martingale difference sequence*:

$$
\mathbb{E}[r_{t+1}\mid \mathcal{F}_t] = 0, \qquad r_{t+1} = \varepsilon_{t+1},
$$

with $\varepsilon_{t+1}$ iid, typically assumed Gaussian or at least with
finite variance. Three consequences follow: returns are unpredictable in
mean; volatility is constant (or at worst conditionally time-varying around a
constant long run); tails are thin. Empirically, all three fail.

## 2.2 The FMH: axioms

Edgar Peters (1991, 1994), building on Mandelbrot, formulated the **Fractal
Market Hypothesis** (FMH). Its five axioms:

**A1 (Heterogeneous horizons).** The market is composed of investors with
heterogeneous investment horizons $\{T_i\}_{i\in I}$ — from the millisecond
HFT arbitrageur to the multi-decade pension fund. Each horizon class trades
on a different information set $\mathcal{F}_{t}^{(T_i)}$.

**A2 (Local stability via diversity).** Liquidity is maintained so long as
horizons coexist: a long-term buyer absorbs the short-term seller's
inventory. The market is "stable" not because prices are correct but
because investors disagree about *which* time scale is relevant.

**A3 (Information irrelevance across scales).** Fundamental information is
relevant to long-term horizons; technical noise is relevant to short-term
horizons. A single "efficient price" does not exist.

**A4 (Self-similarity of statistical laws).** Return distributions are
approximately self-similar across time scales — the same family of stable /
multifractal laws applies, only the parameters rescale:

$$
\mathrm{Law}(r^{(\Delta t)}) = \Delta t^{H}\, \mathrm{Law}(r^{(1)})\quad \text{(in the mono-fractal limit)}.
$$

**A5 (Crises as horizon collapse).** When every investor suddenly shares the
same horizon — panic in 1987, 2008, 2020 — liquidity dies. In the FMH,
crises are the breakdown of horizon diversity, not a deviation from a
"true" price.

## 2.3 Testable implications: EMH vs FMH

| Implication | EMH prediction | FMH prediction | Empirical verdict |
|---|---|---|---|
| Autocorrelation of $r_t$ | $\rho_r(k) = 0$ | $\rho_r(k)$ small, sign varies by regime | Mostly zero, but long memory visible at $\mathcal{O}(\text{minutes})$ and $\mathcal{O}(\text{years})$ |
| Autocorrelation of $|r_t|$ | $\rho_{\|r\|}(k) = 0$ | $\rho_{\|r\|}(k) \sim k^{2H-2}$ | Fits $H \approx 0.75$ for equity indices (Lo, 1991; Ding, Granger & Engle, 1993) |
| Tail of $r_t$ | Gaussian, $\Pr[\|r\|>x] \sim e^{-x^2/2}$ | $\Pr[\|r\|>x] \sim x^{-\alpha}$ | Power law, $\alpha\in[2.5,4]$ for daily equities (Gopikrishnan et al., 1999) |
| $\tau(q)$ scaling | $\tau(q) = q/2 - 1$ linear | Strictly concave | Concave (Calvet & Fisher, 2002) |
| Crisis frequency | Gaussian, $\approx 10^{-6}$ per year | Endogenous, cascade-driven | Far higher than Gaussian |

Every row is a vote for the FMH.

## 2.4 Heterogeneous Agent Models (HAMs) and the fractal picture

Brock & Hommes (1998), LeBaron (2001, 2006), Lux & Marchesi (1999), and the
Santa Fe stock-market simulations showed that heterogeneous-agent models —
with fundamentalists and chartists switching based on recent performance —
*endogenously generate* stylised facts consistent with the FMH: fat tails,
clustered volatility, and apparent multifractality. Formally, if
$x_t^{(f)}$ is a fundamentalist's fair value and $x_t^{(c)}$ the chartist's
extrapolation, the price

$$
p_{t+1} = \underbrace{\frac{n_t^{(f)}}{n_t^{(f)}+n_t^{(c)}}}_{\text{weight}}
\cdot x_t^{(f)}
+ \underbrace{\frac{n_t^{(c)}}{n_t^{(f)}+n_t^{(c)}}}_{\text{weight}}
\cdot x_t^{(c)} + \eta_t
$$

with switching probability governed by a Gibbs measure on realised profits
produces self-similar intermittency in aggregate returns. The FMH is the
*statistical phenomenology* of such microscopic dynamics.

## 2.5 Weak, semi-strong and strong forms, revisited

Fama's trichotomy (weak / semi-strong / strong) can be recast under the FMH:

- **Weak FMH**: the scaling exponents $\tau(q)$ of past returns do not
  suffice to forecast future *returns in mean*, but may forecast
  *volatility regimes*.
- **Semi-strong FMH**: publicly available information is priced only at the
  horizons for which it is relevant; micro-structure flow is priced at
  seconds, earnings at weeks, demographics at decades.
- **Strong FMH**: no agent can systematically exploit all horizons
  simultaneously — the curse of capacity.

Under this lens, the classical EMH "anomalies" — momentum (Jegadeesh &
Titman, 1993), value (Fama & French, 1993), low-vol — are not anomalies but
horizon-specific rents, collected by agents whose horizon happens to match
the rent's natural scale.

## 2.6 The mathematical core: generalised Hurst and scaling

The FMH's quantitative core is the *generalised Hurst exponent* $H(q)$:

$$
\mathbb{E}|X(t+\Delta t) - X(t)|^q \;\sim\; (\Delta t)^{q\,H(q)}, \qquad \Delta t \to 0^+.
$$

Three regimes:

1. $H(q) = H$ constant $\Rightarrow$ mono-fractal, typically fBm.
2. $H(q)$ strictly decreasing $\Rightarrow$ multifractal (essay 05).
3. $H(2) = 1/2$ and $H(q) \ne 1/2$ for $q\ne 2$ $\Rightarrow$ uncorrelated
   returns with non-trivial higher-order structure — the typical fingerprint
   of liquid equities.

The FMH predicts (2) or (3); the EMH demands $H(q)=1/2$ for all $q$. In the
code package, `mmg.fractal_analysis.mfdfa` estimates $H(q)$, and
`mmg.plotting.plot_hq_spectrum` renders the prediction.

## 2.7 Consequences for portfolio theory

Markowitz mean-variance optimisation assumes $\mathrm{Var}(r) < \infty$. When
tail index $\alpha < 2$, as in Mandelbrot (1963), variance is infinite and
the efficient frontier is *not* the minimum-variance curve but the
**minimum-scale** curve, where "scale" is the stable dispersion parameter
$c$ in

$$
\varphi(u) = \exp\Bigl\{i\mu u - |c u|^\alpha\bigl[1 - i\beta\,\mathrm{sgn}(u)\,\tan(\pi\alpha/2)\bigr]\Bigr\}.
$$

Fama & Roll (1971) and more recently Rachev, Mittnik and collaborators
(2000–2020) have re-derived the CAPM, APT, and optimal portfolios under
stable-Paretian marginals; the correction to Markowitz is non-trivial and
worth a full chapter, which we defer to essay 03.

## 2.8 Summary: what is "fractal" about the FMH?

The FMH is *fractal* in three simultaneous senses:

1. **Geometric**: price paths have non-integer Hausdorff dimension.
2. **Statistical**: return distributions are stable or multifractal.
3. **Behavioural**: investors organise themselves across a
   self-similar hierarchy of horizons.

These three senses cohere mathematically via the multifractal time change
$X(t) = B_H[\theta(t)]$ introduced in essay 01 and fleshed out in essay 05.

## References

Peters (1991, 1994); Mandelbrot & Hudson (2004); Fama (1970); Brock & Hommes (1998);
Lux & Marchesi (1999); Lo (1991); Rachev & Mittnik (2000); Calvet & Fisher (2002, 2008).
