# 06 — Applications to the Options Market

## 6.1 The smile as a refutation of Black–Scholes

Let $C^{\mathrm{BS}}(S, K, T; \sigma)$ be the Black–Scholes European call
value. For each market quote $C^{\text{mkt}}(K, T)$ define the **implied
volatility**

$$
\sigma_{\mathrm{imp}}(K, T) : C^{\mathrm{BS}}(S_0, K, T; \sigma_{\mathrm{imp}}) = C^{\text{mkt}}(K, T).
$$

Under Black–Scholes, $\sigma_{\mathrm{imp}}$ would be constant in $K$ and
$T$. Empirically it is not: post-1987, equity-index options display a
pronounced **smile/skew** — out-of-the-money puts trade at much higher
implied vol than at-the-money calls. The smile is *the* empirical signature
of non-Gaussian return densities.

Mandelbrot's lesson: the smile is a *feature*, not a bug. It is the
Radon–Nikodym signature of a fat-tailed, volatility-clustered, risk-neutral
measure.

## 6.2 Stable-Paretian European options

Under the Mandelbrot–Taylor time-change, risk-neutral log-prices obey

$$
X(T) - X(0) = \mu T + c\,T^{1/\alpha}\,Z, \qquad Z\sim S_{\alpha,\beta}(1,0;0).
$$

For $\alpha < 2$ there is no closed form, but the call price can be
computed from the Carr–Madan (1999) FFT formula using the characteristic
function

$$
\varphi_T(u) = \exp\!\left\{iu\mu T - (cT^{1/\alpha})^\alpha |u|^\alpha\bigl[1 - i\beta\,\mathrm{sgn}(u)\tan(\pi\alpha/2)\bigr]\right\}.
$$

Carr–Madan's damped-call transform:

$$
C(K, T) = \frac{e^{-\eta k}}{\pi}\int_0^\infty e^{-i v k}\,\Psi(v)\,dv,
\qquad
\Psi(v) = \frac{e^{-rT}\varphi_T(v - i(\eta+1))}{\eta^2 + \eta - v^2 + i(2\eta+1)v},
$$

with $k = \log K$, damping $\eta>0$. For $\alpha<2$ and $\beta\ne 0$ this
replicates the empirical smile with *two* parameters $(\alpha,\beta)$
rather than the dozens of a local-vol surface. Implemented in
`mmg.options.stable_option_price`.

### 6.2.1 Calibration

The standard exercise: calibrate $(\alpha,\beta,c)$ to the market surface by
minimising

$$
\boldsymbol\theta^\star = \arg\min_{\boldsymbol\theta}
\sum_{i}w_i\bigl[C^{\text{mkt}}(K_i,T_i) - C^{\text{model}}(K_i,T_i;\boldsymbol\theta)\bigr]^2.
$$

Typical findings for SPX (monthly options): $\alpha\in[1.6, 1.8]$,
$\beta\in[-0.3,-0.1]$, consistent with the pronounced left-skew.

## 6.3 Rough volatility and the MRW link

Gatheral, Jaisson & Rosenbaum (2018) estimate $\hat H \approx 0.1$ for
log-realised-vol. Under the **rBergomi** model

$$
\mathrm{d}S_t = S_t\,\sqrt{v_t}\,dW_t,\qquad
v_t = \xi_0(t)\,\exp\!\bigl(\eta \widehat W_t^H - \tfrac{\eta^2}{2}t^{2H}\bigr),
$$

with $\widehat W^H$ a Volterra fBm of index $H\approx 0.1$. This is a
*log-normal* model of volatility with **very rough** paths. In the small-$H$
limit, the MRW model of essay 05 becomes a natural cousin: both feature
log-normal multifractal volatility, the difference being that rBergomi is
Markovian at the continuous-time level (with a fractional kernel) while
MRW is non-Markovian at a specified integral scale $T$.

**Key ATM-skew result** (Alòs, León, Vives 2007; Fukasawa 2017):

$$
\lim_{T\downarrow 0}\frac{\partial \sigma_{\mathrm{imp}}(k=0, T)}{\partial \log K} \;\sim\; T^{H - 1/2}.
$$

For $H=1/2$ (Black–Scholes), zero skew; for $H\approx 0.1$, ATM skew
explodes as $T\to 0$. This matches the observed short-dated skew
steepening that local-vol cannot reproduce.

## 6.4 MMAR-consistent implied surface

Under MMAR with log-normal cascade parameter $\lambda$, the moment-generating
function of log-returns over horizon $\Delta t$ is

$$
\log\mathbb{E}\bigl[e^{q X(\Delta t)}\bigr] \;=\; \tau_\theta(q/2)\,\log \Delta t + \mathcal{O}(1),
$$

giving the cumulants $\kappa_k(\Delta t) = \mathcal{O}((\Delta t)^{-\zeta_k})$
with $\zeta_k>0$. Cornish–Fisher expansion yields an implied-vol smile whose
curvature decays as $\Delta t^{-\zeta}$ with $\zeta$ determined by $\lambda$.
This gives a parsimonious, term-structure-aware surface parametrisation:

$$
\sigma_{\mathrm{imp}}(k, T) \approx \sigma_0(T) + a(T)\,k + b(T)\,k^2, \qquad
a(T) \sim T^{-\zeta_1},\ b(T) \sim T^{-\zeta_2}.
$$

`mmg.options.mmar_implied_vol_smile` returns $\sigma_{\mathrm{imp}}(K,T)$ by
Monte Carlo on an MMAR simulation.

## 6.5 Risk-neutral densities and tail risk

Breeden & Litzenberger (1978):

$$
q(K, T) = e^{rT}\frac{\partial^2 C(K,T)}{\partial K^2}.
$$

A multifractal / stable-Paretian fit delivers $q(K,T)$ with correct tail
behaviour $q(K) \sim K^{-\alpha-1}$ — crucial for tail-risk hedging at
$5\sigma$ where Gaussian models under-price by factors of $10^2$–$10^4$.

## 6.6 Options-specific strategies derived from fractal principles

### 6.6.1 Volatility-of-volatility trades

MMAR/MRW predict non-trivial scaling of **vol-of-vol**:

$$
\mathrm{Var}\!\bigl[\log \sigma_{t+\Delta t} - \log \sigma_t\bigr] \sim \lambda^2 \log(T/\Delta t).
$$

This logarithmic growth (not linear as in Gaussian models) implies that
**VIX-of-VIX futures** and VVIX should display a log-scale term structure.
A curve steepness measure

$$
\mathrm{steep}_{VVIX}(T_1, T_2) = \frac{\log \mathrm{VVIX}(T_2) - \log\mathrm{VVIX}(T_1)}{\log T_2 - \log T_1}
$$

should hover near $\lambda^2 / 2$ under MRW; deviations are trading signals.

### 6.6.2 Skew arbitrage across horizons

Short-dated skew is steeper than MMAR predicts ⇒ short the put skew
(sell OTM puts, buy ATM) and hedge dynamically. Longer-dated skew is
shallower than MMAR predicts ⇒ vice versa. The **fractal skew curve**
$T \mapsto a(T)$ provides the benchmark against which market quotes are
judged.

### 6.6.3 Tail-risk insurance priced by Mandelbrot

Given fitted $(\alpha,\beta,c)$ on a stable model, the fair premium of a
put struck at $K = S_0 e^{-n\sigma\sqrt T}$ (far out-of-the-money) is

$$
P \approx e^{-rT}\int_{-\infty}^{\log K}(K - S_0 e^x)\,q(x)\,dx.
$$

Under Gaussian $q$ this is exponentially small; under stable $q$ it decays
only as a power. Systematic purchase of far OTM puts when the stable
implied $\alpha$ drops below its historical mode (regime of *tail
intensification*) is the quantitative core of what Taleb calls "barbell"
or "tail-protection" strategies.

### 6.6.4 Dispersion trading with multifractal volatilities

Index options are priced on an aggregate process whose multifractal
spectrum is narrower than the multifractals of individual names (by
central-limit-like aggregation). This aggregation mismatch creates the
**dispersion premium**: selling index vol and buying single-name vol
earns the spread

$$
\Delta = \sqrt{\sum_i w_i^2 \sigma_i^2 + \sum_{i\ne j}w_iw_j\sigma_i\sigma_j\rho_{ij}} - \sigma_{\mathrm{index}},
$$

positive on average and systematically so when cross-correlations are
multifractally persistent, which `mmg.fundamentals.mf_cross_correlation`
can measure.

## 6.7 Hedging with fractal underlyings

Under the Black–Scholes diffusion, delta-hedging is perfect in the limit of
continuous rebalancing. Under fBm with $H \ne 1/2$, Itô calculus fails
(fBm is *not* a semimartingale for $H \ne 1/2$) and no self-financing
delta-hedge exists in the strict sense. Cheridito (2003) showed that
adding an independent Brownian regularisation

$$
S_t = S_0 \exp\bigl(\mu t + \sigma B_H(t) + \varepsilon W(t)\bigr)
$$

restores arbitrage-freeness while preserving most of the fractal
signature. In practice, hedging under rough / fractal vol requires:

- higher rebalance frequency for $H<1/2$ (anti-persistent vol);
- acceptance of *residual gamma risk* that cannot be dynamically hedged;
- a *vega overlay* via VIX futures or variance swaps.

## 6.8 Summary

| Phenomenon | Black–Scholes | Mandelbrot-style |
|---|---|---|
| Smile shape | flat | power-law / log-term-structure |
| Crash pricing | $\Pr \approx 0$ | $\Pr \sim K^{-\alpha}$, realistic |
| Short-dated skew as $T\to 0$ | bounded | $\propto T^{H-1/2}$, explodes |
| Vega exposure | single $\sigma$ | spectrum $\{\sigma(q)\}_q$ |
| Dispersion premium | small | large, multifractal-driven |

Mandelbrot's framework *reinterprets* rather than replaces the option
machinery: Greeks, replication, variance swaps all survive, but the
parameter set is richer and the term-structure scaling becomes a first-class
object.

## References

Mandelbrot & Taylor (1967); Carr & Madan (1999);
Breeden & Litzenberger (1978); Alòs, León & Vives (2007);
Gatheral, Jaisson & Rosenbaum (2018); Fukasawa (2017);
Calvet & Fisher (2008); Cheridito (2003); Taleb (2020, *Statistical Consequences of Fat Tails*).
