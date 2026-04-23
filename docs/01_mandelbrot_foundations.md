# 01 — Foundations: Fractal Geometry and the Mandelbrot Program

> *"Clouds are not spheres, mountains are not cones, coastlines are not circles,
> bark is not smooth, nor does lightning travel in a straight line."* — B. Mandelbrot, *The Fractal Geometry of Nature* (1982).

## 1.1 The epistemic break

Classical mathematical finance, crystallised in the Black–Scholes–Merton
framework, inherits from Bachelier (1900) and Samuelson (1965) the assumption
that logarithmic prices follow an Itô diffusion

$$
dX_t = \mu\,dt + \sigma\, dW_t, \qquad W_t \sim \mathcal{N}(0,t),
$$

so that price paths are *continuous*, *locally Lipschitz in probability*, and
have *finite variance increments*. Mandelbrot's research program (1962–2004)
can be read as a single, forty-year-long refutation of these three clauses.
The refutation is not ideological: it is empirical. On any speculative series
long enough to matter — cotton 1816–1958, the Dow 1888–1962, S&P 500 tick
data 1984–2023 — one finds

1. **leptokurtic returns** with power-law tails, $\Pr[|r|>x] \sim L(x)\,x^{-\alpha}$, $\alpha<2$;
2. **persistent autocorrelation of $|r_t|$ and $r_t^2$** even when $r_t$ itself is uncorrelated;
3. **non-linear scaling of moments**, $\mathbb{E}|X(t+\Delta t)-X(t)|^q \sim (\Delta t)^{\tau(q)+1}$ with $\tau(q)$ strictly concave.

Each of (1)–(3) is already incompatible with geometric Brownian motion. Taken
together, they force the modeller into the world of *fractal* and
*multifractal* processes.

## 1.2 Self-similarity and self-affinity

Let $X : \mathbb{R}_+ \to \mathbb{R}$ be a stochastic process. $X$ is called
**self-similar** with exponent $H$ (or $H$-ss) if for every $c > 0$,

$$
\{X(ct)\}_{t \geq 0} \stackrel{d}{=} \{c^{H} X(t)\}_{t\geq 0}, \qquad H \in (0,1].
$$

If, moreover, the process is indexed by real time but valued in real numbers
(so that the "zoom" affects the two axes asymmetrically), we speak of
**self-affinity**: $X(ct) \stackrel{d}{=} c^H X(t)$ only in law, not geometrically.
Brownian motion is self-affine with $H=1/2$; **fractional Brownian motion**
$B_H$ (Mandelbrot & Van Ness, 1968) generalises this to any $H \in (0,1)$.

The *signature* of self-affinity in a scaling plot is a straight line:

$$
\log \mathbb{E}|X(t+\Delta t) - X(t)|^q = q H \log(\Delta t) + \text{const}.
$$

A *mono-fractal* process exhibits a single $H$ for all $q$. A *multi-fractal*
process does not: the slope depends on $q$, and $\tau(q)/q$ is no longer constant.
Mandelbrot's thesis is that real markets are multifractal.

## 1.3 Hausdorff and box-counting dimension

Given a bounded set $E \subset \mathbb{R}^d$ and $s \geq 0$, the
$s$-**Hausdorff measure** is

$$
\mathcal{H}^s(E) \;=\; \lim_{\delta \downarrow 0}\,\inf\!\left\{
\sum_{i} (\mathrm{diam}\,U_i)^s \,:\, E \subset \bigcup_i U_i,\ \mathrm{diam}\,U_i < \delta
\right\}.
$$

The **Hausdorff dimension** of $E$ is

$$
\dim_H(E) \;=\; \inf\{s : \mathcal{H}^s(E) = 0\} \;=\; \sup\{s : \mathcal{H}^s(E) = +\infty\}.
$$

For the graph of $B_H$ on $[0,1]$,

$$
\dim_H\bigl(\mathrm{graph}\,B_H\bigr) \;=\; 2 - H, \qquad \text{a.s.}
$$

Thus the graph of Brownian motion has Hausdorff dimension $3/2$ — between a
line and a plane — and the graph of an anti-persistent process ($H<1/2$)
sits even higher, closer to area-filling. Empirically, a scatter of daily S&P
log-prices on a log-log plot yields, via box-counting, a dimension close to
$1.4$, i.e. $H \approx 0.6$, compatible with mild persistence.

## 1.4 The Noah and Joseph effects

Mandelbrot (1967) named the two pathologies of real series:

- the **Noah effect** (discontinuity, fat tails) — referring to the flood:
  sudden catastrophic jumps. Mathematically, $\mathrm{Var}(X) = \infty$; the
  price process lives in a stable-Paretian regime with $\alpha < 2$.
- the **Joseph effect** (persistence, long memory) — referring to the seven
  lean and fat years. Mathematically, $\sum_k \rho(k) = \infty$ for the
  autocorrelations of $|r_t|$ (or of $r_t$ itself, in pre-indexed commodities).

These are *independent* pathologies. Brownian motion has neither; fractional
Brownian motion has only Joseph; a Lévy $\alpha$-stable motion has only Noah;
a true multifractal (MMAR, MRW, MSM) has *both*. The Mandelbrot program is
the construction, over four decades, of a tractable family of processes
displaying both.

## 1.5 The three principles of the program

The Mandelbrot approach to prices rests on three methodological axioms:

1. **Scale invariance first.** Statistical laws should hold across many time
   scales; the correct null hypothesis is not "independent Gaussian" but
   "the moments scale as power laws."
2. **Characteristic functions over moments.** When variance is infinite,
   the characteristic function $\varphi(u) = \mathbb{E}\,e^{iuX}$ remains the
   fundamental object. All Gaussian-adjacent tools (autocorrelation, variance,
   Sharpe ratios) become secondary.
3. **Time is endogenous.** Clock time is not the natural parameter of price
   dynamics. Mandelbrot introduces a *trading time* $\theta(t)$ — a
   multifractal, singular, increasing measure — such that

   $$
   X(t) \;=\; B_H\bigl[\theta(t)\bigr].
   $$

   This is the *multifractal time deformation* on which the MMAR (1997) rests.

## 1.6 Why it matters for finance

If prices are multifractal, then:

- Sharpe ratios, Value-at-Risk, and every moment-based risk number are scale-
  dependent, biased at short horizons, and potentially undefined at long ones.
- The implied-volatility smile of options is not a pricing puzzle but a
  necessary consequence of non-Gaussian marginal laws (essay 06).
- Risk-adjusted carry in futures (Samuelson effect + long memory) admits a
  scaling exponent that forecasts volatility at horizon $h$ (essay 07).
- Fundamental ratios (P/E, debt/EBITDA) inherit multifractality via the
  multiplicative cascades in earnings and macro aggregates (essay 08).

The rest of the collection develops these consequences analytically and
computationally. We now turn, in essay 02, to the direct competitor of the
Efficient Market Hypothesis: the *Fractal Market Hypothesis* of Peters (1994),
which embeds Mandelbrot's ideas into a coherent behavioural picture.

## References (see `docs/10_bibliography.md` for full entries)

- Mandelbrot (1963) *JPE*; (1967) *JB*; (1982) *Fractal Geometry of Nature*.
- Mandelbrot & Van Ness (1968) *SIAM Rev*.
- Samuelson (1965) *IMR*; Fama (1965) *JB*.
- Falconer (2003) *Fractal Geometry: Mathematical Foundations*.
