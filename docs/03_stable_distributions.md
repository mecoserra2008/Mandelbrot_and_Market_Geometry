# 03 — Stable Distributions and the Noah Effect

## 3.1 Motivation

Mandelbrot's 1963 paper *The Variation of Certain Speculative Prices*
(Journal of Business) introduced into economics the family of
$\alpha$-**stable distributions**, previously studied by Paul Lévy (1925) and
Gnedenko–Kolmogorov (1954). The claim: cotton prices 1816–1958 have tails
thicker than Gaussian in a very specific way — they fit a stable law with
$\alpha \approx 1.7$. Since then, the same finding has been replicated on
thousands of series.

## 3.2 Definition

A random variable $X$ is $\alpha$-**stable** if, for independent copies
$X_1, X_2, \dots, X_n \stackrel{\text{iid}}{\sim} X$, there exist
$a_n > 0$ and $b_n \in \mathbb{R}$ such that

$$
X_1 + X_2 + \dots + X_n \;\stackrel{d}{=}\; a_n X + b_n.
$$

Lévy's theorem: the only non-degenerate solutions have $a_n = n^{1/\alpha}$
with $\alpha \in (0, 2]$. For $\alpha = 2$ the law is Gaussian; for
$\alpha < 2$ it has power-law tails $\Pr[|X|>x] \sim C\,x^{-\alpha}$ and
infinite variance.

### Characteristic function (Nolan's parameterisation $S(\alpha, \beta, c, \mu; 0)$)

$$
\varphi_X(u) = \exp\!\left\{
iu\mu - |cu|^\alpha\left[1 + i\beta\,\mathrm{sgn}(u)\,\omega_\alpha(|cu|)\right]
\right\},
$$

where

$$
\omega_\alpha(t) =
\begin{cases}
\tan(\pi\alpha/2) & \alpha \ne 1, \\
-\tfrac{2}{\pi}\log t & \alpha = 1.
\end{cases}
$$

Parameters:

- $\alpha \in (0, 2]$ — *index of stability* (tail thickness).
- $\beta \in [-1, 1]$ — *skewness*.
- $c > 0$ — *scale* (analogue of $\sigma$ but not variance).
- $\mu \in \mathbb{R}$ — *location*.

Closed-form PDFs exist only for $\alpha \in \{1/2, 1, 2\}$ (Lévy, Cauchy,
Gaussian). For general $\alpha$, the PDF is computed by numerical inversion
of $\varphi_X$ or by the Zolotarev integral representation — both implemented
in `mmg.stable`.

## 3.3 Generalised Central Limit Theorem

**Theorem (Gnedenko–Kolmogorov, 1954).** Let $Y_1, Y_2, \dots$ be iid with
$\Pr[|Y|>y] \sim y^{-\alpha} L(y)$ for some slowly varying $L$ and
$\alpha \in (0,2)$. Then there exist $a_n, b_n$ such that

$$
a_n^{-1}\!\left(\sum_{i=1}^n Y_i - b_n\right) \;\xrightarrow{d}\; S_\alpha,
$$

a stable law. For $\alpha = 2$ one recovers the classical CLT with Gaussian
limit; for $\alpha < 2$ the limit is non-Gaussian stable. Thus, **stable
laws are the unique attractors of iid sums under power-law tails.** This is
why Mandelbrot insisted they are the "natural" null hypothesis for returns.

## 3.4 Tail behaviour and moments

For $0<\alpha<2$:

$$
\Pr[X > x] \sim \frac{1+\beta}{2}\,C_\alpha\,x^{-\alpha}, \qquad
C_\alpha = \frac{1-\alpha}{\Gamma(2-\alpha)\cos(\pi\alpha/2)}.
$$

Moments: $\mathbb{E}|X|^p < \infty$ iff $p < \alpha$ (and $p<1$ if
$\alpha\le 1$). Hence:

- $\alpha<1$: even the mean is infinite.
- $1\le\alpha<2$: mean exists, variance does not.
- $\alpha = 2$: Gaussian; all moments finite.

Typical empirical values of $\alpha$ for daily returns are in $[1.5, 1.9]$;
for high-frequency intraday returns, $\alpha$ often falls to $\approx 1.3$.

## 3.5 Estimation

### 3.5.1 McCulloch (1986) quantile method

Fast, robust, no iteration. Uses five empirical quantiles
$\hat{x}_{0.05}, \hat{x}_{0.25}, \hat{x}_{0.50}, \hat{x}_{0.75}, \hat{x}_{0.95}$
to form

$$
\nu_\alpha = \frac{\hat{x}_{0.95}-\hat{x}_{0.05}}{\hat{x}_{0.75}-\hat{x}_{0.25}},
\qquad
\nu_\beta = \frac{\hat{x}_{0.95} + \hat{x}_{0.05} - 2\hat{x}_{0.50}}{\hat{x}_{0.95}-\hat{x}_{0.05}},
$$

and inverts lookup tables for $(\alpha, \beta)$. This is implemented in
`mmg.stable.mcculloch_fit`.

### 3.5.2 Hill estimator

For the upper tail index $\alpha_+$,

$$
\hat{\alpha}_+^{-1} = \frac{1}{k}\sum_{i=1}^{k}\log\frac{X_{(n-i+1)}}{X_{(n-k)}},
$$

where $X_{(1)}\le\dots\le X_{(n)}$ is the order statistic. Bias-variance
trade-off in the choice of $k$; the Hill plot $k\mapsto \hat{\alpha}(k)$
should be approximately flat in the *tail region*.

### 3.5.3 Empirical characteristic function (ECF)

Minimise $\int|\hat{\varphi}_n(u) - \varphi_\theta(u)|^2\,w(u)\,du$ over
$\theta = (\alpha,\beta,c,\mu)$. Asymptotically efficient; can be
expensive. Useful for options-market implied densities.

## 3.6 Simulation: the Chambers–Mallows–Stuck (CMS) method

Let $U \sim \mathrm{Uniform}(-\pi/2, \pi/2)$, $W \sim \mathrm{Exp}(1)$,
independent.

**Case $\alpha \ne 1$:**

$$
X = c \cdot S_{\alpha,\beta}\cdot \frac{\sin\left(\alpha(U + B_{\alpha,\beta})\right)}{(\cos U)^{1/\alpha}}
\left[\frac{\cos(U - \alpha(U+B_{\alpha,\beta}))}{W}\right]^{(1-\alpha)/\alpha} + \mu,
$$

with $B_{\alpha,\beta} = \frac{1}{\alpha}\arctan\!\left(\beta\tan(\pi\alpha/2)\right)$
and $S_{\alpha,\beta} = \left[1+\beta^2\tan^2(\pi\alpha/2)\right]^{1/(2\alpha)}$.

**Case $\alpha = 1$:** a separate formula; see `mmg.stable.rvs`.

This is the canonical simulator; no rejection, $O(1)$ per sample.

## 3.7 Stable laws as a pricing kernel: the Mandelbrot–Taylor model

Mandelbrot & Taylor (1967) proposed that *physical time* should be replaced
by a *stable subordinator*: let $T(t)$ be a $\tfrac{\alpha}{2}$-stable,
non-negative, non-decreasing process (a "random clock"), and let
$W$ be standard Brownian motion. Then

$$
X(t) = W\bigl[T(t)\bigr]
$$

has $\alpha$-stable marginals. This is the earliest form of the
**subordination** idea that later matured into the MMAR (essay 05), variance
gamma (Madan, Carr, Chang 1998), and time-changed Lévy models.

## 3.8 Stable portfolio theory (sketch)

Under iid $\alpha$-stable returns, a linear combination
$\sum w_i X_i$ with jointly stable vector $\boldsymbol{X}$ is itself
stable with scale

$$
c_w = \left(\int_{S^{d-1}} |w^\top s|^\alpha\,\Gamma(ds)\right)^{1/\alpha},
$$

where $\Gamma$ is the **spectral measure** on the unit sphere. The
**minimum-scale portfolio** replaces the mean-variance optimum and admits a
dual cone structure (Belkacem, Lévy Véhel, Walter, 1996). In the code
package, `mmg.strategies.min_scale_portfolio` implements this optimisation
via projected gradient on the simplex.

## 3.9 Caveats

- Power-law tails are *often* compatible with many alternatives: Student-$t$,
  tempered stable, generalised hyperbolic. Do not conclude stability from
  tails alone. The critical test is **summation stability**: is the law of
  $r_1 + r_2 + \dots + r_n$ the same family, rescaled? Mandelbrot's
  signature test is to plot the CDF of $n$-day returns against that of
  $1$-day returns, rescaled by $n^{1/\alpha}$.
- Tail indices estimated at different scales should agree under true
  stability. Empirically they do not quite: tails tend to be *thinner* at
  weekly than at daily scales — the **aggregational Gaussianisation** of
  returns, which motivates the multifractal rather than the strict stable
  model (essay 05).

## 3.10 Bottom line

Stable-Paretian laws solve the Noah problem — fat, scale-invariant tails —
but not the Joseph problem — long memory of volatility. They are necessary
but not sufficient. The multifractal models of essay 05 contain them as a
particular limit.

## References

Lévy (1925); Gnedenko & Kolmogorov (1954); Mandelbrot (1963, 1967);
Mandelbrot & Taylor (1967); Fama & Roll (1971); McCulloch (1986);
Nolan (2020, *Univariate Stable Distributions*); Rachev & Mittnik (2000).
