# 05 — Multifractal Models: MMAR, MRW, MSM, MFDFA

## 5.1 What is multifractality?

A process $X(t)$ is **multifractal** on $[0,T]$ if there exists a function
$\tau: \mathbb{R} \to \mathbb{R}$, called the **scaling function**, such
that for $q$ in some non-empty interval,

$$
\mathbb{E}\,|X(t+\Delta t) - X(t)|^q \;=\; c(q)\,(\Delta t)^{\tau(q) + 1},
\qquad 0 \le t, t+\Delta t \le T.
$$

If $\tau(q)$ is **linear** in $q$, the process is *mono-fractal*
(Brownian motion, fBm). If $\tau$ is *strictly concave*, the process is
genuinely multifractal. The **generalised Hurst exponent** is

$$
H(q) = \frac{\tau(q) + 1}{q}.
$$

By concavity, $H(q)$ is non-increasing; a linear $\tau$ gives constant $H$.

## 5.2 The Legendre spectrum $f(\alpha)$

Define the **local Hölder exponent** at $t$:

$$
\alpha(t) = \lim_{\Delta t\downarrow 0}\frac{\log|X(t+\Delta t)-X(t)|}{\log \Delta t}.
$$

The **multifractal spectrum** is the Hausdorff dimension of the level sets:

$$
f(\alpha) = \dim_H\{t : \alpha(t) = \alpha\}.
$$

The Legendre (thermodynamic) relation:

$$
f(\alpha) = \inf_q\bigl[\alpha q - \tau(q)\bigr], \qquad
\tau(q) = \inf_\alpha\bigl[\alpha q - f(\alpha)\bigr].
$$

A multifractal has a *bump-shaped* $f(\alpha)$ over a non-trivial interval
$[\alpha_{\min}, \alpha_{\max}]$; a monofractal has $f$ degenerate to a
single point. The code exposes both:
`mfdfa` returns $\tau(q)$ and $H(q)$; `legendre_spectrum` returns $f(\alpha)$
by Legendre transform.

## 5.3 Multiplicative cascades: the combinatorial core

Mandelbrot (1974) showed that the generic construction of a multifractal
measure is a **multiplicative cascade**. On the dyadic tree, at generation
$n$, partition $[0,1]$ into $2^n$ intervals $I_{i,n}$ and assign mass

$$
\mu(I_{i,n}) = M_{i_1} M_{i_1 i_2} \cdots M_{i_1\cdots i_n},
$$

with $\{M_\cdot\}$ iid positive multipliers normalised so that
$\mathbb{E}[M_0 + M_1] = 1$ (mass conservation). Then as $n\to\infty$,

$$
\tau(q) = -1 - \log_2 \mathbb{E}[M_0^q + M_1^q] = q - 1 - \log_2 \mathbb{E}[M^q],
$$

(for the canonical symmetric cascade), and $f(\alpha)$ is the Legendre
transform. Choices of multiplier:

- **Binomial cascade**: $M \in \{m_0, m_1\}$ with $m_0+m_1=1$ — pedagogical.
- **Log-normal cascade**: $\log M \sim \mathcal{N}(-\lambda^2\log 2, \lambda^2\log 2)$
  — Kolmogorov's 1962 model of turbulence.
- **Log-Poisson**: She–Lévêque (1994), used in turbulence.

## 5.4 The MMAR — Multifractal Model of Asset Returns

**Construction (Mandelbrot, Fisher & Calvet, 1997).**
Let $B_H$ be fBm with index $H\in(0,1)$ (typically $H=1/2$ for MMAR's
standard form: uncorrelated returns). Let $\theta(t)$ be the cumulative
distribution function of a multifractal cascade measure on $[0,T]$.
Define

$$
X(t) \;=\; B_H\bigl[\theta(t)\bigr], \qquad t\in[0,T].
$$

Then $X$ has the scaling function

$$
\tau_X(q) = \tau_\theta(qH),
$$

which is strictly concave whenever $\theta$ is. Returns are uncorrelated
(for $H=1/2$), but $|r_t|^q$ exhibits rich multifractal scaling. The MMAR
was the first rigorous model unifying the Noah and Joseph effects.

Empirically, Calvet & Fisher (2002) show that MMAR fits log-normal
cascade parameters $(H, \lambda)$ close to $(0.5, 0.44)$ on daily equity
indices, reproducing the $f(\alpha)$ spectrum of data.

## 5.5 The MRW — Multifractal Random Walk

Bacry, Delour & Muzy (2001) replaced the combinatorial cascade by a
**continuous Gaussian field** correlated over a logarithmic kernel:

$$
r_t = \varepsilon_t\, e^{\omega_t},
\qquad \varepsilon_t \stackrel{\text{iid}}{\sim}\mathcal{N}(0,\sigma^2),
$$

with $\omega_t$ a Gaussian process independent of $\varepsilon$ and
autocorrelation

$$
\mathrm{Cov}(\omega_t,\omega_s) = \lambda^2 \log\!\frac{T}{|t-s| + 1},
\qquad |t-s|\le T,
$$

truncated at the **integral scale** $T$ (a correlation horizon, typically
one year for daily returns). This gives:

- Gaussian conditional on $\omega$ (convenient for option pricing);
- closed-form cumulants: $\log$-normal volatility, exact multifractal
  scaling for $q \le q^*(\lambda) = 1 + \lambda^{-2}$;
- two free parameters $(\lambda, T)$ plus $\sigma$.

MRW is the continuous-time workhorse and the natural pricing model. In
code: `mmg.mrw.simulate_mrw`.

## 5.6 The MSM — Markov-Switching Multifractal

Calvet & Fisher (2001, 2004, 2008) proposed a **Markov-chain approximation**
to the cascade, designed for maximum-likelihood inference. Volatility is a
product of $\bar k$ latent components:

$$
\sigma_t = \bar\sigma\,\prod_{k=1}^{\bar k} M_{k,t}^{1/2},
$$

each $M_{k,t}$ jumping to a new draw from a fixed distribution with
intensity $\gamma_k = 1 - (1-\gamma_1)^{b^{k-1}}$, $b>1$. The hidden state
is the vector $\boldsymbol{M}_t = (M_{1,t},\dots,M_{\bar k,t})$, a finite
Markov chain on $2^{\bar k}$ points (for a binomial $M$). The likelihood

$$
\mathcal{L}(\boldsymbol\theta) = \prod_t \boldsymbol{\pi}_t^\top \Pi \operatorname{diag}(\phi_t)\boldsymbol{1},
$$

with forward filter, is tractable for $\bar k \le 10$ or so. MSM has beaten
GARCH and FIGARCH in out-of-sample VaR prediction (Calvet & Fisher 2004,
2008). In code: `mmg.msm.simulate_msm` and (a small) `mmg.msm.fit_mle`.

## 5.7 MFDFA: estimating the multifractal spectrum from data

Kantelhardt, Zschiegner, Koscielny-Bunde, Havlin, Bunde & Stanley (2002).

**Algorithm.** Given $\{x_t\}_{t=1}^N$:

1. Compute profile $Y(k) = \sum_{t=1}^k(x_t - \bar x)$.
2. For each scale $s \in [s_{\min}, s_{\max}]$, split into
   $N_s = \lfloor N/s \rfloor$ non-overlapping windows (both directions).
3. In each window detrend by a polynomial (order $\nu$) to get residuals.
4. Compute $F^2_\nu(s, \text{window})$ and take $q$-averaged fluctuation:

   $$
   F_q(s) = \left[\frac{1}{2 N_s}\sum_{\text{windows}} \bigl[F^2_\nu(s, \cdot)\bigr]^{q/2}\right]^{1/q}
   \quad(q\ne 0),
   $$

   with logarithmic averaging at $q=0$.
5. Estimate $h(q)$ from $F_q(s) \sim s^{h(q)}$ — the **generalised Hurst**.
6. Convert to $\tau(q) = q\,h(q) - 1$.
7. Legendre transform for $f(\alpha)$.

MFDFA is the default empirical tool and is implemented (pure numpy) in
`mmg.fractal_analysis.mfdfa`.

## 5.8 Interpreting the spectrum

The shape of $f(\alpha)$ tells a story:

- **Width** $\Delta\alpha = \alpha_{\max} - \alpha_{\min}$: magnitude of
  multifractality; larger width = more intermittency. For the S&P 500
  daily, $\Delta\alpha \approx 0.45$; for a GARCH(1,1) simulation
  calibrated to the same data, $\Delta\alpha \approx 0.15$ — GARCH
  under-captures multifractality.
- **Asymmetry** $\alpha_0 - (\alpha_{\min}+\alpha_{\max})/2$: positive
  values indicate *left-sided* dominance, i.e. small-fluctuation regions
  (low volatility) have richer multifractal structure than high volatility;
  equities typically show mild left asymmetry.
- **Peak** $\alpha_0 = \arg\max f(\alpha)$: the most probable regularity,
  close to the monofractal Hurst of absolute returns.

Shuffling the time series destroys long-memory structure while preserving
the marginal; comparing $f(\alpha)$ of data vs. shuffled data quantifies
the contribution of temporal correlations versus heavy tails. Both are
typically needed to reproduce the data — this is the *two-source theorem*
(Kwapien & Drozdz, 2012).

## 5.9 Continuous-time limits and rough volatility

Interest in 2014–2020 revived after Gatheral, Jaisson & Rosenbaum (2018)
showed that **realised volatility itself is rough**, with a Hurst index
$H \approx 0.1$ — very far below $1/2$. This led to **rough volatility
models** (rBergomi, rough Heston), which are close relatives of the MRW:
log-volatility is a fBm with small $H$. The MRW is the limiting log-
normal rough volatility model. See essay 06 for option-pricing
implications.

## 5.10 Diagram: from cascade to price

```
cascade multipliers  →  multifractal measure  →  trading time θ(t)
                                                      ↓
                                           X(t) = B_H(θ(t))  ← MMAR
                                                 ↕
continuous kernel  →  Gaussian field ω(t)  →  r_t = ε_t e^{ω_t}  ← MRW
                                                 ↕
Markov-chain       →  product components  →  σ_t = σ̄ ∏ M_{k,t}^{1/2}  ← MSM
```

All three specifications share the same limiting Legendre spectrum when
calibrated to log-normal cascades; MMAR is cleanest theoretically, MRW
cleanest analytically, MSM cleanest statistically.

## References

Mandelbrot (1974) *JFM*; Mandelbrot, Fisher & Calvet (1997) *Cowles disc. paper 1164*;
Calvet & Fisher (2001, 2002, 2004, 2008) *JEcmx/JFE*;
Bacry, Delour, Muzy (2001) *PRE*; Muzy, Delour, Bacry (2000) *EPJB*;
Kantelhardt et al. (2002) *Physica A*;
Gatheral, Jaisson & Rosenbaum (2018) *Quant. Finance*;
Kwapien & Drozdz (2012) *Phys. Rep.*.
