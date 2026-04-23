# Mandelbrot and Market Geometry

A research + code package on the *fractal geometry of financial markets*, in the
spirit of Benoît B. Mandelbrot's work (1963–2004) and its descendants:
stable-Paretian laws, fractional Brownian motion, the Multifractal Model of
Asset Returns (MMAR), the Multifractal Random Walk (MRW), and the
Markov-Switching Multifractal (MSM). The codebase is deliberately numpy-first
so that every estimator, simulator, and test can be read as a transparent
mathematical object rather than a black box.

## Purpose

Modern mathematical finance was built on three assumptions that Mandelbrot
attacked, one after the other, for forty years:

1. **Gaussianity** of log-returns — falsified by leptokurtic, heavy tails;
2. **Independence** (random walk) — falsified by long memory in volatility;
3. **Continuity of variance** — falsified by volatility clustering and the
   multifractal spectrum of absolute returns.

Together these failures form what Mandelbrot called the three *H*'s:
*heavy tails, long memory, and heterogeneous scaling.* The mathematical
object that unifies them is **multifractality**: prices do not live on a
smooth Brownian manifold but on a fractal set whose local roughness varies
across time and scale. This repository operationalises that view.

## Repository layout

```
docs/          — 10 research essays (LaTeX-flavoured Markdown)
mmg/           — Mandelbrot Market Geometry package (numpy-first)
examples/      — Runnable scripts reproducing the key figures and tests
tests/         — Lightweight numerical regression tests
requirements.txt
```

### Research essays (`docs/`)

| # | File | Topic |
|---|------|-------|
| 01 | `01_mandelbrot_foundations.md`    | Fractal geometry, self-similarity, Hausdorff dimension |
| 02 | `02_fractal_market_hypothesis.md` | FMH/EMH tension, heterogeneous agents, scaling |
| 03 | `03_stable_distributions.md`      | α-stable / Lévy–Paretian laws; tail estimation |
| 04 | `04_long_memory_hurst.md`         | Hurst exponent, R/S, modified R/S, DFA |
| 05 | `05_multifractal_models.md`       | MMAR, MRW, MSM, MFDFA, Legendre spectrum |
| 06 | `06_options_applications.md`      | Vol surfaces, stable-Paretian option pricing, rough vol |
| 07 | `07_futures_applications.md`      | Commodity long memory, term-structure scaling |
| 08 | `08_fundamental_analysis.md`      | Multifractality of earnings / macro series |
| 09 | `09_trading_strategies.md`        | Strategies derived from fractal principles |
| 10 | `10_bibliography.md`              | Annotated academic bibliography |

### Python package (`mmg/`)

| Module | Contents |
|--------|----------|
| `fractal_analysis.py` | `hurst_rs`, `hurst_rs_modified`, `dfa`, `mfdfa`, `legendre_spectrum` |
| `stable.py`           | α-stable PDF (series), simulator (CMS), McCulloch quantile estimator |
| `fbm.py`              | Fractional Brownian motion (Davies–Harte, Cholesky, Hosking) |
| `mmar.py`             | Multifractal Model of Asset Returns (binomial/log-normal cascade × fBm) |
| `mrw.py`              | Multifractal Random Walk (Bacry–Delour–Muzy) |
| `msm.py`              | Markov-Switching Multifractal (Calvet–Fisher) |
| `options.py`          | Stable-Paretian European option pricer, implied-vol smile from MMAR |
| `futures.py`          | Samuelson effect, fractal term-structure, cointegrated pairs |
| `fundamentals.py`     | Multifractal cross-correlation of price vs. earnings/macro |
| `strategies.py`       | Hurst-regime, fractal momentum/reversion, volatility-of-volatility |
| `tests.py`            | Lo's modified R/S, GPH, shuffle tests for multifractality |
| `plotting.py`         | Partition function, f(α) spectrum, Hurst scaling, QQ plots |

## Quick start

```bash
pip install -r requirements.txt
python examples/demo.py
```

## Mathematical conventions

Throughout the docs and docstrings we use the following notation:

- $X(t)$ : log-price $\log P(t)$; $r_t = X(t) - X(t-1)$ its increment.
- $H \in (0,1)$ : Hurst self-affinity exponent.
- $\alpha \in (0,2]$ : index of stability of a stable law.
- $B_H(t)$ : fractional Brownian motion with Hurst parameter $H$.
- $\theta(t)$ : multifractal *trading time* (a non-decreasing singular measure).
- $\tau(q)$ : scaling function of the $q$-th moment.
- $f(\alpha)$ : multifractal (Legendre) spectrum, $f(\alpha) = \inf_q [\alpha q - \tau(q)]$.
- $\mathbb{E}$ : expectation under the physical measure $\mathbb{P}$.

## Warning

Everything here is a *research toolkit*. It is not investment advice, and the
estimators are deliberately exposed at a level that makes their assumptions
visible. When you apply them to live markets, read the docstrings and the
corresponding essay in `docs/` first.
