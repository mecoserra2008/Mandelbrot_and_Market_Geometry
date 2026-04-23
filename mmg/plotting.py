"""Matplotlib helpers for fractal diagnostics.

All functions accept axes; if None, they create a fresh Figure and Axes
and return (fig, ax).  The style is deliberately minimal and
monochrome-friendly; no colour palette is hardcoded.
"""

from __future__ import annotations

import numpy as np

try:
    import matplotlib.pyplot as plt
except ImportError:      # pragma: no cover
    plt = None


def _ensure_ax(ax, figsize=(5.5, 4.0)):
    if plt is None:
        raise ImportError("matplotlib is required for plotting")
    if ax is None:
        fig, ax = plt.subplots(figsize=figsize)
        return fig, ax, True
    return ax.figure, ax, False


def plot_scaling(scales: np.ndarray, values: np.ndarray,
                 slope: float | None = None,
                 label: str = "", ax=None):
    """Log-log scaling plot with optional regression line."""
    fig, ax, _ = _ensure_ax(ax)
    mask = np.isfinite(values) & (values > 0)
    ax.loglog(scales[mask], values[mask], "o", label=label)
    if slope is not None and mask.any():
        x = scales[mask]
        ref = values[mask][0] * (x / x[0]) ** slope
        ax.loglog(x, ref, "--", alpha=0.6, label=f"slope = {slope:.3f}")
    ax.set_xlabel("scale $s$")
    ax.set_ylabel(r"$F(s)$")
    ax.legend(loc="best")
    ax.grid(True, which="both", alpha=0.3)
    return fig, ax


def plot_hq_spectrum(qs: np.ndarray, hq: np.ndarray, ax=None):
    """Generalised Hurst h(q) curve."""
    fig, ax, _ = _ensure_ax(ax)
    ax.plot(qs, hq, "o-")
    ax.axhline(0.5, ls=":", alpha=0.5, label="monofractal H = 0.5")
    ax.set_xlabel("$q$")
    ax.set_ylabel("$h(q)$")
    ax.grid(True, alpha=0.3)
    ax.legend()
    return fig, ax


def plot_legendre_spectrum(alpha: np.ndarray, f_alpha: np.ndarray, ax=None):
    """f(alpha) Legendre (multifractal) spectrum."""
    fig, ax, _ = _ensure_ax(ax)
    ax.plot(alpha, f_alpha, "o-")
    ax.set_xlabel(r"$\alpha$")
    ax.set_ylabel(r"$f(\alpha)$")
    ax.grid(True, alpha=0.3)
    return fig, ax


def plot_qq_stable(x: np.ndarray, alpha: float, beta: float = 0.0,
                   c: float = 1.0, mu: float = 0.0, ax=None):
    """QQ-plot of sample vs stable-Paretian quantiles (via simulation)."""
    from .stable import rvs
    fig, ax, _ = _ensure_ax(ax)
    rng = np.random.default_rng(0)
    sim = rvs(alpha, beta, c, mu, size=max(100_000, x.size * 10), rng=rng)
    qs = np.linspace(0.005, 0.995, 200)
    ax.plot(np.quantile(sim, qs), np.quantile(x, qs), "o", alpha=0.6)
    lims = [min(ax.get_xlim()[0], ax.get_ylim()[0]),
            max(ax.get_xlim()[1], ax.get_ylim()[1])]
    ax.plot(lims, lims, "--", color="k", alpha=0.5)
    ax.set_xlabel("stable quantile")
    ax.set_ylabel("sample quantile")
    ax.grid(True, alpha=0.3)
    return fig, ax


def plot_mandelbrot_dashboard(dashboard: dict, ax=None):
    """Horizontal bar-chart visualisation of the five-number dashboard."""
    fig, ax, _ = _ensure_ax(ax, figsize=(6.5, 3.2))
    names = ["alpha_hat", "c_hat", "H_returns", "H_absreturns",
             "spectrum_width"]
    vals = [dashboard.get(k, np.nan) for k in names]
    ax.barh(names, vals)
    for i, v in enumerate(vals):
        ax.text(v, i, f" {v:.3f}", va="center")
    ax.set_xlabel("value")
    ax.grid(True, alpha=0.3, axis="x")
    return fig, ax
