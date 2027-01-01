"""Publication-style figures for the market-risk notebook and README."""

from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import stats

NAVY = "#1f4e79"
SLATE = "#5d6d7e"
RED = "#b03a2e"
GOLD = "#b7950b"
GREEN = "#1e7a46"
TEAL = "#0e6b6b"
ORANGE = "#c56a1a"
PALETTE = {
    "SPY": NAVY,
    "TLT": TEAL,
    "GLD": GOLD,
    "EFA": ORANGE,
    "PORT": RED,
}


def apply_style() -> None:
    plt.rcParams.update(
        {
            "figure.facecolor": "white",
            "axes.facecolor": "white",
            "axes.edgecolor": "#333333",
            "axes.labelcolor": "#222222",
            "axes.titlesize": 12,
            "axes.titleweight": "bold",
            "axes.grid": True,
            "grid.color": "#e6e6e6",
            "grid.linewidth": 0.8,
            "font.size": 10,
            "legend.frameon": False,
            "savefig.bbox": "tight",
            "savefig.dpi": 160,
        }
    )


def savefig(fig: plt.Figure, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path)
    plt.close(fig)


def plot_normalized_prices(prices: pd.DataFrame, path: Path) -> None:
    apply_style()
    norm = 100.0 * prices / prices.iloc[0]
    fig, ax = plt.subplots(figsize=(10.5, 5.4))
    for col in norm.columns:
        ax.plot(norm.index, norm[col], label=col, color=PALETTE.get(col, SLATE), lw=1.4)
    ax.set_title("Adjusted prices, rebased to 100 on 3 January 2005")
    ax.set_ylabel("Index level")
    ax.legend(ncol=4, loc="upper left")
    savefig(fig, path)


def plot_portfolio_returns(port: pd.Series, rv: pd.Series, path: Path) -> None:
    apply_style()
    fig, axes = plt.subplots(2, 1, figsize=(10.5, 6.6), sharex=True, gridspec_kw={"height_ratios": [1.3, 1]})
    axes[0].plot(port.index, 100 * port, color=NAVY, lw=0.6)
    axes[0].axhline(0, color=SLATE, lw=0.8)
    axes[0].set_ylabel("Daily return (%)")
    axes[0].set_title("Equal-weight portfolio: daily returns and 21-day realised volatility")
    axes[1].plot(rv.index, 100 * rv, color=RED, lw=1.1)
    axes[1].set_ylabel("Ann. volatility (%)")
    axes[1].axvspan(pd.Timestamp("2020-02-20"), pd.Timestamp("2020-04-15"), color=RED, alpha=0.12, label="COVID crash")
    axes[1].axvspan(pd.Timestamp("2008-09-01"), pd.Timestamp("2009-03-31"), color=GOLD, alpha=0.15, label="GFC window")
    axes[1].legend(loc="upper right")
    savefig(fig, path)


def plot_histograms(returns: pd.DataFrame, path: Path) -> None:
    apply_style()
    cols = list(returns.columns)
    fig, axes = plt.subplots(2, 3, figsize=(10.8, 6.6), constrained_layout=True)
    axes = axes.ravel()
    for i, col in enumerate(cols):
        x = 100 * returns[col].dropna()
        ax = axes[i]
        ax.hist(x, bins=80, density=True, color=PALETTE.get(col, NAVY), alpha=0.75, edgecolor="white")
        grid = np.linspace(x.min(), x.max(), 400)
        ax.plot(grid, stats.norm.pdf(grid, x.mean(), x.std(ddof=1)), color="black", lw=1.2, label="Normal")
        ax.set_title(col)
        ax.set_xlabel("Return (%)")
    for j in range(len(cols), len(axes)):
        axes[j].axis("off")
    axes[0].legend(loc="upper right")
    fig.suptitle("Daily return histograms versus a fitted normal density")
    savefig(fig, path)


def plot_qq(returns: pd.DataFrame, path: Path) -> None:
    apply_style()
    fig, axes = plt.subplots(2, 3, figsize=(10.8, 6.8), constrained_layout=True)
    axes = axes.ravel()
    for i, col in enumerate(returns.columns):
        x = returns[col].dropna().to_numpy()
        stats.probplot(x, dist="norm", plot=axes[i])
        axes[i].get_lines()[0].set_markerfacecolor(PALETTE.get(col, NAVY))
        axes[i].get_lines()[0].set_markeredgecolor(PALETTE.get(col, NAVY))
        axes[i].get_lines()[0].set_markersize(3)
        axes[i].get_lines()[1].set_color("black")
        axes[i].set_title(f"{col} normal QQ")
    for j in range(len(returns.columns), len(axes)):
        axes[j].axis("off")
    fig.suptitle("Normal QQ plots: tails leave the reference line")
    savefig(fig, path)


def plot_acf_clustering(port: pd.Series, path: Path, nlags: int = 30) -> None:
    apply_style()
    from statsmodels.tsa.stattools import acf

    r = port.dropna()
    acf_r = acf(r, nlags=nlags, fft=True)
    acf_sq = acf(r**2, nlags=nlags, fft=True)
    lags = np.arange(nlags + 1)
    fig, axes = plt.subplots(1, 2, figsize=(10.5, 4.4))
    axes[0].bar(lags, acf_r, color=NAVY, width=0.8)
    axes[0].axhline(1.96 / np.sqrt(len(r)), color=RED, ls="--", lw=1)
    axes[0].axhline(-1.96 / np.sqrt(len(r)), color=RED, ls="--", lw=1)
    axes[0].set_title("ACF of portfolio returns")
    axes[0].set_xlabel("Lag")
    axes[1].bar(lags, acf_sq, color=RED, width=0.8)
    axes[1].axhline(1.96 / np.sqrt(len(r)), color=NAVY, ls="--", lw=1)
    axes[1].axhline(-1.96 / np.sqrt(len(r)), color=NAVY, ls="--", lw=1)
    axes[1].set_title("ACF of squared portfolio returns")
    axes[1].set_xlabel("Lag")
    fig.suptitle("Volatility clustering: weak return autocorrelation, persistent squared returns", y=1.03)
    savefig(fig, path)


def plot_conditional_vol(port: pd.Series, sigma_garch: pd.Series, sigma_gjr: pd.Series, path: Path) -> None:
    apply_style()
    fig, ax = plt.subplots(figsize=(10.5, 5.2))
    ax.plot(port.index, 100 * np.sqrt(252) * port.rolling(21).std(), color="#cfd6dd", lw=1.0, label="21-day realised")
    ax.plot(sigma_garch.index, 100 * np.sqrt(252) * sigma_garch, color=NAVY, lw=1.2, label="GARCH(1,1)-t")
    ax.plot(sigma_gjr.index, 100 * np.sqrt(252) * sigma_gjr, color=RED, lw=1.1, label="GJR-GARCH(1,1)-t")
    ax.set_title("Conditional volatility versus a short realised-volatility window")
    ax.set_ylabel("Annualised volatility (%)")
    ax.legend(loc="upper right")
    savefig(fig, path)


def plot_residual_diagnostics(std_resid: pd.Series, nu: float, path: Path) -> None:
    apply_style()
    z = pd.Series(std_resid).dropna()
    fig, axes = plt.subplots(1, 3, figsize=(11.2, 3.8))
    axes[0].plot(z.index, z, color=NAVY, lw=0.5)
    axes[0].set_title("Standardised residuals")
    stats.probplot(z, dist="norm", plot=axes[1])
    axes[1].set_title("Normal QQ of residuals")
    # arch Student-t residuals are standardised to unit variance.
    scale = np.sqrt((nu - 2.0) / nu)
    osm, osr = stats.probplot(z, dist=stats.t, sparams=(nu,), fit=False)
    osm = np.asarray(osm) * scale
    axes[2].scatter(osm, osr, s=6, color=RED, alpha=0.6)
    lim = np.array([min(osm.min(), osr.min()), max(osm.max(), osr.max())])
    axes[2].plot(lim, lim, color="black", lw=1)
    axes[2].set_title(f"Student-t QQ (nu={nu:.2f})")
    axes[2].set_xlabel("Theoretical quantiles")
    axes[2].set_ylabel("Ordered residuals")
    fig.suptitle("GJR-GARCH-t residual diagnostics")
    fig.tight_layout()
    savefig(fig, path)


def plot_var_overlay(port: pd.Series, forecasts: dict[str, pd.Series], path: Path, alpha: float) -> None:
    apply_style()
    fig, ax = plt.subplots(figsize=(10.5, 5.4))
    ax.plot(port.index, 100 * port, color="#c5ced6", lw=0.55, label="Portfolio return")
    colors = [NAVY, RED, TEAL, GOLD]
    for (name, series), color in zip(forecasts.items(), colors):
        ax.plot(series.index, -100 * series, color=color, lw=1.15, label=f"{name} VaR")
    ax.set_title(f"Out-of-sample {int(alpha*100)}% one-day VaR versus realised returns")
    ax.set_ylabel("Percent")
    ax.legend(loc="lower left", ncol=2)
    savefig(fig, path)


def plot_covid_stress(port: pd.Series, var_map: dict[str, pd.Series], vix: pd.Series, path: Path) -> None:
    apply_style()
    start, end = "2020-02-03", "2020-04-30"
    fig, axes = plt.subplots(2, 1, figsize=(10.5, 6.6), sharex=True, gridspec_kw={"height_ratios": [1.4, 1]})
    sl = port.loc[start:end]
    axes[0].bar(sl.index, 100 * sl, color=np.where(sl < 0, RED, GREEN), width=0.8, alpha=0.85)
    for name, series, color in [
        ("HS VaR 99%", var_map["historical"], NAVY),
        ("GJR-FHS VaR 99%", var_map["gjr_fhs"], RED),
    ]:
        s = series.loc[start:end]
        axes[0].plot(s.index, -100 * s, color=color, lw=1.4, label=name)
    axes[0].set_ylabel("Percent")
    axes[0].set_title("March 2020: portfolio losses against 99% VaR")
    axes[0].legend(loc="lower left")
    v = vix.reindex(sl.index).ffill()
    axes[1].plot(v.index, v, color=NAVY, lw=1.4)
    axes[1].set_ylabel("VIX")
    axes[1].set_title("CBOE VIX (FRED VIXCLS)")
    savefig(fig, path)


def plot_backtest_bars(summary: pd.DataFrame, path: Path) -> None:
    apply_style()
    fig, axes = plt.subplots(1, 2, figsize=(11.0, 4.8), sharey=True)
    for ax, alpha in zip(axes, [0.95, 0.99]):
        sub = summary[summary["alpha"] == alpha].copy()
        labels = sub["method"].tolist()
        x = np.arange(len(labels))
        ax.bar(x - 0.18, sub["n_exceptions"], width=0.36, color=NAVY, label="Observed")
        ax.bar(x + 0.18, sub["expected"], width=0.36, color="#d5dbe1", label="Expected")
        ax.set_xticks(x)
        ax.set_xticklabels(labels, rotation=35, ha="right")
        ax.set_title(f"{int(alpha*100)}% VaR exceptions")
        ax.set_ylabel("Count")
    axes[0].legend(loc="upper right")
    fig.suptitle("Out-of-sample exception counts versus the nominal rate", y=1.03)
    savefig(fig, path)
