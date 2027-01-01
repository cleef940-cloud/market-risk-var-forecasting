"""Return construction and stylised-fact diagnostics."""

from __future__ import annotations

import numpy as np
import pandas as pd
from scipy import stats
from statsmodels.stats.diagnostic import acorr_ljungbox, het_arch
from statsmodels.tsa.stattools import acf


def simple_returns(prices: pd.DataFrame) -> pd.DataFrame:
    return prices.pct_change().dropna(how="any")


def equal_weight_portfolio(returns: pd.DataFrame) -> pd.Series:
    port = returns.mean(axis=1)
    port.name = "PORT"
    return port


def wealth_index(returns: pd.Series, start: float = 100.0) -> pd.Series:
    return start * (1.0 + returns).cumprod()


def stylised_facts(series: pd.Series, lags: int = 10) -> dict:
    x = pd.Series(series).dropna().astype(float)
    jb = stats.jarque_bera(x)
    lb_ret = acorr_ljungbox(x, lags=[lags], return_df=True)
    lb_sq = acorr_ljungbox(x**2, lags=[lags], return_df=True)
    arch_lm = het_arch(x, nlags=lags)
    return {
        "n": int(x.shape[0]),
        "mean": float(x.mean()),
        "std": float(x.std(ddof=1)),
        "skew": float(stats.skew(x, bias=False)),
        "excess_kurtosis": float(stats.kurtosis(x, fisher=True, bias=False)),
        "min": float(x.min()),
        "max": float(x.max()),
        "jb_stat": float(jb.statistic),
        "jb_pvalue": float(jb.pvalue),
        "lb_ret_stat": float(lb_ret["lb_stat"].iloc[0]),
        "lb_ret_pvalue": float(lb_ret["lb_pvalue"].iloc[0]),
        "lb_sq_stat": float(lb_sq["lb_stat"].iloc[0]),
        "lb_sq_pvalue": float(lb_sq["lb_pvalue"].iloc[0]),
        "arch_lm_stat": float(arch_lm[0]),
        "arch_lm_pvalue": float(arch_lm[1]),
        "acf_ret_1": float(acf(x, nlags=1, fft=True)[1]),
        "acf_sq_1": float(acf(x**2, nlags=1, fft=True)[1]),
    }


def facts_table(returns: pd.DataFrame) -> pd.DataFrame:
    rows = {col: stylised_facts(returns[col]) for col in returns.columns}
    table = pd.DataFrame(rows).T
    table.index.name = "series"
    return table


def rolling_volatility(returns: pd.Series, window: int = 21) -> pd.Series:
    vol = returns.rolling(window).std(ddof=1) * np.sqrt(252)
    vol.name = f"rv_{window}d"
    return vol


def hill_tail_index(series: pd.Series, k: int | None = None) -> dict:
    """Hill estimator on the left tail of losses (positive tail of -returns)."""
    losses = -pd.Series(series).dropna().astype(float)
    losses = losses[losses > 0].sort_values(ascending=False).to_numpy()
    n = losses.size
    if n < 50:
        raise ValueError("Not enough positive losses for a Hill estimate")
    if k is None:
        k = max(25, int(np.floor(0.05 * n)))
    k = min(k, n - 1)
    threshold = losses[k]
    logs = np.log(losses[:k] / threshold)
    inv_alpha = float(np.mean(logs))
    alpha = 1.0 / inv_alpha if inv_alpha > 0 else np.inf
    se = alpha / np.sqrt(k)
    return {
        "k": int(k),
        "threshold": float(threshold),
        "alpha": float(alpha),
        "se": float(se),
        "ci_low": float(alpha - 1.96 * se),
        "ci_high": float(alpha + 1.96 * se),
    }
