"""GARCH-family volatility models with Student-t innovations."""

from __future__ import annotations

import numpy as np
import pandas as pd
from arch import arch_model
from scipy import stats
from statsmodels.stats.diagnostic import acorr_ljungbox, het_arch


def _as_percent(returns: pd.Series) -> pd.Series:
    out = pd.Series(returns).dropna().astype(float) * 100.0
    out.name = getattr(returns, "name", "ret")
    return out


def fit_garch_t(returns: pd.Series, gjr: bool = False):
    y = _as_percent(returns)
    model = arch_model(
        y,
        mean="Constant",
        vol="GARCH",
        p=1,
        o=1 if gjr else 0,
        q=1,
        dist="t",
        rescale=False,
    )
    return model.fit(disp="off", show_warning=False)


def persistence(result, gjr: bool = False) -> float:
    params = result.params
    value = float(params["alpha[1]"] + params["beta[1]"])
    if gjr:
        value += 0.5 * float(params["gamma[1]"])
    return value


def half_life_days(persist: float) -> float:
    if persist <= 0 or persist >= 1:
        return float("inf")
    return float(np.log(0.5) / np.log(persist))


def model_summary_row(result, name: str, gjr: bool = False) -> dict:
    params = result.params
    std_err = result.std_err
    row = {
        "model": name,
        "mu": float(params["mu"]),
        "omega": float(params["omega"]),
        "alpha": float(params["alpha[1]"]),
        "beta": float(params["beta[1]"]),
        "gamma": float(params["gamma[1]"]) if gjr else 0.0,
        "nu": float(params["nu"]),
        "persistence": persistence(result, gjr=gjr),
        "half_life_days": half_life_days(persistence(result, gjr=gjr)),
        "loglik": float(result.loglikelihood),
        "aic": float(result.aic),
        "bic": float(result.bic),
        "nobs": int(result.nobs),
    }
    for key in ["mu", "omega", "alpha[1]", "beta[1]", "nu"] + (["gamma[1]"] if gjr else []):
        row[f"se_{key}"] = float(std_err[key])
        row[f"t_{key}"] = float(result.tvalues[key])
        row[f"p_{key}"] = float(result.pvalues[key])
    return row


def residual_diagnostics(result, lags: int = 10) -> dict:
    z = pd.Series(result.std_resid).dropna().astype(float)
    jb = stats.jarque_bera(z)
    lb = acorr_ljungbox(z, lags=[lags], return_df=True)
    lb_sq = acorr_ljungbox(z**2, lags=[lags], return_df=True)
    arch_lm = het_arch(z, nlags=lags)
    return {
        "n": int(z.shape[0]),
        "mean": float(z.mean()),
        "std": float(z.std(ddof=1)),
        "skew": float(stats.skew(z, bias=False)),
        "excess_kurtosis": float(stats.kurtosis(z, fisher=True, bias=False)),
        "jb_stat": float(jb.statistic),
        "jb_pvalue": float(jb.pvalue),
        "lb_stat": float(lb["lb_stat"].iloc[0]),
        "lb_pvalue": float(lb["lb_pvalue"].iloc[0]),
        "lb_sq_stat": float(lb_sq["lb_stat"].iloc[0]),
        "lb_sq_pvalue": float(lb_sq["lb_pvalue"].iloc[0]),
        "arch_lm_stat": float(arch_lm[0]),
        "arch_lm_pvalue": float(arch_lm[1]),
    }


def conditional_volatility(result) -> pd.Series:
    sigma = pd.Series(result.conditional_volatility, dtype=float) / 100.0
    sigma.name = "sigma"
    return sigma


def news_impact_curve(result, gjr: bool, grid: np.ndarray | None = None) -> pd.DataFrame:
    params = result.params
    omega = float(params["omega"])
    alpha = float(params["alpha[1]"])
    beta = float(params["beta[1]"])
    gamma = float(params["gamma[1]"]) if gjr else 0.0
    uncond = omega / max(1e-12, 1.0 - persistence(result, gjr=gjr))
    if grid is None:
        grid = np.linspace(-4.0, 4.0, 161)
    shock = grid  # percent units, matching the fitted model
    next_var = omega + (alpha + gamma * (shock < 0)) * shock**2 + beta * uncond
    return pd.DataFrame({"shock_pct": shock, "next_vol_ann": np.sqrt(next_var * 252) / 100.0 * 100.0})
