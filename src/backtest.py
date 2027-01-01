"""VaR backtests: Kupiec, Christoffersen and Basel traffic lights."""

from __future__ import annotations

import numpy as np
import pandas as pd
from scipy import stats

from src.risk import (
    filtered_historical_var_es,
    garch_parametric_var_es,
    historical_var_es,
    normal_var_es,
    student_t_var_es,
)
from src.volatility import fit_garch_t


def hits_from_forecasts(returns: pd.Series, var_forecast: pd.Series) -> pd.Series:
    aligned = pd.concat([returns.rename("r"), var_forecast.rename("var")], axis=1).dropna()
    hits = (aligned["r"] < -aligned["var"]).astype(int)
    hits.name = "hit"
    return hits


def kupiec_pof(hits, alpha: float) -> dict:
    h = np.asarray(hits, dtype=int)
    t = int(h.size)
    n = int(h.sum())
    p = 1.0 - alpha
    phat = n / t if t else np.nan
    # Likelihood ratio; 0 * log(0) := 0
    def _xlogy(count, prob):
        if count == 0:
            return 0.0
        return count * np.log(prob)

    log_l_null = _xlogy(t - n, 1.0 - p) + _xlogy(n, p)
    if n == 0:
        log_l_alt = 0.0
    elif n == t:
        log_l_alt = 0.0
    else:
        log_l_alt = _xlogy(t - n, 1.0 - phat) + _xlogy(n, phat)
    lr = float(-2.0 * (log_l_null - log_l_alt))
    pvalue = float(1.0 - stats.chi2.cdf(lr, 1))
    return {
        "n_obs": t,
        "n_exceptions": n,
        "expected": t * p,
        "hit_rate": phat,
        "lr_uc": lr,
        "pvalue_uc": pvalue,
        "reject_5pct": bool(pvalue < 0.05),
    }


def christoffersen_independence(hits) -> dict:
    h = np.asarray(hits, dtype=int)
    if h.size < 2:
        raise ValueError("Need at least two hits to test independence")
    n00 = n01 = n10 = n11 = 0
    for prev, curr in zip(h[:-1], h[1:]):
        if prev == 0 and curr == 0:
            n00 += 1
        elif prev == 0 and curr == 1:
            n01 += 1
        elif prev == 1 and curr == 0:
            n10 += 1
        else:
            n11 += 1

    def _safe_div(num, den):
        return num / den if den else 0.0

    pi01 = _safe_div(n01, n00 + n01)
    pi11 = _safe_div(n11, n10 + n11)
    pi = _safe_div(n01 + n11, n00 + n01 + n10 + n11)

    def _term(count, prob):
        if count == 0 or prob <= 0.0 or prob >= 1.0:
            return 0.0
        return count * np.log(prob)

    log_l_null = _term(n00 + n10, 1.0 - pi) + _term(n01 + n11, pi)
    log_l_alt = (
        _term(n00, 1.0 - pi01)
        + _term(n01, pi01)
        + _term(n10, 1.0 - pi11)
        + _term(n11, pi11)
    )
    lr = float(-2.0 * (log_l_null - log_l_alt))
    lr = max(lr, 0.0)
    pvalue = float(1.0 - stats.chi2.cdf(lr, 1))
    return {
        "n00": n00,
        "n01": n01,
        "n10": n10,
        "n11": n11,
        "pi01": pi01,
        "pi11": pi11,
        "lr_ind": lr,
        "pvalue_ind": pvalue,
        "reject_5pct": bool(pvalue < 0.05),
    }


def christoffersen_cc(hits, alpha: float) -> dict:
    uc = kupiec_pof(hits, alpha)
    ind = christoffersen_independence(hits)
    lr = uc["lr_uc"] + ind["lr_ind"]
    pvalue = float(1.0 - stats.chi2.cdf(lr, 2))
    return {
        **{f"uc_{k}": v for k, v in uc.items()},
        **{f"ind_{k}": v for k, v in ind.items()},
        "lr_cc": float(lr),
        "pvalue_cc": pvalue,
        "reject_5pct": bool(pvalue < 0.05),
    }


def basel_traffic_light(n_exceptions: int, window: int = 250, alpha: float = 0.99) -> str:
    if window != 250 or abs(alpha - 0.99) > 1e-12:
        return "n/a"
    if n_exceptions <= 4:
        return "green"
    if n_exceptions <= 9:
        return "yellow"
    return "red"


def wilson_interval(n_exceptions: int, n_obs: int, z: float = 1.96) -> tuple[float, float]:
    if n_obs == 0:
        return (np.nan, np.nan)
    phat = n_exceptions / n_obs
    denom = 1.0 + z**2 / n_obs
    centre = phat + z**2 / (2.0 * n_obs)
    margin = z * np.sqrt(phat * (1.0 - phat) / n_obs + z**2 / (4.0 * n_obs**2))
    return float((centre - margin) / denom), float((centre + margin) / denom)


def evaluate_var_series(returns: pd.Series, var_forecast: pd.Series, es_forecast: pd.Series, alpha: float) -> dict:
    hits = hits_from_forecasts(returns, var_forecast)
    aligned = pd.concat(
        [
            returns.rename("r"),
            var_forecast.rename("var"),
            es_forecast.rename("es"),
            hits,
        ],
        axis=1,
    ).dropna()
    uc = kupiec_pof(aligned["hit"], alpha)
    ind = christoffersen_independence(aligned["hit"])
    cc = christoffersen_cc(aligned["hit"], alpha)
    exceptions = aligned.loc[aligned["hit"] == 1]
    avg_exceed = float((-exceptions["r"] - exceptions["var"]).mean()) if len(exceptions) else 0.0
    loss = -aligned["r"]
    # Acerbi-Szekely Z2: mean(I_t * L_t / ES_t) / (1-alpha) - 1. Zero under a correct ES.
    p = 1.0 - alpha
    es_ratio = float((aligned["hit"] * loss / aligned["es"]).mean() / p - 1.0)
    ci_low, ci_high = wilson_interval(uc["n_exceptions"], uc["n_obs"])
    last_250 = aligned.iloc[-250:] if len(aligned) >= 250 else aligned
    n_250 = int((last_250["r"] < -last_250["var"]).sum())
    return {
        "alpha": alpha,
        "n_obs": uc["n_obs"],
        "n_exceptions": uc["n_exceptions"],
        "expected": uc["expected"],
        "hit_rate": uc["hit_rate"],
        "hit_rate_ci_low": ci_low,
        "hit_rate_ci_high": ci_high,
        "mean_var": float(aligned["var"].mean()),
        "mean_es": float(aligned["es"].mean()),
        "avg_var_exceedance": avg_exceed,
        "acerbi_szekely_z2": es_ratio,
        "lr_uc": uc["lr_uc"],
        "pvalue_uc": uc["pvalue_uc"],
        "lr_ind": ind["lr_ind"],
        "pvalue_ind": ind["pvalue_ind"],
        "lr_cc": cc["lr_cc"],
        "pvalue_cc": cc["pvalue_cc"],
        "reject_uc_5pct": uc["reject_5pct"],
        "reject_ind_5pct": ind["reject_5pct"],
        "reject_cc_5pct": cc["reject_5pct"],
        "exceptions_last_250": n_250,
        "basel_last_250": basel_traffic_light(n_250, window=250, alpha=alpha),
    }


def rolling_unconditional_forecasts(
    returns: pd.Series,
    window: int,
    alpha: float,
    method: str,
) -> pd.DataFrame:
    r = pd.Series(returns).astype(float)
    var = pd.Series(np.nan, index=r.index, name="var")
    es = pd.Series(np.nan, index=r.index, name="es")
    values = r.to_numpy()
    for t in range(window, len(r)):
        sample = values[t - window : t]
        if method == "historical":
            v, e = historical_var_es(sample, alpha)
        elif method == "normal":
            v, e = normal_var_es(sample, alpha)
        elif method == "student_t":
            v, e = student_t_var_es(sample, alpha)
        else:
            raise ValueError(method)
        var.iloc[t] = v
        es.iloc[t] = e
    return pd.DataFrame({"var": var, "es": es})


def rolling_garch_states(
    returns: pd.Series,
    window: int,
    gjr: bool = False,
    refit_every: int = 1,
) -> dict:
    """Rolling one-step GARCH states: mu, sigma, nu and standardised residuals."""
    r = pd.Series(returns).astype(float)
    mu_out = pd.Series(np.nan, index=r.index)
    sigma_out = pd.Series(np.nan, index=r.index)
    nu_out = pd.Series(np.nan, index=r.index)
    resid_out: list = [None] * len(r)

    last_fit_t = None
    mu = sigma2 = nu = None
    omega = alpha_p = beta = gamma = None
    std_resid = None

    values = r.to_numpy()
    for t in range(window, len(r)):
        need_refit = last_fit_t is None or (t - last_fit_t) >= refit_every
        if need_refit:
            sample = r.iloc[t - window : t]
            result = fit_garch_t(sample, gjr=gjr)
            params = result.params
            omega = float(params["omega"]) / 10000.0
            alpha_p = float(params["alpha[1]"])
            beta = float(params["beta[1]"])
            gamma = float(params["gamma[1]"]) if gjr else 0.0
            nu = float(params["nu"])
            std_resid = pd.Series(result.std_resid).dropna().to_numpy()
            fcast = result.forecast(horizon=1, reindex=False)
            mu = float(fcast.mean.iloc[-1, 0]) / 100.0
            sigma2 = float(fcast.variance.iloc[-1, 0]) / 10000.0
            last_fit_t = t
        else:
            eps = float(values[t - 1] - mu)
            sigma2 = omega + (alpha_p + gamma * (eps < 0.0)) * eps**2 + beta * sigma2

        mu_out.iloc[t] = mu
        sigma_out.iloc[t] = float(np.sqrt(max(sigma2, 1e-16)))
        nu_out.iloc[t] = nu
        resid_out[t] = std_resid

    return {"mu": mu_out, "sigma": sigma_out, "nu": nu_out, "std_resid": resid_out}


def garch_forecasts_from_states(states: dict, alpha: float, prefix: str) -> pd.DataFrame:
    index = states["mu"].index
    var_p = pd.Series(np.nan, index=index)
    es_p = pd.Series(np.nan, index=index)
    var_f = pd.Series(np.nan, index=index)
    es_f = pd.Series(np.nan, index=index)
    for t, idx in enumerate(index):
        mu = states["mu"].iloc[t]
        if np.isnan(mu):
            continue
        sigma = float(states["sigma"].iloc[t])
        nu = float(states["nu"].iloc[t])
        vp, ep = garch_parametric_var_es(float(mu), sigma, nu, alpha)
        vf, ef = filtered_historical_var_es(states["std_resid"][t], float(mu), sigma, alpha)
        var_p.iloc[t] = vp
        es_p.iloc[t] = ep
        var_f.iloc[t] = vf
        es_f.iloc[t] = ef
    return pd.DataFrame(
        {
            f"{prefix}_param_var": var_p,
            f"{prefix}_param_es": es_p,
            f"{prefix}_fhs_var": var_f,
            f"{prefix}_fhs_es": es_f,
            f"{prefix}_sigma": states["sigma"],
        }
    )


def rolling_garch_forecasts(
    returns: pd.Series,
    window: int,
    alpha: float,
    gjr: bool = False,
    refit_every: int = 1,
) -> pd.DataFrame:
    """One-day-ahead GARCH-t VaR/ES. Parameters are refit on a rolling window.

    Between refits the variance recursion is updated with the newly observed
    return so the forecast still uses information through t-1.
    """
    prefix = "gjr" if gjr else "garch"
    states = rolling_garch_states(returns, window, gjr=gjr, refit_every=refit_every)
    return garch_forecasts_from_states(states, alpha, prefix)
