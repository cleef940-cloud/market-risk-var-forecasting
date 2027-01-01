"""Value at Risk and Expected Shortfall estimators."""

from __future__ import annotations

import numpy as np
import pandas as pd
from scipy import stats


def _as_array(returns) -> np.ndarray:
    x = np.asarray(pd.Series(returns).dropna(), dtype=float)
    if x.size == 0:
        raise ValueError("Empty return sample")
    return x


def historical_var_es(returns, alpha: float) -> tuple[float, float]:
    """Left-tail historical VaR and ES, reported as positive loss fractions."""
    x = np.sort(_as_array(returns))
    q = np.quantile(x, 1.0 - alpha, method="linear")
    tail = x[x <= q]
    if tail.size == 0:
        tail = x[:1]
    var = float(-q)
    es = float(-tail.mean())
    return var, es


def normal_var_es(returns, alpha: float) -> tuple[float, float]:
    x = _as_array(returns)
    mu = float(x.mean())
    sigma = float(x.std(ddof=1))
    z = float(stats.norm.ppf(alpha))
    var = float(-(mu - sigma * z))
    es = float(-(mu - sigma * stats.norm.pdf(z) / (1.0 - alpha)))
    return var, es


def _std_t_es_left(alpha: float, nu: float) -> float:
    """Expected shortfall of a unit-variance Student-t at level alpha.

    Returns a positive number: -E[Z | Z <= q_{1-alpha}].
    """
    if nu <= 2:
        raise ValueError("Student-t ES requires nu > 2")
    p = 1.0 - alpha
    scale = np.sqrt((nu - 2.0) / nu)
    q_raw = float(stats.t.ppf(p, nu))
    dens = float(stats.t.pdf(q_raw, nu))
    # E[T | T <= q] for standard (non-unit-variance) t
    cond = -(dens / p) * (nu + q_raw**2) / (nu - 1.0)
    return float(-cond * scale)


def student_t_var_es_from_params(mu: float, sigma: float, nu: float, alpha: float) -> tuple[float, float]:
    """VaR/ES for mu + sigma * Z, Z unit-variance Student-t."""
    p = 1.0 - alpha
    scale = np.sqrt((nu - 2.0) / nu)
    q = mu + sigma * scale * float(stats.t.ppf(p, nu))
    var = float(-q)
    es = float(-(mu - sigma * _std_t_es_left(alpha, nu)))
    return var, es


def student_t_var_es(returns, alpha: float) -> tuple[float, float]:
    x = _as_array(returns)
    nu, loc, scale = stats.t.fit(x)
    nu = float(max(nu, 2.05))
    sigma = float(scale) * np.sqrt(nu / (nu - 2.0))
    return student_t_var_es_from_params(float(loc), sigma, nu, alpha)


def filtered_historical_var_es(
    std_resid,
    mu: float,
    sigma: float,
    alpha: float,
) -> tuple[float, float]:
    z = _as_array(std_resid)
    scenarios = mu + sigma * z
    return historical_var_es(scenarios, alpha)


def garch_parametric_var_es(mu: float, sigma: float, nu: float, alpha: float) -> tuple[float, float]:
    return student_t_var_es_from_params(mu, sigma, nu, alpha)


def verify_student_t_es(nu: float = 6.0, alpha: float = 0.99, n: int = 400_000, seed: int = 7) -> dict:
    rng = np.random.default_rng(seed)
    scale = np.sqrt((nu - 2.0) / nu)
    draws = stats.t.rvs(nu, size=n, random_state=rng) * scale
    var_emp, es_emp = historical_var_es(draws, alpha)
    var_th, es_th = student_t_var_es_from_params(0.0, 1.0, nu, alpha)
    return {
        "var_emp": var_emp,
        "es_emp": es_emp,
        "var_th": var_th,
        "es_th": es_th,
        "var_abs_err": abs(var_emp - var_th),
        "es_abs_err": abs(es_emp - es_th),
    }
