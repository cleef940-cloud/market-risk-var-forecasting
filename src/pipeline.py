"""Run the full market-risk analysis and write tables plus figures."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

from src.backtest import (
    evaluate_var_series,
    garch_forecasts_from_states,
    rolling_garch_states,
    rolling_unconditional_forecasts,
)
from src.data import download_prices, load_vix, project_root
from src.plots import (
    plot_acf_clustering,
    plot_backtest_bars,
    plot_conditional_vol,
    plot_covid_stress,
    plot_histograms,
    plot_normalized_prices,
    plot_portfolio_returns,
    plot_qq,
    plot_residual_diagnostics,
    plot_var_overlay,
)
from src.returns import (
    equal_weight_portfolio,
    facts_table,
    hill_tail_index,
    rolling_volatility,
    simple_returns,
)
from src.risk import verify_student_t_es
from src.volatility import (
    conditional_volatility,
    fit_garch_t,
    model_summary_row,
    residual_diagnostics,
)

WINDOW = 500
REFIT_EVERY = 5
ALPHAS = (0.95, 0.99)


def _jsonable(obj):
    if isinstance(obj, dict):
        return {k: _jsonable(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_jsonable(v) for v in obj]
    if isinstance(obj, (np.floating,)):
        return float(obj)
    if isinstance(obj, (np.integer,)):
        return int(obj)
    if isinstance(obj, pd.Timestamp):
        return str(obj.date())
    return obj


def run(prefer_cache: bool = True) -> dict:
    root = project_root()
    fig_dir = root / "figures"
    res_dir = root / "results"
    fig_dir.mkdir(exist_ok=True)
    res_dir.mkdir(exist_ok=True)

    prices, source = download_prices(prefer_cache=prefer_cache, save_cache=True)
    vix = load_vix(prefer_cache=True)
    rets = simple_returns(prices)
    port = equal_weight_portfolio(rets)
    panel = rets.copy()
    panel["PORT"] = port

    facts = facts_table(panel)
    facts.to_csv(res_dir / "stylised_facts.csv")
    hill = hill_tail_index(port)

    garch = fit_garch_t(port, gjr=False)
    gjr = fit_garch_t(port, gjr=True)
    model_table = pd.DataFrame(
        [
            model_summary_row(garch, "GARCH(1,1)-t", gjr=False),
            model_summary_row(gjr, "GJR-GARCH(1,1)-t", gjr=True),
        ]
    )
    model_table.to_csv(res_dir / "garch_estimates.csv", index=False)
    diag = pd.DataFrame(
        [
            {"model": "GARCH(1,1)-t", **residual_diagnostics(garch)},
            {"model": "GJR-GARCH(1,1)-t", **residual_diagnostics(gjr)},
        ]
    )
    diag.to_csv(res_dir / "residual_diagnostics.csv", index=False)

    sigma_garch = conditional_volatility(garch)
    sigma_gjr = conditional_volatility(gjr)

    forecasts = {}
    summaries = []
    garch_states = rolling_garch_states(port, WINDOW, gjr=False, refit_every=REFIT_EVERY)
    gjr_states = rolling_garch_states(port, WINDOW, gjr=True, refit_every=REFIT_EVERY)
    for alpha in ALPHAS:
        hist = rolling_unconditional_forecasts(port, WINDOW, alpha, "historical")
        normal = rolling_unconditional_forecasts(port, WINDOW, alpha, "normal")
        student = rolling_unconditional_forecasts(port, WINDOW, alpha, "student_t")
        garch_roll = garch_forecasts_from_states(garch_states, alpha, "garch")
        gjr_roll = garch_forecasts_from_states(gjr_states, alpha, "gjr")
        pack = {
            "Historical": hist,
            "Normal": normal,
            "Student-t": student,
            "GARCH-t": garch_roll.rename(
                columns={"garch_param_var": "var", "garch_param_es": "es"}
            )[["var", "es"]],
            "GARCH-FHS": garch_roll.rename(
                columns={"garch_fhs_var": "var", "garch_fhs_es": "es"}
            )[["var", "es"]],
            "GJR-t": gjr_roll.rename(
                columns={"gjr_param_var": "var", "gjr_param_es": "es"}
            )[["var", "es"]],
            "GJR-FHS": gjr_roll.rename(
                columns={"gjr_fhs_var": "var", "gjr_fhs_es": "es"}
            )[["var", "es"]],
        }
        forecasts[alpha] = pack
        for method, frame in pack.items():
            row = evaluate_var_series(port, frame["var"], frame["es"], alpha)
            row["method"] = method
            summaries.append(row)
            frame.to_csv(res_dir / f"forecasts_{method.lower().replace('-', '_')}_{int(alpha*100)}.csv")

    summary = pd.DataFrame(summaries)
    cols = ["method", "alpha"] + [c for c in summary.columns if c not in {"method", "alpha"}]
    summary = summary[cols]
    summary.to_csv(res_dir / "backtest_summary.csv", index=False)

    # Stress window counts
    stress_rows = []
    covid = slice("2020-02-20", "2020-04-15")
    for alpha in ALPHAS:
        for method, frame in forecasts[alpha].items():
            aligned = pd.concat([port.rename("r"), frame["var"], frame["es"]], axis=1).loc[covid].dropna()
            n_ex = int((aligned["r"] < -aligned["var"]).sum())
            worst = aligned["r"].min()
            stress_rows.append(
                {
                    "method": method,
                    "alpha": alpha,
                    "n_days": int(len(aligned)),
                    "n_exceptions": n_ex,
                    "worst_return": float(worst),
                    "mean_var": float(aligned["var"].mean()),
                    "max_var": float(aligned["var"].max()),
                }
            )
    stress = pd.DataFrame(stress_rows)
    stress.to_csv(res_dir / "covid_stress.csv", index=False)

    rv = rolling_volatility(port, 21)
    plot_normalized_prices(prices, fig_dir / "fig01_prices_normalized.png")
    plot_portfolio_returns(port, rv, fig_dir / "fig02_portfolio_returns_vol.png")
    plot_histograms(panel, fig_dir / "fig03_return_histograms.png")
    plot_qq(panel, fig_dir / "fig04_qq_plots.png")
    plot_acf_clustering(port, fig_dir / "fig05_acf_clustering.png")
    plot_conditional_vol(port, sigma_garch, sigma_gjr, fig_dir / "fig06_garch_conditional_vol.png")
    plot_residual_diagnostics(pd.Series(gjr.std_resid), float(gjr.params["nu"]), fig_dir / "fig07_residual_diagnostics.png")
    plot_var_overlay(
        port,
        {
            "Historical": forecasts[0.99]["Historical"]["var"],
            "Normal": forecasts[0.99]["Normal"]["var"],
            "GJR-t": forecasts[0.99]["GJR-t"]["var"],
            "GJR-FHS": forecasts[0.99]["GJR-FHS"]["var"],
        },
        fig_dir / "fig08_var_backtest_overlay.png",
        0.99,
    )
    plot_covid_stress(
        port,
        {
            "historical": forecasts[0.99]["Historical"]["var"],
            "gjr_fhs": forecasts[0.99]["GJR-FHS"]["var"],
        },
        vix,
        fig_dir / "fig09_covid_stress.png",
    )
    plot_backtest_bars(summary, fig_dir / "fig10_backtest_summary.png")

    es_check = verify_student_t_es()
    headline = {
        "data_source": source,
        "n_prices": int(len(prices)),
        "n_returns": int(len(port)),
        "start": str(prices.index.min().date()),
        "end": str(prices.index.max().date()),
        "port_mean": float(port.mean()),
        "port_std": float(port.std(ddof=1)),
        "port_skew": float(facts.loc["PORT", "skew"]),
        "port_excess_kurtosis": float(facts.loc["PORT", "excess_kurtosis"]),
        "port_jb_pvalue": float(facts.loc["PORT", "jb_pvalue"]),
        "port_min": float(port.min()),
        "port_min_date": str(port.idxmin().date()),
        "port_max": float(port.max()),
        "port_max_date": str(port.idxmax().date()),
        "hill": hill,
        "garch": model_table.to_dict(orient="records"),
        "diagnostics": diag.to_dict(orient="records"),
        "es_formula_check": es_check,
        "window": WINDOW,
        "refit_every": REFIT_EVERY,
        "covid_portfolio_return_2020_02_19_to_03_23": float((1 + port.loc["2020-02-19":"2020-03-23"]).prod() - 1),
        "vix_2020_03_16": float(vix.loc["2020-03-16"]) if "2020-03-16" in vix.index else None,
    }
    (res_dir / "headline.json").write_text(json.dumps(_jsonable(headline), indent=2))
    print(summary.to_string(index=False))
    print(json.dumps(_jsonable(headline), indent=2))
    return {"summary": summary, "headline": headline, "facts": facts, "stress": stress}


if __name__ == "__main__":
    run(prefer_cache=True)
