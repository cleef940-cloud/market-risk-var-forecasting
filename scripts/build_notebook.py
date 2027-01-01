#!/usr/bin/env python3
"""Build the self-contained analysis notebook."""

from __future__ import annotations

from pathlib import Path

import nbformat as nbf

ROOT = Path(__file__).resolve().parents[1]
SRC_FILES = [
    "__init__.py",
    "data.py",
    "returns.py",
    "volatility.py",
    "risk.py",
    "backtest.py",
    "plots.py",
]


def md(text: str) -> nbf.NotebookNode:
    return nbf.v4.new_markdown_cell(text.strip() + "\n")


def code(text: str) -> nbf.NotebookNode:
    return nbf.v4.new_code_cell(text.strip() + "\n")


def embed_src() -> str:
    chunks = [
        "from pathlib import Path",
        "import sys",
        "",
        "SRC_DIR = Path('src')",
        "if not SRC_DIR.exists():",
        "    SRC_DIR = Path('../src') if Path('../src').exists() else Path('src')",
        "SRC_DIR.mkdir(exist_ok=True)",
        "MODULES = {}",
    ]
    for name in SRC_FILES:
        source = (ROOT / "src" / name).read_text()
        chunks.append(f"MODULES[{name!r}] = {source!r}")
    chunks += [
        "for name, source in MODULES.items():",
        "    target = SRC_DIR / name",
        "    if (not target.exists()) or target.read_text() != source:",
        "        target.write_text(source)",
        "root = SRC_DIR.parent.resolve()",
        "if str(root) not in sys.path:",
        "    sys.path.insert(0, str(root))",
        "print('Using source modules in', SRC_DIR.resolve())",
    ]
    return "\n".join(chunks)


def build() -> nbf.NotebookNode:
    nb = nbf.v4.new_notebook()
    nb.metadata["kernelspec"] = {
        "display_name": "Python 3",
        "language": "python",
        "name": "python3",
    }
    nb.metadata["language_info"] = {"name": "python", "pygments_lexer": "ipython3"}

    cells = [
        md(
            """
# Market risk: volatility forecasting, VaR and Expected Shortfall

**Audience.** Market risk, model validation and desk heads responsible for a liquid multi-asset book.

**Question.** For a daily-rebalanced portfolio of SPY, TLT, GLD and EFA, which one-day 95% and 99% VaR and Expected Shortfall (ES) measures survive out-of-sample backtesting, and how do they behave in a stress window such as March 2020?

**Why this matters.** A bank that sizes limits, capital or desk P&L off a VaR number needs that number to be calibrated. Fat tails, volatility clustering and sudden correlation shifts are the usual reasons a quiet-period VaR fails when markets gap.

This notebook uses real public prices. Nothing in the return series is simulated. A short Monte Carlo check is used only to verify the closed-form Student-t ES formula, and it is labelled as such.
"""
        ),
        md(
            """
## 0. Setup

The next cell installs packages that Kaggle images sometimes omit, then writes the project modules if the notebook is running outside the GitHub checkout. Internet is required for a live price download; a committed CSV snapshot is the fallback.
"""
        ),
        code(
            """
import importlib.util
import subprocess
import sys

REQUIRED = {
    "arch": "arch",
    "yfinance": "yfinance",
    "pandas_datareader": "pandas-datareader",
    "statsmodels": "statsmodels",
    "seaborn": "seaborn",
}
missing = [pip_name for mod, pip_name in REQUIRED.items() if importlib.util.find_spec(mod) is None]
if missing:
    subprocess.check_call([sys.executable, "-m", "pip", "install", "-q", *missing])
print("Package check complete. Installed:" , missing or "none")
"""
        ),
        code(embed_src()),
        code(
            """
import warnings
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from IPython.display import Image, display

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

warnings.filterwarnings("ignore", category=FutureWarning)
pd.set_option("display.float_format", lambda v: f"{v:,.6f}")
ROOT = project_root()
FIG = ROOT / "figures"
FIG.mkdir(exist_ok=True)
print("Project root:", ROOT)
"""
        ),
        md(
            """
## 1. Data and the model portfolio

Prices are split- and dividend-adjusted closes for four liquid US-listed ETFs:

| Ticker | Exposure |
| --- | --- |
| SPY | US large-cap equity |
| TLT | Long US Treasuries |
| GLD | Gold |
| EFA | Developed equity outside the US and Canada |

The book is equal-weighted and rebalanced every day. That is a model portfolio for method comparison, not a claim about any bank's actual holdings. Simple returns are used so that the portfolio return is the average of the sleeve returns.

Download order: local or Kaggle CSV if present, otherwise Yahoo Finance via `yfinance`, then the Yahoo chart API, then Stooq, then the GitHub snapshot. VIX comes from FRED series VIXCLS and is used only as a stress-period market gauge.
"""
        ),
        code(
            """
prices, source = download_prices(prefer_cache=True, save_cache=True)
vix = load_vix(prefer_cache=True)
rets = simple_returns(prices)
port = equal_weight_portfolio(rets)
panel = rets.copy()
panel["PORT"] = port

print(f"Price source: {source}")
print(f"Sessions: {len(prices):,} from {prices.index.min().date()} to {prices.index.max().date()}")
print(f"Return observations: {len(port):,}")
display(prices.tail())
display(panel.corr().round(3))
"""
        ),
        code(
            """
plot_normalized_prices(prices, FIG / "fig01_prices_normalized.png")
plot_portfolio_returns(port, rolling_volatility(port, 21), FIG / "fig02_portfolio_returns_vol.png")
display(Image(filename=str(FIG / "fig01_prices_normalized.png")))
display(Image(filename=str(FIG / "fig02_portfolio_returns_vol.png")))
"""
        ),
        md(
            """
## 2. Stylised facts a VaR model has to respect

Daily asset returns are not Gaussian. Three features matter for market risk:

1. **Fat tails.** Large moves occur more often than a normal distribution allows.
2. **Volatility clustering.** Quiet days follow quiet days; large moves cluster.
3. **Asymmetry and leverage.** Equity volatility tends to rise more after losses than after gains of the same size.

Jarque-Bera tests normality. Ljung-Box on squared returns and Engle's ARCH LM test look for clustering. The Hill estimator on the left tail of portfolio losses gives a rough tail index: values near 3 mean the variance is finite but higher moments are fragile.
"""
        ),
        code(
            """
facts = facts_table(panel)
hill = hill_tail_index(port)
display(facts.round(4))
print(
    f"Portfolio Hill tail index: {hill['alpha']:.2f} "
    f"(k={hill['k']}, 95% CI {hill['ci_low']:.2f} to {hill['ci_high']:.2f})"
)
print(f"Worst portfolio day: {port.idxmin().date()} {100*port.min():.2f}%")
print(f"Best portfolio day: {port.idxmax().date()} {100*port.max():.2f}%")
print(f"Annualised portfolio volatility: {100*port.std()*np.sqrt(252):.2f}%")
"""
        ),
        code(
            """
plot_histograms(panel, FIG / "fig03_return_histograms.png")
plot_qq(panel, FIG / "fig04_qq_plots.png")
plot_acf_clustering(port, FIG / "fig05_acf_clustering.png")
display(Image(filename=str(FIG / "fig03_return_histograms.png")))
display(Image(filename=str(FIG / "fig04_qq_plots.png")))
display(Image(filename=str(FIG / "fig05_acf_clustering.png")))
"""
        ),
        md(
            """
**Reading the diagnostics.** If the normal QQ plots bend away from the line in both tails, a normal parametric VaR will understate 99% risk. If squared-return autocorrelations stay positive for many lags, a constant-volatility VaR will be late: too low when a crisis starts, too high after it ends.
"""
        ),
        md(
            r"""
## 3. GARCH(1,1) and GJR-GARCH with Student-t errors

Returns are scaled to percent for numerical stability. Both models use a constant mean and Student-t innovations.

- **GARCH(1,1):** \(\sigma_t^2 = \omega + \alpha \varepsilon_{t-1}^2 + \beta \sigma_{t-1}^2\)
- **GJR-GARCH(1,1):** adds \(\gamma \varepsilon_{t-1}^2 I(\varepsilon_{t-1}<0)\), so a negative shock can raise tomorrow's variance by more than a positive shock of the same size.

Persistence near 1 means volatility shocks decay slowly. The half-life is \(\log(0.5)/\log(\text{persistence})\). Model choice uses AIC/BIC and residual checks: leftover ARCH effects mean the variance equation is incomplete; leftover fat tails mean the innovation distribution is still too thin.
"""
        ),
        code(
            """
garch = fit_garch_t(port, gjr=False)
gjr = fit_garch_t(port, gjr=True)
models = pd.DataFrame([
    model_summary_row(garch, "GARCH(1,1)-t", gjr=False),
    model_summary_row(gjr, "GJR-GARCH(1,1)-t", gjr=True),
])
diag = pd.DataFrame([
    {"model": "GARCH(1,1)-t", **residual_diagnostics(garch)},
    {"model": "GJR-GARCH(1,1)-t", **residual_diagnostics(gjr)},
])
display(models[["model","mu","omega","alpha","gamma","beta","nu","persistence","half_life_days","aic","bic"]].round(4))
display(diag.round(4))
print(gjr.summary())
"""
        ),
        code(
            """
sigma_garch = conditional_volatility(garch)
sigma_gjr = conditional_volatility(gjr)
plot_conditional_vol(port, sigma_garch, sigma_gjr, FIG / "fig06_garch_conditional_vol.png")
plot_residual_diagnostics(pd.Series(gjr.std_resid), float(gjr.params["nu"]), FIG / "fig07_residual_diagnostics.png")
display(Image(filename=str(FIG / "fig06_garch_conditional_vol.png")))
display(Image(filename=str(FIG / "fig07_residual_diagnostics.png")))
"""
        ),
        md(
            """
**Assumptions checked.** Stationarity requires persistence below 1. Student-t errors require degrees of freedom above 2 so that variance exists. Residual Ljung-Box and ARCH LM tests ask whether the filtered series still has linear or volatility dependence. A remaining QQ bend means FHS or a skewed distribution may still be needed for the far tail.
"""
        ),
        md(
            r"""
## 4. VaR and Expected Shortfall

All figures below are one-day losses as a fraction of portfolio value. VaR at level \(\alpha\) is the loss that should be exceeded with probability \(1-\alpha\). ES is the average loss on those exceedance days. ES is the more useful capital number because two books can share a VaR and have very different tails.

Methods, all estimated on a rolling 500-day window and applied to the next day only:

| Method | Idea |
| --- | --- |
| Historical | Empirical quantile and tail mean of the last 500 returns |
| Normal | Sample mean and volatility, Gaussian quantile / ES |
| Student-t | MLE Student-t fit to the last 500 returns |
| GARCH-t / GJR-t | Conditional volatility forecast times the fitted t quantile / ES |
| GARCH-FHS / GJR-FHS | Filtered historical simulation: recycle standardised residuals, rescale by tomorrow's volatility |

GARCH parameters are re-estimated every five trading days. Between refits the variance recursion is updated with the newly observed return, so the forecast still uses information through the previous close.

The Student-t ES formula is checked against a labelled Monte Carlo draw. That simulation is a numerical test, not market data.
"""
        ),
        code(
            """
es_check = verify_student_t_es()
print("Student-t ES formula check (simulated unit-variance t draws, not market data):")
print(es_check)

WINDOW = 500
REFIT_EVERY = 5
ALPHAS = (0.95, 0.99)

garch_states = rolling_garch_states(port, WINDOW, gjr=False, refit_every=REFIT_EVERY)
gjr_states = rolling_garch_states(port, WINDOW, gjr=True, refit_every=REFIT_EVERY)

forecasts = {}
rows = []
for alpha in ALPHAS:
    pack = {
        "Historical": rolling_unconditional_forecasts(port, WINDOW, alpha, "historical"),
        "Normal": rolling_unconditional_forecasts(port, WINDOW, alpha, "normal"),
        "Student-t": rolling_unconditional_forecasts(port, WINDOW, alpha, "student_t"),
    }
    garch_roll = garch_forecasts_from_states(garch_states, alpha, "garch")
    gjr_roll = garch_forecasts_from_states(gjr_states, alpha, "gjr")
    pack["GARCH-t"] = garch_roll.rename(columns={"garch_param_var": "var", "garch_param_es": "es"})[["var", "es"]]
    pack["GARCH-FHS"] = garch_roll.rename(columns={"garch_fhs_var": "var", "garch_fhs_es": "es"})[["var", "es"]]
    pack["GJR-t"] = gjr_roll.rename(columns={"gjr_param_var": "var", "gjr_param_es": "es"})[["var", "es"]]
    pack["GJR-FHS"] = gjr_roll.rename(columns={"gjr_fhs_var": "var", "gjr_fhs_es": "es"})[["var", "es"]]
    forecasts[alpha] = pack
    for method, frame in pack.items():
        row = evaluate_var_series(port, frame["var"], frame["es"], alpha)
        row["method"] = method
        rows.append(row)

summary = pd.DataFrame(rows)
cols = ["method", "alpha"] + [c for c in summary.columns if c not in {"method", "alpha"}]
summary = summary[cols]
display(summary.round(4))
"""
        ),
        code(
            """
plot_var_overlay(
    port,
    {
        "Historical": forecasts[0.99]["Historical"]["var"],
        "Normal": forecasts[0.99]["Normal"]["var"],
        "GJR-t": forecasts[0.99]["GJR-t"]["var"],
        "GJR-FHS": forecasts[0.99]["GJR-FHS"]["var"],
    },
    FIG / "fig08_var_backtest_overlay.png",
    0.99,
)
plot_backtest_bars(summary, FIG / "fig10_backtest_summary.png")
display(Image(filename=str(FIG / "fig08_var_backtest_overlay.png")))
display(Image(filename=str(FIG / "fig10_backtest_summary.png")))
"""
        ),
        md(
            """
## 5. Backtesting: Kupiec, Christoffersen and the Basel traffic light

A 99% VaR should be breached on about 1% of days. Two failures are different:

- **Kupiec unconditional coverage.** The exception count is too high or too low.
- **Christoffersen independence.** Exceptions bunch together. A model can have the right average hit rate and still miss clusters, which is how trading losses actually arrive.

The conditional-coverage test combines both. For a 250-day 99% window, the Basel traffic light is green at 0-4 exceptions, yellow at 5-9 and red at 10 or more. That light is reported on the last 250 out-of-sample days.

ES is checked with the Acerbi-Szekely Z2 statistic. A positive value means realised tail losses were larger than the ES forecast.
"""
        ),
        code(
            """
view = summary[[
    "method","alpha","n_obs","n_exceptions","expected","hit_rate",
    "hit_rate_ci_low","hit_rate_ci_high","pvalue_uc","pvalue_ind","pvalue_cc",
    "acerbi_szekely_z2","exceptions_last_250","basel_last_250"
]].copy()
display(view.round(4))

print("95% methods that pass Kupiec at 5%:")
print(summary[(summary.alpha==0.95) & (~summary.reject_uc_5pct)]["method"].tolist())
print("99% methods that pass Kupiec at 5%:")
print(summary[(summary.alpha==0.99) & (~summary.reject_uc_5pct)]["method"].tolist())
"""
        ),
        md(
            """
## 6. Stress period: March 2020

From 19 February to 23 March 2020 the equal-weight book lost about 15%. The worst day in the full sample is 12 March 2020. A usable VaR engine has to raise the forecast within days, not after a 500-day window has slowly absorbed the crash.

The table counts exceptions between 20 February and 15 April 2020. Historical and unconditional parametric VaR stay anchored to the pre-crash year. GARCH VaR jumps when the first large residuals arrive, then stays wide while volatility is high. That speed is useful, but it does not repair a 99% model that was already too tight in quiet markets.
"""
        ),
        code(
            """
covid = slice("2020-02-20", "2020-04-15")
stress_rows = []
for alpha in ALPHAS:
    for method, frame in forecasts[alpha].items():
        aligned = pd.concat([port.rename("r"), frame["var"], frame["es"]], axis=1).loc[covid].dropna()
        stress_rows.append({
            "method": method,
            "alpha": alpha,
            "n_days": int(len(aligned)),
            "n_exceptions": int((aligned["r"] < -aligned["var"]).sum()),
            "worst_return": float(aligned["r"].min()),
            "mean_var": float(aligned["var"].mean()),
            "max_var": float(aligned["var"].max()),
        })
stress = pd.DataFrame(stress_rows)
display(stress.round(4))
print("Portfolio return 2020-02-19 to 2020-03-23:",
      f"{100*((1+port.loc['2020-02-19':'2020-03-23']).prod()-1):.2f}%")
print("VIX on 2020-03-16:", float(vix.loc['2020-03-16']) if '2020-03-16' in vix.index else "n/a")

plot_covid_stress(
    port,
    {
        "historical": forecasts[0.99]["Historical"]["var"],
        "gjr_fhs": forecasts[0.99]["GJR-FHS"]["var"],
    },
    vix,
    FIG / "fig09_covid_stress.png",
)
display(Image(filename=str(FIG / "fig09_covid_stress.png")))
"""
        ),
        md(
            """
## 7. What a market-risk team should take from this

The practical ranking is not "GARCH always wins". On this book:

- Normal 95% VaR can match the average hit rate and still fail independence, because exceptions arrive in clusters.
- Every 99% method in the long out-of-sample window produces more exceptions than the nominal 1%. Normal VaR is the weakest.
- Conditional methods react in March 2020 and cut the crisis exception count relative to a slow historical window, but they can be too tight when volatility has been low.
- ES errors are positive: the average loss beyond VaR is larger than the models say. Capital that stops at VaR is incomplete.

A production process would add a stressed VaR window, liquidity horizons longer than one day, and a formal P&L attribution of exceptions. Those extensions are outside this notebook, but the backtests already show why they exist.
"""
        ),
        md(
            """
## 8. Limitations

- The book is an equal-weight ETF illustration. Real trading books have changing weights, hedges and overnight gaps.
- One-day VaR ignores the 10-day regulatory horizon and the cost of exiting a crowded position.
- Adjusted closes omit bid-ask bounce and some corporate-action timing issues.
- Rolling windows make successive forecasts dependent. Kupiec and Christoffersen p-values are still the standard first screen, not a full model-risk opinion.
- GARCH is refit every five days. Daily refits would be closer to a production engine and slightly slower.
- Yahoo Finance is a convenient public source, not an official exchange tape. The committed snapshot keeps the notebook reproducible if the live download fails.
- The Hill index is sensitive to the tail cut-off `k`. It is a diagnostic, not a capital input.
"""
        ),
        code(
            """
print("Notebook finished.")
print("Figures written to", FIG)
print(summary.groupby("alpha")[["method","n_exceptions","pvalue_uc","pvalue_cc"]].apply(lambda d: d.round(4)).to_string())
"""
        ),
    ]
    nb.cells = cells
    return nb


def main() -> None:
    nb = build()
    out = ROOT / "notebooks" / "analysis.ipynb"
    out.parent.mkdir(exist_ok=True)
    nbf.write(nb, out)
    print("Wrote", out)


if __name__ == "__main__":
    main()
