# Market risk: GARCH volatility, VaR and backtesting

A bank market-risk desk needs a one-day loss number it can defend. This project asks whether standard VaR and Expected Shortfall (ES) measures for a liquid multi-asset book are calibrated, and how they behave when volatility jumps. The book is an equal-weight, daily-rebalanced portfolio of SPY, TLT, GLD and EFA. The methods are historical simulation, normal and Student-t parametric VaR, GARCH(1,1)-t, GJR-GARCH(1,1)-t, and filtered historical simulation. Forecasts are strictly out of sample on a rolling 500-day window from 2007 to 2026.

## Data

Daily split- and dividend-adjusted closes, 3 January 2005 to 31 December 2026 (5,534 sessions, 5,533 returns).

- Primary source: Yahoo Finance via `yfinance`. Fallback: Yahoo chart API, then Stooq, then the committed snapshot `data/etf_adjusted_close.csv`.
- Stress gauge: CBOE VIX from FRED series [VIXCLS](https://fred.stlouisfed.org/series/VIXCLS), cached as `data/vixcls_fred.csv`.
- Citation: Yahoo Finance historical prices for SPY, TLT, GLD and EFA; Federal Reserve Bank of St. Louis, VIXCLS.

Yahoo Finance is a public convenience source, not an official exchange tape. The CSV snapshot is included so the analysis can be rerun if a live download fails. See `data/README.md`.

## Methods

1. Stylised facts: moments, Jarque-Bera, Ljung-Box, ARCH LM, QQ plots, Hill tail index.
2. Full-sample GARCH(1,1) and GJR-GARCH(1,1) with Student-t errors (`arch`), with residual diagnostics.
3. One-day 95% and 99% VaR and ES: historical, normal, Student-t, GARCH-t, GJR-t, GARCH-FHS, GJR-FHS.
4. Backtests: Kupiec unconditional coverage, Christoffersen independence and conditional coverage, Wilson intervals for the hit rate, Acerbi-Szekely ES statistic, Basel 250-day traffic light at 99%.
5. Stress window: 20 February to 15 April 2020.

GARCH parameters are re-estimated every five trading days. Between refits the variance recursion is updated with the latest return.

## Key results

Numbers below are from the committed run on the cached price snapshot.

**Return facts.** The equal-weight book has mean daily return 0.034% and daily volatility 0.703% (11.16% annualised). Excess kurtosis is 9.60 and Jarque-Bera rejects normality. The worst day is 12 March 2020 (−5.98%). Squared-return autocorrelation at lag 1 is 0.22, and the ARCH LM test rejects a constant variance. The Hill left-tail index is 3.17 (95% CI 2.62 to 3.73).

**Volatility models.** GJR-GARCH-t is preferred on information criteria (AIC 9,774.8 versus 9,805.1). The leverage coefficient is 0.062 (p = 7.5×10⁻⁷). Persistence is 0.989, a half-life of about 60 trading days. Student-t degrees of freedom are 7.23. After GJR filtering, the ARCH LM test no longer rejects (p = 0.19), but residual skewness remains (−0.40) and normality is still rejected.

**Backtests, 5,033 out-of-sample days.**

| Method | 95% exceptions (expected 251.7) | 95% Kupiec p | 99% exceptions (expected 50.3) | 99% Kupiec p | Last 250 days, 99% |
| --- | ---: | ---: | ---: | ---: | --- |
| Historical | 282 | 0.054 | 72 | 0.0039 | 7, yellow |
| Normal | 251 | 0.966 | 101 | 2.7×10⁻¹⁰ | 10, red |
| Student-t | 289 | 0.018 | 67 | 0.025 | 8, yellow |
| GARCH-t | 311 | 0.00021 | 84 | 1.3×10⁻⁵ | 7, yellow |
| GARCH-FHS | 287 | 0.025 | 69 | 0.012 | 5, yellow |
| GJR-t | 308 | 0.00042 | 84 | 1.3×10⁻⁵ | 6, yellow |
| GJR-FHS | 290 | 0.015 | 71 | 0.0058 | 4, green |

Normal 95% VaR matches the average hit rate and still fails Christoffersen independence (p = 5.6×10⁻⁵): the exceptions cluster. Every 99% method produces more exceptions than the nominal 1% over the full window. ES is also too low: the Acerbi-Szekely statistic is positive for every method, and largest for normal 99% ES (1.64).

**March 2020.** From 19 February to 23 March 2020 the book lost 14.90%. VIX closed at 82.69 on 16 March 2020. In the 39-day window from 20 February to 15 April, 99% historical VaR was breached 9 times and normal VaR 10 times. GJR-FHS was breached 6 times, after the conditional volatility forecast rose from about 1.7% to more than 8%. Conditional models react; they do not make the long-sample 99% coverage test pass.

![Normal QQ plots of daily returns](figures/fig04_qq_plots.png)

![GJR-GARCH conditional volatility](figures/fig06_garch_conditional_vol.png)

![March 2020 losses against 99% VaR](figures/fig09_covid_stress.png)

![Out-of-sample VaR exception counts](figures/fig10_backtest_summary.png)

## Limitations

- Equal weights and daily rebalancing are a model book, not a live trading inventory.
- The horizon is one day. Regulatory 10-day VaR and liquidity horizons are not estimated.
- Rolling forecasts are serially dependent, so backtest p-values are a first screen.
- GARCH is refit every five days rather than every day.
- Adjusted closes ignore bid-ask bounce.
- The Hill index depends on the tail cut-off.

## Reproduce

```bash
python3 -m pip install -r requirements.txt
python3 scripts/download_data.py   # optional refresh of the cache
make analysis                      # tables in results/, figures in figures/
make notebook                      # execute notebooks/analysis.ipynb
```

The notebook is self-contained: it installs missing packages, writes the `src/` modules if needed, and downloads prices when the cache is absent. On Kaggle, enable internet. No Kaggle dataset is required. An optional offline attachment is the pair of files in `data/`. Replace `KAGGLE_USERNAME` in `kaggle/kernel-metadata.json` before pushing.

## Skills demonstrated

- Market-risk measurement: VaR, Expected Shortfall, filtered historical simulation
- Volatility modelling with GARCH and GJR-GARCH, Student-t errors, residual diagnostics
- Out-of-sample backtesting with Kupiec, Christoffersen and Basel traffic-light rules
- Stress-period interpretation for a non-specialist risk audience
- Reproducible Python workflow with a cached public-data snapshot
