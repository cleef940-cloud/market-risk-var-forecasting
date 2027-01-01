# Data snapshot

`etf_adjusted_close.csv` holds daily split- and dividend-adjusted closing prices for SPY, TLT, GLD and EFA from 3 January 2005 through 31 December 2026 (5,534 sessions). Prices were downloaded with `yfinance` from Yahoo Finance.

`vixcls_fred.csv` is the CBOE Volatility Index (VIXCLS) from FRED, Federal Reserve Bank of St. Louis: https://fred.stlouisfed.org/series/VIXCLS

The ETF file is a reproducibility cache. Yahoo Finance data remain subject to Yahoo's terms of use; the snapshot is included so the notebook can be rerun if a live download fails. Redistribute the live series from the original source when those terms require it.

Refresh the cache with:

```bash
python scripts/download_data.py
```
