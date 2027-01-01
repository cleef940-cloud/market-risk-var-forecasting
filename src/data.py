"""Download and cache daily prices for the model portfolio."""

from __future__ import annotations

import io
import time
from pathlib import Path
from typing import Iterable

import pandas as pd
import requests

TICKERS = ("SPY", "TLT", "GLD", "EFA")
START = "2005-01-01"
END = "2027-01-01"
CACHE_NAME = "etf_adjusted_close.csv"
VIX_NAME = "vixcls_fred.csv"
GITHUB_CACHE = (
    "https://raw.githubusercontent.com/cleef940-cloud/"
    "market-risk-var-forecasting/main/data/etf_adjusted_close.csv"
)
GITHUB_VIX = (
    "https://raw.githubusercontent.com/cleef940-cloud/"
    "market-risk-var-forecasting/main/data/vixcls_fred.csv"
)
FRED_VIX = "https://fred.stlouisfed.org/graph/fredgraph.csv?id=VIXCLS"
YAHOO_CHART = (
    "https://query1.finance.yahoo.com/v8/finance/chart/{ticker}"
    "?period1={period1}&period2={period2}&interval=1d&events=div%7Csplit"
)
STOOQ = "https://stooq.com/q/d/l/?s={ticker}.us&i=d"
HEADERS = {"User-Agent": "Mozilla/5.0 (compatible; market-risk-research/1.0)"}


def project_root() -> Path:
    here = Path(__file__).resolve()
    for candidate in [here.parent.parent, Path.cwd(), Path.cwd().parent]:
        if (candidate / "data").exists() or (candidate / "notebooks").exists():
            return candidate
    return Path.cwd()


def cache_path(name: str = CACHE_NAME) -> Path:
    return project_root() / "data" / name


def _clean_price_frame(frame: pd.DataFrame) -> pd.DataFrame:
    out = frame.copy()
    out.index = pd.to_datetime(out.index).tz_localize(None).normalize()
    out = out.sort_index()
    out = out[~out.index.duplicated(keep="last")]
    out = out.apply(pd.to_numeric, errors="coerce")
    out = out.dropna(how="any")
    missing = [c for c in TICKERS if c not in out.columns]
    if missing:
        raise ValueError(f"Price panel is missing tickers: {missing}")
    out = out.loc[:, list(TICKERS)]
    if len(out) < 1000:
        raise ValueError(f"Price panel is too short: {len(out)} rows")
    return out


def load_cached_prices(path: Path | None = None) -> pd.DataFrame:
    path = path or cache_path()
    frame = pd.read_csv(path, parse_dates=["Date"], index_col="Date")
    return _clean_price_frame(frame)


def _download_yfinance(tickers: Iterable[str], start: str, end: str) -> pd.DataFrame:
    import yfinance as yf

    series = {}
    for ticker in tickers:
        last_error = None
        for _ in range(4):
            try:
                hist = yf.Ticker(ticker).history(
                    start=start, end=end, auto_adjust=True, actions=False
                )
                if hist is None or hist.empty:
                    raise RuntimeError(f"empty history for {ticker}")
                close = hist["Close"].copy()
                close.index = pd.to_datetime(close.index).tz_localize(None).normalize()
                close.name = ticker
                series[ticker] = close
                last_error = None
                break
            except Exception as exc:  # noqa: BLE001 - fallback path
                last_error = exc
                time.sleep(1.5)
        if last_error is not None:
            raise RuntimeError(f"yfinance failed for {ticker}: {last_error}") from last_error
    return _clean_price_frame(pd.concat(series.values(), axis=1))


def _download_yahoo_chart(tickers: Iterable[str], start: str, end: str) -> pd.DataFrame:
    period1 = int(pd.Timestamp(start, tz="UTC").timestamp())
    period2 = int(pd.Timestamp(end, tz="UTC").timestamp())
    series = {}
    for ticker in tickers:
        url = YAHOO_CHART.format(ticker=ticker, period1=period1, period2=period2)
        response = requests.get(url, timeout=30, headers=HEADERS)
        response.raise_for_status()
        payload = response.json()["chart"]["result"][0]
        stamps = pd.to_datetime(payload["timestamp"], unit="s", utc=True).tz_convert(None)
        adj = payload["indicators"].get("adjclose", [{}])[0].get("adjclose")
        close = adj if adj is not None else payload["indicators"]["quote"][0]["close"]
        series[ticker] = pd.Series(close, index=stamps, name=ticker)
    return _clean_price_frame(pd.concat(series.values(), axis=1))


def _download_stooq(tickers: Iterable[str], start: str, end: str) -> pd.DataFrame:
    series = {}
    start_ts, end_ts = pd.Timestamp(start), pd.Timestamp(end)
    for ticker in tickers:
        url = STOOQ.format(ticker=ticker.lower())
        response = requests.get(url, timeout=30, headers=HEADERS)
        response.raise_for_status()
        frame = pd.read_csv(io.StringIO(response.text))
        if "Date" not in frame.columns or "Close" not in frame.columns:
            raise RuntimeError(f"Unexpected Stooq payload for {ticker}")
        close = frame.set_index(pd.to_datetime(frame["Date"]))["Close"]
        close = close.loc[(close.index >= start_ts) & (close.index < end_ts)]
        close.name = ticker
        series[ticker] = close
    return _clean_price_frame(pd.concat(series.values(), axis=1))


def _download_github_cache() -> pd.DataFrame:
    response = requests.get(GITHUB_CACHE, timeout=30, headers=HEADERS)
    response.raise_for_status()
    frame = pd.read_csv(io.StringIO(response.text), parse_dates=["Date"], index_col="Date")
    return _clean_price_frame(frame)


def download_prices(
    start: str = START,
    end: str = END,
    prefer_cache: bool = False,
    save_cache: bool = True,
) -> tuple[pd.DataFrame, str]:
    """Return adjusted closes and the source label that succeeded."""
    errors: list[str] = []
    local = cache_path()

    if prefer_cache and local.exists():
        return load_cached_prices(local), "local-cache"

    loaders = [
        ("yfinance", lambda: _download_yfinance(TICKERS, start, end)),
        ("yahoo-chart", lambda: _download_yahoo_chart(TICKERS, start, end)),
        ("stooq", lambda: _download_stooq(TICKERS, start, end)),
        ("github-cache", _download_github_cache),
    ]
    if local.exists():
        loaders.append(("local-cache", lambda: load_cached_prices(local)))

    for name, loader in loaders:
        try:
            prices = loader()
            if save_cache:
                local.parent.mkdir(parents=True, exist_ok=True)
                prices.to_csv(local, index_label="Date", float_format="%.6f")
            return prices, name
        except Exception as exc:  # noqa: BLE001 - try next source
            errors.append(f"{name}: {exc}")

    raise RuntimeError("All price sources failed:\n" + "\n".join(errors))


def load_vix(prefer_cache: bool = False) -> pd.Series:
    local = cache_path(VIX_NAME)
    errors: list[str] = []

    def _from_frame(frame: pd.DataFrame) -> pd.Series:
        cols = {c.lower(): c for c in frame.columns}
        date_col = cols.get("date") or cols.get("observation_date") or frame.columns[0]
        value_col = cols.get("vixcls") or frame.columns[1]
        out = frame[[date_col, value_col]].copy()
        out.columns = ["Date", "VIXCLS"]
        out["Date"] = pd.to_datetime(out["Date"])
        out["VIXCLS"] = pd.to_numeric(out["VIXCLS"], errors="coerce")
        series = out.dropna().set_index("Date")["VIXCLS"].sort_index()
        series.name = "VIXCLS"
        return series

    if prefer_cache and local.exists():
        return _from_frame(pd.read_csv(local))

    for name, loader in [
        ("fred", lambda: pd.read_csv(FRED_VIX)),
        ("local-cache", lambda: pd.read_csv(local) if local.exists() else (_ for _ in ()).throw(FileNotFoundError(local))),
        ("github-cache", lambda: pd.read_csv(GITHUB_VIX)),
    ]:
        try:
            series = _from_frame(loader())
            local.parent.mkdir(parents=True, exist_ok=True)
            series.rename("VIXCLS").to_csv(local, index_label="Date", header=True)
            return series
        except Exception as exc:  # noqa: BLE001
            errors.append(f"{name}: {exc}")
    raise RuntimeError("All VIX sources failed:\n" + "\n".join(errors))
