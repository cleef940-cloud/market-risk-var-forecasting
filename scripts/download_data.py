#!/usr/bin/env python3
"""Refresh the committed price and VIX snapshots."""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.data import download_prices, load_vix  # noqa: E402


def main() -> None:
    prices, source = download_prices(prefer_cache=False, save_cache=True)
    vix = load_vix(prefer_cache=False)
    print(f"prices source={source} rows={len(prices)} start={prices.index.min().date()} end={prices.index.max().date()}")
    print(f"vix rows={len(vix)} start={vix.index.min().date()} end={vix.index.max().date()}")


if __name__ == "__main__":
    main()
