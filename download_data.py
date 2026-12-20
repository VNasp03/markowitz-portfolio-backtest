"""Download real daily adjusted close prices for a 5-ETF multi-asset universe.

Universe:
  - SPY : US Equities (S&P 500)
  - VGK : European Equities (FTSE Developed Europe)
  - EEM : Emerging Markets Equities (MSCI EM)
  - IEF : US 7-10Y Treasury Bonds
  - GLD : Gold

Saves aligned daily adjusted close prices to ./data/etf_prices.csv so all
optimization and backtesting runs reproducibly offline.
"""

from __future__ import annotations

import json
import urllib.request
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd

BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / "data"
OUT_CSV = DATA_DIR / "etf_prices.csv"

TICKERS = ["SPY", "VGK", "EEM", "IEF", "GLD"]
START_TS = int(datetime(2016, 1, 1, tzinfo=timezone.utc).timestamp())
END_TS = int(datetime(2026, 12, 19, tzinfo=timezone.utc).timestamp())


def fetch_yahoo_adjclose(ticker: str) -> pd.Series:
    url = (
        f"https://query1.finance.yahoo.com/v8/finance/chart/{ticker}"
        f"?period1={START_TS}&period2={END_TS}&interval=1d&events=div%2Csplits"
    )
    req = urllib.request.Request(
        url,
        headers={"User-Agent": "Mozilla/5.0 (compatible; PortfolioResearch/1.0)"},
    )
    with urllib.request.urlopen(req, timeout=20) as resp:
        payload = json.loads(resp.read().decode("utf-8"))

    result = payload["chart"]["result"][0]
    timestamps = result["timestamp"]
    adjclose = result["indicators"]["adjclose"][0]["adjclose"]
    dates = pd.to_datetime(timestamps, unit="s", utc=True).normalize().tz_localize(None)
    s = pd.Series(adjclose, index=dates, name=ticker, dtype="float64")
    s = s[~s.index.duplicated(keep="last")].dropna()
    return s


def main() -> None:
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    series_list = []
    for ticker in TICKERS:
        print(f"Fetching {ticker}...")
        s = fetch_yahoo_adjclose(ticker)
        print(f"  {ticker}: {len(s)} trading days ({s.index.min().date()} -> {s.index.max().date()})")
        series_list.append(s)

    df = pd.concat(series_list, axis=1, join="inner").sort_index()
    df.index.name = "Date"
    df.to_csv(OUT_CSV)
    print(f"\nSaved {len(df)} aligned trading days to {OUT_CSV}")
    print(f"Range: {df.index.min().date()} -> {df.index.max().date()}")


if __name__ == "__main__":
    main()
