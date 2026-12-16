"""Download daily prices once and keep them in data/raw/prices.csv so every run
(and anyone cloning the repo) uses exactly the same data."""
from __future__ import annotations

from pathlib import Path

import pandas as pd

# name -> Yahoo ticker
ASSETS = {
    "spy": "SPY",    # S&P 500
    "vix": "^VIX",   # implied volatility index
    "tlt": "TLT",    # long-dated US treasuries
    "gld": "GLD",    # gold
    "uup": "UUP",    # US dollar
    "uso": "USO",    # crude oil
}
START = "2008-01-01"
RAW = Path(__file__).resolve().parent.parent / "data" / "raw" / "prices.csv"


def download(start: str = START, end: str | None = None) -> pd.DataFrame:
    import yfinance as yf

    raw = yf.download(list(ASSETS.values()), start=start, end=end, auto_adjust=True, progress=False)
    close = raw["Close"].rename(columns={v: k for k, v in ASSETS.items()})
    high = raw["High"]["SPY"].rename("spy_high")
    low = raw["Low"]["SPY"].rename("spy_low")
    df = pd.concat([close[list(ASSETS)], high, low], axis=1).dropna()
    df.index.name = "date"
    return df


def load(refresh: bool = False) -> pd.DataFrame:
    if refresh or not RAW.exists():
        RAW.parent.mkdir(parents=True, exist_ok=True)
        download().round(4).to_csv(RAW)
    return pd.read_csv(RAW, index_col="date", parse_dates=True)
