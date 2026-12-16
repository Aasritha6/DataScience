"""Features and target.

Rule for every feature: the value on day t uses prices up to and including day t,
nothing later. tests/test_no_leakage.py checks this by truncating the data and
confirming past feature values don't change.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

TRADING_DAYS = 252


def realized_vol(returns: pd.Series, window: int) -> pd.Series:
    return returns.rolling(window).std() * np.sqrt(TRADING_DAYS)


def rsi(close: pd.Series, window: int = 14) -> pd.Series:
    delta = close.diff()
    gain = delta.clip(lower=0).ewm(alpha=1 / window, adjust=False).mean()
    loss = (-delta.clip(upper=0)).ewm(alpha=1 / window, adjust=False).mean()
    return 100 - 100 / (1 + gain / loss)


def expanding_percentile(s: pd.Series, min_periods: int = 252) -> pd.Series:
    """Where today's value ranks among all values seen so far (0-1)."""
    return s.expanding(min_periods).rank(pct=True)


def absorption_ratio(returns: pd.DataFrame, window: int = 63, k: int = 1) -> pd.Series:
    """Share of cross-asset variance explained by the top-k principal component
    (Kritzman et al., 2011). Rises when assets start moving together, which tends
    to happen when markets are fragile."""
    out = pd.Series(np.nan, index=returns.index)
    values = returns.values
    for end in range(window, len(returns) + 1):
        block = values[end - window:end]
        eig = np.linalg.eigvalsh(np.corrcoef(block, rowvar=False))
        out.iloc[end - 1] = eig[-k:].sum() / eig.sum()
    return out


def build_features(prices: pd.DataFrame) -> pd.DataFrame:
    rets = np.log(prices[["spy", "tlt", "gld", "uup", "uso"]]).diff()
    spy = prices["spy"]
    f = pd.DataFrame(index=prices.index)

    # SPY volatility at several horizons and how they compare
    for w in (5, 10, 21, 63):
        f[f"spy_vol_{w}d"] = realized_vol(rets["spy"], w)
    f["vol_ratio_5_63"] = f["spy_vol_5d"] / f["spy_vol_63d"]
    f["spy_vol_21d_pctile"] = expanding_percentile(f["spy_vol_21d"])
    # Parkinson range-based vol uses the day's high/low, so it reacts faster than close-to-close
    hl = np.log(prices["spy_high"] / prices["spy_low"]) ** 2 / (4 * np.log(2))
    f["spy_range_vol_10d"] = np.sqrt(hl.rolling(10).mean() * TRADING_DAYS)

    # SPY trend and stress
    for w in (5, 21, 63):
        f[f"spy_ret_{w}d"] = spy.pct_change(w)
    f["spy_drawdown_252d"] = spy / spy.rolling(252, min_periods=21).max() - 1
    f["spy_rsi_14"] = rsi(spy)
    f["spy_dist_ma50"] = spy / spy.rolling(50).mean() - 1

    # VIX: level, where it sits historically, and implied minus realized vol
    vix = prices["vix"]
    f["vix"] = vix
    f["vix_pctile"] = expanding_percentile(vix)
    f["vix_change_5d"] = vix.pct_change(5)
    f["vix_minus_rv21"] = vix / 100 - f["spy_vol_21d"]

    # Other assets: flight to safety, dollar, oil shocks
    for a in ("tlt", "gld", "uup", "uso"):
        f[f"{a}_ret_21d"] = prices[a].pct_change(21)
        f[f"{a}_vol_21d"] = realized_vol(rets[a], 21)
    f["corr_spy_tlt_63d"] = rets["spy"].rolling(63).corr(rets["tlt"])
    f["corr_spy_gld_63d"] = rets["spy"].rolling(63).corr(rets["gld"])
    f["absorption_ratio_63d"] = absorption_ratio(rets.dropna()).reindex(f.index)
    f["absorption_ratio_change_21d"] = f["absorption_ratio_63d"].diff(21)
    return f


def build_target(prices: pd.DataFrame, horizon: int = 5, pct: float = 0.8) -> pd.Series:
    """1 if SPY's realized vol over the NEXT `horizon` days is above the 80th percentile
    of all `horizon`-day realized vols seen up to today.

    Two things the earlier version got wrong:
      - forward vol must use returns t+1..t+horizon only. `rets.shift(-1).rolling(5)`
        mixes four past returns with one future one, so it mostly re-labels the
        current 5-day vol and makes the problem look easy.
      - the threshold must only use the past. A full-sample quantile leaks the
        future distribution into every label.
    """
    rets = np.log(prices["spy"]).diff()
    vol = realized_vol(rets, horizon)               # vol of t-horizon+1..t
    future_vol = vol.shift(-horizon)                # vol of t+1..t+horizon
    threshold = vol.expanding(252).quantile(pct)    # known at t
    y = (future_vol > threshold).astype(float)
    y[future_vol.isna() | threshold.isna()] = np.nan
    return y.rename("target")
