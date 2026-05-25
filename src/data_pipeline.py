"""
data_pipeline.py
Complete data ingestion, feature engineering, and signal extraction pipeline.
"""

import pandas as pd
import numpy as np
from pathlib import Path
from typing import Dict, List, Tuple
import warnings
warnings.filterwarnings('ignore')


class MarketDataLoader:
    """Loads and aligns multi-asset financial time series data."""

    ASSETS = {
        'spy': 'SPY (S&P 500)',
        'tlt': 'TLT (20+ Year Treasuries)',
        'gld': 'GLD (Gold)',
        'dxy': 'UUP (US Dollar Index)',
        'copper': 'CPER (Copper)',
        'oil': 'USO (Crude Oil)',
        'vix': 'VIXY (Volatility Proxy)'
    }

    def __init__(self, raw_dir: str = "data/raw"):
        self.raw_dir = Path(raw_dir)
        self.data = {}

    def load_all(self) -> Dict[str, pd.DataFrame]:
        """Load all asset CSV files and standardize columns."""
        for ticker, name in self.ASSETS.items():
            filepath = self.raw_dir / f"{ticker}.csv"
            if not filepath.exists():
                print(f"⚠️  Missing: {filepath}")
                continue
            df = pd.read_csv(filepath)
            df['Date'] = pd.to_datetime(df['Date'])
            df = df.sort_values('Date').reset_index(drop=True)
            df = df[['Date', 'Open', 'High', 'Low', 'Close', 'Volume']].copy()
            df.columns = ['date', 'open', 'high', 'low', 'close', 'volume']
            self.data[ticker] = df
            print(f"✅ Loaded {name}: {len(df)} rows")
        return self.data

    def align_dates(self) -> pd.DataFrame:
        """Align all assets to common trading dates."""
        if not self.data:
            self.load_all()

        # Start with SPY dates as master
        master_dates = self.data['spy']['date'].copy()
        aligned = pd.DataFrame({'date': master_dates})

        for ticker, df in self.data.items():
            df_renamed = df.rename(columns={
                'open': f'{ticker}_open',
                'high': f'{ticker}_high', 
                'low': f'{ticker}_low',
                'close': f'{ticker}_close',
                'volume': f'{ticker}_volume'
            })
            aligned = aligned.merge(df_renamed, on='date', how='inner')

        return aligned.sort_values('date').reset_index(drop=True)


class FeatureEngineer:
    """Extracts technical, cross-asset, and regime features from market data."""

    def __init__(self, df: pd.DataFrame):
        self.df = df.copy()
        self.features = pd.DataFrame({'date': df['date']})

    # ─── Technical Features ──────────────────────────────────────────────

    def _returns(self, col: str, periods: List[int] = [1, 5, 10, 21]) -> pd.DataFrame:
        """Log returns over multiple horizons."""
        out = {}
        for p in periods:
            out[f'{col}_ret_{p}d'] = np.log(self.df[col] / self.df[col].shift(p))
        return pd.DataFrame(out)

    def _volatility(self, col: str, windows: List[int] = [5, 10, 21]) -> pd.DataFrame:
        """Realized volatility (annualized)."""
        out = {}
        daily_ret = np.log(self.df[col] / self.df[col].shift(1))
        for w in windows:
            out[f'{col}_vol_{w}d'] = daily_ret.rolling(w).std() * np.sqrt(252)
        return pd.DataFrame(out)

    def _momentum(self, col: str, windows: List[int] = [5, 10, 21, 63]) -> pd.DataFrame:
        """Price momentum (normalized by recent volatility)."""
        out = {}
        for w in windows:
            mom = (self.df[col] / self.df[col].shift(w) - 1)
            vol = self.df[col].pct_change().rolling(w).std()
            out[f'{col}_mom_{w}d'] = mom / (vol + 1e-8)
        return pd.DataFrame(out)

    def _rsi(self, col: str, period: int = 14) -> pd.Series:
        """Relative Strength Index."""
        delta = self.df[col].diff()
        gain = delta.where(delta > 0, 0).rolling(period).mean()
        loss = (-delta.where(delta < 0, 0)).rolling(period).mean()
        rs = gain / (loss + 1e-8)
        return 100 - (100 / (1 + rs))

    def _bollinger(self, col: str, window: int = 20) -> pd.DataFrame:
        """Bollinger Band position (0 = lower band, 1 = upper band)."""
        ma = self.df[col].rolling(window).mean()
        std = self.df[col].rolling(window).std()
        upper = ma + 2 * std
        lower = ma - 2 * std
        pos = (self.df[col] - lower) / (upper - lower + 1e-8)
        width = (upper - lower) / ma
        return pd.DataFrame({
            f'{col}_bb_pos': pos,
            f'{col}_bb_width': width
        })

    def _atr(self, high_col: str, low_col: str, close_col: str, window: int = 14) -> pd.Series:
        """Average True Range."""
        high = self.df[high_col]
        low = self.df[low_col]
        close = self.df[close_col]
        prev_close = close.shift(1)
        tr1 = high - low
        tr2 = (high - prev_close).abs()
        tr3 = (low - prev_close).abs()
        tr = pd.concat([tr1, tr2, tr3], axis=1).max(axis=1)
        return tr.rolling(window).mean()

    # ─── Cross-Asset Features ────────────────────────────────────────────

    def _cross_asset_features(self) -> pd.DataFrame:
        """Features capturing inter-market relationships."""
        out = {}

        # Gold/Copper ratio (economic health proxy)
        out['gold_copper_ratio'] = self.df['gld_close'] / self.df['copper_close']
        out['gold_copper_ratio_z'] = (
            (out['gold_copper_ratio'] - out['gold_copper_ratio'].rolling(63).mean()) /
            out['gold_copper_ratio'].rolling(63).std()
        )

        # SPY/TLT ratio (risk-on/risk-off)
        out['spy_tlt_ratio'] = self.df['spy_close'] / self.df['tlt_close']
        out['spy_tlt_ratio_z'] = (
            (out['spy_tlt_ratio'] - out['spy_tlt_ratio'].rolling(63).mean()) /
            out['spy_tlt_ratio'].rolling(63).std()
        )

        # Oil/Gold ratio (inflation expectations)
        out['oil_gold_ratio'] = self.df['oil_close'] / self.df['gld_close']

        # Dollar impact on risk assets
        spy_ret = self.df['spy_close'].pct_change()
        dxy_ret = self.df['dxy_close'].pct_change()
        out['spy_dxy_beta'] = (
            spy_ret.rolling(21).cov(dxy_ret) / dxy_ret.rolling(21).var()
        )

        # Cross-asset correlation breakdown
        spy_ret = self.df['spy_close'].pct_change()
        tlt_ret = self.df['tlt_close'].pct_change()
        out['spy_tlt_corr_21d'] = spy_ret.rolling(21).corr(tlt_ret)
        out['spy_tlt_corr_63d'] = spy_ret.rolling(63).corr(tlt_ret)

        # Correlation regime shift (when 21d deviates from 63d)
        out['corr_regime_shift'] = (out['spy_tlt_corr_21d'] - out['spy_tlt_corr_63d']).abs()

        return pd.DataFrame(out)

    # ─── Volume & Flow Features ──────────────────────────────────────────

    def _volume_features(self) -> pd.DataFrame:
        """Volume-based features."""
        out = {}
        spy_vol = self.df['spy_volume']
        spy_close = self.df['spy_close']

        out['spy_volume_z'] = (spy_vol - spy_vol.rolling(21).mean()) / spy_vol.rolling(21).std()
        out['spy_volume_trend'] = spy_vol.rolling(5).mean() / spy_vol.rolling(21).mean()

        # Volume-price divergence
        spy_ret = spy_close.pct_change()
        out['vol_price_divergence'] = (
            spy_vol.rolling(5).mean().pct_change() - spy_ret.rolling(5).mean().abs()
        )

        # VIX volume relative to SPY volume (fear intensity)
        out['vix_spy_vol_ratio'] = self.df['vix_volume'] / spy_vol

        return pd.DataFrame(out)

    # ─── Regime Detection Features ───────────────────────────────────────

    def _regime_features(self) -> pd.DataFrame:
        """Features that detect regime changes."""
        out = {}
        spy_close = self.df['spy_close']
        vix_close = self.df['vix_close']

        # Volatility regime (VIX level categories)
        out['vix_regime'] = pd.cut(vix_close, 
                                   bins=[0, 15, 20, 25, 35, 100],
                                   labels=[0, 1, 2, 3, 4]).astype(float)

        # Volatility of volatility (VIX changes)
        vix_ret = vix_close.pct_change()
        out['vix_vol_of_vol'] = vix_ret.rolling(10).std() * np.sqrt(252)

        # Skewness of returns (tail risk)
        spy_ret = spy_close.pct_change()
        out['spy_skew_21d'] = spy_ret.rolling(21).skew()
        out['spy_kurt_21d'] = spy_ret.rolling(21).kurt()

        # Drawdown features
        rolling_max = spy_close.cummax()
        drawdown = (spy_close - rolling_max) / rolling_max
        out['spy_drawdown'] = drawdown
        out['spy_max_dd_63d'] = drawdown.rolling(63).min()

        # Acceleration (second derivative of price)
        out['spy_acceleration'] = spy_close.diff().diff()

        # Gap analysis (overnight moves)
        out['spy_gap'] = (self.df['spy_open'] - self.df['spy_close'].shift(1)) / self.df['spy_close'].shift(1)
        out['spy_gap_z'] = (out['spy_gap'] - out['spy_gap'].rolling(21).mean()) / out['spy_gap'].rolling(21).std()

        return pd.DataFrame(out)

    # ─── Build All Features ──────────────────────────────────────────────

    def build_all(self) -> pd.DataFrame:
        """Build complete feature matrix."""
        print("🔧 Building features...")

        # Technical features for each asset
        assets = ['spy', 'tlt', 'gld', 'dxy', 'copper', 'oil', 'vix']
        for asset in assets:
            close_col = f'{asset}_close'
            high_col = f'{asset}_high'
            low_col = f'{asset}_low'

            self.features = pd.concat([
                self.features,
                self._returns(close_col),
                self._volatility(close_col),
                self._momentum(close_col),
                pd.DataFrame({f'{asset}_rsi': self._rsi(close_col)}),
                self._bollinger(close_col),
                pd.DataFrame({f'{asset}_atr': self._atr(high_col, low_col, close_col)})
            ], axis=1)

        # Cross-asset, volume, regime
        self.features = pd.concat([
            self.features,
            self._cross_asset_features(),
            self._volume_features(),
            self._regime_features()
        ], axis=1)

        # Drop rows with NaN (from rolling windows)
        self.features = self.features.dropna().reset_index(drop=True)

        print(f"✅ Feature matrix: {self.features.shape[0]} rows × {self.features.shape[1]-1} features")
        return self.features


class TargetBuilder:
    """Builds prediction targets for the model."""

    def __init__(self, df: pd.DataFrame):
        self.df = df.copy()

    def build_volatility_target(self, horizon: int = 5, threshold_pct: float = 80) -> pd.DataFrame:
        """
        Target: Will realized volatility in next N days exceed historical threshold?
        This is the 'crisis' prediction target.
        """
        spy_close = self.df['spy_close']

        # Future realized volatility
        future_ret = spy_close.pct_change().shift(-1).rolling(horizon).std() * np.sqrt(252)

        # Historical volatility baseline (expanding window, min 63 days)
        hist_vol = spy_close.pct_change().expanding(min_periods=63).std() * np.sqrt(252)
        hist_vol_rolling = spy_close.pct_change().rolling(252).std() * np.sqrt(252)

        # Threshold: 80th percentile of historical volatility
        threshold = hist_vol_rolling.quantile(threshold_pct / 100)

        target = (future_ret > threshold).astype(int)

        return pd.DataFrame({
            'date': self.df['date'],
            'target_vol_spike': target,
            'future_vol': future_ret,
            'vol_threshold': threshold
        })

    def build_regime_target(self, lookback: int = 21) -> pd.DataFrame:
        """
        Target: Will the market enter a high-volatility regime?
        Defined as VIX staying above 20 for 5+ consecutive days within next 21 days.
        """
        vix = self.df['vix_close']

        # Forward-looking: in next 21 days, does VIX stay >20 for 5+ days?
        future_vix = pd.concat([
            vix.shift(-i) for i in range(1, lookback + 1)
        ], axis=1)

        high_vol_days = (future_vix > 20).sum(axis=1)
        target = (high_vol_days >= 5).astype(int)

        return pd.DataFrame({
            'date': self.df['date'],
            'target_regime_shift': target,
            'future_high_vol_days': high_vol_days
        })

    def build_drawdown_target(self, horizon: int = 21, threshold: float = -0.05) -> pd.DataFrame:
        """
        Target: Will SPY experience >5% drawdown in next 21 days?
        """
        spy = self.df['spy_close']

        # Forward max drawdown
        future_prices = pd.concat([spy.shift(-i) for i in range(1, horizon + 1)], axis=1)
        future_max = future_prices.max(axis=1)
        future_min = future_prices.min(axis=1)

        max_dd = (future_min - spy) / spy
        target = (max_dd < threshold).astype(int)

        return pd.DataFrame({
            'date': self.df['date'],
            'target_drawdown': target,
            'future_max_dd': max_dd
        })


def build_master_dataset(raw_dir: str = "data/raw", 
                         output_path: str = "data/processed/master_features.csv") -> pd.DataFrame:
    """End-to-end pipeline: load -> features -> targets -> save."""

    print("=" * 60)
    print("🚀 PROJECT SYNAPSE: Data Pipeline")
    print("=" * 60)

    # 1. Load data
    loader = MarketDataLoader(raw_dir)
    aligned = loader.align_dates()
    print(f"📊 Aligned dataset: {len(aligned)} rows, {aligned.shape[1]} columns")
    fe = FeatureEngineer(aligned)
    features = fe.build_all()

    # 3. Build targets
    tb = TargetBuilder(aligned)
    target_vol = tb.build_volatility_target(horizon=5, threshold_pct=80)
    target_regime = tb.build_regime_target(lookback=21)
    target_dd = tb.build_drawdown_target(horizon=21, threshold=-0.05)

    # 4. Merge
    master = features.merge(target_vol[['date', 'target_vol_spike']], on='date', how='inner')
    master = master.merge(target_regime[['date', 'target_regime_shift']], on='date', how='inner')
    master = master.merge(target_dd[['date', 'target_drawdown']], on='date', how='inner')

    # 5. Save
    Path(output_path).parent.mkdir(parents=True, exist_ok=True)
    master.to_csv(output_path, index=False)

    print(f" 💾 Saved to: {output_path}")
    print(f"📈 Final shape: {master.shape}")
    print(f"🎯 Target distributions:")
    for col in ['target_vol_spike', 'target_regime_shift', 'target_drawdown']:
        pos_rate = master[col].mean() * 100
        print(f"   {col}: {pos_rate:.1f}% positive")

    return master


if __name__ == "__main__":
    df = build_master_dataset()
