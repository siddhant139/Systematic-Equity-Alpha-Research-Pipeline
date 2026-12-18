"""Vectorized alpha feature engineering and cross-sectional normalization."""

from __future__ import annotations

from typing import List

import numpy as np
import pandas as pd
from scipy.stats import norm

FEATURE_COLS: List[str] = [
    "rev_1d",
    "rev_5d",
    "mom_21d",
    "mom_63d",
    "mom_126d_skip21",
    "sharpe_21d",
    "vol_21d",
    "vol_ratio",
    "vol_shock_20d",
    "amihud_21d",
    "hl_range_5d",
    "close_loc_5d",
]

RISK_FACTOR_COLS: List[str] = [
    "beta_63d",
    "vol_21d_raw",
    "log_dollar_vol_21d",
]


def build_features(panel: pd.DataFrame, spy_ret: pd.Series) -> pd.DataFrame:
    """Compute 12 backward-looking alpha signals and 3 risk-factor proxies."""
    df = panel.copy().sort_index()
    df.loc[df["volume"] <= 0, "volume"] = np.nan
    df.loc[df["close"] <= 0, "close"] = np.nan
    df["dollar_vol"] = df["close"] * df["volume"]

    grp = df.groupby(level="ticker", group_keys=False)

    prev_close = grp["close"].shift(1)
    daily_ret = df["close"] / prev_close - 1.0
    log_ret = np.log(df["close"] / prev_close)

    # 1. Reversal
    df["rev_1d"] = -log_ret
    df["rev_5d"] = -grp["close"].transform(lambda s: np.log(s / s.shift(5)))

    # 2. Momentum
    df["mom_21d"] = grp["close"].transform(lambda s: s / s.shift(21) - 1.0)
    df["mom_63d"] = grp["close"].transform(lambda s: s / s.shift(63) - 1.0)
    df["mom_126d_skip21"] = grp["close"].transform(lambda s: s.shift(21) / s.shift(126) - 1.0)

    # 3. Volatility & Vol-adjusted
    vol_5d = daily_ret.groupby(level="ticker").transform(lambda s: s.rolling(5, min_periods=5).std())
    vol_21d = daily_ret.groupby(level="ticker").transform(lambda s: s.rolling(21, min_periods=15).std())
    vol_63d = daily_ret.groupby(level="ticker").transform(lambda s: s.rolling(63, min_periods=40).std())

    df["vol_21d"] = vol_21d
    df["vol_21d_raw"] = vol_21d
    df["sharpe_21d"] = df["mom_21d"] / (vol_21d * np.sqrt(21.0) + 1e-8)
    df["vol_ratio"] = vol_5d / (vol_63d + 1e-8)

    # 4. Volume & Liquidity
    avg_vol_20d = grp["volume"].transform(lambda s: s.rolling(20, min_periods=10).mean())
    vol_ratio_raw = (df["volume"] / (avg_vol_20d + 1e-8)).clip(lower=1e-4, upper=1e4)
    df["vol_shock_20d"] = np.log(vol_ratio_raw)

    amihud_daily = (daily_ret.abs() / (df["dollar_vol"] + 1e-8)).clip(upper=1e2)
    df["amihud_21d"] = amihud_daily.groupby(level="ticker").transform(
        lambda s: s.rolling(21, min_periods=10).mean()
    )
    avg_dv_21d = grp["dollar_vol"].transform(lambda s: s.rolling(21, min_periods=10).mean())
    df["log_dollar_vol_21d"] = np.log(avg_dv_21d.clip(lower=1.0))

    # 5. Intraday / Microstructure proxies
    hl_range = (df["high"] - df["low"]) / (df["close"] + 1e-8)
    close_loc = (df["close"] - df["low"]) / ((df["high"] - df["low"]) + 1e-8)
    df["hl_range_5d"] = hl_range.groupby(level="ticker").transform(lambda s: s.rolling(5, min_periods=3).mean())
    df["close_loc_5d"] = close_loc.groupby(level="ticker").transform(lambda s: s.rolling(5, min_periods=3).mean())

    # 6. Rolling 63-day Market Beta vs SPY (strictly backward-looking)
    spy_aligned = spy_ret.reindex(df.index.get_level_values("date")).to_numpy()
    df["_ret"] = daily_ret
    df["_spy"] = spy_aligned
    df["_ret_spy"] = df["_ret"] * df["_spy"]

    g = df.groupby(level="ticker", group_keys=False)
    mean_r = g["_ret"].transform(lambda s: s.rolling(63, min_periods=40).mean())
    mean_s = g["_spy"].transform(lambda s: s.rolling(63, min_periods=40).mean())
    mean_rs = g["_ret_spy"].transform(lambda s: s.rolling(63, min_periods=40).mean())
    var_s = g["_spy"].transform(lambda s: s.rolling(63, min_periods=40).var(ddof=0))
    df["beta_63d"] = (mean_rs - mean_r * mean_s) / (var_s + 1e-8)

    df = df.drop(columns=["_ret", "_spy", "_ret_spy"])
    return df


def _rank_gauss_series(s: pd.Series) -> pd.Series:
    """Winsorize at [1%, 99%] then map midpoint ranks (rank - 0.5) / N through norm.ppf."""
    valid = s.replace([np.inf, -np.inf], np.nan).dropna()
    n = len(valid)
    if n < 3:
        return pd.Series(0.0, index=s.index)
    lo, hi = valid.quantile(0.01), valid.quantile(0.99)
    clipped = valid.clip(lower=lo, upper=hi)
    ranks = clipped.rank(method="average")
    u = (ranks - 0.5) / n
    gauss = pd.Series(norm.ppf(u), index=valid.index)
    return gauss.reindex(s.index).fillna(0.0)


def cross_sectional_normalize(df: pd.DataFrame, cols: List[str]) -> pd.DataFrame:
    """Apply per-date winsorization and Gaussian-rank normalization to feature columns."""
    out = df.copy()
    for col in cols:
        out[col] = out.groupby(level="date", group_keys=False)[col].transform(_rank_gauss_series)
    return out
