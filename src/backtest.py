"""Dollar-neutral portfolio construction, tranche smoothing, trailing IC weighting,
costed backtest, and statistical diagnostics."""

from __future__ import annotations

from typing import Dict

import numpy as np
import pandas as pd
from scipy.stats import spearmanr


def signals_to_weights(
    signals: pd.Series,
    quantile: float = 0.20,
    tranche_days: int = 1,
) -> pd.DataFrame:
    """Convert (date, ticker) signals into dollar-neutral unit-leverage weights.

    Each date t:
      - Top `quantile` stocks receive equal positive weights summing to +0.5.
      - Bottom `quantile` stocks receive equal negative weights summing to -0.5.
      - Cross-sections with fewer than 2 distinct finite values (e.g., all-zero cash signal)
        stay strictly flat (0.0 weight) instead of assigning arbitrary tied ranks.
    If `tranche_days > 1`, averages weights over a rolling `tranche_days` window
    (overlapping tranche rebalancing) to control daily turnover.
    """
    sig_mat = signals.unstack(level="ticker").sort_index()
    weights = pd.DataFrame(0.0, index=sig_mat.index, columns=sig_mat.columns)

    for dt, row in sig_mat.iterrows():
        valid = row.dropna()
        if valid.nunique() < 2:
            continue
        n = len(valid)
        k = max(1, int(np.floor(n * quantile)))
        if n < 2 * k:
            continue
        ranked = valid.rank(method="first")
        longs = ranked[ranked > n - k].index
        shorts = ranked[ranked <= k].index
        weights.loc[dt, longs] = 0.5 / len(longs)
        weights.loc[dt, shorts] = -0.5 / len(shorts)

    if tranche_days > 1:
        weights = weights.rolling(window=tranche_days, min_periods=1).mean()

    return weights.fillna(0.0)


def newey_west_tstat(series: pd.Series, max_lag: int = 4) -> float:
    """Compute Newey-West HAC t-statistic for the mean of an autocorrelated series."""
    x = series.dropna().to_numpy(dtype=float)
    n = len(x)
    if n < max_lag + 2:
        return np.nan
    mean_x = x.mean()
    u = x - mean_x
    gamma0 = np.dot(u, u) / n
    var = gamma0
    for lag in range(1, max_lag + 1):
        w = 1.0 - lag / (max_lag + 1.0)
        gamma_l = np.dot(u[lag:], u[:-lag]) / n
        var += 2.0 * w * gamma_l
    se = np.sqrt(max(var, 1e-16) / n)
    return float(mean_x / se)


def compute_daily_rank_ic(signals: pd.Series, targets: pd.Series) -> pd.Series:
    """Compute cross-sectional Spearman Rank IC per date."""
    df = pd.DataFrame({"sig": signals, "tgt": targets}).dropna()
    ics = {}
    for dt, grp in df.groupby(level="date"):
        if len(grp) < 5 or grp["sig"].nunique() < 2 or grp["tgt"].nunique() < 2:
            continue
        rho, _ = spearmanr(grp["sig"], grp["tgt"])
        if np.isfinite(rho):
            ics[dt] = rho
    return pd.Series(ics, name="rank_ic").sort_index()


def compute_trailing_ic_weights(
    daily_ic_df: pd.DataFrame,
    cutoff_date: pd.Timestamp,
    window_days: int = 252,
    min_ic_days: int = 63,
    all_neg_fallback: str = "flat",
) -> Dict[str, float]:
    """Compute leak-free trailing Rank-IC weights across models.

    Uses only realized daily IC rows strictly before `cutoff_date`. Callers must set
    `cutoff_date` to `test_start` shifted backward by `purge_days = horizon_days + execution_lag_days`
    trading days so unrealized forward labels never leak into ensemble weights.
    """
    cols = list(daily_ic_df.columns)
    n_models = len(cols)
    if n_models == 0:
        return {}
    if all_neg_fallback not in {"flat", "equal"}:
        raise ValueError(f"Unsupported all_neg_fallback: {all_neg_fallback!r}")

    equal_w = {c: 1.0 / n_models for c in cols}
    if daily_ic_df.empty:
        return equal_w

    past = daily_ic_df.loc[daily_ic_df.index < pd.Timestamp(cutoff_date)].sort_index()
    past = past.dropna(how="all").tail(window_days)
    if len(past) < min_ic_days:
        return equal_w

    raw: Dict[str, float] = {}
    for c in cols:
        vals = past[c].dropna()
        if vals.empty:
            raw[c] = 0.0
        else:
            m_ic = float(vals.mean())
            raw[c] = max(0.0, m_ic) if np.isfinite(m_ic) else 0.0

    total = sum(raw.values())
    if total <= 0.0:
        if all_neg_fallback == "equal":
            return equal_w
        return {c: 0.0 for c in cols}

    return {c: raw[c] / total for c in cols}


def run_backtest(
    weights: pd.DataFrame,
    exec_ret_1d: pd.Series,
    signals: pd.Series,
    targets: pd.Series,
    cost_bps: float = 5.0,
    horizon_days: int = 5,
) -> Dict:
    """Run costed daily backtest and compute signal & portfolio performance metrics."""
    ret_mat = exec_ret_1d.unstack(level="ticker").reindex_like(weights).fillna(0.0)
    w = weights.fillna(0.0)

    gross_ret = (w * ret_mat).sum(axis=1)
    turnover = w.diff().abs().sum(axis=1, min_count=1).fillna(w.abs().sum(axis=1))
    cost = (cost_bps / 10000.0) * turnover
    net_ret = gross_ret - cost

    cum_pnl = (1.0 + net_ret).cumprod() - 1.0
    running_max = (1.0 + cum_pnl).cummax()
    drawdown = (1.0 + cum_pnl) / running_max - 1.0

    ann_ret = float(net_ret.mean() * 252.0)
    ann_vol = float(net_ret.std(ddof=1) * np.sqrt(252.0))
    sharpe = ann_ret / ann_vol if ann_vol > 1e-12 else 0.0
    max_dd = float(drawdown.min())
    avg_to = float(turnover.mean())

    rank_ic = compute_daily_rank_ic(signals, targets)
    mean_ic = float(rank_ic.mean()) if len(rank_ic) else np.nan
    ic_std = float(rank_ic.std(ddof=1)) if len(rank_ic) > 1 else np.nan
    icir_ann = (mean_ic / ic_std) * np.sqrt(252.0) if (ic_std and ic_std > 1e-12) else np.nan
    nw_tstat = newey_west_tstat(rank_ic, max_lag=max(1, horizon_days - 1))

    return {
        "daily_net_ret": net_ret,
        "cum_pnl": cum_pnl,
        "daily_turnover": turnover,
        "rank_ic_series": rank_ic,
        "mean_rank_ic": mean_ic,
        "icir_ann": icir_ann,
        "nw_tstat": nw_tstat,
        "ann_return": ann_ret,
        "ann_vol": ann_vol,
        "sharpe_net": sharpe,
        "max_drawdown": max_dd,
        "avg_daily_turnover": avg_to,
    }
