"""Offline unit tests verifying zero lookahead bias, purge/embargo gaps,
factor-neutralization orthogonality (predictions & targets with NaNs),
trailing IC weighting hygiene, exact backtest accounting, Newey-West HAC
t-stats, flat-cash handling, and dirty real-world market data resilience."""

from __future__ import annotations

import numpy as np
import pandas as pd

from src.backtest import (
    compute_trailing_ic_weights,
    newey_west_tstat,
    run_backtest,
    signals_to_weights,
)
from src.data import _extract_ticker_ohlcv, build_universe_and_targets, generate_synthetic_panel
from src.features import FEATURE_COLS, RISK_FACTOR_COLS, build_features, cross_sectional_normalize
from src.models import neutralize_predictions
from src.splits import purged_walk_forward_splits


def test_no_lookahead_features() -> None:
    """Perturbing future prices (t > t0) by +500% must leave features at t <= t0 identical."""
    panel, spy_ret = generate_synthetic_panel(n_tickers=12, n_days=220, seed=7)
    dates = panel.index.get_level_values("date").unique().sort_values()
    t0 = dates[150]

    feat_orig = cross_sectional_normalize(build_features(panel, spy_ret), FEATURE_COLS)

    panel_pert = panel.copy()
    future_mask = panel_pert.index.get_level_values("date") > t0
    panel_pert.loc[future_mask, ["open", "high", "low", "close"]] *= 6.0
    panel_pert.loc[future_mask, "volume"] *= 3.0
    panel_pert["dollar_vol"] = panel_pert["close"] * panel_pert["volume"]
    spy_pert = spy_ret.copy()
    spy_pert.loc[spy_pert.index > t0] *= 5.0

    feat_pert = cross_sectional_normalize(build_features(panel_pert, spy_pert), FEATURE_COLS)

    past_mask = feat_orig.index.get_level_values("date") <= t0
    pd.testing.assert_frame_equal(
        feat_orig.loc[past_mask, FEATURE_COLS],
        feat_pert.loc[past_mask, FEATURE_COLS],
        check_exact=False,
        rtol=1e-12,
        atol=1e-12,
    )


def test_purge_and_embargo_gaps() -> None:
    """Every walk-forward fold must enforce gap > purge trading days between train and test."""
    dates = pd.bdate_range("2020-01-01", periods=700)
    purge = 6
    embargo = 5
    splits = list(purged_walk_forward_splits(dates, train_len=252, test_len=63, purge=purge, embargo=embargo))
    assert len(splits) > 0

    date_to_pos = {d: i for i, d in enumerate(dates)}
    for train_d, test_d in splits:
        gap = date_to_pos[test_d.min()] - date_to_pos[train_d.max()]
        assert gap > purge, f"Expected gap > {purge}, got {gap}"


def test_neutralization_orthogonality() -> None:
    """Neutralized predictions must have near-zero correlation with all risk factors & sectors."""
    panel, spy_ret = generate_synthetic_panel(n_tickers=25, n_days=120, seed=11)
    feat = build_features(panel, spy_ret).dropna(subset=RISK_FACTOR_COLS)
    rng = np.random.default_rng(11)
    raw_preds = pd.Series(rng.normal(size=len(feat)), index=feat.index, name="raw")

    neut = neutralize_predictions(raw_preds, feat, feat["sector"], RISK_FACTOR_COLS)

    for dt, grp in feat.groupby(level="date"):
        y_n = neut.loc[grp.index].to_numpy()
        if np.std(y_n) < 1e-12:
            continue
        for col in RISK_FACTOR_COLS:
            f_vals = grp[col].to_numpy()
            corr = np.corrcoef(y_n, f_vals)[0, 1]
            assert abs(corr) < 1e-6, f"Residual correlation {corr} too high for {col} on {dt}"
        for sec, s_grp in grp.groupby("sector"):
            sec_mean = neut.loc[s_grp.index].mean()
            assert abs(sec_mean) < 1e-6, f"Sector {sec} mean {sec_mean} not zero on {dt}"


def test_target_neutralization_nan_and_orthogonality() -> None:
    """NaNs in targets must stay NaN (never become 0.0), while finite rows stay orthogonal."""
    panel, spy_ret = generate_synthetic_panel(n_tickers=25, n_days=120, seed=21)
    feat = build_features(panel, spy_ret).dropna(subset=RISK_FACTOR_COLS)
    rng = np.random.default_rng(21)
    target = pd.Series(rng.normal(size=len(feat)), index=feat.index, name="target_y")

    # Inject NaNs at scattered rows plus an entire low-count date
    nan_idx = target.index[::7]
    target.loc[nan_idx] = np.nan
    last_dt = feat.index.get_level_values("date").unique()[-1]
    last_dt_idx = feat.loc[feat.index.get_level_values("date") == last_dt].index
    target.loc[last_dt_idx[3:]] = np.nan  # only 3 valid rows -> below threshold 5

    t_neut = neutralize_predictions(target, feat, feat["sector"], RISK_FACTOR_COLS, out_name="target_y_neut")
    assert t_neut.name == "target_y_neut"
    assert t_neut.loc[nan_idx].isna().all()
    assert t_neut.loc[last_dt_idx].isna().all()

    for dt, grp in feat.groupby(level="date"):
        if dt == last_dt:
            continue
        y_sub = t_neut.loc[grp.index]
        valid = y_sub.notna()
        y_v = y_sub[valid].to_numpy()
        if len(y_v) < 5 or np.std(y_v) < 1e-12:
            continue
        f_sub = grp.loc[y_sub[valid].index]
        for col in RISK_FACTOR_COLS:
            corr = np.corrcoef(y_v, f_sub[col].to_numpy())[0, 1]
            assert abs(corr) < 1e-6, f"Target residual corr {corr} too high for {col} on {dt}"
        for sec, s_grp in f_sub.groupby("sector"):
            sec_mean = y_sub.loc[s_grp.index].mean()
            assert abs(sec_mean) < 1e-6, f"Target sector {sec} mean {sec_mean} not zero on {dt}"


def test_trailing_ic_weights_no_lookahead_and_clipping() -> None:
    """Trailing IC weights must ignore dates >= cutoff, clip negatives to 0, and honor fallbacks."""
    dates = pd.bdate_range("2023-01-02", periods=100)
    cutoff = dates[70]
    ic_df = pd.DataFrame(
        {
            "ridge": -0.02,
            "lgbm": 0.03,
        },
        index=dates,
    )

    # Positive vs negative clipping
    w1 = compute_trailing_ic_weights(ic_df, cutoff_date=cutoff, window_days=252, min_ic_days=63)
    assert w1 == {"ridge": 0.0, "lgbm": 1.0}

    # Perturbing dates >= cutoff must leave weights identical
    ic_pert = ic_df.copy()
    ic_pert.loc[ic_pert.index >= cutoff, "ridge"] = 0.99
    ic_pert.loc[ic_pert.index >= cutoff, "lgbm"] = -0.99
    w2 = compute_trailing_ic_weights(ic_pert, cutoff_date=cutoff, window_days=252, min_ic_days=63)
    assert w2 == w1

    # Cold start (< min_ic_days) falls back to equal weights
    w_cold = compute_trailing_ic_weights(ic_df, cutoff_date=dates[30], window_days=252, min_ic_days=63)
    assert w_cold == {"ridge": 0.5, "lgbm": 0.5}

    # All-negative fallback: "flat" vs "equal"
    ic_neg = pd.DataFrame({"ridge": -0.01, "lgbm": -0.02}, index=dates)
    assert compute_trailing_ic_weights(ic_neg, cutoff, 252, 63, "flat") == {"ridge": 0.0, "lgbm": 0.0}
    assert compute_trailing_ic_weights(ic_neg, cutoff, 252, 63, "equal") == {"ridge": 0.5, "lgbm": 0.5}


def test_horizon_sweep_purge_and_flat_weights() -> None:
    """Each horizon h must enforce non-overlapping labels (train_end + lag + h < test_start),
    and all-zero signals must produce strictly flat 0.0 weights."""
    dates = pd.bdate_range("2020-01-01", periods=800)
    date_to_pos = {d: i for i, d in enumerate(dates)}
    lag = 1
    for h in [5, 10, 21]:
        purge = h + lag
        splits = list(purged_walk_forward_splits(dates, train_len=252, test_len=63, purge=purge, embargo=5))
        assert len(splits) > 0
        for tr_d, te_d in splits:
            last_train_label_pos = date_to_pos[tr_d.max()] + lag + h
            assert last_train_label_pos < date_to_pos[te_d.min()], (
                f"Label overlap for h={h}: label end {last_train_label_pos} >= test start {date_to_pos[te_d.min()]}"
            )

    # All-zero cross-section (flat cash signal) must stay strictly 0.0
    s_dates = pd.bdate_range("2024-01-02", periods=3)
    idx = pd.MultiIndex.from_product([s_dates, ["A", "B", "C", "D", "E"]], names=["date", "ticker"])
    zero_sig = pd.Series(0.0, index=idx)
    w = signals_to_weights(zero_sig, quantile=0.20, tranche_days=5)
    assert np.allclose(w.to_numpy(), 0.0)


def test_backtest_accounting() -> None:
    """Verify dollar neutrality, unit gross leverage, exact turnover, and cost deduction."""
    dates = pd.bdate_range("2024-01-02", periods=3)
    tickers = ["A", "B", "C", "D", "E"]
    idx = pd.MultiIndex.from_product([dates, tickers], names=["date", "ticker"])

    sig_vals = [
        -2, -1, 0, 1, 2,
         2,  1, 0, -1, -2,
         2,  1, 0, -1, -2,
    ]
    signals = pd.Series(sig_vals, index=idx, dtype=float)
    ret_vals = [
        0.00, 0.00, 0.00, 0.00, 0.02,
        0.04, 0.00, 0.00, 0.00, 0.00,
        0.02, 0.00, 0.00, 0.00, -0.02,
    ]
    exec_ret = pd.Series(ret_vals, index=idx, dtype=float)

    w = signals_to_weights(signals, quantile=0.20, tranche_days=1)
    assert np.allclose(w.sum(axis=1), 0.0)
    assert np.allclose(w.abs().sum(axis=1), 1.0)

    res = run_backtest(w, exec_ret, signals, exec_ret, cost_bps=10.0, horizon_days=1)
    expected_net = np.array([0.01 - 0.001 * 1.0, 0.02 - 0.001 * 2.0, 0.02 - 0.0])
    assert np.allclose(res["daily_net_ret"].to_numpy(), expected_net, atol=1e-12)


def test_newey_west_autocorrelation_adjustment() -> None:
    """On a positively autocorrelated series, Newey-West t-stat must be smaller than naive t-stat."""
    rng = np.random.default_rng(123)
    eps = rng.normal(0.02, 0.05, size=400)
    s = pd.Series(eps).rolling(5).mean().dropna()
    naive_t = float(s.mean() / (s.std(ddof=1) / np.sqrt(len(s))))
    nw_t = newey_west_tstat(s, max_lag=4)
    assert np.isfinite(nw_t) and 0 < nw_t < naive_t


def test_dirty_real_world_data_edge_cases() -> None:
    """Simulate real-world market glitches: zero-volume halts, missing bars, late IPO,
    early delisting, sub-$5 penny drop, and both yfinance MultiIndex layouts."""
    panel, spy_ret = generate_synthetic_panel(n_tickers=15, n_days=180, seed=99)
    dates = panel.index.get_level_values("date").unique().sort_values()

    panel.loc[(dates[50:55], "SYN000"), "volume"] = 0.0
    panel.loc[(dates[80:], "SYN001"), "close"] = 2.5
    drop_ipo = (panel.index.get_level_values("ticker") == "SYN002") & (panel.index.get_level_values("date") < dates[90])
    drop_delist = (panel.index.get_level_values("ticker") == "SYN003") & (panel.index.get_level_values("date") > dates[120])
    panel = panel[~(drop_ipo | drop_delist)].copy()

    cfg = {"data": {"min_price": 5.0, "min_adv_usd": 5000000.0}, "target": {"horizon_days": 5, "execution_lag_days": 1}}
    panel = build_universe_and_targets(panel, cfg, horizon_days=10)
    panel = cross_sectional_normalize(build_features(panel, spy_ret), FEATURE_COLS)

    assert np.isfinite(panel[FEATURE_COLS].to_numpy()).all()

    cols_a = pd.MultiIndex.from_product([["AAPL"], ["Open", "High", "Low", "Close", "Volume"]])
    cols_b = pd.MultiIndex.from_product([["Open", "High", "Low", "Close", "Volume"], ["AAPL"]])
    df_a = pd.DataFrame(np.ones((5, 5)) * 100.0, index=dates[:5], columns=cols_a)
    df_b = pd.DataFrame(np.ones((5, 5)) * 100.0, index=dates[:5], columns=cols_b)
    assert _extract_ticker_ohlcv(df_a, "AAPL") is not None
    assert _extract_ticker_ohlcv(df_b, "AAPL") is not None
