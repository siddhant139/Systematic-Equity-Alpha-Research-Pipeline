"""End-to-end CLI runner for the Systematic Equity Alpha Research Pipeline.

Runs target neutralization, leak-free trailing IC-weighted ensembling, and a
multi-horizon ablation sweep (default: 5d / 10d / 21d) while keeping the earlier
post-hoc neutralized models in the comparison table for clean before-vs-after attribution.
"""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Dict, List

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

try:
    import yaml
except ImportError:
    yaml = None

from src.backtest import (
    compute_daily_rank_ic,
    compute_trailing_ic_weights,
    run_backtest,
    signals_to_weights,
)
from src.data import build_universe_and_targets, download_and_cache, generate_synthetic_panel
from src.features import FEATURE_COLS, RISK_FACTOR_COLS, build_features, cross_sectional_normalize
from src.models import fit_predict_lgbm, fit_predict_ridge, neutralize_predictions
from src.splits import purged_walk_forward_splits

DEFAULT_CONFIG = {
    "data": {
        "universe_size": 200,
        "start_date": "2016-01-01",
        "end_date": "2026-12-01",
        "min_price": 5.0,
        "min_adv_usd": 5000000.0,
        "cache_path": "data/panel.parquet",
        "spy_cache_path": "data/spy.parquet",
        "batch_size": 50,
    },
    "target": {
        "horizon_days": 5,
        "horizons": [5, 10, 21],
        "execution_lag_days": 1,
    },
    "validation": {
        "train_window_days": 504,
        "test_window_days": 63,
        "purge_days": 6,
        "embargo_days": 5,
    },
    "models": {
        "ridge_alphas": [0.1, 1.0, 10.0, 100.0, 1000.0, 10000.0],
        "lgbm": {
            "max_depth": 3,
            "num_leaves": 7,
            "min_child_samples": 100,
            "learning_rate": 0.03,
            "n_estimators": 200,
            "subsample": 0.7,
            "subsample_freq": 1,
            "colsample_bytree": 0.7,
            "reg_alpha": 1.0,
            "reg_lambda": 10.0,
            "random_state": 42,
            "n_jobs": -1,
            "verbose": -1,
        },
    },
    "ensemble": {
        "trailing_ic_window_days": 252,
        "min_ic_days": 63,
        "all_neg_fallback": "flat",
    },
    "backtest": {"quantile": 0.20, "tranche_days": 5, "cost_bps": [0, 5, 10]},
}


def _cs_zscore(s: pd.Series) -> pd.Series:
    """Cross-sectionally z-score per date without dividing by zero."""
    def _z(x: pd.Series) -> pd.Series:
        std = x.std()
        if not np.isfinite(std) or std <= 1e-8:
            return pd.Series(0.0, index=x.index)
        return (x - x.mean()) / std

    return s.groupby(level="date").transform(_z)


def _regime_sharpe(daily_ret: pd.Series, spy_vol: pd.Series) -> str:
    aligned = spy_vol.reindex(daily_ret.index)
    med = aligned.median()
    if not np.isfinite(med):
        return "n/a"
    lo = daily_ret[aligned <= med]
    hi = daily_ret[aligned > med]
    lo_sh = (lo.mean() / lo.std()) * np.sqrt(252.0) if len(lo) > 1 and lo.std() > 1e-12 else 0.0
    hi_sh = (hi.mean() / hi.std()) * np.sqrt(252.0) if len(hi) > 1 and hi.std() > 1e-12 else 0.0
    return f"Low-Vol={lo_sh:+.2f} (n={len(lo)}) | High-Vol={hi_sh:+.2f} (n={len(hi)})"


def run_horizon(
    h: int,
    feat_panel: pd.DataFrame,
    spy_ret: pd.Series,
    spy_vol: pd.Series,
    config: Dict,
    out_dir: Path,
    quick_real: bool,
) -> tuple[List[Dict], Dict[str, pd.Series]]:
    """Run full walk-forward evaluation for a single forward horizon `h`."""
    lag = int(config["target"].get("execution_lag_days", 1))
    val_cfg = config["validation"]
    ens_cfg = config.get("ensemble", DEFAULT_CONFIG["ensemble"])
    bt_cfg = config["backtest"]

    purge = h + lag
    embargo = int(val_cfg["embargo_days"])
    train_len = 252 if quick_real else int(val_cfg["train_window_days"])
    test_len = int(val_cfg["test_window_days"])
    q = float(bt_cfg["quantile"])
    tranche = h

    ic_win = int(ens_cfg.get("trailing_ic_window_days", 252))
    min_ic_days = int(ens_cfg.get("min_ic_days", 63))
    all_neg_fb = str(ens_cfg.get("all_neg_fallback", "flat"))

    panel_h = build_universe_and_targets(feat_panel, config, horizon_days=h)
    model_df = panel_h[panel_h["is_liquid"]].dropna(subset=["target_y", "exec_ret_1d"]).copy()
    model_df["target_y_neut"] = neutralize_predictions(
        model_df["target_y"], model_df, model_df["sector"], RISK_FACTOR_COLS, out_name="target_y_neut"
    )
    model_df = model_df.dropna(subset=["target_y_neut"]).copy()

    unique_dates = model_df.index.get_level_values("date").unique().sort_values()
    date_to_pos = {d: i for i, d in enumerate(unique_dates)}
    splits = list(
        purged_walk_forward_splits(
            unique_dates,
            train_len=train_len,
            test_len=test_len,
            purge=purge,
            embargo=embargo,
        )
    )
    if not splits:
        raise RuntimeError(f"No valid walk-forward folds for h={h}d with {len(unique_dates)} dates.")
    print(f"  [h={h:2d}d] Running {len(splits)} folds (purge={purge}d, embargo={embargo}d, tranche={tranche}d)...")

    ridge_ph_list, lgbm_ph_list = [], []
    ridge_tn_list, lgbm_tn_list = [], []
    ens_50_list, ens_ic_list = [], []
    imp_tn_list = []
    weight_logs = []
    daily_ic_df = pd.DataFrame(columns=["ridge", "lgbm"], index=pd.DatetimeIndex([]), dtype=float)

    for fold_idx, (train_dates, test_dates) in enumerate(splits, 1):
        tr = model_df.loc[model_df.index.get_level_values("date").isin(train_dates)]
        te = model_df.loc[model_df.index.get_level_values("date").isin(test_dates)]

        # A. Post-hoc baseline models (trained on demeaned target_y, matching v2)
        r_ph_raw = fit_predict_ridge(
            tr[FEATURE_COLS], tr["target_y"], te[FEATURE_COLS],
            config["models"]["ridge_alphas"], name="ridge_ph_raw",
        )
        l_ph_raw, _ = fit_predict_lgbm(
            tr[FEATURE_COLS], tr["target_y"], te[FEATURE_COLS],
            config["models"]["lgbm"], name="lgbm_ph_raw",
        )
        r_ph_neut = neutralize_predictions(
            r_ph_raw, te, te["sector"], RISK_FACTOR_COLS, out_name="ridge_ph_neut"
        )
        l_ph_neut = neutralize_predictions(
            l_ph_raw, te, te["sector"], RISK_FACTOR_COLS, out_name="lgbm_ph_neut"
        )
        ridge_ph_list.append(r_ph_neut)
        lgbm_ph_list.append(l_ph_neut)

        # B. Target-neutralized models (trained on OLS-residualized target_y_neut)
        r_tn_raw = fit_predict_ridge(
            tr[FEATURE_COLS], tr["target_y_neut"], te[FEATURE_COLS],
            config["models"]["ridge_alphas"], name="ridge_tneut_raw",
        )
        l_tn_raw, imp_tn = fit_predict_lgbm(
            tr[FEATURE_COLS], tr["target_y_neut"], te[FEATURE_COLS],
            config["models"]["lgbm"], name="lgbm_tneut_raw",
        )
        # Light post-hoc OLS pass ensures exact date-t orthogonality (especially for tree splits)
        r_tn_neut = neutralize_predictions(
            r_tn_raw, te, te["sector"], RISK_FACTOR_COLS, out_name="ridge_tneut"
        )
        l_tn_neut = neutralize_predictions(
            l_tn_raw, te, te["sector"], RISK_FACTOR_COLS, out_name="lgbm_tneut"
        )
        ridge_tn_list.append(r_tn_neut)
        lgbm_tn_list.append(l_tn_neut)
        imp_tn_list.append(imp_tn)

        # C. Leak-free trailing IC weights strictly before (test_start - purge trading days)
        test_start = test_dates.min()
        cutoff_idx = max(0, date_to_pos[test_start] - purge)
        cutoff_date = unique_dates[cutoff_idx]

        past_ic = daily_ic_df.loc[daily_ic_df.index < cutoff_date].dropna(how="all").tail(ic_win)
        w_dict = compute_trailing_ic_weights(
            daily_ic_df,
            cutoff_date=cutoff_date,
            window_days=ic_win,
            min_ic_days=min_ic_days,
            all_neg_fallback=all_neg_fb,
        )

        z_r = _cs_zscore(r_tn_neut)
        z_l = _cs_zscore(l_tn_neut)
        ens_50_list.append((0.5 * z_r + 0.5 * z_l).rename("ensemble_50_50"))
        ens_ic_list.append((w_dict["ridge"] * z_r + w_dict["lgbm"] * z_l).rename("ensemble_ic_wt"))

        weight_logs.append(
            {
                "Horizon_d": h,
                "Fold": fold_idx,
                "Test_Start": test_start.strftime("%Y-%m-%d"),
                "Cutoff_Date": cutoff_date.strftime("%Y-%m-%d"),
                "N_Prior_IC_Days": int(len(past_ic)),
                "Trail_IC_Ridge": round(float(past_ic["ridge"].mean()), 5) if len(past_ic) and past_ic["ridge"].notna().any() else np.nan,
                "Trail_IC_LGBM": round(float(past_ic["lgbm"].mean()), 5) if len(past_ic) and past_ic["lgbm"].notna().any() else np.nan,
                "W_Ridge": round(w_dict["ridge"], 4),
                "W_LGBM": round(w_dict["lgbm"], 4),
            }
        )

        # Append realized daily Rank IC of this fold (scored vs target_y_neut) for future folds
        ic_r = compute_daily_rank_ic(r_tn_neut, te["target_y_neut"])
        ic_l = compute_daily_rank_ic(l_tn_neut, te["target_y_neut"])
        fold_ic = pd.DataFrame({"ridge": ic_r, "lgbm": ic_l})
        if daily_ic_df.empty:
            daily_ic_df = fold_ic.copy()
        else:
            daily_ic_df = pd.concat([daily_ic_df, fold_ic]).sort_index()
            daily_ic_df = daily_ic_df[~daily_ic_df.index.duplicated(keep="last")]

    oos = pd.DataFrame(
        {
            "ridge_ph_neut": pd.concat(ridge_ph_list),
            "lgbm_ph_neut": pd.concat(lgbm_ph_list),
            "ridge_tneut": pd.concat(ridge_tn_list),
            "lgbm_tneut": pd.concat(lgbm_tn_list),
            "ensemble_50_50": pd.concat(ens_50_list),
            "ensemble_ic_wt": pd.concat(ens_ic_list),
        }
    ).sort_index()
    oos = oos.join(
        model_df[["rev_5d", "target_y", "target_y_neut", "exec_ret_1d", "sector"] + RISK_FACTOR_COLS]
    )

    # Save per-horizon artifacts
    try:
        oos.to_parquet(out_dir / f"oos_predictions_h{h}.parquet")
    except ImportError:
        oos.to_csv(out_dir / f"oos_predictions_h{h}.csv")

    pd.DataFrame(imp_tn_list).mean().sort_values(ascending=False).to_csv(
        out_dir / f"feature_importance_h{h}.csv"
    )
    pd.DataFrame(weight_logs).to_csv(out_dir / f"ensemble_weights_h{h}.csv", index=False)

    strategies = [
        ("Baseline: rev_5d", "rev_5d", tranche),
        ("Ridge (Post-Hoc Neut)", "ridge_ph_neut", tranche),
        ("LightGBM (Post-Hoc Neut)", "lgbm_ph_neut", tranche),
        ("Ridge (Target-Neut)", "ridge_tneut", tranche),
        ("LightGBM (Target-Neut)", "lgbm_tneut", tranche),
        ("Ensemble 50/50 (Daily)", "ensemble_50_50", 1),
        (f"Ensemble 50/50 ({h}d Tranche)", "ensemble_50_50", tranche),
        (f"Ensemble IC-Wt ({h}d Tranche)", "ensemble_ic_wt", tranche),
    ]
    plot_targets = {
        "Baseline: rev_5d",
        "LightGBM (Target-Neut)",
        f"Ensemble 50/50 ({h}d Tranche)",
        f"Ensemble IC-Wt ({h}d Tranche)",
    }

    summary_rows: List[Dict] = []
    pnl_5bps: Dict[str, pd.Series] = {}

    for name, col, tr_days in strategies:
        weights = signals_to_weights(oos[col], quantile=q, tranche_days=tr_days)
        ic_neut_series = compute_daily_rank_ic(oos[col], oos["target_y_neut"])
        mean_ic_neut = float(ic_neut_series.mean()) if len(ic_neut_series) else np.nan
        for bps in bt_cfg["cost_bps"]:
            res = run_backtest(
                weights, oos["exec_ret_1d"], oos[col], oos["target_y"], cost_bps=bps, horizon_days=h
            )
            summary_rows.append(
                {
                    "Horizon_d": h,
                    "Strategy": name,
                    "Cost_bps": bps,
                    "Mean_Rank_IC": round(res["mean_rank_ic"], 4),
                    "Mean_IC_Neut": round(mean_ic_neut, 4),
                    "ICIR_Ann": round(res["icir_ann"], 2),
                    "NW_tstat": round(res["nw_tstat"], 2),
                    "Net_Sharpe": round(res["sharpe_net"], 2),
                    "Ann_Ret_%": round(res["ann_return"] * 100, 2),
                    "Max_DD_%": round(res["max_drawdown"] * 100, 2),
                    "Daily_TO_%": round(res["avg_daily_turnover"] * 100, 1),
                }
            )
            if bps == 5 and name in plot_targets:
                pnl_5bps[name] = res["cum_pnl"]
            if bps == 5 and name in {"LightGBM (Target-Neut)", f"Ensemble IC-Wt ({h}d Tranche)"}:
                print(f"    [h={h:2d}d] {name} @ 5 bps regimes: {_regime_sharpe(res['daily_net_ret'], spy_vol)}")

    return summary_rows, pnl_5bps


def main() -> None:
    parser = argparse.ArgumentParser(description="Run Systematic Equity Alpha Pipeline")
    parser.add_argument("--config", type=str, default="config.yaml")
    parser.add_argument("--synthetic", action="store_true", help="Run on offline synthetic data")
    parser.add_argument(
        "--quick-real",
        action="store_true",
        help="Fast ~15s real Yahoo Finance test on 30 mega-cap S&P 500 stocks (2021-present)",
    )
    parser.add_argument(
        "--horizons",
        type=int,
        nargs="+",
        default=None,
        help="Override target horizons in trading days (e.g., --horizons 5 10 21)",
    )
    args = parser.parse_args()

    if yaml is not None and Path(args.config).exists():
        with open(args.config, "r", encoding="utf-8") as f:
            config = yaml.safe_load(f)
    else:
        config = DEFAULT_CONFIG

    horizons = (
        [int(x) for x in args.horizons]
        if args.horizons is not None
        else [int(x) for x in config["target"].get("horizons", [config["target"]["horizon_days"]])]
    )

    out_dir = Path("outputs")
    out_dir.mkdir(parents=True, exist_ok=True)

    if args.synthetic:
        print("[1/4] Generating offline synthetic panel...")
        panel, spy_ret = generate_synthetic_panel(n_tickers=40, n_days=900, seed=42)
    elif args.quick_real:
        print("[1/4] Loading/downloading 30 mega-cap S&P 500 stocks & SPY (--quick-real)...")
        panel, spy_ret = download_and_cache(config, quick_real=True)
    else:
        print("[1/4] Loading/downloading full S&P 500 panel & SPY benchmark...")
        panel, spy_ret = download_and_cache(config, quick_real=False)

    print("[2/4] Computing 12 alpha features, 3 risk factors & cross-sectional Gaussian ranks (once)...")
    feat_panel = build_features(panel, spy_ret)
    feat_panel = cross_sectional_normalize(feat_panel, FEATURE_COLS)
    spy_vol = spy_ret.rolling(21).std() * np.sqrt(252.0)

    print(f"[3/4] Running purged walk-forward sweep across horizons: {horizons}...")
    all_rows: List[Dict] = []
    all_pnl: Dict[int, Dict[str, pd.Series]] = {}
    for h in horizons:
        rows_h, pnl_h = run_horizon(h, feat_panel, spy_ret, spy_vol, config, out_dir, args.quick_real)
        all_rows.extend(rows_h)
        all_pnl[h] = pnl_h

    summary_df = pd.DataFrame(all_rows)
    summary_df.to_csv(out_dir / "summary_metrics.csv", index=False)

    print("\n=== Out-of-Sample Summary (5 bps One-Way Cost — All Horizons) ===")
    print(summary_df[summary_df["Cost_bps"] == 5].to_string(index=False))

    print("[4/4] Plotting multi-horizon cumulative net PnL curves (5 bps)...")
    n_h = len(horizons)
    fig, axes = plt.subplots(1, n_h, figsize=(6.0 * n_h, 4.8), sharey=False)
    if n_h == 1:
        axes = [axes]
    for ax, h in zip(axes, horizons):
        for label, curve in all_pnl[h].items():
            ax.plot(curve.index, curve.values * 100.0, label=label, linewidth=1.4)
        ax.axhline(0.0, color="black", linewidth=0.7, linestyle="--")
        ax.set_title(f"Horizon h={h}d (5 bps One-Way Cost)")
        ax.set_ylabel("Cumulative Return (%)")
        ax.grid(True, alpha=0.3)
        ax.legend(fontsize=8)
    fig.suptitle("OOS Cumulative Net PnL: Post-Hoc vs. Target-Neut & IC-Weighted Ensemble", y=1.02)
    fig.tight_layout()
    fig.savefig(out_dir / "pnl_curves.png", dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"\nSaved outputs to {out_dir.resolve()}")


if __name__ == "__main__":
    main()
