# Systematic Equity Alpha Research Pipeline

A leakage-free cross-sectional equity alpha research pipeline in Python evaluated across **200 liquid S&P 500 equities** (2016–2026, ~518K stock-days): **12 price/volume/liquidity signals**, per-date winsorization & Gaussian-rank normalization, **33 purged & embargoed walk-forward folds** across a **5d / 10d / 21d horizon sweep**, regularized **RidgeCV & shallow LightGBM** trained on **OLS-neutralized targets**, **leak-free trailing IC-weighted ensembling** with flat-cash regime protection, and dollar-neutral **overlapping-tranche** backtesting under 0 / 5 / 10 bps one-way transaction costs.

---

## Architecture

```text
config.yaml (top-200 S&P 500, horizons=[5,10,21], lag=1d, purge=h+1, embargo=5d, cost_bps=[0,5,10])
      │
      ▼
src/data.py      ── S&P 500 + SPY download/cache, liquidity filters ($5, $5M ADV), t+1 lagged targets
      │
      ▼
src/features.py  ── 12 backward-looking alpha signals + 3 risk factors → per-date Gaussian ranks
      │
      ▼
src/splits.py    ── Purged (h+1) & embargoed (5d) walk-forward CV (33 folds, zero label overlap)
      │
      ▼
src/models.py    ── OLS target neutralization → RidgeCV & shallow LightGBM → post-hoc OLS pass
      │
      ▼
src/backtest.py  ── Leak-free trailing IC weights (cutoff = test_start - purge), dollar-neutral
                    quintiles, h-day overlapping tranches, bps costs, Rank IC & Newey-West t-stat
```

---

## Out-of-Sample Results (Top 200 S&P 500, 2018–2026, 5 bps One-Way Cost)

All 33 walk-forward folds per horizon (train = 504d, test = 63d, purge = $h + 1$, embargo = 5d, execution lag = 1d). Both **post-hoc** and **target-neutralized** models as well as all three horizons (`5d / 10d / 21d`) are reported side by side with zero selection filtering.

| Horizon | Strategy | Mean Rank IC | Mean IC (Neut) | ICIR (Ann) | NW $t$-stat | Net Sharpe | Ann Ret (%) | Max DD (%) | Daily TO (%) |
| :---: | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **5d** | Baseline: `rev_5d` | 0.0087 | 0.0070 | 0.67 | 1.20 | -0.48 | -4.45 | -39.85 | 31.2 |
| **5d** | Ridge (Post-Hoc Neut) | -0.0044 | -0.0103 | -0.67 | -1.14 | -1.34 | -6.23 | -41.76 | 23.3 |
| **5d** | LightGBM (Post-Hoc Neut) | 0.0041 | 0.0095 | 0.62 | 1.08 | +0.13 | +0.61 | -9.56 | 19.3 |
| **5d** | Ridge (Target-Neut) | -0.0031 | -0.0015 | -0.41 | -0.70 | -0.64 | -3.59 | -31.71 | 22.6 |
| **5d** | LightGBM (Target-Neut) | 0.0042 | 0.0114 | 0.62 | 1.05 | +0.19 | +0.92 | -11.07 | 19.0 |
| **5d** | Ensemble 50/50 (Daily) | 0.0009 | 0.0055 | 0.13 | 0.22 | -0.98 | -5.66 | -42.21 | 59.9 |
| **5d** | Ensemble 50/50 (5d Tranche) | 0.0009 | 0.0055 | 0.13 | 0.22 | -0.36 | -1.85 | -20.94 | 21.5 |
| **5d** | **Ensemble IC-Wt (5d Tranche)** | **0.0028** | **0.0101** | **0.39** | **0.59** | **+0.16** | **+0.69** | **-9.50** | **15.7** |
| **10d** | Baseline: `rev_5d` | -0.0013 | 0.0038 | -0.10 | -0.15 | -0.33 | -2.58 | -25.86 | 15.6 |
| **10d** | Ridge (Post-Hoc Neut) | -0.0101 | -0.0139 | -1.61 | -2.10 | -0.88 | -3.71 | -27.63 | 12.4 |
| **10d** | LightGBM (Post-Hoc Neut) | 0.0038 | 0.0185 | 0.58 | 0.73 | +0.19 | +0.88 | -11.04 | 10.2 |
| **10d** | Ridge (Target-Neut) | -0.0098 | -0.0082 | -1.35 | -1.63 | -0.37 | -2.00 | -22.83 | 11.6 |
| **10d** | LightGBM (Target-Neut) | 0.0060 | 0.0241 | 0.88 | 1.09 | +0.25 | +1.20 | -16.74 | 10.0 |
| **10d** | Ensemble 50/50 (Daily) | -0.0023 | 0.0056 | -0.34 | -0.43 | -1.00 | -5.79 | -40.29 | 53.2 |
| **10d** | Ensemble 50/50 (10d Tranche) | -0.0023 | 0.0056 | -0.34 | -0.43 | +0.04 | +0.21 | -14.37 | 11.0 |
| **10d** | **Ensemble IC-Wt (10d Tranche)** | **0.0046** | **0.0197** | **0.67** | **0.74** | **+0.34** | **+1.51** | **-9.55** | **8.4** |
| **21d** | Baseline: `rev_5d` | 0.0026 | 0.0058 | 0.22 | 0.31 | -0.28 | -1.56 | -17.57 | 7.5 |
| **21d** | Ridge (Post-Hoc Neut) | -0.0084 | -0.0105 | -1.31 | -1.23 | -0.30 | -1.25 | -16.90 | 6.6 |
| **21d** | LightGBM (Post-Hoc Neut) | 0.0093 | 0.0246 | 1.35 | 1.19 | +0.24 | +1.02 | -7.21 | 5.7 |
| **21d** | Ridge (Target-Neut) | -0.0107 | -0.0069 | -1.52 | -1.42 | -0.21 | -1.06 | -21.09 | 6.3 |
| **21d** | LightGBM (Target-Neut) | **0.0145** | **0.0309** | **2.10** | **1.83** | +0.22 | +0.99 | -12.62 | 5.4 |
| **21d** | Ensemble 50/50 (Daily) | 0.0032 | 0.0115 | 0.48 | 0.44 | -0.63 | -3.68 | -29.13 | 48.7 |
| **21d** | Ensemble 50/50 (21d Tranche) | 0.0032 | 0.0115 | 0.48 | 0.44 | +0.19 | +0.90 | -11.64 | 6.1 |
| **21d** | **Ensemble IC-Wt (21d Tranche)** | **0.0119** | **0.0257** | **1.72** | **1.47** | **+0.28** | **+1.20** | **-8.49** | **5.2** |

![Out-of-Sample Cumulative Net PnL across 5d, 10d, and 21d Horizons (5 bps)](assets/pnl_curves.png)

### Volatility Regime Breakdown (`Ensemble IC-Wt @ 5 bps`, Median 21d SPY Vol Split)

| Horizon | Low-Vol Regime Sharpe | High-Vol Regime Sharpe | OOS Trading Days |
| :---: | :---: | :---: | :---: |
| **5d** | +0.31 ($n=1029$) | +0.00 ($n=1029$) | 2,058 |
| **10d** | **+0.52** ($n=1024$) | **+0.17** ($n=1024$) | 2,048 |
| **21d** | **+0.25** ($n=1013$) | **+0.31** ($n=1013$) | 2,026 |

### Key Ablation Findings

* **Target Neutralization:** Regressing `target_y` cross-sectionally against risk factors (`beta_63d`, `vol_21d_raw`, `log_dollar_vol_21d`, and GICS sector dummies) *before* fitting improved `Mean_IC_Neut` for both Ridge and LightGBM at every horizon—lifting 21d LightGBM from `0.0093` to **`0.0145` Rank IC** (`0.0309` neutralized IC, **`2.10` annualized ICIR**, **`1.83` Newey-West $t$-stat**).
* **Trailing IC-Weighted Ensembling:** Weighting models proportional to `max(0, trailing_OOS_IC)` with a strict `test_start - purge` cutoff and flat-cash fallback eliminated 50/50 signal cancellation at all three horizons—lifting 10d Net Sharpe from `+0.04` to **`+0.34`** (`-9.55%` max DD, `8.4%` daily turnover) and stepping to cash during negative-IC regimes.
* **Turnover Compression:** Matching overlapping tranche windows to the target horizon cut 10d daily turnover by **~79%** (`53.2%` $\rightarrow$ `11.0%` for 50/50; `8.4%` for IC-Wt) and 21d turnover to **`5.2%/day`**, keeping net Sharpe positive after 5 bps costs where daily rebalancing lost `-0.63` to `-1.00`.

---

## Quick Start

```bash
pip install -r requirements.txt

# 1. Run all 9 rigor unit tests (zero lookahead, purge gaps, OLS orthogonality,
#    target-NaN preservation, trailing IC hygiene, flat-cash weights, PnL math, NW HAC, dirty data)
pytest -v

# 2. Fast offline smoke test on synthetic data
python run_experiment.py --synthetic

# 3. Fast ~15s real Yahoo Finance test (30 mega-cap S&P 500 stocks, 2021-present)
python run_experiment.py --quick-real

# 4. Full 3-horizon S&P 500 sweep (top 200 liquid stocks, 2016-2026; caches data/panel.parquet)
python run_experiment.py

# 5. Run specific horizon(s) only
python run_experiment.py --horizons 10
```

---

## Methodology & Data Hygiene

* **Execution Lag ($t+1$):** Features are computed at close of day $t$ and executed at close of day $t+1$ (`exec_ret_1d = close[t+2] / close[t+1] - 1`), eliminating same-bar close lookahead and bid-ask bounce.
* **Dynamic Purged & Embargoed Walk-Forward CV:** Drops the final `purge_days = h + lag` (`6 / 11 / 22`) days of each 504-day training window so forward training labels end strictly before `test_start`, plus a 5-day embargo buffer.
* **OLS Target & Prediction Neutralization:** Residualizes both training targets (`target_y_neut`) and OOS predictions against rolling 63d market beta, 21d volatility, log dollar volume, and GICS sector dummies (no separate intercept to prevent multicollinearity). Verified by unit test to correlation $< 10^{-6}$.
* **Leak-Free Trailing IC Weighting:** Scores each model's realized OOS Rank IC strictly before `cutoff_date = test_start - purge_days` over a 252-day rolling window (63-day warmup), clips negative ICs to `0`, and shifts to cash (`0.0` weight, guarded against tied-rank allocations) when all models have non-positive trailing IC.
* **Survivorship Bias Disclosure:** Free Yahoo Finance S&P 500 constituents reflect current index membership rather than historical point-in-time constituents (e.g., CRSP/Compustat). This limitation is explicitly documented rather than hidden.

---

## Repository Structure

```text
systematic-alpha-pipeline/
├── config.yaml                    # Universe, horizons [5,10,21], model & ensemble hyperparams
├── run_experiment.py              # CLI runner: feature build, 3-horizon walk-forward sweep, plots
├── requirements.txt
├── assets/
│   └── pnl_curves.png             # Multi-horizon 5 bps OOS cumulative net PnL plot
├── notebooks/
│   └── research_analysis.ipynb    # Diagnostic notebook (rolling IC, weights, feature importances)
├── src/
│   ├── data.py                    # Yahoo Finance batch download/cache, liquidity filters, targets
│   ├── features.py                # 12 alpha signals, 3 risk factors, per-date Gaussian ranking
│   ├── splits.py                  # Purged & embargoed walk-forward generator
│   ├── models.py                  # RidgeCV, shallow LightGBM, NaN-safe cross-sectional OLS
│   └── backtest.py                # Trailing IC weights, quintile tranches, costed PnL, NW t-stat
└── tests/
    └── test_rigor.py              # 9 automated leakage, orthogonality, accounting & edge-case tests
```
