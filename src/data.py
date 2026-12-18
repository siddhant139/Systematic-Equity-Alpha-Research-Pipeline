"""Data acquisition, caching, liquidity filtering, and leakage-free target construction."""

from __future__ import annotations

import io
import time
import urllib.request
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd

FALLBACK_SP500: List[Tuple[str, str]] = [
    ("AAPL", "Information Technology"), ("MSFT", "Information Technology"),
    ("NVDA", "Information Technology"), ("AMZN", "Consumer Discretionary"),
    ("META", "Communication Services"), ("GOOGL", "Communication Services"),
    ("BRK-B", "Financials"), ("LLY", "Health Care"),
    ("AVGO", "Information Technology"), ("JPM", "Financials"),
    ("XOM", "Energy"), ("UNH", "Health Care"),
    ("V", "Financials"), ("PG", "Consumer Staples"),
    ("MA", "Financials"), ("JNJ", "Health Care"),
    ("HD", "Consumer Discretionary"), ("COST", "Consumer Staples"),
    ("ABBV", "Health Care"), ("WMT", "Consumer Staples"),
    ("CVX", "Energy"), ("MRK", "Health Care"),
    ("KO", "Consumer Staples"), ("PEP", "Consumer Staples"),
    ("BAC", "Financials"), ("CRM", "Information Technology"),
    ("TMO", "Health Care"), ("ORCL", "Information Technology"),
    ("MCD", "Consumer Discretionary"), ("CSCO", "Information Technology"),
]


def fetch_sp500_metadata() -> pd.DataFrame:
    """Fetch S&P 500 ticker list and GICS sectors from Wikipedia with a browser User-Agent."""
    url = "https://en.wikipedia.org/wiki/List_of_S%26P_500_companies"
    try:
        req = urllib.request.Request(
            url,
            headers={"User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64)"},
        )
        with urllib.request.urlopen(req, timeout=15) as resp:
            html = resp.read().decode("utf-8")
        tables = pd.read_html(io.StringIO(html))
        df = tables[0][["Symbol", "GICS Sector"]].copy()
        df.columns = ["ticker", "sector"]
        df["ticker"] = df["ticker"].astype(str).str.replace(".", "-", regex=False).str.strip()
        return df.drop_duplicates(subset=["ticker"]).reset_index(drop=True)
    except Exception as exc:
        print(f"  [warn] Wikipedia scrape failed ({exc}); using {len(FALLBACK_SP500)}-ticker fallback.")
        return pd.DataFrame(FALLBACK_SP500, columns=["ticker", "sector"])


def _extract_ticker_ohlcv(raw: pd.DataFrame, tkr: str) -> pd.DataFrame | None:
    """Safely extract OHLCV DataFrame for a single ticker from any yfinance column layout."""
    if raw is None or raw.empty:
        return None
    if isinstance(raw.columns, pd.MultiIndex):
        lvl0 = raw.columns.get_level_values(0)
        lvl1 = raw.columns.get_level_values(1)
        if tkr in lvl0:
            sub = raw[tkr]
        elif tkr in lvl1:
            sub = raw.xs(tkr, axis=1, level=1)
        else:
            return None
    else:
        sub = raw

    required = ["Open", "High", "Low", "Close", "Volume"]
    if not all(c in sub.columns for c in required):
        return None
    sub = sub[required].dropna(subset=["Close"]).copy()
    if sub.empty:
        return None
    sub.columns = ["open", "high", "low", "close", "volume"]
    sub.index = pd.to_datetime(sub.index).tz_localize(None)
    sub.index.name = "date"
    return sub


def download_and_cache(
    config: Dict,
    quick_real: bool = False,
) -> Tuple[pd.DataFrame, pd.Series]:
    """Download OHLCV panel + SPY benchmark via yfinance and cache to parquet.

    If `quick_real=True`, downloads 30 liquid mega-cap tickers over 2021-present into
    separate cache files so real Yahoo Finance connectivity can be verified in ~15 seconds.
    """
    import yfinance as yf

    data_cfg = config["data"]
    if quick_real:
        cache_path = Path("data/panel_quick.parquet")
        spy_cache_path = Path("data/spy_quick.parquet")
        start = "2021-01-01"
        end = data_cfg["end_date"]
        meta = pd.DataFrame(FALLBACK_SP500, columns=["ticker", "sector"])
        universe_size = len(FALLBACK_SP500)
    else:
        cache_path = Path(data_cfg["cache_path"])
        spy_cache_path = Path(data_cfg["spy_cache_path"])
        start = data_cfg["start_date"]
        end = data_cfg["end_date"]
        meta = fetch_sp500_metadata()
        universe_size = int(data_cfg.get("universe_size", 200))

    cache_path.parent.mkdir(parents=True, exist_ok=True)

    if cache_path.exists() and spy_cache_path.exists():
        print(f"  Loaded cached dataset from {cache_path}")
        panel = pd.read_parquet(cache_path)
        spy_df = pd.read_parquet(spy_cache_path)
        return panel, spy_df["spy_ret"]

    tickers = meta["ticker"].tolist()
    sector_map = dict(zip(meta["ticker"], meta["sector"]))
    batch_size = int(data_cfg.get("batch_size", 50))

    # Download SPY benchmark
    spy_raw = yf.download("SPY", start=start, end=end, auto_adjust=True, progress=False)
    spy_sub = _extract_ticker_ohlcv(spy_raw, "SPY")
    if spy_sub is None or spy_sub.empty:
        raise RuntimeError("Failed to download SPY benchmark from yfinance.")
    spy_close = spy_sub["close"].astype(float)
    spy_ret = (spy_close / spy_close.shift(1) - 1.0).rename("spy_ret")
    spy_ret.to_frame().to_parquet(spy_cache_path)

    # Download equities in paced batches to avoid Yahoo rate limits
    frames = []
    n_batches = (len(tickers) + batch_size - 1) // batch_size
    for b_idx, i in enumerate(range(0, len(tickers), batch_size), 1):
        batch = tickers[i : i + batch_size]
        print(f"  Downloading batch {b_idx}/{n_batches} ({len(batch)} tickers)...")
        raw = yf.download(
            batch,
            start=start,
            end=end,
            auto_adjust=True,
            group_by="ticker",
            progress=False,
            threads=True,
        )
        for tkr in batch:
            sub = _extract_ticker_ohlcv(raw, tkr)
            if sub is None:
                continue
            sub["ticker"] = tkr
            sub["sector"] = sector_map.get(tkr, "Unknown")
            frames.append(sub.reset_index())
        if b_idx < n_batches:
            time.sleep(0.5)

    if not frames:
        raise RuntimeError("Failed to download any equity data from yfinance.")

    panel = pd.concat(frames, ignore_index=True)
    panel["date"] = pd.to_datetime(panel["date"])
    panel["dollar_vol"] = panel["close"] * panel["volume"]

    top_tickers = (
        panel.groupby("ticker")["dollar_vol"]
        .median()
        .sort_values(ascending=False)
        .head(universe_size)
        .index
    )
    panel = panel[panel["ticker"].isin(top_tickers)].copy()
    panel = panel.set_index(["date", "ticker"]).sort_index()
    panel.to_parquet(cache_path)
    n_tkr = panel.index.get_level_values("ticker").nunique()
    print(f"  Cached {n_tkr} tickers ({len(panel):,} rows) to {cache_path}")
    return panel, spy_ret


def generate_synthetic_panel(
    n_tickers: int = 30,
    n_days: int = 900,
    seed: int = 42,
) -> Tuple[pd.DataFrame, pd.Series]:
    """Generate a deterministic synthetic panel for offline testing and smoke runs."""
    rng = np.random.default_rng(seed)
    dates = pd.bdate_range("2020-01-02", periods=n_days)
    sectors = ["Technology", "Financials", "Health Care", "Energy", "Industrials"]

    spy_ret_vals = rng.normal(0.0003, 0.011, size=n_days)
    spy_ret = pd.Series(spy_ret_vals, index=dates, name="spy_ret")

    rows = []
    for i in range(n_tickers):
        tkr = f"SYN{i:03d}"
        sec = sectors[i % len(sectors)]
        beta = rng.uniform(0.6, 1.4)
        idio_vol = rng.uniform(0.010, 0.025)
        rets = np.zeros(n_days)
        for t in range(1, n_days):
            rev_component = -0.04 * rets[t - 1]
            rets[t] = beta * spy_ret_vals[t] + rev_component + rng.normal(0.0, idio_vol)
        close = 50.0 * np.exp(np.cumsum(rets))
        high = close * (1.0 + np.abs(rng.normal(0.008, 0.004, size=n_days)))
        low = close * (1.0 - np.abs(rng.normal(0.008, 0.004, size=n_days)))
        open_p = close * (1.0 + rng.normal(0.0, 0.003, size=n_days))
        vol = rng.lognormal(mean=13.5, sigma=0.4, size=n_days)

        df_i = pd.DataFrame(
            {
                "date": dates,
                "ticker": tkr,
                "open": open_p,
                "high": high,
                "low": low,
                "close": close,
                "volume": vol,
                "sector": sec,
            }
        )
        rows.append(df_i)

    panel = pd.concat(rows, ignore_index=True).set_index(["date", "ticker"]).sort_index()
    panel["dollar_vol"] = panel["close"] * panel["volume"]
    return panel, spy_ret


def build_universe_and_targets(
    panel: pd.DataFrame,
    config: Dict,
    horizon_days: int | None = None,
) -> pd.DataFrame:
    """Apply liquidity filters and construct leakage-free forward targets.

    Execution convention (1-day lag):
      - Features are computed at close of day t.
      - Trade executes at close of day t + 1.
      - 1-day realized execution return for signal(t): close[t+2] / close[t+1] - 1.
      - h-day forward target for signal(t): close[t+1+h] / close[t+1] - 1,
        cross-sectionally demeaned per date t.
    """
    df = panel.copy().sort_index()
    min_price = float(config["data"]["min_price"])
    min_adv = float(config["data"]["min_adv_usd"])
    h = int(horizon_days if horizon_days is not None else config["target"]["horizon_days"])
    lag = int(config["target"].get("execution_lag_days", 1))

    df.loc[df["volume"] <= 0, "volume"] = np.nan
    df.loc[df["close"] <= 0, "close"] = np.nan
    df["dollar_vol"] = df["close"] * df["volume"]

    grp = df.groupby(level="ticker", group_keys=False)
    df["adv_20d"] = grp["dollar_vol"].transform(lambda s: s.rolling(20, min_periods=10).median())
    df["is_liquid"] = (df["close"] >= min_price) & (df["adv_20d"] >= min_adv)

    df["exec_ret_1d"] = grp["close"].transform(lambda s: s.shift(-(lag + 1)) / s.shift(-lag) - 1.0)
    df["fwd_ret_h"] = grp["close"].transform(lambda s: s.shift(-(lag + h)) / s.shift(-lag) - 1.0)

    df["target_y"] = df["fwd_ret_h"] - df.groupby(level="date")["fwd_ret_h"].transform("mean")
    return df
