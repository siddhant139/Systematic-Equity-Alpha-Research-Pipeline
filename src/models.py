"""Regularized ML models (Ridge, shallow LightGBM) and cross-sectional OLS neutralization."""

from __future__ import annotations

from typing import Dict, List, Tuple

import numpy as np
import pandas as pd
from sklearn.linear_model import RidgeCV


def fit_predict_ridge(
    X_train: pd.DataFrame,
    y_train: pd.Series,
    X_test: pd.DataFrame,
    alphas: List[float],
    name: str = "ridge_raw",
) -> pd.Series:
    """Fit cross-validated Ridge regression and return out-of-sample predictions."""
    model = RidgeCV(alphas=alphas)
    model.fit(X_train.to_numpy(), y_train.to_numpy())
    preds = model.predict(X_test.to_numpy())
    return pd.Series(preds, index=X_test.index, name=name)


def fit_predict_lgbm(
    X_train: pd.DataFrame,
    y_train: pd.Series,
    X_test: pd.DataFrame,
    params: Dict,
    name: str = "lgbm_raw",
) -> Tuple[pd.Series, pd.Series]:
    """Fit shallow, heavily regularized LightGBM (falls back to HistGradientBoosting if unavailable)."""
    try:
        import lightgbm as lgb

        model = lgb.LGBMRegressor(**params)
        model.fit(X_train, y_train)
        preds = model.predict(X_test)
        importances = pd.Series(model.feature_importances_, index=X_train.columns, dtype=float)
    except ImportError:
        from sklearn.ensemble import HistGradientBoostingRegressor

        model = HistGradientBoostingRegressor(
            max_depth=int(params.get("max_depth", 3)),
            max_leaf_nodes=int(params.get("num_leaves", 7)),
            min_samples_leaf=int(params.get("min_child_samples", 100)),
            learning_rate=float(params.get("learning_rate", 0.03)),
            max_iter=int(params.get("n_estimators", 200)),
            l2_regularization=float(params.get("reg_lambda", 10.0)),
            random_state=int(params.get("random_state", 42)),
        )
        model.fit(X_train.to_numpy(), y_train.to_numpy())
        preds = model.predict(X_test.to_numpy())
        importances = pd.Series(0.0, index=X_train.columns, dtype=float)
    return pd.Series(preds, index=X_test.index, name=name), importances


def neutralize_predictions(
    preds: pd.Series,
    factors_df: pd.DataFrame,
    sectors: pd.Series,
    factor_cols: List[str],
    out_name: str | None = None,
) -> pd.Series:
    """Cross-sectionally orthogonalize a series (predictions or targets) against risk factors & sectors.

    For each date t (over finite rows only):
        y_neut = y - F @ lstsq(F, y)
    where F contains standardized continuous risk factors and one-hot sector dummies
    (no separate intercept column to avoid multicollinearity with full sector dummies).
    Missing values in `preds` and dates with fewer than 5 finite rows remain NaN.
    """
    combined = (
        pd.DataFrame({"pred": preds})
        .join(factors_df[factor_cols])
        .join(sectors.rename("sector"))
    )
    col_name = out_name if out_name is not None else f"{preds.name}_neut"
    result = pd.Series(np.nan, index=preds.index, name=col_name, dtype=float)

    for _, grp in combined.groupby(level="date"):
        y = grp["pred"].to_numpy(dtype=float)
        valid_mask = np.isfinite(y)
        if valid_mask.sum() < 5:
            continue

        valid_pos = np.flatnonzero(valid_mask)
        sub = grp.iloc[valid_pos]

        cont = sub[factor_cols].copy()
        for c in factor_cols:
            med = cont[c].median() if cont[c].notna().any() else 0.0
            cont[c] = cont[c].fillna(0.0 if np.isnan(med) else med)
            std = cont[c].std()
            if std > 1e-8:
                cont[c] = (cont[c] - cont[c].mean()) / std
            else:
                cont[c] = 0.0

        sec_dummies = pd.get_dummies(sub["sector"].fillna("Unknown"), dtype=float)
        F_v = np.hstack([cont.to_numpy(dtype=float), sec_dummies.to_numpy(dtype=float)])
        y_v = y[valid_mask]

        beta, _, _, _ = np.linalg.lstsq(F_v, y_v, rcond=None)
        result.loc[sub.index] = y_v - F_v @ beta

    return result


def neutralize_cross_section(
    values: pd.Series,
    factors_df: pd.DataFrame,
    sectors: pd.Series,
    factor_cols: List[str],
    out_name: str | None = None,
) -> pd.Series:
    """Alias for cross-sectional OLS neutralization (usable on targets or predictions)."""
    return neutralize_predictions(values, factors_df, sectors, factor_cols, out_name=out_name)
