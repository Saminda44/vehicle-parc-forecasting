"""Monthly motorcycle sales forecast: total first, then split by model family.

* **Total:** the average of two paths. One is the last 3 months' level, de-seasonalised
  and grown at a damped recent growth rate; the other is damped Holt on the
  de-seasonalised series. Averaging two reasonable methods is a cheap, robust hedge
  against either one's failure mode.
* **Split:** each family's share of the last 6 months. A family launched in the last
  6 months keeps its observed share. This is top-down: families always add up to the total.

Seasonality is a multiplicative month-of-year index from the training history. The
backtest is rolling-origin over the last 24 months (12-month horizon), against seasonal
naive (same month last year) and a flat last-12-months average.
"""

from __future__ import annotations

import numpy as np
import pandas as pd


def monthly(unit_sales: pd.DataFrame) -> pd.DataFrame:
    """Family x month unit counts (rows: Period months)."""
    m = unit_sales["Billing_Date"].dt.to_period("M")
    table = unit_sales.assign(month=m).pivot_table(
        index="month", columns="Model_Family", values="SlsVolQty", aggfunc="sum"
    )
    full = pd.period_range(table.index.min(), table.index.max(), freq="M")
    return table.reindex(full, fill_value=0).fillna(0)


def seasonal_index(total: pd.Series) -> np.ndarray:
    """12 multiplicative factors, month 1..12, from ratio to a centred 12-month mean."""
    trend = total.rolling(12, center=True, min_periods=12).mean()
    ratio = (total / trend).dropna()
    idx = ratio.groupby(ratio.index.month).median().reindex(range(1, 13)).fillna(1.0).to_numpy()
    return idx / idx.mean()


def damped_holt(y: np.ndarray, h: int, alpha=0.3, beta=0.1, phi=0.85) -> np.ndarray:
    level, trend = y[0], 0.0
    for v in y[1:]:
        prev = level
        level = alpha * v + (1 - alpha) * (level + phi * trend)
        trend = beta * (level - prev) + (1 - beta) * phi * trend
    return np.maximum(0, level + np.cumsum(phi ** np.arange(1, h + 1)) * trend)


def forecast_total(total: pd.Series, h: int) -> np.ndarray:
    si = seasonal_index(total)
    months = total.index.month.to_numpy()
    deseason = total.to_numpy() / si[months - 1]
    future_m = ((months[-1] + np.arange(1, h + 1) - 1) % 12) + 1
    level = deseason[-3:].mean()
    yoy = deseason[-12:].sum() / max(deseason[-24:-12].sum(), 1e-9) - 1
    growth = np.clip(yoy, -0.3, 0.3) / 12
    path_a = level * np.cumprod(np.full(h, 1 + growth) ** (0.9 ** np.arange(h)))
    path_b = damped_holt(deseason, h)
    return (0.5 * path_a + 0.5 * path_b) * si[future_m - 1]


def split(table: pd.DataFrame, total_fc: np.ndarray) -> pd.DataFrame:
    recent = table.iloc[-6:].sum()
    share = recent / max(recent.sum(), 1e-9)
    return pd.DataFrame(np.outer(total_fc, share.to_numpy()), columns=table.columns)


def backtest(table: pd.DataFrame, h: int = 12, n_origins: int = 13) -> pd.DataFrame:
    """Rolling origins over the last ``n_origins + h - 1`` months. WAPE and bias per method."""
    total = table.sum(axis=1)
    rows = []
    for k in range(n_origins):
        cut = len(total) - h - (n_origins - 1 - k)
        train, test = total.iloc[:cut], total.iloc[cut : cut + h].to_numpy()
        fam_train, fam_test = table.iloc[:cut], table.iloc[cut : cut + h]
        candidates = {
            "combined (this project)": forecast_total(train, h),
            "seasonal naive": train.iloc[-12:].to_numpy()[:h],
            "flat 12-month average": np.full(h, train.iloc[-12:].mean()),
        }
        for name, fc in candidates.items():
            fam_fc = split(fam_train, fc)
            rows.append(
                {
                    "origin": str(train.index[-1] + 1),
                    "method": name,
                    "total_wape": np.abs(test - fc).sum() / test.sum(),
                    "total_bias": (fc.sum() - test.sum()) / test.sum(),
                    "family_wape": np.abs(fam_test.to_numpy() - fam_fc.to_numpy()).sum()
                    / fam_test.to_numpy().sum(),
                }
            )
    return pd.DataFrame(rows)
