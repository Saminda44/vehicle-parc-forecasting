"""Units in operation (UIO) by age, and parts demand driven by the fleet.

UIO: every monthly sales cohort, aged forward and thinned by survival:

    UIO(family, month, age) = sum over cohorts of  sold(cohort) * S(age of cohort)

Parts demand: a part fitting one family is modelled as bikes on the road at each age
times a replacement rate per bike at that age,

    demand(t) = sum over ages a of  UIO(t, a) * rate(a)

The rates are fitted by non-negative least squares with a smoothness penalty (rates
should change gradually with age; non-negative, because a bike cannot un-buy a part):

    minimise ||y - X rate||^2 + alpha ||D rate||^2   subject to rate >= 0

where D takes differences between neighbouring ages. This is the model to use when a
fleet is ageing into a part's wear-out years: history alone cannot see that coming.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.optimize import nnls

from parc.survival import Weibull

AGES = np.arange(0, 13)


def expected_uio(
    sold: pd.DataFrame, curves: dict[str, Weibull], months: pd.PeriodIndex
) -> dict[str, np.ndarray]:
    """``sold``: family x month counts (Period index).

    Returns family -> array of shape (len(months), ages)."""
    out = {}
    for fam in sold.columns:
        cohorts = sold[fam]
        cohorts = cohorts[cohorts > 0]
        c_ord = np.array([p.ordinal for p in cohorts.index])
        counts = cohorts.to_numpy(float)
        grid = np.zeros((len(months), len(AGES)))
        for i, m in enumerate(months):
            age_m = m.ordinal - c_ord
            ok = age_m >= 0
            alive = counts[ok] * curves[fam].survival(age_m[ok] / 12)
            yrs = np.minimum(age_m[ok] // 12, AGES[-1])
            grid[i] = np.bincount(yrs, weights=alive, minlength=len(AGES))[: len(AGES)]
        out[fam] = grid
    return out


def fit_rates(uio: np.ndarray, demand: np.ndarray, alpha: float = 50.0) -> np.ndarray:
    """Penalised non-negative least squares for replacement rates by age."""
    scale = max(uio.max(), 1.0)
    X = uio / scale
    D = np.diff(np.eye(uio.shape[1]), axis=0)
    A = np.vstack([X, np.sqrt(alpha) * D])
    b = np.concatenate([demand, np.zeros(D.shape[0])])
    rate, _ = nnls(A, b)
    return rate / scale


def evaluate_parts(
    parts: pd.DataFrame,
    uio_train: dict[str, np.ndarray],
    uio_test: dict[str, np.ndarray],
    n_train: int,
) -> pd.DataFrame:
    """Fleet-driven vs history-only forecasts for the test months, per part."""
    rows = []
    for (pid, fam, kind), g in parts.groupby(["part", "family", "kind"]):
        y = g.sort_values("month")["demand"].to_numpy(float)
        y_train, y_test = y[:n_train], y[n_train:]
        rate = fit_rates(uio_train[fam], y_train)
        fc = {
            "fleet-driven": uio_test[fam] @ rate,
            "last 12 months average": np.full(len(y_test), y_train[-12:].mean()),
            "same month last year": y_train[-12:][: len(y_test)],
        }
        for name, f in fc.items():
            rows.append(
                {
                    "part": pid,
                    "family": fam,
                    "kind": kind,
                    "method": name,
                    "actual": y_test.sum(),
                    "forecast": f.sum(),
                    "abs_error": np.abs(y_test - f).sum(),
                }
            )
    return pd.DataFrame(rows)
