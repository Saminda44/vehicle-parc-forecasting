"""How long motorcycles stay on the road: survival analysis with censoring.

Most bikes ever sold are still running, so their lifetime is not known yet, only that it
is *at least* their current age. That is right-censoring. Two common mistakes:

* dropping running bikes and fitting only scrapped ones: keeps only the short lives,
  so lifetime is badly underestimated;
* treating running bikes as if scrapped today: same bias, smaller.

This module fits survival properly:

* ``kaplan_meier``: non-parametric survival curve S(t), product over event times of
  (1 - deaths / at risk). Censored bikes count as at risk until they drop out.
* ``fit_weibull``: maximum likelihood with censoring. Scrapped bikes contribute the
  density f(t), running bikes the survival S(t) = exp(-(t / scale) ** shape).

Real gold data has **no de-registration records**, so survival cannot be fitted there.
Real mode uses the scenario curves in ``SCENARIOS`` instead (Weibull shape 2.2, scale 12 /
16 / 20 years) and says so in its output.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
from scipy.optimize import minimize

SCENARIOS = {"short life": (2.2, 12.0), "base": (2.2, 16.0), "long life": (2.2, 20.0)}


@dataclass(frozen=True)
class Weibull:
    shape: float
    scale: float

    def survival(self, t: np.ndarray) -> np.ndarray:
        return np.exp(-((np.asarray(t, float) / self.scale) ** self.shape))

    @property
    def median(self) -> float:
        return float(self.scale * np.log(2) ** (1 / self.shape))


def kaplan_meier(years: np.ndarray, event: np.ndarray, grid: np.ndarray) -> np.ndarray:
    """S(t) on ``grid`` from durations and event flags (True = scrapped)."""
    t = np.sort(np.asarray(years, float))
    scrapped = np.sort(np.asarray(years, float)[np.asarray(event, bool)])
    times, deaths = np.unique(scrapped, return_counts=True)
    at_risk = len(t) - np.searchsorted(t, times, side="left")  # still on the road just before t
    s = np.cumprod(1 - deaths / at_risk)
    pos = np.searchsorted(times, np.asarray(grid, float), side="right") - 1
    return np.where(pos >= 0, s[np.clip(pos, 0, None)], 1.0)


def fit_weibull(years: np.ndarray, event: np.ndarray) -> Weibull:
    t = np.maximum(np.asarray(years, float), 1e-3)
    e = np.asarray(event, bool)

    def nll(theta):
        k, lam = np.exp(theta)
        z = (t / lam) ** k
        log_f = np.log(k / lam) + (k - 1) * np.log(t / lam) - z
        return -(log_f[e].sum() - z[~e].sum())

    res = minimize(
        nll,
        x0=np.log([1.5, np.median(t) * 3]),
        method="Nelder-Mead",
        options={"xatol": 1e-6, "fatol": 1e-6, "maxiter": 2000},
    )
    k, lam = np.exp(res.x)
    return Weibull(float(k), float(lam))


def naive_fits(years: np.ndarray, event: np.ndarray) -> dict[str, Weibull]:
    """The two common mistakes, for comparison."""
    t, e = np.asarray(years), np.asarray(event, bool)
    return {
        "scrapped bikes only": fit_weibull(t[e], np.ones(e.sum(), bool)),
        "running bikes counted as scrapped": fit_weibull(t, np.ones(len(t), bool)),
    }


def by_segment(lifetimes: pd.DataFrame) -> dict[str, Weibull]:
    return {
        seg: fit_weibull(g["years"].to_numpy(), g["scrapped"].to_numpy())
        for seg, g in lifetimes.groupby("Segment")
    }
