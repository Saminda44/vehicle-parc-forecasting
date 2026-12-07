"""Motorcycle sales, vehicles still on the road, and the parts demand they drive.

Demo mode generates, in the shape of the gold tables:

* ``gld_unit_sales``: one row per vehicle sold (date, model, family, segment, colour),
  12 years of history with seasonality, growth and model launches,
* a de-registration table: when each vehicle left the road, *censored* at the
  observation date (most vehicles are still running, so their lifetime is unknown).
  Real gold data has no such table; see ``survival.py`` for what real mode does instead,
* monthly demand for fleet-driven parts: each part fits one model family, and its
  demand follows the number of that family's bikes on the road at each age times a
  replacement rate by age (a clutch plate wears out at 5-8 years, not at 1).

Nothing here comes from a real company: model names, volumes and lifetimes are invented.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

FAMILIES = {
    # family: (segment, monthly base volume, launch year, Weibull scale in years)
    "CITY 110": ("commuter", 420, 2014, 17.0),
    "CITY 125": ("commuter", 260, 2016, 16.0),
    "TOUR 150": ("commuter", 150, 2017, 15.0),
    "SPORT 155": ("sport", 90, 2019, 11.0),
    "SCOOT 125": ("scooter", 120, 2021, 13.0),
    "SPORT 250": ("sport", 25, 2024, 10.0),
}
WEIBULL_SHAPE = 2.2
START, END = "2014-01", "2025-12"  # sales history; observation date = end of 2025
COLOURS = ["BLACK", "RED", "BLUE", "WHITE", "GREY"]


@dataclass
class Demo:
    unit_sales: pd.DataFrame  # gold-shaped sales, one row per vehicle
    lifetimes: pd.DataFrame  # VIN, years observed, scrapped (bool): censored lifetimes
    parts_demand: pd.DataFrame  # part, family, month, demand
    true_rates: pd.DataFrame  # part, age, replacement rate per bike per month


def generate(seed: int = 4) -> Demo:
    rng = np.random.default_rng(seed)
    months = pd.period_range(START, END, freq="M")
    season = 1 + 0.18 * np.sin(2 * np.pi * (months.month.to_numpy() - 3) / 12)
    rows = []
    for fam, (seg, base, launch, _) in FAMILIES.items():
        age = (months.year - launch) + months.month / 12
        ramp = np.clip(age / 1.5, 0, 1)  # sales ramp up over the first 18 months
        growth = 1.04 ** np.clip(months.year - 2014, 0, None)
        shock = np.where(
            (months.year == 2020) & (months.month.isin([4, 5, 6])), 0.3, 1.0
        )  # lockdown
        mu = base * ramp * season * growth * shock * (months.year >= launch)
        qty = rng.poisson(mu)
        for m, q in zip(months, qty, strict=True):
            if q:
                rows.append((m, fam, seg, int(q)))
    sales = []
    vin = 0
    for m, fam, seg, q in rows:
        days = rng.integers(0, 28, q)
        colours = rng.choice(COLOURS, q, p=[0.35, 0.2, 0.2, 0.15, 0.1])
        for d, c in zip(days, colours, strict=True):
            vin += 1
            sales.append(
                {
                    "Billing_Date": m.start_time + pd.Timedelta(days=int(d)),
                    "Year": m.year,
                    "Month": m.month,
                    "Model": fam.replace(" ", "")[:6] + "X",
                    "Model_Family": fam,
                    "Segment": seg,
                    "Color": c,
                    "VIN": f"DEMO{vin:08d}",
                    "SlsVolQty": 1.0,
                }
            )
    unit_sales = pd.DataFrame(sales)

    # Lifetimes: Weibull by family, censored at the observation date.
    obs_end = pd.Timestamp("2025-12-31")
    scale = unit_sales["Model_Family"].map({f: v[3] for f, v in FAMILIES.items()}).to_numpy()
    life = scale * rng.weibull(WEIBULL_SHAPE, len(unit_sales))
    on_road = (obs_end - unit_sales["Billing_Date"]).dt.days.to_numpy() / 365.25
    lifetimes = pd.DataFrame(
        {
            "VIN": unit_sales["VIN"],
            "Model_Family": unit_sales["Model_Family"],
            "Segment": unit_sales["Segment"],
            "years": np.minimum(life, on_road),
            "scrapped": life <= on_road,
        }
    )

    parts, rates = _parts(unit_sales, lifetimes, months, rng)
    return Demo(unit_sales, lifetimes, parts, rates)


def _parts(unit_sales, lifetimes, months, rng) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Fleet-driven parts demand: bikes on the road by age x replacement rate by age."""
    ages = np.arange(0, 13)
    profiles = {
        "wear": np.exp(-0.5 * ((ages - 6) / 2.2) ** 2),  # clutch plates, chains
        "service": np.clip(ages / 2, 0, 1),  # filters: every bike, from year 1
        "late": 1 / (1 + np.exp(-(ages - 9))),  # parts that fail late in life
    }
    fleet = uio_by_age_month(unit_sales, lifetimes, months)  # (family, month, age) -> bikes
    out, true = [], []
    part = 0
    for fam in FAMILIES:
        for kind, prof in profiles.items():
            for _ in range(4):
                part += 1
                pid = f"PT{part:04d}"
                level = rng.uniform(0.002, 0.02)
                rate = level * prof
                bikes = (
                    fleet.loc[fam].reindex(index=months, columns=ages, fill_value=0).to_numpy()
                )  # (months, ages)
                mu = bikes @ rate
                demand = rng.poisson(mu)
                out.append(
                    pd.DataFrame(
                        {
                            "part": pid,
                            "family": fam,
                            "kind": kind,
                            "month": months,
                            "demand": demand,
                        }
                    )
                )
                true.append(pd.DataFrame({"part": pid, "age": ages, "rate": rate}))
    return pd.concat(out, ignore_index=True), pd.concat(true, ignore_index=True)


def uio_by_age_month(
    unit_sales: pd.DataFrame, lifetimes: pd.DataFrame, months: pd.PeriodIndex
) -> pd.DataFrame:
    """Bikes actually on the road, by family, month and whole-year age (demo truth)."""
    sold = unit_sales["Billing_Date"].dt.to_period("M")
    end_life = unit_sales["Billing_Date"] + pd.to_timedelta(lifetimes["years"] * 365.25, unit="D")
    scrapped = lifetimes["scrapped"].to_numpy()
    frames = []
    sold_ord = np.array([p.ordinal for p in sold])
    end_ord = np.where(
        scrapped, np.array([p.ordinal for p in end_life.dt.to_period("M")]), np.iinfo(np.int64).max
    )
    fam = unit_sales["Model_Family"].to_numpy()
    for m in months:
        alive = (sold_ord <= m.ordinal) & (end_ord > m.ordinal)
        age = (m.ordinal - sold_ord[alive]) // 12
        frames.append(pd.DataFrame({"family": fam[alive], "month": m, "age": age}))
    df = pd.concat(frames)
    return df.groupby(["family", "month", "age"]).size().unstack(fill_value=0)
