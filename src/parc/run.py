"""Bike sales forecast, fleet survival, units in operation by age, and fleet-driven parts demand.

    python -m parc.run                    # demo data
    python -m parc.run --data D:/gold     # real gld_unit_sales (survival from scenarios: see below)

Real gold data has no de-registration records, so survival cannot be estimated from it.
Real mode therefore uses the scenario curves in ``survival.SCENARIOS`` and writes UIO under
each scenario; the survival fit and the parts back-test run in demo mode only.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from parc import fleet, sales_forecast, survival  # noqa: E402
from parc.data import FAMILIES, generate  # noqa: E402

HOLDOUT_START = pd.Period("2025-01", "M")


def censor_at(lifetimes: pd.DataFrame, sold_dates: pd.Series, date: pd.Timestamp) -> pd.DataFrame:
    """What was knowable at ``date``: bikes sold by then, lifetimes censored at that date."""
    on_road = (date - sold_dates).dt.days / 365.25
    keep = on_road > 0
    years = np.minimum(lifetimes["years"], on_road)
    scrapped = lifetimes["scrapped"] & (lifetimes["years"] <= on_road)
    return lifetimes.assign(years=years, scrapped=scrapped)[keep]


def read_unit_sales(folder: Path) -> pd.DataFrame:
    for ext, reader in ((".parquet", pd.read_parquet), (".csv", pd.read_csv)):
        p = folder / f"gld_unit_sales{ext}"
        if p.exists():
            df = reader(p)
            break
    else:
        raise FileNotFoundError(f"no gld_unit_sales file in {folder}")
    missing = [c for c in ("Billing_Date", "Model", "SlsVolQty") if c not in df]
    if missing:
        raise ValueError(f"gld_unit_sales: missing columns {missing}")
    df["Billing_Date"] = pd.to_datetime(df["Billing_Date"], errors="coerce")
    df["SlsVolQty"] = pd.to_numeric(df["SlsVolQty"], errors="coerce").fillna(0)
    if "Model_Family" not in df:
        df["Model_Family"] = df["Model"]
    # Personal data (VIN, customer) is not needed beyond counting: drop it on read.
    return df.drop(
        columns=[c for c in ("VIN", "Customer_Id", "Age_At_Purchase") if c in df]
    ).dropna(subset=["Billing_Date"])


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path)
    args = parser.parse_args(argv)
    out = Path("real_results" if args.data else "results")
    out.mkdir(exist_ok=True)

    if args.data:
        sales = read_unit_sales(args.data)
        table = sales_forecast.monthly(sales)
        bt = sales_forecast.backtest(table)
        bt.to_csv(out / "sales_backtest.csv", index=False)
        print(bt.groupby("method")[["total_wape", "total_bias", "family_wape"]].mean().round(3))
        months = pd.period_range(table.index[-1] + 1, periods=12, freq="M")
        fc = sales_forecast.split(table, sales_forecast.forecast_total(table.sum(axis=1), 12))
        fc.index = months
        sold = pd.concat([table, fc])
        frames = []
        for name, (k, lam) in survival.SCENARIOS.items():
            curves = {f: survival.Weibull(k, lam) for f in sold.columns}
            uio = fleet.expected_uio(sold, curves, pd.PeriodIndex([table.index[-1], months[-1]]))
            for fam, grid in uio.items():
                for j, label in enumerate(("now", "in 12 months")):
                    frames.append(
                        pd.DataFrame(
                            {
                                "scenario": name,
                                "family": fam,
                                "when": label,
                                "age": fleet.AGES,
                                "uio": grid[j].round(),
                            }
                        )
                    )
        pd.concat(frames).to_csv(out / "feat_uio_by_age.csv", index=False)
        print(
            "Survival: scenario curves (no de-registration data). UIO written to",
            out / "feat_uio_by_age.csv",
        )
        return

    demo = generate()
    sold_all = sales_forecast.monthly(demo.unit_sales)

    # 1. Sales forecast back-test.
    bt = sales_forecast.backtest(sold_all)
    bt_summary = bt.groupby("method")[["total_wape", "total_bias", "family_wape"]].mean().round(4)
    bt.to_csv(out / "sales_backtest.csv", index=False)

    # 2. Survival: proper censored fit vs the two common mistakes, against the truth.
    lt = demo.lifetimes
    grid = np.arange(0, 21)
    proper = survival.fit_weibull(lt["years"].to_numpy(), lt["scrapped"].to_numpy())
    naive = survival.naive_fits(lt["years"].to_numpy(), lt["scrapped"].to_numpy())
    segs = survival.by_segment(lt)
    truth_scale = {f: v[3] for f, v in FAMILIES.items()}
    surv_table = pd.DataFrame(
        [
            {
                "fit": "censored Weibull (this project)",
                "shape": proper.shape,
                "scale": proper.scale,
                "median_life": proper.median,
            }
        ]
        + [
            {"fit": k, "shape": w.shape, "scale": w.scale, "median_life": w.median}
            for k, w in naive.items()
        ]
    ).round(2)
    seg_table = pd.DataFrame(
        [
            {
                "segment": s,
                "fitted_scale": round(w.scale, 2),
                "fitted_shape": round(w.shape, 2),
                "median_life": round(w.median, 1),
            }
            for s, w in segs.items()
        ]
    )
    km = survival.kaplan_meier(lt["years"].to_numpy(), lt["scrapped"].to_numpy(), grid)

    # 3. Fleet-driven parts demand, back-tested on 2025 with what was known at end-2024.
    cutoff = pd.Timestamp("2024-12-31")
    known = censor_at(lt, demo.unit_sales["Billing_Date"], cutoff)
    fam_of = demo.unit_sales.set_index("VIN")["Model_Family"]
    curves = {}
    for fam in sold_all.columns:
        g = known[known["VIN"].map(fam_of) == fam]
        curves[fam] = survival.fit_weibull(g["years"].to_numpy(), g["scrapped"].to_numpy())
    train_sold = sold_all.loc[: HOLDOUT_START - 1]
    fc = sales_forecast.split(train_sold, sales_forecast.forecast_total(train_sold.sum(axis=1), 12))
    fc.index = pd.period_range(HOLDOUT_START, periods=12, freq="M")
    months_all = sold_all.index
    train_months = months_all[months_all < HOLDOUT_START]
    uio_train = fleet.expected_uio(train_sold, curves, train_months)
    uio_test = fleet.expected_uio(pd.concat([train_sold, fc]), curves, fc.index)
    scores = fleet.evaluate_parts(demo.parts_demand, uio_train, uio_test, len(train_months))
    parts_summary = (
        scores.groupby(["kind", "method"])
        .apply(
            lambda d: pd.Series(
                {
                    "wape": d["abs_error"].sum() / d["actual"].sum(),
                    "bias": d["forecast"].sum() / d["actual"].sum() - 1,
                }
            ),
            include_groups=False,
        )
        .round(3)
        .reset_index()
    )
    overall = (
        scores.groupby("method")
        .apply(lambda d: d["abs_error"].sum() / d["actual"].sum(), include_groups=False)
        .round(3)
    )

    # Feature tables for downstream projects.
    uio_now = fleet.expected_uio(sold_all, curves, pd.PeriodIndex([months_all[-1]]))
    pd.DataFrame(
        [
            {"family": f, "age": a, "uio": round(float(g[0, a]))}
            for f, g in uio_now.items()
            for a in fleet.AGES
        ]
    ).to_csv(out / "feat_uio_by_age.csv", index=False)

    surv_table.to_csv(out / "survival_fits.csv", index=False)
    seg_table.to_csv(out / "survival_by_segment.csv", index=False)
    parts_summary.to_csv(out / "parts_backtest.csv", index=False)
    meta = {
        "vehicles": len(demo.unit_sales),
        "share_scrapped_by_end_2025": round(float(lt["scrapped"].mean()), 3),
        "true_lifetime": {"shape": 2.2, "scale_by_family": truth_scale},
        "sales_backtest": bt_summary.to_dict(orient="index"),
        "parts_wape_overall": overall.to_dict(),
    }
    (out / "run.json").write_text(json.dumps(meta, indent=2, default=float))
    plot(grid, km, proper, naive, sold_all, out / "survival_and_fleet.png", uio_now)
    print(bt_summary, "\n", surv_table, "\n", seg_table, "\n", parts_summary, "\n", overall)


def plot(grid, km, proper, naive, sold_all, path, uio_now) -> None:
    fig, (a, b) = plt.subplots(1, 2, figsize=(11, 4), dpi=150)
    a.step(grid, km, where="post", color="#333", lw=1.5, label="Kaplan-Meier (all bikes)")
    a.plot(grid, proper.survival(grid), color="#1F5FA8", lw=2, label="Weibull, censoring handled")
    style = {"scrapped bikes only": "#C0392B", "running bikes counted as scrapped": "#D9822B"}
    for k, w in naive.items():
        a.plot(grid, w.survival(grid), "--", color=style[k], lw=1.5, label=f"Weibull, {k}")
    a.set_xlabel("Bike age (years)")
    a.set_ylabel("Share still on the road")
    a.legend(frameon=False, fontsize=7)
    total = np.zeros(len(fleet.AGES))
    for fam, g in uio_now.items():
        b.bar(fleet.AGES, g[0], bottom=total, label=fam, width=0.8)
        total += g[0]
    b.set_xlabel("Bike age (years)")
    b.set_ylabel("Bikes on the road, end of 2025")
    b.legend(frameon=False, fontsize=7, ncol=2)
    for ax in (a, b):
        ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


if __name__ == "__main__":
    main()
