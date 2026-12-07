import numpy as np
import pandas as pd
import pytest

from parc import fleet, sales_forecast, survival
from parc.run import censor_at, read_unit_sales


def censored_sample(n=20000, shape=2.2, scale=15.0, max_follow=10.0, seed=0):
    rng = np.random.default_rng(seed)
    life = scale * rng.weibull(shape, n)
    follow = rng.uniform(0, max_follow, n)  # bikes sold at different times
    return np.minimum(life, follow), life <= follow


def test_kaplan_meier_matches_lifelines():
    lifelines = pytest.importorskip("lifelines")
    t, e = censored_sample(3000)
    grid = np.array([1.0, 3.0, 5.0, 8.0])
    km = lifelines.KaplanMeierFitter().fit(t, e)
    np.testing.assert_allclose(
        survival.kaplan_meier(t, e, grid), km.survival_function_at_times(grid).to_numpy(), atol=1e-9
    )


def test_censored_weibull_recovers_truth_and_naive_fits_do_not():
    t, e = censored_sample()
    w = survival.fit_weibull(t, e)
    assert w.shape == pytest.approx(2.2, rel=0.08)
    assert w.scale == pytest.approx(15.0, rel=0.08)
    for bad in survival.naive_fits(t, e).values():
        assert bad.median < 0.6 * w.median  # both mistakes badly understate lifetime


def test_expected_uio_ages_and_thins_cohorts():
    months = pd.period_range("2020-01", "2022-01", freq="M")
    sold = pd.DataFrame({"F": 0.0}, index=months)
    sold.loc[pd.Period("2020-01", "M"), "F"] = 100
    keep_all = {"F": survival.Weibull(2.0, 1e9)}
    grid = fleet.expected_uio(sold, keep_all, pd.PeriodIndex([pd.Period("2022-01", "M")]))["F"]
    assert grid[0, 2] == pytest.approx(100)  # 24 months old -> age 2, nobody scrapped
    half = {"F": survival.Weibull(1.0, 2 / np.log(2))}  # median life exactly 2 years
    grid = fleet.expected_uio(sold, half, pd.PeriodIndex([pd.Period("2022-01", "M")]))["F"]
    assert grid[0, 2] == pytest.approx(50, rel=1e-6)


def test_fit_rates_recovers_a_smooth_profile():
    rng = np.random.default_rng(1)
    uio = rng.uniform(500, 3000, (120, len(fleet.AGES)))
    true = 0.01 * np.exp(-0.5 * ((fleet.AGES - 6) / 2.5) ** 2)
    y = uio @ true
    est = fleet.fit_rates(uio, y, alpha=1.0)
    assert (est >= 0).all()
    np.testing.assert_allclose(est, true, atol=0.0015)


def test_sales_split_adds_up_and_backtest_runs():
    months = pd.period_range("2019-01", "2024-12", freq="M")
    rng = np.random.default_rng(2)
    table = pd.DataFrame(
        {"A": rng.poisson(100, len(months)), "B": rng.poisson(50, len(months))}, index=months
    )
    fc = sales_forecast.forecast_total(table.sum(axis=1), 12)
    parts = sales_forecast.split(table, fc)
    np.testing.assert_allclose(parts.sum(axis=1).to_numpy(), fc)
    bt = sales_forecast.backtest(table, n_origins=3)
    assert set(bt["method"]) == {
        "combined (this project)",
        "seasonal naive",
        "flat 12-month average",
    }
    assert len(bt) == 9


def test_censor_at_hides_the_future():
    sold = pd.Series(pd.to_datetime(["2020-01-01", "2023-01-01", "2025-06-01"]))
    lt = pd.DataFrame(
        {"VIN": list("abc"), "years": [1.0, 2.5, 0.2], "scrapped": [True, True, False]}
    )
    known = censor_at(lt, sold, pd.Timestamp("2024-01-01")).set_index("VIN")
    assert "c" not in known.index  # sold after the cut-off
    assert known.loc["a", "scrapped"]  # scrapped in 2021: known by 2024
    assert not known.loc["b", "scrapped"]  # scrapped in 2025: not yet known in 2024
    assert known.loc["b", "years"] == pytest.approx(1.0, abs=0.01)


def test_real_reader_drops_personal_data(tmp_path):
    pd.DataFrame(
        {
            "Billing_Date": ["2025-01-03"],
            "Model": ["X1"],
            "SlsVolQty": [1],
            "VIN": ["SECRET"],
            "Age_At_Purchase": [33],
        }
    ).to_csv(tmp_path / "gld_unit_sales.csv", index=False)
    df = read_unit_sales(tmp_path)
    assert "VIN" not in df and "Age_At_Purchase" not in df
    assert df["Model_Family"].tolist() == ["X1"]
