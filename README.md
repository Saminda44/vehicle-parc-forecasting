# Vehicle Parc Forecasting

[![CI](https://github.com/Saminda44/vehicle-parc-forecasting/actions/workflows/ci.yml/badge.svg)](https://github.com/Saminda44/vehicle-parc-forecasting/actions/workflows/ci.yml) ![Python 3.12](https://img.shields.io/badge/python-3.12-blue) [![License: MIT](https://img.shields.io/badge/license-MIT-green)](LICENSE) [![Part of Spare Parts AI](https://img.shields.io/badge/portfolio-Spare%20Parts%20AI-17314f)](https://github.com/Saminda44/spare-parts-ai)

Spare-parts demand starts with the bikes on the road. This project forecasts motorcycle
sales, estimates how long bikes stay on the road (survival analysis with censoring),
projects the bikes in operation by age, and uses that fleet to forecast parts demand.
That last step lets a planner see an ageing fleet coming before it shows up in order
history.

Part of the [Spare Parts AI portfolio](https://github.com/Saminda44/spare-parts-ai). It
reads `gld_unit_sales` from
[spare-parts-ml-data-pipeline](https://github.com/Saminda44/spare-parts-ml-data-pipeline)
and writes `feat_uio_by_age.csv` (bikes on the road by family and age) for the
forecasting and inventory projects.

![Survival curves and the fleet by age](results/survival_and_fleet.png)

## Results (demo data: 146,644 bikes, 6 model families, 2014–2025)

### 1. Sales forecast

Back-tested over 13 rolling origins, each forecasting 12 months ahead:

| Method | Total error (WAPE) | Bias | Error by family |
|---|---:|---:|---:|
| **Combined (this project)** | **3.1%** | −2.3% | **5.7%** |
| Same month last year | 4.9% | −4.9% | 6.5% |
| Flat 12-month average | 12.0% | −4.9% | 12.9% |

The total is the average of two methods: recent level × damped growth, and damped
Holt, both on de-seasonalised sales. Families are split from it by their recent share,
so they always add up to the total.

### 2. How long bikes last: censoring decides the answer

By the end of 2025 only 8.6% of the bikes ever sold had been scrapped. For the other
91.4%, lifetime is unknown: it is *at least* their current age (right-censored). Three
ways to fit a Weibull lifetime to the same data:

| Fit | Median life | |
|---|---:|---|
| **Censoring handled (maximum likelihood)** | **14.0 years** | True median for these bikes: 13.3 years |
| Scrapped bikes only | 4.8 years | Keeps only the bikes that died young |
| Running bikes counted as scrapped today | 3.6 years | Treats "still running" as "dead" |

Both shortcuts understate lifetime by about 70%, which would make the fleet, and the
parts demand it drives, look far smaller than it is. The proper fit is 5% high overall,
because one Weibull is fitted to a mix of segments that age differently. Fitted per
segment, it lands close to the truth:

| Segment | Fitted median | True median |
|---|---:|---:|
| Commuter | 14.1 years | 13.9 |
| Scooter | 10.8 | 11.0 |
| Sport | 8.8 | 9.3 |

That is why the parts back-test below fits survival per model family, not once for all
bikes. The Kaplan–Meier curve agrees with the Weibull fit up to 12
years and then goes flat, because no bike in the data is older. Extrapolating beyond the
oldest bike needs a model.

### 3. Parts demand driven by the fleet

72 parts each fit one family, with demand that depends on bike age (wear parts peak
around 6 years, service parts apply from year 1, some parts fail late in life). Rates by
age were fitted on 2014–2024 and 2025 was forecast from the projected fleet, using only
information available at the end of 2024 (survival re-fitted with censoring at that date;
2025 sales from the forecast, not the actuals).

| Parts | Fleet-driven | Last 12 months average | Same month last year |
|---|---:|---:|---:|
| Service (filters, plugs) | **5.8%** | 14.8% | 15.0% |
| Wear (clutch plates, chains) | **11.6%** | 15.7% | 16.1% |
| Late-life failures | 46.0% | 43.9% | 44.3% |
| **All parts** | **9.2%** | 16.3% | 16.5% |

- **The fleet sees growth coming.** History-only forecasts are biased about 15% low on
  service and wear parts, because the fleet grew and aged during 2025. The fleet-driven
  forecast's bias is −3% for service parts and −2.5% for wear parts.
- **Late-life parts are the honest limit.** In 2025 the oldest cohorts reach 9–11 years,
  where these parts start failing, but almost no bike was that old during training, so
  their rates could not be learned. Every method misses by about 45%. Where the fleet has
  few bikes at an age, the fitted rate is a guess, not an estimate.

## Method

| Step | File | How |
|---|---|---|
| Sales forecast | `sales_forecast.py` | Multiplicative seasonal index; average of level × damped growth and damped Holt; top-down family split; rolling-origin back-test |
| Survival | `survival.py` | Kaplan–Meier written from the product-limit formula (a test checks it against `lifelines`); Weibull maximum likelihood with censoring (scrapped bikes contribute the density, running bikes the survival probability) |
| Bikes on the road | `fleet.expected_uio` | Every monthly sales cohort aged forward and thinned by S(age) |
| Parts from the fleet | `fleet.fit_rates` | Demand = Σ bikes(age) × rate(age); rates by non-negative least squares with a smoothness penalty between neighbouring ages |
| Leakage control | `run.censor_at` | The 2025 back-test uses lifetimes censored at the end of 2024: a bike scrapped in 2025 counts as still running |

## Real mode

```bash
python -m parc.run --data D:/gold
```

This reads `gld_unit_sales`. Personal columns (VIN, customer, age at purchase) are
dropped as the file is read, because counting bikes doesn't need them.

**Honest constraint:** the real gold layer has no de-registration records, so survival
**cannot be fitted** on real data. Real mode runs the sales back-test, then projects
bikes on the road under three scenario lifetimes (Weibull shape 2.2; scale 12, 16 or 20
years) and writes all three to `real_results/feat_uio_by_age.csv`. The fitted survival
above is shown on demo data, where lifetimes are known. With de-registration data, the
same code would fit it.

## Run it

```bash
python -m venv .venv && . .venv/bin/activate      # Windows: .venv\Scripts\activate
pip install -e ".[dev]"
python -m parc.run        # demo data, about 10 seconds, writes results/
pytest                    # 7 tests
```

The tests check:
- Kaplan–Meier matches `lifelines` to 1e-9;
- the censored Weibull recovers known parameters while both shortcuts understate life;
- bikes on the road are aged and thinned exactly;
- replacement rates are recovered;
- families add up to the total;
- censoring at a date hides later scrappings;
- the real reader drops personal data.

## Next steps

- Add de-registration or service-visit records to the pipeline, so survival can be
  fitted on real data rather than assumed.
- Fit rates by part group, not per part, so parts with little history borrow strength
  from similar parts.
- Use the fleet driver as an input to the global LightGBM model in
  [intermittent-demand-forecasting](https://github.com/Saminda44/intermittent-demand-forecasting).
