# 📈 FUTURE_ML_1 — Sales Forecasting

Forecasting daily sales revenue from historical order data, with a static
dashboard to explore the results.

**Live demo:** 🟢 [futureml1.vercel.app](https://futureml1.vercel.app)

## Problem

Given past orders, predict total revenue for each of the next 30 days — the
kind of forecast a sales team uses for targets, staffing and inventory.

## Data

`sales_data.csv` — 1,000 orders from **2019-01-02 to 2020-12-30** (536 of 729
days have orders), total revenue **€113,361,738.71**, average order value
€113,361.74. Columns: country, order value (EUR), cost, date, category,
customer name, sales manager, sales rep, device type, order id.

Only anonymised aggregates are ever exported: customer and staff names do not
appear in `data.json`, `forecast_output.csv` or the dashboard.

## Method

1. **Aggregate** orders into a daily revenue series; days with no orders = €0.
2. **Features (past only):** revenue lagged 1 / 7 / 14 days, trailing 7- and
   28-day means, linear trend, day-of-week and day-of-year seasonality
   (sin/cos encoded).
3. **Model:** ridge regression, implemented in pure Python (standard library
   only — no pandas/scikit-learn install needed). Regularisation strength λ is
   chosen on a validation slice at the end of the training period.
4. **Evaluation:** time-based split — train on the first 80% of days
   (2019-01-30 → 2020-08-11), test on the most recent 20%
   (2020-08-12 → 2020-12-30), which the model never sees during training.
5. **Forecast:** refit on all data, then predict the next 30 calendar days
   (2020-12-31 → 2021-01-29) recursively, feeding each prediction back in as
   history. Forecast total: **€4,662,944.74** (~€155,431/day).

### What was fixed vs. the original version

| Original issue | Fix |
|---|---|
| "Future" = last 30 *historical* rows re-predicted | True next-30-calendar-days forecast |
| Random train/test split on time data (future leaks into training) | Time-based split |
| `cost` used as a feature (~83% of order value = near-leakage; unknown for future orders) | Dropped |
| Categorical columns label-encoded as arbitrary integers | Not used as features for a total-revenue forecast; shown as aggregate breakdowns |
| No evaluation metrics | MAE / RMSE / R², reported next to a naive baseline |
| Customer names in the dataset flowed toward outputs | Only anonymised aggregates exported |
| Needed pandas + scikit-learn + matplotlib | Standard library only; dashboard is static HTML/CSS/JS |

## Results (held-out test period, daily revenue)

| Model | MAE | RMSE | R² |
|---|---|---|---|
| Ridge (λ=1000, chosen by validation) | €115,402.20 | €148,168.92 | −0.0189 |
| Baseline: predict training-period mean | €113,301.63 | €146,817.08 | −0.0004 |

**Honest reading:** the model does *not* beat the naive baseline on this data.
That is expected — ~1.4 very large, irregular orders per day means daily
revenue is mostly noise, with little learnable temporal signal (a heavily
regularised model correctly shrinks toward the mean). The point of this
project is a correct, leakage-free forecasting pipeline with transparent
evaluation; on data with real seasonality/trend (e.g. retail daily sales),
the same pipeline would be expected to show genuine skill.

## Dashboard

`index.html` + `styles.css` + `app.js` (no build step, no CDN — charts are
hand-rolled SVG) reading `data.json`:

- KPI cards (total/average revenue, 30-day forecast total)
- Monthly revenue chart
- Actual vs predicted over the held-out test period (weekly totals) + metrics table
- Next-30-days forecast chart
- Revenue breakdowns by category and country
- **What-if form** that runs the exact exported ridge coefficients in the browser

## How to run

```bash
# Regenerate forecast_output.csv and data.json (Python 3, no dependencies)
python3 sales_forecasting.py

# Serve the dashboard locally
python3 -m http.server 8000
# open http://localhost:8000
```

Optional flags: `--input`, `--forecast-out`, `--data-out`.

## Deploy (Vercel)

This repo is deploy-ready as a static site: import it in Vercel with no build
command and the repository root as the output directory (`vercel.json` is
included). `data.json` is committed, so the dashboard works without running
Python at deploy time; re-run the script and commit when the data changes.

## Files

| File | Purpose |
|---|---|
| `sales_forecasting.py` | Data pipeline, model, evaluation, 30-day forecast, `data.json` export |
| `sales_data.csv` | Input orders (1,000 rows) |
| `forecast_output.csv` | Generated next-30-days forecast (regenerate with the script) |
| `data.json` | Aggregates, metrics, forecast and model coefficients for the dashboard |
| `index.html` / `styles.css` / `app.js` | Static dashboard |
| `forecast-lib.js` | Browser-only "forecast your own CSV" pipeline (JS mirror of the Python model; file never leaves the browser) |
| `tests/forecast-lib.test.js` | Node tests for the CSV parser + forecaster (`node tests/forecast-lib.test.js`) |
| `vercel.json` | Static deploy config |

## Author

Priya Bharti — [github.com/priya12996](https://github.com/priya12996)

## Forecast API

`POST /api/forecast` with JSON `{"date":"2020-12-31","lag1":297858,"lag7":128332,"lag14":202869,"roll7":128332,"roll28":202869}` runs the exported ridge coefficients server-side with validation (400/405 JSON errors); the what-if form falls back to the identical JS computation, labelled, if the API is unreachable. Scale note: average daily revenue is about €155,503 (avg order €113,362), so what-if predictions around €155k–€160k are expected — not a units error.

## Forecast your own CSV

The dashboard can forecast **your own** sales data: upload a CSV with
`date` and `revenue` columns (order-level rows are summed per day, missing
days count as 0, at least 90 days of history). The identical leakage-free
pipeline (past-only features, lambda chosen on a validation slice, time-based
80/20 split, metrics vs the train-mean baseline, recursive 30-day forecast)
runs entirely in the browser via `forecast-lib.js` — the file is never sent
to a server. The forecast can be downloaded as CSV, and a clearly-labelled
synthetic sample CSV is offered for trying it out.
