#!/usr/bin/env python3
"""
Sales forecasting for FUTURE_ML_1.

What this does
--------------
1. Loads order-level sales data (``sales_data.csv``).
2. Aggregates orders into a *daily* revenue series (EUR), filling days with
   no orders with 0 so the time axis is regular.
3. Builds leakage-safe features from the past only: lagged revenue
   (1 / 7 / 14 days ago), trailing 7- and 28-day means, a linear trend, and
   day-of-week / day-of-year seasonality (sin/cos encoded).
4. Evaluates with a **time-based split** (train on the past, test on the most
   recent 20% of days) and reports MAE, RMSE and R^2 next to a naive
   train-mean baseline, so the model's skill is judged honestly.
5. Refits on all data and forecasts the **next 30 calendar days** after the
   last observed date, recursively feeding each day's prediction back in as
   history for the following day.
6. Writes ``forecast_output.csv`` (date, predicted_sales) and ``data.json``
   (aggregates + metrics + model coefficients used by the static dashboard).

Design choices / fixes vs. the original version
-----------------------------------------------
- The original "future" was the last 30 *historical* rows re-predicted; this
  version forecasts genuinely future dates.
- The original used a random train/test split on time-ordered data, which
  leaks the future into training; this version splits by time.
- The original used ``cost`` as a feature. Cost is ~83% of order value in
  this dataset, i.e. near-leakage of the target, and it is unknown for future
  orders, so it is dropped.
- The original label-encoded categoricals (country, category, device, sales
  manager/rep) as arbitrary integers for a tree model. Here the forecast is
  for total daily revenue, so order attributes are not features at all;
  category/country/device are reported as aggregate breakdowns instead.
- Customer names (and sales staff names) never appear in any output: only
  anonymised aggregates are exported.
- The model is ridge regression implemented with the Python standard library
  only (no pandas/scikit-learn needed), which also makes its coefficients
  exportable so the dashboard's what-if form can run the exact same model in
  JavaScript. Regularisation strength is chosen on a validation slice taken
  from the end of the training period.

Honest limitation: this dataset is ~1.4 large, irregular orders per day, so
daily revenue is intrinsically noisy and hard to forecast. Expect R^2 near
or below zero against the test-period mean; the value here is a correct,
leakage-free pipeline with transparent metrics, not a crystal ball.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
from collections import defaultdict
from datetime import date, timedelta
from pathlib import Path

SCALE = 100_000.0  # model works in units of EUR 100k for numerical stability
LAMBDA_CANDIDATES = [0.1, 1.0, 10.0, 100.0, 1_000.0, 10_000.0]
FEATURE_NAMES = [
    "trend_years",
    "lag_1d",
    "lag_7d",
    "lag_14d",
    "rolling_7d_mean",
    "rolling_28d_mean",
    "dow_sin",
    "dow_cos",
    "year_sin",
    "year_cos",
]
MIN_HISTORY = 28  # days needed before the first feature row exists


# --------------------------------------------------------------------------
# Data loading / aggregation
# --------------------------------------------------------------------------

def parse_date(raw: str) -> date:
    raw = raw.strip()
    for fmt in ("%m/%d/%Y", "%Y-%m-%d", "%d/%m/%Y"):
        try:
            from datetime import datetime

            return datetime.strptime(raw, fmt).date()
        except ValueError:
            continue
    raise ValueError(f"Unrecognised date format: {raw!r}")


def parse_money(raw: str) -> float:
    return float(raw.replace(",", "").strip())


def load_orders(path: Path) -> list[dict]:
    with path.open(newline="", encoding="utf-8-sig") as fh:
        rows = list(csv.DictReader(fh))
    orders = []
    for row in rows:
        orders.append(
            {
                "date": parse_date(row["date"]),
                "value": parse_money(row["order_value_EUR"]),
                "category": row.get("category", "Unknown").strip(),
                "country": row.get("country", "Unknown").strip(),
                "device": row.get("device_type", "Unknown").strip(),
                # customer_name / sales_manager / sales_rep are deliberately
                # not carried forward: no personal names in any output.
            }
        )
    orders.sort(key=lambda o: o["date"])
    return orders


def daily_series(orders: list[dict]) -> tuple[list[date], list[float]]:
    totals: dict[date, float] = defaultdict(float)
    for order in orders:
        totals[order["date"]] += order["value"]
    start, end = min(totals), max(totals)
    dates = [start + timedelta(days=i) for i in range((end - start).days + 1)]
    return dates, [totals.get(d, 0.0) for d in dates]


# --------------------------------------------------------------------------
# Features (past-only: index i may only look at series[<i])
# --------------------------------------------------------------------------

def feature_row(series: list[float], dates: list[date], i: int) -> list[float]:
    d = dates[i]
    return [
        i / 365.25,
        series[i - 1] / SCALE,
        series[i - 7] / SCALE,
        series[i - 14] / SCALE,
        sum(series[i - 7 : i]) / 7 / SCALE,
        sum(series[i - 28 : i]) / 28 / SCALE,
        math.sin(2 * math.pi * d.weekday() / 7),
        math.cos(2 * math.pi * d.weekday() / 7),
        math.sin(2 * math.pi * d.timetuple().tm_yday / 365.25),
        math.cos(2 * math.pi * d.timetuple().tm_yday / 365.25),
    ]


# --------------------------------------------------------------------------
# Ridge regression (standard library only)
# --------------------------------------------------------------------------

def solve_linear_system(a: list[list[float]], b: list[float]) -> list[float]:
    """Gaussian elimination with partial pivoting."""
    n = len(b)
    m = [row[:] + [b[i]] for i, row in enumerate(a)]
    for col in range(n):
        pivot = max(range(col, n), key=lambda r: abs(m[r][col]))
        m[col], m[pivot] = m[pivot], m[col]
        for r in range(n):
            if r != col and m[col][col] != 0:
                factor = m[r][col] / m[col][col]
                for j in range(col, n + 1):
                    m[r][j] -= factor * m[col][j]
    return [m[i][n] / m[i][i] for i in range(n)]


class RidgeModel:
    """Ridge regression on standardised features; intercept is unpenalised
    because features and target are centred on the training means."""

    def __init__(self, lam: float):
        self.lam = lam
        self.feature_means: list[float] = []
        self.feature_stds: list[float] = []
        self.target_mean = 0.0
        self.coefficients: list[float] = []  # in standardised-feature space

    def fit(self, x: list[list[float]], y: list[float]) -> "RidgeModel":
        n_features = len(x[0])
        self.feature_means = [sum(row[j] for row in x) / len(x) for j in range(n_features)]
        self.feature_stds = []
        for j in range(n_features):
            var = sum((row[j] - self.feature_means[j]) ** 2 for row in x) / len(x)
            self.feature_stds.append(math.sqrt(var) or 1.0)
        self.target_mean = sum(y) / len(y)

        xs = [self._standardise(row) for row in x]
        yc = [v - self.target_mean for v in y]
        xtx = [
            [sum(xs[k][i] * xs[k][j] for k in range(len(xs))) for j in range(n_features)]
            for i in range(n_features)
        ]
        for i in range(n_features):
            xtx[i][i] += self.lam
        xty = [sum(xs[k][i] * yc[k] for k in range(len(xs))) for i in range(n_features)]
        self.coefficients = solve_linear_system(xtx, xty)
        return self

    def _standardise(self, row: list[float]) -> list[float]:
        return [
            (row[j] - self.feature_means[j]) / self.feature_stds[j]
            for j in range(len(row))
        ]

    def predict_one(self, row: list[float]) -> float:
        xs = self._standardise(row)
        return self.target_mean + sum(c * v for c, v in zip(self.coefficients, xs))

    def export(self) -> dict:
        """Everything the dashboard needs to run this exact model in JS."""
        return {
            "feature_names": FEATURE_NAMES,
            "feature_means": self.feature_means,
            "feature_stds": self.feature_stds,
            "coefficients": self.coefficients,
            "target_mean": self.target_mean,
            "scale": SCALE,
            "lambda": self.lam,
        }


# --------------------------------------------------------------------------
# Metrics
# --------------------------------------------------------------------------

def metrics(actual: list[float], predicted: list[float]) -> dict:
    n = len(actual)
    mean = sum(actual) / n
    mae = sum(abs(a - p) for a, p in zip(actual, predicted)) / n
    rmse = math.sqrt(sum((a - p) ** 2 for a, p in zip(actual, predicted)) / n)
    ss_res = sum((a - p) ** 2 for a, p in zip(actual, predicted))
    ss_tot = sum((a - mean) ** 2 for a in actual)
    return {
        "mae": round(mae, 2),
        "rmse": round(rmse, 2),
        "r2": round(1 - ss_res / ss_tot, 4) if ss_tot else 0.0,
    }


# --------------------------------------------------------------------------
# Main pipeline
# --------------------------------------------------------------------------

def breakdown(orders: list[dict], key: str) -> list[dict]:
    totals: dict[str, float] = defaultdict(float)
    counts: dict[str, int] = defaultdict(int)
    for order in orders:
        totals[order[key]] += order["value"]
        counts[order[key]] += 1
    grand = sum(totals.values())
    return [
        {
            "name": name,
            "revenue": round(totals[name], 2),
            "orders": counts[name],
            "share_pct": round(100 * totals[name] / grand, 2),
        }
        for name in sorted(totals, key=lambda n: totals[n], reverse=True)
    ]


def run(input_path: Path, forecast_path: Path, data_path: Path) -> dict:
    orders = load_orders(input_path)
    dates, series = daily_series(orders)

    indices = list(range(MIN_HISTORY, len(series)))
    split = int(len(indices) * 0.8)
    train_idx, test_idx = indices[:split], indices[split:]

    def xy(idxs):
        return (
            [feature_row(series, dates, i) for i in idxs],
            [series[i] / SCALE for i in idxs],
        )

    # --- choose lambda on a validation slice (last 20% of the train period)
    val_split = int(len(train_idx) * 0.8)
    sub_train, val_idx = train_idx[:val_split], train_idx[val_split:]
    x_sub, y_sub = xy(sub_train)
    x_val, y_val = xy(val_idx)
    best_lam, best_val_mae = None, math.inf
    for lam in LAMBDA_CANDIDATES:
        model = RidgeModel(lam).fit(x_sub, y_sub)
        preds = [max(0.0, model.predict_one(row)) for row in x_val]
        val_mae = sum(abs(a - p) for a, p in zip(y_val, preds)) / len(y_val)
        if val_mae < best_val_mae:
            best_lam, best_val_mae = lam, val_mae

    # --- evaluate on the held-out future (test) period
    x_train, y_train = xy(train_idx)
    x_test, y_test = xy(test_idx)
    eval_model = RidgeModel(best_lam).fit(x_train, y_train)
    test_pred = [max(0.0, eval_model.predict_one(row)) * SCALE for row in x_test]
    test_actual = [series[i] for i in test_idx]
    train_mean_daily = sum(series[i] for i in train_idx) / len(train_idx)
    model_metrics = metrics(test_actual, test_pred)
    baseline_metrics = metrics(test_actual, [train_mean_daily] * len(test_actual))

    # --- refit on all data and forecast the next 30 calendar days
    x_all, y_all = xy(indices)
    final_model = RidgeModel(best_lam).fit(x_all, y_all)
    ext_dates = dates[:]
    ext_series = series[:]
    forecast = []
    for _ in range(30):
        next_date = ext_dates[-1] + timedelta(days=1)
        ext_dates.append(next_date)
        row = feature_row(ext_series + [0.0], ext_dates, len(ext_dates) - 1)
        pred = max(0.0, final_model.predict_one(row)) * SCALE
        ext_series.append(pred)
        forecast.append({"date": next_date.isoformat(), "predicted_sales": round(pred, 2)})

    with forecast_path.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.writer(fh)
        writer.writerow(["date", "predicted_sales"])
        for point in forecast:
            writer.writerow([point["date"], point["predicted_sales"]])

    # --- aggregates for the dashboard (no personal names anywhere)
    monthly: dict[str, float] = defaultdict(float)
    monthly_orders: dict[str, int] = defaultdict(int)
    for order in orders:
        key = order["date"].strftime("%Y-%m")
        monthly[key] += order["value"]
        monthly_orders[key] += 1

    # Weekly actual-vs-predicted over the test period (daily is too noisy
    # to read; weekly sums keep the comparison honest and legible).
    weekly_test = []
    for start in range(0, len(test_idx) - 6, 7):
        chunk = range(start, start + 7)
        weekly_test.append(
            {
                "week_start": dates[test_idx[start]].isoformat(),
                "actual": round(sum(test_actual[i] for i in chunk), 2),
                "predicted": round(sum(test_pred[i] for i in chunk), 2),
            }
        )

    total_revenue = sum(o["value"] for o in orders)
    data = {
        "generated_from": "sales_data.csv",
        "orders": len(orders),
        "date_range": {"start": dates[0].isoformat(), "end": dates[-1].isoformat()},
        "days": len(dates),
        "days_with_orders": sum(1 for v in series if v > 0),
        "total_revenue": round(total_revenue, 2),
        "avg_order_value": round(total_revenue / len(orders), 2),
        "avg_daily_revenue": round(total_revenue / len(dates), 2),
        "monthly": [
            {"month": m, "revenue": round(monthly[m], 2), "orders": monthly_orders[m]}
            for m in sorted(monthly)
        ],
        "by_category": breakdown(orders, "category"),
        "by_country": breakdown(orders, "country"),
        "by_device": breakdown(orders, "device"),
        "evaluation": {
            "split": "time-based: train on first 80% of days, test on most recent 20%",
            "train_period": {
                "start": dates[train_idx[0]].isoformat(),
                "end": dates[train_idx[-1]].isoformat(),
            },
            "test_period": {
                "start": dates[test_idx[0]].isoformat(),
                "end": dates[test_idx[-1]].isoformat(),
            },
            "model": model_metrics,
            "baseline_train_mean": baseline_metrics,
            "chosen_lambda": best_lam,
            "weekly_test": weekly_test,
        },
        "forecast_30d": forecast,
        "forecast_total_30d": round(sum(p["predicted_sales"] for p in forecast), 2),
        "model": final_model.export(),
        # Defaults for the dashboard what-if form: most recent observed values.
        "recent": {
            "last_day_revenue": round(series[-1], 2),
            "rolling_7d_mean": round(sum(series[-7:]) / 7, 2),
            "rolling_28d_mean": round(sum(series[-28:]) / 28, 2),
            "next_date": forecast[0]["date"],
            "trend_years_next": round(len(dates) / 365.25, 4),
        },
    }
    data_path.write_text(json.dumps(data, indent=2) + "\n", encoding="utf-8")
    return data


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[1])
    parser.add_argument("--input", default="sales_data.csv", help="order-level CSV")
    parser.add_argument("--forecast-out", default="forecast_output.csv")
    parser.add_argument("--data-out", default="data.json", help="dashboard data JSON")
    args = parser.parse_args()

    data = run(Path(args.input), Path(args.forecast_out), Path(args.data_out))
    ev = data["evaluation"]
    print(f"Orders: {data['orders']}  ({data['date_range']['start']} to {data['date_range']['end']})")
    print(f"Total revenue: EUR {data['total_revenue']:,.2f}")
    print(f"Chosen lambda (validation): {ev['chosen_lambda']}")
    print(
        f"Test period {ev['test_period']['start']} to {ev['test_period']['end']}: "
        f"MAE EUR {ev['model']['mae']:,.2f}, RMSE EUR {ev['model']['rmse']:,.2f}, "
        f"R2 {ev['model']['r2']}"
    )
    print(
        f"Baseline (train mean): MAE EUR {ev['baseline_train_mean']['mae']:,.2f}, "
        f"R2 {ev['baseline_train_mean']['r2']}"
    )
    print(
        f"Next 30 days forecast ({data['forecast_30d'][0]['date']} to "
        f"{data['forecast_30d'][-1]['date']}): EUR {data['forecast_total_30d']:,.2f} total"
    )
    print(f"Wrote {args.forecast_out} and {args.data_out}")


if __name__ == "__main__":
    main()
