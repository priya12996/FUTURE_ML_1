"use strict";
/* FUTURE_ML_1 — forecast YOUR OWN sales CSV, entirely in the browser.
 * Mirrors sales_forecasting.py: daily aggregation (missing days = 0),
 * past-only lag/rolling/seasonality features, ridge regression with lambda
 * chosen on a validation slice, time-based 80/20 split, metrics vs the
 * train-mean baseline, then a recursive 30-day forecast refit on all data.
 * The uploaded file is parsed locally and never sent anywhere.
 * Works in the browser (window.ForecastLib) and Node (module.exports). */
(function (root) {
  var MIN_HISTORY = 28; // rolling-28 feature needs 28 past days
  var MIN_DAYS = 90;    // below this the split/metrics are meaningless
  var LAMBDA_CANDIDATES = [0.1, 1, 10, 100, 1000, 10000];

  /* ---------- CSV parsing ---------- */
  function splitCsvLine(line) {
    var cells = [], cur = "", inQuotes = false;
    for (var i = 0; i < line.length; i++) {
      var ch = line[i];
      if (inQuotes) {
        if (ch === '"') {
          if (line[i + 1] === '"') { cur += '"'; i++; } else inQuotes = false;
        } else cur += ch;
      } else if (ch === '"') inQuotes = true;
      else if (ch === "," || ch === ";" || ch === "\t") { cells.push(cur); cur = ""; }
      else cur += ch;
    }
    cells.push(cur);
    return cells.map(function (c) { return c.trim(); });
  }

  function parseDateCell(raw) {
    var s = String(raw || "").trim();
    var m = /^(\d{4})-(\d{2})-(\d{2})/.exec(s) ||
            /^(\d{4})\/(\d{2})\/(\d{2})/.exec(s);
    if (m) return isoDate(+m[1], +m[2], +m[3]);
    m = /^(\d{1,2})[\/\-](\d{1,2})[\/\-](\d{4})$/.exec(s); // DD/MM/YYYY
    if (m) return isoDate(+m[3], +m[2], +m[1]);
    return null;
  }
  function isoDate(y, mo, d) {
    var dt = new Date(Date.UTC(y, mo - 1, d));
    if (dt.getUTCFullYear() !== y || dt.getUTCMonth() !== mo - 1 ||
        dt.getUTCDate() !== d) return null;
    return dt.toISOString().slice(0, 10);
  }
  function addDays(iso, n) {
    var dt = new Date(iso + "T00:00:00Z");
    dt.setUTCDate(dt.getUTCDate() + n);
    return dt.toISOString().slice(0, 10);
  }

  var DATE_HEADERS = ["date", "day", "order date", "order_date", "created", "timestamp"];
  var VALUE_HEADERS = ["revenue", "sales", "amount", "order value", "order_value",
    "total", "value", "price", "income"];

  /* Parse CSV text -> {dates, series, rowsUsed, rowsSkipped, dateColumn,
   * valueColumn}. Multiple rows per day are summed (order-level data);
   * days with no rows become 0, exactly like the Python pipeline. */
  function parseSalesCsv(text) {
    var lines = String(text || "").replace(/^\uFEFF/, "")
      .split(/\r?\n/).filter(function (l) { return l.trim() !== ""; });
    if (lines.length < 2) throw new Error("CSV needs a header row plus data rows.");
    if (lines.length > 50001) throw new Error("CSV too large (max 50,000 rows).");
    var headers = splitCsvLine(lines[0]).map(function (h) { return h.toLowerCase(); });
    var dateIdx = headers.findIndex(function (h) { return DATE_HEADERS.indexOf(h) >= 0; });
    var valueIdx = headers.findIndex(function (h) { return VALUE_HEADERS.indexOf(h) >= 0; });
    if (dateIdx < 0 || valueIdx < 0) {
      throw new Error("Could not find date + revenue columns. Headers seen: " +
        headers.join(", ") + ". Rename them to e.g. date,revenue.");
    }
    var totals = {}, used = 0, skipped = 0;
    for (var i = 1; i < lines.length; i++) {
      var cells = splitCsvLine(lines[i]);
      var date = parseDateCell(cells[dateIdx]);
      var value = parseFloat(String(cells[valueIdx] || "")
        .replace(/[€$£₹,\s]/g, ""));
      if (!date || !isFinite(value)) { skipped++; continue; }
      totals[date] = (totals[date] || 0) + value;
      used++;
    }
    var days = Object.keys(totals).sort();
    if (!days.length) throw new Error("No valid date/revenue rows found.");
    var dates = [], series = [], cursor = days[0], last = days[days.length - 1];
    while (cursor <= last) {
      dates.push(cursor);
      series.push(totals[cursor] || 0);
      cursor = addDays(cursor, 1);
      if (dates.length > 3650) throw new Error("Date range too long (max 10 years).");
    }
    return {
      dates: dates, series: series, rowsUsed: used, rowsSkipped: skipped,
      dateColumn: headers[dateIdx], valueColumn: headers[valueIdx],
    };
  }

  /* ---------- model (mirror of sales_forecasting.py) ---------- */
  function featureRow(series, dates, i, scale) {
    var d = new Date(dates[i] + "T00:00:00Z");
    var dow = (d.getUTCDay() + 6) % 7; // Monday = 0, like Python weekday()
    var startOfYear = Date.UTC(d.getUTCFullYear(), 0, 0);
    var yday = Math.floor((d.getTime() - startOfYear) / 86400000);
    var roll = function (n) {
      var s = 0; for (var k = i - n; k < i; k++) s += series[k];
      return s / n / scale;
    };
    return [
      i / 365.25,
      series[i - 1] / scale, series[i - 7] / scale, series[i - 14] / scale,
      roll(7), roll(28),
      Math.sin(2 * Math.PI * dow / 7), Math.cos(2 * Math.PI * dow / 7),
      Math.sin(2 * Math.PI * yday / 365.25), Math.cos(2 * Math.PI * yday / 365.25),
    ];
  }

  function solve(A, b) {
    var n = b.length;
    var M = A.map(function (row, i) { return row.concat([b[i]]); });
    for (var col = 0; col < n; col++) {
      var piv = col;
      for (var r = col + 1; r < n; r++)
        if (Math.abs(M[r][col]) > Math.abs(M[piv][col])) piv = r;
      var tmp = M[col]; M[col] = M[piv]; M[piv] = tmp;
      for (var r2 = 0; r2 < n; r2++) {
        if (r2 === col || M[col][col] === 0) continue;
        var f = M[r2][col] / M[col][col];
        for (var c = col; c <= n; c++) M[r2][c] -= f * M[col][c];
      }
    }
    return M.map(function (row, i) { return row[n] / row[i]; });
  }

  function fitRidge(X, y, lam) {
    var d = X[0].length, means = [], stds = [], j, k;
    for (j = 0; j < d; j++) {
      var m = 0; for (k = 0; k < X.length; k++) m += X[k][j];
      m /= X.length; means.push(m);
      var v = 0; for (k = 0; k < X.length; k++) v += Math.pow(X[k][j] - m, 2);
      stds.push(Math.sqrt(v / X.length) || 1);
    }
    var yMean = y.reduce(function (a, b2) { return a + b2; }, 0) / y.length;
    var Z = X.map(function (row) {
      return row.map(function (val, j2) { return (val - means[j2]) / stds[j2]; });
    });
    var A = [], b = [];
    for (var i = 0; i < d; i++) {
      A.push([]);
      for (j = 0; j < d; j++) {
        var s = 0; for (k = 0; k < Z.length; k++) s += Z[k][i] * Z[k][j];
        A[i].push(s + (i === j ? lam : 0));
      }
      var sb = 0; for (k = 0; k < Z.length; k++) sb += Z[k][i] * (y[k] - yMean);
      b.push(sb);
    }
    return { means: means, stds: stds, yMean: yMean, coef: solve(A, b) };
  }
  function predictOne(model, row) {
    var out = model.yMean;
    for (var j = 0; j < row.length; j++)
      out += model.coef[j] * ((row[j] - model.means[j]) / model.stds[j]);
    return out;
  }
  function metrics(actual, predicted) {
    var n = actual.length;
    var mean = actual.reduce(function (a, b) { return a + b; }, 0) / n;
    var mae = 0, se = 0, ssTot = 0;
    for (var i = 0; i < n; i++) {
      mae += Math.abs(actual[i] - predicted[i]);
      se += Math.pow(actual[i] - predicted[i], 2);
      ssTot += Math.pow(actual[i] - mean, 2);
    }
    return {
      mae: mae / n, rmse: Math.sqrt(se / n),
      r2: ssTot ? 1 - se / ssTot : 0,
    };
  }

  /* Full pipeline on a daily series. Returns evaluation + 30-day forecast. */
  function forecastSeries(dates, series, horizon) {
    horizon = horizon || 30;
    if (series.length < MIN_DAYS) {
      throw new Error("Need at least " + MIN_DAYS + " days of history for a " +
        "meaningful forecast (got " + series.length + " days).");
    }
    var meanDaily = series.reduce(function (a, b) { return a + b; }, 0) / series.length;
    var scale = meanDaily > 0 ? meanDaily : 1; // adaptive, cf. Python SCALE
    var indices = [];
    for (var i = MIN_HISTORY; i < series.length; i++) indices.push(i);
    var split = Math.floor(indices.length * 0.8);
    var trainIdx = indices.slice(0, split), testIdx = indices.slice(split);
    var xy = function (idxs) {
      return {
        X: idxs.map(function (i2) { return featureRow(series, dates, i2, scale); }),
        y: idxs.map(function (i2) { return series[i2] / scale; }),
      };
    };
    // Lambda on a validation slice (last 20% of the train period).
    var valSplit = Math.floor(trainIdx.length * 0.8);
    var sub = xy(trainIdx.slice(0, valSplit)), val = xy(trainIdx.slice(valSplit));
    var bestLam = LAMBDA_CANDIDATES[0], bestMae = Infinity;
    LAMBDA_CANDIDATES.forEach(function (lam) {
      var model = fitRidge(sub.X, sub.y, lam);
      var mae = val.X.reduce(function (s, row, k) {
        return s + Math.abs(val.y[k] - Math.max(0, predictOne(model, row)));
      }, 0) / val.X.length;
      if (mae < bestMae) { bestMae = mae; bestLam = lam; }
    });
    // Held-out test evaluation vs train-mean baseline.
    var train = xy(trainIdx), test = xy(testIdx);
    var evalModel = fitRidge(train.X, train.y, bestLam);
    var testPred = test.X.map(function (row) {
      return Math.max(0, predictOne(evalModel, row)) * scale;
    });
    var testActual = testIdx.map(function (i2) { return series[i2]; });
    var trainMean = trainIdx.reduce(function (s, i2) { return s + series[i2]; }, 0) /
      trainIdx.length;
    // Refit on all data, forecast recursively.
    var all = xy(indices);
    var finalModel = fitRidge(all.X, all.y, bestLam);
    var extDates = dates.slice(), extSeries = series.slice(), forecast = [];
    for (var h = 0; h < horizon; h++) {
      var nextDate = addDays(extDates[extDates.length - 1], 1);
      extDates.push(nextDate);
      var row = featureRow(extSeries.concat([0]), extDates, extDates.length - 1, scale);
      var pred = Math.max(0, predictOne(finalModel, row)) * scale;
      extSeries.push(pred);
      forecast.push({ date: nextDate, predicted: Math.round(pred * 100) / 100 });
    }
    return {
      days: series.length,
      start: dates[0], end: dates[dates.length - 1],
      meanDaily: meanDaily, chosenLambda: bestLam,
      trainDays: trainIdx.length, testDays: testIdx.length,
      testStart: dates[testIdx[0]], testEnd: dates[testIdx[testIdx.length - 1]],
      model: metrics(testActual, testPred),
      baseline: metrics(testActual, testActual.map(function () { return trainMean; })),
      forecast: forecast,
      forecastTotal: forecast.reduce(function (s, p) { return s + p.predicted; }, 0),
    };
  }

  function forecastCsv(forecast) {
    return "date,predicted_sales\n" + forecast.map(function (p) {
      return p.date + "," + p.predicted;
    }).join("\n") + "\n";
  }

  var api = {
    parseSalesCsv: parseSalesCsv, forecastSeries: forecastSeries,
    forecastCsv: forecastCsv, MIN_DAYS: MIN_DAYS,
  };
  if (typeof module !== "undefined" && module.exports) module.exports = api;
  root.ForecastLib = api;
})(typeof window !== "undefined" ? window : globalThis);
