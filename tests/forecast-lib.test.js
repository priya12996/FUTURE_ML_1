"use strict";
/* Node tests: node tests/forecast-lib.test.js */
const assert = require("assert");
const lib = require("../forecast-lib.js");

// Order-level rows summed per day; missing days become 0; DD/MM/YYYY works.
let csv = "date,revenue\n01/01/2025,100\n2025-01-01,50\n2025-01-03,200\nbad,999\n2025-01-04,oops\n";
let parsed = lib.parseSalesCsv(csv);
assert.deepStrictEqual(parsed.dates, ["2025-01-01", "2025-01-02", "2025-01-03"]);
assert.deepStrictEqual(parsed.series, [150, 0, 200]);
assert.strictEqual(parsed.rowsUsed, 3);
assert.strictEqual(parsed.rowsSkipped, 2);

// Bad headers and too-short history fail honestly.
assert.throws(() => lib.parseSalesCsv("foo,bar\n2025-01-01,5\n"), /date \+ revenue/);
assert.throws(() => lib.forecastSeries(parsed.dates, parsed.series), /at least 90 days/);

// Synthetic weekly-pattern series: forecast shape + sane metrics.
const dates = [], series = [];
const start = Date.UTC(2025, 0, 1);
for (let i = 0; i < 240; i++) {
  const d = new Date(start + i * 86400000);
  dates.push(d.toISOString().slice(0, 10));
  const weekend = [0, 6].includes(d.getUTCDay()) ? 1.6 : 1;
  series.push(Math.round((8000 + i * 12) * weekend * (1 + 0.15 * Math.sin(i / 9))));
}
const r = lib.forecastSeries(dates, series, 30);
assert.strictEqual(r.forecast.length, 30);
assert.strictEqual(r.forecast[0].date, "2025-08-29");
assert.ok(r.forecast.every((p) => p.predicted >= 0 && isFinite(p.predicted)));
assert.ok(r.forecastTotal > 0);
assert.ok(isFinite(r.model.mae) && isFinite(r.baseline.mae));
assert.ok(r.testDays > 0 && r.trainDays > r.testDays);
const out = lib.forecastCsv(r.forecast);
assert.ok(out.startsWith("date,predicted_sales\n2025-08-29,"));
assert.strictEqual(out.trim().split("\n").length, 31);
console.log("forecast-lib.test.js: all assertions passed",
  "| model MAE", Math.round(r.model.mae), "vs baseline", Math.round(r.baseline.mae));
