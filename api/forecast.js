"use strict";
/**
 * POST /api/forecast — serverless mirror of the what-if ridge model.
 * Coefficients/means/stds are copied verbatim from data.json (exported by
 * sales_forecasting.py, target scaled by 100000). The frontend tries this
 * endpoint first and falls back to the identical JS computation, labelled.
 * Note on scale: average daily revenue in the data is about EUR 155,503
 * (avg order about EUR 113,362, ~1.4 orders/day), so a what-if prediction
 * around EUR 155k-160k is the expected magnitude, not a units bug.
 */
var MODEL = {"feature_names": ["trend_years", "lag_1d", "lag_7d", "lag_14d", "rolling_7d_mean", "rolling_28d_mean", "dow_sin", "dow_cos", "year_sin", "year_cos"], "feature_means": [1.0349075975359343, 1.55443662767475, 1.5542253094151213, 1.5610917256776033, 1.5550377337680863, 1.551040645964948, 0.0013907673497601065, -0.0003174335719776437, -0.010452361938466655, -0.04030010245140112], "feature_stds": [0.5540343968473118, 1.552665275253907, 1.557526072815516, 1.5526555979978758, 0.6846732130195589, 0.46644600364171884, 0.7075596772803282, 0.7066521549454611, 0.719376154642186, 0.6933719045393572], "coefficients": [0.02823238025217582, -0.013363178420651335, 0.01966489539403406, 0.023989421611689477, 0.06405096300934263, 0.08315866958361347, 0.023518073100473706, 0.010175621601472253, -0.020696167739583056, -0.03957741204555298], "target_mean": 1.552712181027104, "scale": 100000.0, "lambda": 1000.0};
var RECENT = {"last_day_revenue": 297857.55, "rolling_7d_mean": 128331.63, "rolling_28d_mean": 202869.29, "next_date": "2020-12-31", "trend_years_next": 1.9959};
var AVG_DAILY_REVENUE = 155503.07;
var MAX_REVENUE = 5000000;

function dayOfYear(d) { return Math.floor((d - new Date(d.getFullYear(), 0, 0)) / 86400000); }

function validate(body) {
  var errors = [], d = body || {};
  var date = null;
  if (typeof d.date !== "string" || !/^\d{4}-\d{2}-\d{2}$/.test(d.date)) {
    errors.push("date must be YYYY-MM-DD");
  } else {
    var p = d.date.split("-").map(Number);
    date = new Date(p[0], p[1] - 1, p[2]);
    if (date.getFullYear() !== p[0] || date.getMonth() !== p[1] - 1 || date.getDate() !== p[2]) {
      errors.push("date is not a valid calendar date"); date = null;
    }
  }
  var fields = ["lag1", "lag7", "lag14", "roll7", "roll28"], values = {};
  fields.forEach(function (f) {
    var v = Number(d[f]);
    if (d[f] === undefined || d[f] === null || d[f] === "" || !Number.isFinite(v))
      errors.push(f + " must be a number (EUR/day)");
    else if (v < 0 || v > MAX_REVENUE)
      errors.push(f + " must be between 0 and " + MAX_REVENUE + " EUR");
    else values[f] = v;
  });
  return { errors: errors, date: date, values: values };
}

function predict(date, v) {
  var dow = (date.getDay() + 6) % 7;
  var features = [
    RECENT.trend_years_next,
    v.lag1 / MODEL.scale, v.lag7 / MODEL.scale, v.lag14 / MODEL.scale,
    v.roll7 / MODEL.scale, v.roll28 / MODEL.scale,
    Math.sin((2 * Math.PI * dow) / 7), Math.cos((2 * Math.PI * dow) / 7),
    Math.sin((2 * Math.PI * dayOfYear(date)) / 365.25),
    Math.cos((2 * Math.PI * dayOfYear(date)) / 365.25)
  ];
  var out = MODEL.target_mean;
  features.forEach(function (x, j) {
    out += MODEL.coefficients[j] * ((x - MODEL.feature_means[j]) / MODEL.feature_stds[j]);
  });
  return Math.max(0, out * MODEL.scale);
}

function handler(req, res) {
  if (req.method !== "POST") {
    res.setHeader("Allow", "POST");
    return res.status(405).json({ ok: false, errors: ["Method not allowed — use POST"] });
  }
  var body = req.body;
  if (typeof body === "string") {
    try { body = JSON.parse(body); } catch (e) {
      return res.status(400).json({ ok: false, errors: ["Request body must be valid JSON"] });
    }
  }
  if (!body || typeof body !== "object" || Array.isArray(body))
    return res.status(400).json({ ok: false, errors: ["Request body must be a JSON object {date, lag1, lag7, lag14, roll7, roll28}"] });
  var v = validate(body);
  if (v.errors.length) return res.status(400).json({ ok: false, errors: v.errors });
  var predicted = predict(v.date, v.values);
  return res.status(200).json({
    ok: true, date: body.date,
    predicted_revenue_eur: Math.round(predicted * 100) / 100,
    avg_daily_revenue_eur: AVG_DAILY_REVENUE,
    note: "Daily revenue prediction. Historical average is about EUR 155,503/day, so six-figure predictions are the expected scale."
  });
}

module.exports = handler;
module.exports.validate = validate;
module.exports.predict = predict;
