"""Flask web dashboard for weather-edge."""

import logging
import traceback
from dataclasses import asdict
from datetime import datetime, timedelta, timezone

from flask import Flask, jsonify, render_template, request

from weather_edge.db import WeatherDB
from weather_edge.edge import analyze_edge
from weather_edge.engine import compute_probability, parse_question
from weather_edge.fetchers import nws, openmeteo

import numpy as np

logger = logging.getLogger(__name__)

app = Flask(__name__)
db = WeatherDB()


# ── HTML routes ──────────────────────────────────────────────────────

@app.route("/")
def dashboard():
    return render_template("dashboard.html")


@app.route("/fetch")
def fetch_page():
    return render_template("fetch.html")


@app.route("/analyze")
def analyze_page():
    return render_template("analyze.html")


@app.route("/backtest")
def backtest_page():
    return render_template("backtest.html")


# ── API routes ───────────────────────────────────────────────────────

@app.route("/api/cities")
def api_cities():
    cities = [
        {"name": name.title(), "lat": coords[0], "lon": coords[1]}
        for name, coords in sorted(nws.CITY_COORDS.items())
    ]
    return jsonify(cities)


@app.route("/api/fetch", methods=["POST"])
def api_fetch():
    data = request.get_json(force=True)
    city = data.get("city", "New York")
    days = int(data.get("days", 7))
    historical_days = int(data.get("historical_days", 90))

    try:
        lat, lon = nws.resolve_city(city)
    except ValueError as e:
        return jsonify({"error": str(e)}), 400

    city_norm = city.title()
    results = {"city": city_norm, "forecasts": 0, "ensemble": 0, "observations": 0, "errors": []}

    # NWS forecast
    try:
        rows = nws.fetch_forecast(lat, lon, city_norm, days)
        results["forecasts"] += db.store_forecasts(rows)
    except Exception as e:
        results["errors"].append(f"NWS forecast: {e}")

    # Open-Meteo deterministic
    try:
        rows = openmeteo.fetch_deterministic(lat, lon, city_norm, days)
        results["forecasts"] += db.store_forecasts(rows)
    except Exception as e:
        results["errors"].append(f"Deterministic: {e}")

    # Ensemble
    try:
        rows = openmeteo.fetch_ensemble(lat, lon, city_norm, days)
        results["ensemble"] += db.store_forecasts(rows)
    except Exception as e:
        results["errors"].append(f"Ensemble: {e}")

    # Historical
    try:
        rows = openmeteo.fetch_historical(lat, lon, city_norm, historical_days)
        results["observations"] += db.store_observations(rows)
    except Exception as e:
        results["errors"].append(f"Historical: {e}")

    # NWS observations
    try:
        rows = nws.fetch_observations(lat, lon, city_norm)
        results["observations"] += db.store_observations(rows)
    except Exception as e:
        results["errors"].append(f"NWS obs: {e}")

    return jsonify(results)


@app.route("/api/analyze", methods=["POST"])
def api_analyze():
    data = request.get_json(force=True)
    city = data.get("city", "New York").title()
    question = data.get("question", "")
    target_date = data.get("target_date", "")
    market_price = float(data.get("market_price", 0.5))
    bankroll = float(data.get("bankroll", 1000))
    edge_threshold = float(data.get("edge_threshold", 0.05))

    if not question or not target_date:
        return jsonify({"error": "question and target_date are required"}), 400
    if not (0 < market_price < 1):
        return jsonify({"error": "market_price must be between 0 and 1"}), 400

    try:
        estimate = compute_probability(db, city, question, target_date)
    except ValueError as e:
        return jsonify({"error": str(e)}), 400

    analysis = analyze_edge(estimate, market_price, bankroll, edge_threshold)

    # Store the result
    import json
    db.store_analysis({
        "city": city,
        "question": question,
        "target_date": target_date,
        "model_probability": analysis.model_probability,
        "confidence_low": analysis.confidence_low,
        "confidence_high": analysis.confidence_high,
        "market_price": analysis.market_price,
        "edge": analysis.edge,
        "kelly_fraction": analysis.kelly_fraction,
        "kelly_bet": analysis.kelly_bet,
        "expected_value": analysis.expected_value,
        "details_json": json.dumps({
            "side": analysis.side,
            "confidence_level": analysis.confidence_level,
            "model_weights": estimate.model_weights,
            "raw_ensemble_prob": estimate.raw_ensemble_prob,
            "bias_correction": estimate.bias_correction,
        }),
    })

    return jsonify({
        "city": city,
        "question": question,
        "target_date": target_date,
        "model_probability": analysis.model_probability,
        "market_price": analysis.market_price,
        "edge": analysis.edge,
        "edge_pct": analysis.edge_pct,
        "side": analysis.side,
        "expected_value": analysis.expected_value,
        "kelly_fraction": analysis.kelly_fraction,
        "kelly_bet": analysis.kelly_bet,
        "confidence_low": analysis.confidence_low,
        "confidence_high": analysis.confidence_high,
        "confidence_level": analysis.confidence_level,
        "is_opportunity": analysis.is_opportunity,
        "raw_ensemble_prob": estimate.raw_ensemble_prob,
        "bias_correction": estimate.bias_correction,
        "model_weights": estimate.model_weights,
        "n_ensemble_members": estimate.n_ensemble_members,
        "source_probabilities": estimate.details.get("source_probabilities", {}),
        "source_member_counts": estimate.details.get("source_member_counts", {}),
        "threshold": estimate.details.get("threshold"),
        "metric": estimate.details.get("metric"),
        "operator": estimate.details.get("operator"),
    })


@app.route("/api/backtest")
def api_backtest():
    city = request.args.get("city", "New York").title()
    metric = request.args.get("metric", "high_temp")
    days = int(request.args.get("days", 90))

    end_date = datetime.now(timezone.utc).strftime("%Y-%m-%d")
    start_date = (datetime.now(timezone.utc) - timedelta(days=days)).strftime("%Y-%m-%d")
    comparisons = db.get_forecast_vs_actual(city, metric, start_date, end_date)

    if not comparisons:
        return jsonify({"city": city, "metric": metric, "results": [], "message": "No data yet. Run fetch first."})

    by_source: dict[str, list] = {}
    for c in comparisons:
        by_source.setdefault(c["source"], []).append(c)

    results = []
    for source, rows in sorted(by_source.items()):
        errors = [r["forecast_value"] - r["actual_value"] for r in rows]
        errors_np = np.array(errors)
        results.append({
            "source": source,
            "rmse": round(float(np.sqrt(np.mean(errors_np ** 2))), 2),
            "mae": round(float(np.mean(np.abs(errors_np))), 2),
            "mean_bias": round(float(np.mean(errors_np)), 2),
            "n_samples": len(rows),
        })

    return jsonify({"city": city, "metric": metric, "results": results})


@app.route("/api/report")
def api_report():
    limit = int(request.args.get("limit", 20))
    analyses = db.get_recent_analyses(limit)
    return jsonify(analyses)


@app.route("/api/forecasts")
def api_forecasts():
    """Return ensemble member values for charting distributions."""
    city = request.args.get("city", "New York").title()
    target_date = request.args.get("target_date", "")
    metric = request.args.get("metric", "high_temp")

    if not target_date:
        return jsonify({"error": "target_date is required"}), 400

    forecasts = db.get_latest_forecasts(city, target_date, metric)
    if not forecasts:
        return jsonify({"error": "No forecasts found"}), 404

    # Group by source
    by_source: dict[str, list[float]] = {}
    for f in forecasts:
        src = f["source"]
        by_source.setdefault(src, []).append(f["value"])

    return jsonify({
        "city": city,
        "target_date": target_date,
        "metric": metric,
        "sources": by_source,
    })


# ── Error handlers ───────────────────────────────────────────────────

@app.errorhandler(Exception)
def handle_error(e):
    logger.error("Unhandled error: %s\n%s", e, traceback.format_exc())
    return jsonify({"error": str(e)}), 500


def main():
    import os
    logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
    port = int(os.environ.get("PORT", 8050))
    print(f"Starting Weather Edge dashboard at http://localhost:{port}")
    app.run(host="0.0.0.0", debug=True, port=port, use_reloader=False)


if __name__ == "__main__":
    main()
