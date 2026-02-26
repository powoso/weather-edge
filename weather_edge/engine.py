"""Probability engine — aggregates ensemble forecasts into calibrated probabilities."""

import logging
import re
from dataclasses import dataclass
from datetime import datetime, timedelta

import numpy as np
from scipy import stats

from weather_edge.db import WeatherDB

logger = logging.getLogger(__name__)


@dataclass
class ProbabilityEstimate:
    probability: float       # calibrated P(event)
    confidence_low: float    # lower bound of 90% CI
    confidence_high: float   # upper bound of 90% CI
    raw_ensemble_prob: float # uncorrected ensemble fraction
    bias_correction: float   # additive correction applied
    model_weights: dict[str, float]
    n_ensemble_members: int
    details: dict


def parse_question(question: str) -> tuple[str, str, float]:
    """Parse a natural-language market question into (metric, operator, threshold).

    Examples:
        "High temp above 45F"    → ("high_temp", ">", 45.0)
        "Low temp below 20F"     → ("low_temp", "<", 20.0)
        "High temp exceeds 80"   → ("high_temp", ">", 80.0)
        "Precip above 0.1 inch"  → ("precip_amount", ">", 0.1)
    """
    q = question.lower().strip()

    # Determine metric
    if "high temp" in q or "high_temp" in q or "maximum temp" in q:
        metric = "high_temp"
    elif "low temp" in q or "low_temp" in q or "minimum temp" in q:
        metric = "low_temp"
    elif "precip" in q:
        metric = "precip_amount"
    else:
        metric = "high_temp"  # default

    # Determine operator
    if any(w in q for w in ["above", "exceed", "over", "greater", "more than", "higher than", ">"]):
        op = ">"
    elif any(w in q for w in ["below", "under", "less than", "lower than", "<"]):
        op = "<"
    else:
        op = ">"  # default

    # Extract threshold number
    numbers = re.findall(r"[-+]?\d*\.?\d+", q)
    if not numbers:
        raise ValueError(f"Could not parse threshold from question: '{question}'")
    threshold = float(numbers[-1])  # Take the last number found

    return metric, op, threshold


def compute_probability(
    db: WeatherDB,
    city: str,
    question: str,
    target_date: str,
) -> ProbabilityEstimate:
    """Calculate a calibrated probability for a market question.

    Pipeline:
    1. Parse question → metric, operator, threshold
    2. Fetch latest ensemble forecasts per source
    3. Calculate raw fraction of members satisfying the condition per model
    4. Compute model weights from recent forecast accuracy
    5. Aggregate into a weighted probability
    6. Apply bias correction from forecast-vs-actual comparisons
    7. Compute confidence intervals via Beta-binomial model
    """
    metric, op, threshold = parse_question(question)

    # ── Step 1: Gather ensemble forecasts ────────────────────────────
    forecasts = db.get_latest_forecasts(city, target_date, metric)
    if not forecasts:
        raise ValueError(
            f"No forecasts found for {city} on {target_date} ({metric}). Run 'fetch' first."
        )

    ensemble_by_source: dict[str, list[float]] = {}
    deterministic_by_source: dict[str, float] = {}

    for f in forecasts:
        src = f["source"]
        val = f["value"]
        if f["ensemble_member"] is not None:
            ensemble_by_source.setdefault(src, []).append(val)
        else:
            deterministic_by_source[src] = val

    # ── Step 2: Raw ensemble probabilities per model ─────────────────
    source_probs: dict[str, float] = {}
    source_n: dict[str, int] = {}

    for src, members in ensemble_by_source.items():
        arr = np.array(members)
        if op == ">":
            frac = float(np.mean(arr > threshold))
        else:
            frac = float(np.mean(arr < threshold))
        source_probs[src] = frac
        source_n[src] = len(members)

    # For deterministic models without ensembles, create a synthetic
    # probability using the forecast value and typical forecast error.
    for src, val in deterministic_by_source.items():
        if src not in source_probs:
            # Use typical daily high temp forecast std dev (~3°F for short range)
            std_dev = _estimate_forecast_std(db, city, metric, src)
            if op == ">":
                prob = 1.0 - stats.norm.cdf(threshold, loc=val, scale=std_dev)
            else:
                prob = stats.norm.cdf(threshold, loc=val, scale=std_dev)
            source_probs[src] = prob
            source_n[src] = 1  # synthetic

    if not source_probs:
        raise ValueError("No usable forecast data after processing.")

    # ── Step 3: Model weights from recent accuracy ───────────────────
    model_weights = _compute_model_weights(db, city, metric, target_date)

    # Normalize weights to only include sources we have forecasts for
    available = {s: model_weights.get(s, 1.0) for s in source_probs}
    total_w = sum(available.values())
    if total_w > 0:
        weights = {s: w / total_w for s, w in available.items()}
    else:
        weights = {s: 1.0 / len(available) for s in available}

    # ── Step 4: Weighted aggregation ─────────────────────────────────
    raw_prob = sum(source_probs[s] * weights[s] for s in weights)

    # ── Step 5: Bias correction ──────────────────────────────────────
    bias = _compute_bias_correction(db, city, metric, target_date)
    calibrated = np.clip(raw_prob + bias, 0.001, 0.999)

    # ── Step 6: Confidence interval via Beta-binomial ────────────────
    total_members = sum(source_n.values())
    # Effective sample size (down-weight correlated ensemble members)
    effective_n = min(total_members, 30)  # cap due to inter-model correlation
    alpha = calibrated * effective_n + 1
    beta_param = (1 - calibrated) * effective_n + 1
    ci_low = float(stats.beta.ppf(0.05, alpha, beta_param))
    ci_high = float(stats.beta.ppf(0.95, alpha, beta_param))

    return ProbabilityEstimate(
        probability=float(calibrated),
        confidence_low=ci_low,
        confidence_high=ci_high,
        raw_ensemble_prob=float(raw_prob),
        bias_correction=float(bias),
        model_weights=weights,
        n_ensemble_members=total_members,
        details={
            "metric": metric,
            "operator": op,
            "threshold": threshold,
            "source_probabilities": source_probs,
            "source_member_counts": source_n,
        },
    )


def _estimate_forecast_std(
    db: WeatherDB, city: str, metric: str, source: str
) -> float:
    """Estimate forecast standard deviation from recent errors, or use a default."""
    end = datetime.utcnow().strftime("%Y-%m-%d")
    start = (datetime.utcnow() - timedelta(days=30)).strftime("%Y-%m-%d")
    comparisons = db.get_forecast_vs_actual(city, metric, start, end)
    errors = [
        c["forecast_value"] - c["actual_value"]
        for c in comparisons
        if c["source"] == source
    ]
    if len(errors) >= 5:
        return float(np.std(errors))
    # Default standard deviations by metric
    defaults = {"high_temp": 3.5, "low_temp": 3.0, "precip_amount": 0.15}
    return defaults.get(metric, 3.5)


def _compute_model_weights(
    db: WeatherDB, city: str, metric: str, target_date: str
) -> dict[str, float]:
    """Weight models by inverse RMSE over last 30 days of forecasts."""
    end = datetime.utcnow().strftime("%Y-%m-%d")
    start = (datetime.utcnow() - timedelta(days=30)).strftime("%Y-%m-%d")
    comparisons = db.get_forecast_vs_actual(city, metric, start, end)

    errors_by_source: dict[str, list[float]] = {}
    for c in comparisons:
        src = c["source"]
        err = c["forecast_value"] - c["actual_value"]
        errors_by_source.setdefault(src, []).append(err)

    weights: dict[str, float] = {}
    for src, errs in errors_by_source.items():
        rmse = float(np.sqrt(np.mean(np.array(errs) ** 2)))
        # Inverse RMSE weighting (add floor to avoid div-by-zero)
        weights[src] = 1.0 / max(rmse, 0.5)

    return weights if weights else {}


def _compute_bias_correction(
    db: WeatherDB, city: str, metric: str, target_date: str
) -> float:
    """Compute forecast bias from last 30 days of forecast-vs-actual.

    Returns an additive probability correction. Positive = model
    under-predicts the event, negative = over-predicts.
    """
    end = datetime.utcnow().strftime("%Y-%m-%d")
    start = (datetime.utcnow() - timedelta(days=30)).strftime("%Y-%m-%d")
    comparisons = db.get_forecast_vs_actual(city, metric, start, end)

    if len(comparisons) < 5:
        return 0.0

    # Mean signed error: forecast - actual
    errors = [c["forecast_value"] - c["actual_value"] for c in comparisons]
    mean_bias = float(np.mean(errors))

    # Convert temperature bias to probability adjustment.
    # If forecasts are biased +2°F high, and we're asking "will it exceed X",
    # the model over-predicts warm outcomes → subtract probability.
    # Rule of thumb: 1°F bias ≈ 3% probability shift for typical thresholds.
    prob_adjustment = -mean_bias * 0.03
    return np.clip(prob_adjustment, -0.15, 0.15)
