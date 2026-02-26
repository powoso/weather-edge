"""Open-Meteo forecast, ensemble, and historical data fetcher."""

import logging
import time
from datetime import datetime, timedelta, timezone

import requests

logger = logging.getLogger(__name__)

FORECAST_URL = "https://api.open-meteo.com/v1/forecast"
ENSEMBLE_URL = "https://ensemble-api.open-meteo.com/v1/ensemble"
ARCHIVE_URL = "https://archive-api.open-meteo.com/v1/archive"

# Open-Meteo free tier: 10,000 req/day, no strict per-second limit,
# but we stay polite.
MIN_REQUEST_INTERVAL = 0.2
_last_request_time = 0.0


def _rate_limit() -> None:
    global _last_request_time
    elapsed = time.monotonic() - _last_request_time
    if elapsed < MIN_REQUEST_INTERVAL:
        time.sleep(MIN_REQUEST_INTERVAL - elapsed)
    _last_request_time = time.monotonic()


def _get(url: str, params: dict) -> dict:
    _rate_limit()
    resp = requests.get(url, params=params, timeout=30)
    resp.raise_for_status()
    data = resp.json()
    if "error" in data and data.get("error"):
        raise RuntimeError(f"Open-Meteo error: {data.get('reason', data)}")
    return data


# ── Deterministic forecasts (GFS + ECMWF) ───────────────────────────

DETERMINISTIC_MODELS = {
    "gfs": "gfs_global",
    "ecmwf": "ecmwf_ifs025",
}


def fetch_deterministic(
    lat: float,
    lon: float,
    city: str,
    days: int = 7,
) -> list[dict]:
    """Fetch GFS and ECMWF deterministic daily forecasts."""
    params = {
        "latitude": lat,
        "longitude": lon,
        "daily": "temperature_2m_max,temperature_2m_min,precipitation_sum,precipitation_probability_max",
        "models": ",".join(DETERMINISTIC_MODELS.values()),
        "temperature_unit": "fahrenheit",
        "precipitation_unit": "inch",
        "forecast_days": min(days, 16),
        "timezone": "America/New_York",
    }
    data = _get(FORECAST_URL, params)
    now = datetime.now(timezone.utc).isoformat()
    rows: list[dict] = []

    for model_key, model_name in DETERMINISTIC_MODELS.items():
        daily = data.get("daily", {})
        dates = daily.get("time", [])

        # Open-Meteo returns model-specific keys when multiple models are requested
        # e.g., temperature_2m_max_gfs_global, temperature_2m_max_ecmwf_ifs025
        high_key = f"temperature_2m_max_{model_name}"
        low_key = f"temperature_2m_min_{model_name}"
        precip_key = f"precipitation_sum_{model_name}"
        precip_prob_key = f"precipitation_probability_max_{model_name}"

        # Fallback to plain keys if only one model or different naming
        highs = daily.get(high_key, daily.get("temperature_2m_max", []))
        lows = daily.get(low_key, daily.get("temperature_2m_min", []))
        precips = daily.get(precip_key, daily.get("precipitation_sum", []))
        precip_probs = daily.get(precip_prob_key, daily.get("precipitation_probability_max", []))

        for i, date_str in enumerate(dates):
            today = datetime.now(timezone.utc).date()
            target = datetime.strptime(date_str, "%Y-%m-%d").date()
            lead_hours = max(0, (target - today).days) * 24

            if i < len(highs) and highs[i] is not None:
                rows.append(_row(model_key, city, lat, lon, date_str, now, lead_hours,
                                 "high_temp", highs[i], "F"))
            if i < len(lows) and lows[i] is not None:
                rows.append(_row(model_key, city, lat, lon, date_str, now, lead_hours,
                                 "low_temp", lows[i], "F"))
            if i < len(precips) and precips[i] is not None:
                rows.append(_row(model_key, city, lat, lon, date_str, now, lead_hours,
                                 "precip_amount", precips[i], "inch"))
            if i < len(precip_probs) and precip_probs[i] is not None:
                rows.append(_row(model_key, city, lat, lon, date_str, now, lead_hours,
                                 "precip_prob", precip_probs[i], "%"))
    return rows


# ── Ensemble forecasts ───────────────────────────────────────────────

ENSEMBLE_MODELS = {
    "gfs_ensemble": "gfs025",
    "ecmwf_ensemble": "ecmwf_ifs025",
}


def fetch_ensemble(
    lat: float,
    lon: float,
    city: str,
    days: int = 7,
) -> list[dict]:
    """Fetch per-member ensemble forecasts via hourly endpoint, aggregate to daily max/min."""
    rows: list[dict] = []
    now = datetime.now(timezone.utc).isoformat()
    today = datetime.now(timezone.utc).date()

    for source_key, model_name in ENSEMBLE_MODELS.items():
        params = {
            "latitude": lat,
            "longitude": lon,
            "hourly": "temperature_2m,precipitation",
            "models": model_name,
            "temperature_unit": "fahrenheit",
            "precipitation_unit": "inch",
            "forecast_days": min(days, 15),
        }
        try:
            data = _get(ENSEMBLE_URL, params)
        except (requests.HTTPError, RuntimeError) as e:
            logger.warning("Ensemble fetch failed for %s: %s", model_name, e)
            continue

        hourly = data.get("hourly", {})
        times = hourly.get("time", [])
        if not times:
            continue

        # Discover member keys: temperature_2m_member01, temperature_2m_member02, ...
        temp_member_keys = sorted(
            k for k in hourly if k.startswith("temperature_2m_member")
        )
        precip_member_keys = sorted(
            k for k in hourly if k.startswith("precipitation_member")
        )

        # If no explicit member keys, the API returned only the ensemble mean
        if not temp_member_keys:
            temp_member_keys = ["temperature_2m"] if "temperature_2m" in hourly else []
        if not precip_member_keys:
            precip_member_keys = ["precipitation"] if "precipitation" in hourly else []

        n_members = max(len(temp_member_keys), len(precip_member_keys))
        logger.debug("%s: found %d ensemble members", source_key, n_members)

        # Group hourly timestamps by date
        date_indices: dict[str, list[int]] = {}
        for i, ts in enumerate(times):
            date_str = ts[:10]
            date_indices.setdefault(date_str, []).append(i)

        # For each member, compute daily max/min temp and precip sum
        for member_idx, key in enumerate(temp_member_keys):
            member_temps = hourly.get(key, [])
            for date_str, indices in date_indices.items():
                vals = [member_temps[i] for i in indices
                        if i < len(member_temps) and member_temps[i] is not None]
                if not vals:
                    continue
                lead_hours = max(0, (datetime.strptime(date_str, "%Y-%m-%d").date() - today).days) * 24
                rows.append(_row(source_key, city, lat, lon, date_str, now,
                                 lead_hours, "high_temp", max(vals), "F", member_idx))
                rows.append(_row(source_key, city, lat, lon, date_str, now,
                                 lead_hours, "low_temp", min(vals), "F", member_idx))

        for member_idx, key in enumerate(precip_member_keys):
            member_precip = hourly.get(key, [])
            for date_str, indices in date_indices.items():
                vals = [member_precip[i] for i in indices
                        if i < len(member_precip) and member_precip[i] is not None]
                if not vals:
                    continue
                lead_hours = max(0, (datetime.strptime(date_str, "%Y-%m-%d").date() - today).days) * 24
                rows.append(_row(source_key, city, lat, lon, date_str, now,
                                 lead_hours, "precip_amount", sum(vals), "inch", member_idx))

    return rows


# ── Historical observations ──────────────────────────────────────────

def fetch_historical(
    lat: float,
    lon: float,
    city: str,
    days: int = 90,
) -> list[dict]:
    """Fetch historical daily observations from Open-Meteo archive."""
    end_date = (datetime.now(timezone.utc) - timedelta(days=1)).strftime("%Y-%m-%d")
    start_date = (datetime.now(timezone.utc) - timedelta(days=days)).strftime("%Y-%m-%d")

    params = {
        "latitude": lat,
        "longitude": lon,
        "daily": "temperature_2m_max,temperature_2m_min,precipitation_sum",
        "temperature_unit": "fahrenheit",
        "precipitation_unit": "inch",
        "start_date": start_date,
        "end_date": end_date,
        "timezone": "America/New_York",
    }
    data = _get(ARCHIVE_URL, params)
    now = datetime.now(timezone.utc).isoformat()
    rows: list[dict] = []
    daily = data.get("daily", {})
    dates = daily.get("time", [])
    highs = daily.get("temperature_2m_max", [])
    lows = daily.get("temperature_2m_min", [])
    precips = daily.get("precipitation_sum", [])

    for i, date_str in enumerate(dates):
        if i < len(highs) and highs[i] is not None:
            rows.append({
                "city": city, "latitude": lat, "longitude": lon,
                "obs_date": date_str, "fetch_time": now,
                "metric": "high_temp", "value": highs[i], "unit": "F",
                "source": "open_meteo",
            })
        if i < len(lows) and lows[i] is not None:
            rows.append({
                "city": city, "latitude": lat, "longitude": lon,
                "obs_date": date_str, "fetch_time": now,
                "metric": "low_temp", "value": lows[i], "unit": "F",
                "source": "open_meteo",
            })
        if i < len(precips) and precips[i] is not None:
            rows.append({
                "city": city, "latitude": lat, "longitude": lon,
                "obs_date": date_str, "fetch_time": now,
                "metric": "precip_amount", "value": precips[i], "unit": "inch",
                "source": "open_meteo",
            })
    return rows


# ── Helpers ──────────────────────────────────────────────────────────

def _row(
    source: str,
    city: str,
    lat: float,
    lon: float,
    target_date: str,
    fetch_time: str,
    lead_hours: int,
    metric: str,
    value: float,
    unit: str,
    ensemble_member: int | None = None,
) -> dict:
    return {
        "source": source,
        "city": city,
        "latitude": lat,
        "longitude": lon,
        "target_date": target_date,
        "fetch_time": fetch_time,
        "lead_hours": lead_hours,
        "metric": metric,
        "value": float(value),
        "unit": unit,
        "ensemble_member": ensemble_member,
        "raw_json": None,
    }
