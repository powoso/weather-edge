"""NWS (api.weather.gov) forecast and observation fetcher."""

import logging
import time
from datetime import datetime, timezone

import requests

logger = logging.getLogger(__name__)

BASE_URL = "https://api.weather.gov"
HEADERS = {
    "User-Agent": "weather-edge/0.1 (prediction-market-weather-tool)",
    "Accept": "application/geo+json",
}

# NWS asks for ≤ 5 req/sec; we stay conservative.
MIN_REQUEST_INTERVAL = 0.3
_last_request_time = 0.0


def _rate_limit() -> None:
    global _last_request_time
    elapsed = time.monotonic() - _last_request_time
    if elapsed < MIN_REQUEST_INTERVAL:
        time.sleep(MIN_REQUEST_INTERVAL - elapsed)
    _last_request_time = time.monotonic()


def _get(url: str, params: dict | None = None) -> dict:
    _rate_limit()
    resp = requests.get(url, headers=HEADERS, params=params, timeout=15)
    resp.raise_for_status()
    return resp.json()


# ── Geocoding ────────────────────────────────────────────────────────

# Common US cities → (lat, lon) for convenience; the NWS API only covers the US.
CITY_COORDS: dict[str, tuple[float, float]] = {
    "new york": (40.7128, -74.0060),
    "los angeles": (34.0522, -118.2437),
    "chicago": (41.8781, -87.6298),
    "houston": (29.7604, -95.3698),
    "phoenix": (33.4484, -112.0740),
    "philadelphia": (39.9526, -75.1652),
    "san antonio": (29.4241, -98.4936),
    "san diego": (32.7157, -117.1611),
    "dallas": (32.7767, -96.7970),
    "miami": (25.7617, -80.1918),
    "atlanta": (33.7490, -84.3880),
    "boston": (42.3601, -71.0589),
    "seattle": (47.6062, -122.3321),
    "denver": (39.7392, -104.9903),
    "washington": (38.9072, -77.0369),
    "nashville": (36.1627, -86.7816),
    "las vegas": (36.1699, -115.1398),
    "portland": (45.5152, -122.6784),
    "minneapolis": (44.9778, -93.2650),
    "detroit": (42.3314, -83.0458),
}


def resolve_city(city: str) -> tuple[float, float]:
    """Return (lat, lon) for a city name. Falls back to NWS-compatible coords."""
    key = city.lower().strip()
    if key in CITY_COORDS:
        return CITY_COORDS[key]
    raise ValueError(
        f"Unknown city '{city}'. Use one of: {', '.join(sorted(CITY_COORDS))} "
        "or pass --lat/--lon directly."
    )


def get_grid_point(lat: float, lon: float) -> dict:
    """Resolve lat/lon to NWS grid coordinates."""
    data = _get(f"{BASE_URL}/points/{lat:.4f},{lon:.4f}")
    props = data["properties"]
    return {
        "grid_id": props["gridId"],
        "grid_x": props["gridX"],
        "grid_y": props["gridY"],
        "station_url": props["observationStations"],
        "city": props.get("relativeLocation", {}).get("properties", {}).get("city", ""),
        "state": props.get("relativeLocation", {}).get("properties", {}).get("state", ""),
    }


# ── Forecasts ────────────────────────────────────────────────────────

def fetch_forecast(
    lat: float,
    lon: float,
    city: str,
    days: int = 7,
) -> list[dict]:
    """Fetch NWS 7-day forecast and convert to storage rows."""
    grid = get_grid_point(lat, lon)
    data = _get(
        f"{BASE_URL}/gridpoints/{grid['grid_id']}/{grid['grid_x']},{grid['grid_y']}/forecast",
        params={"units": "us"},
    )
    now = datetime.now(timezone.utc).isoformat()
    rows: list[dict] = []
    for period in data["properties"]["periods"]:
        target_date = period["startTime"][:10]
        temp = period["temperature"]
        is_day = period["isDaytime"]
        metric = "high_temp" if is_day else "low_temp"
        rows.append(
            {
                "source": "nws",
                "city": city,
                "latitude": lat,
                "longitude": lon,
                "target_date": target_date,
                "fetch_time": now,
                "lead_hours": None,
                "metric": metric,
                "value": float(temp),
                "unit": "F",
                "ensemble_member": None,
                "raw_json": None,
            }
        )
        # Also extract precipitation probability
        precip = period.get("probabilityOfPrecipitation", {}).get("value")
        if precip is not None:
            rows.append(
                {
                    "source": "nws",
                    "city": city,
                    "latitude": lat,
                    "longitude": lon,
                    "target_date": target_date,
                    "fetch_time": now,
                    "lead_hours": None,
                    "metric": "precip_prob",
                    "value": float(precip),
                    "unit": "%",
                    "ensemble_member": None,
                    "raw_json": None,
                }
            )
    return rows


# ── Observations ─────────────────────────────────────────────────────

def fetch_observations(
    lat: float,
    lon: float,
    city: str,
    days: int = 30,
) -> list[dict]:
    """Fetch recent observations from the nearest NWS station."""
    grid = get_grid_point(lat, lon)
    stations_data = _get(grid["station_url"])
    if not stations_data.get("features"):
        logger.warning("No NWS stations found near %s", city)
        return []
    station_id = stations_data["features"][0]["properties"]["stationIdentifier"]
    obs_data = _get(f"{BASE_URL}/stations/{station_id}/observations")
    now = datetime.now(timezone.utc).isoformat()
    rows: list[dict] = []
    seen_dates: set[tuple[str, str]] = set()

    for feature in obs_data.get("features", []):
        props = feature["properties"]
        ts = props.get("timestamp", "")
        if not ts:
            continue
        obs_date = ts[:10]
        temp_c = props.get("temperature", {}).get("value")
        if temp_c is None:
            continue
        temp_f = temp_c * 9 / 5 + 32

        # NWS returns multiple obs per day; take the first occurrence per date
        # for high/low approximation.
        key_high = (obs_date, "high_temp")
        key_low = (obs_date, "low_temp")

        if key_high not in seen_dates:
            seen_dates.add(key_high)
            rows.append(
                {
                    "city": city,
                    "latitude": lat,
                    "longitude": lon,
                    "obs_date": obs_date,
                    "fetch_time": now,
                    "metric": "high_temp",
                    "value": round(temp_f, 1),
                    "unit": "F",
                    "source": "nws",
                }
            )
        else:
            # Update if this temp is higher
            for r in rows:
                if r["obs_date"] == obs_date and r["metric"] == "high_temp":
                    if temp_f > r["value"]:
                        r["value"] = round(temp_f, 1)

        if key_low not in seen_dates:
            seen_dates.add(key_low)
            rows.append(
                {
                    "city": city,
                    "latitude": lat,
                    "longitude": lon,
                    "obs_date": obs_date,
                    "fetch_time": now,
                    "metric": "low_temp",
                    "value": round(temp_f, 1),
                    "unit": "F",
                    "source": "nws",
                }
            )
        else:
            for r in rows:
                if r["obs_date"] == obs_date and r["metric"] == "low_temp":
                    if temp_f < r["value"]:
                        r["value"] = round(temp_f, 1)
    return rows
