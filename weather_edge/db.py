"""SQLite storage layer for forecasts, observations, and analysis results."""

import json
import sqlite3
from contextlib import contextmanager
from datetime import datetime
from pathlib import Path
from typing import Any

DEFAULT_DB_PATH = Path.home() / ".weather-edge" / "weather.db"

SCHEMA = """
CREATE TABLE IF NOT EXISTS forecasts (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    source TEXT NOT NULL,          -- 'nws', 'gfs', 'ecmwf', 'gfs_ensemble', 'ecmwf_ensemble'
    city TEXT NOT NULL,
    latitude REAL NOT NULL,
    longitude REAL NOT NULL,
    target_date TEXT NOT NULL,     -- date the forecast is *for* (YYYY-MM-DD)
    fetch_time TEXT NOT NULL,      -- when we pulled the data (ISO 8601)
    lead_hours INTEGER,            -- hours between issuance and target
    metric TEXT NOT NULL,          -- 'high_temp', 'low_temp', 'precip_prob', etc.
    value REAL NOT NULL,
    unit TEXT,
    ensemble_member INTEGER,       -- NULL for deterministic, member index for ensembles
    raw_json TEXT                   -- full API response fragment for debugging
);

CREATE TABLE IF NOT EXISTS observations (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    city TEXT NOT NULL,
    latitude REAL NOT NULL,
    longitude REAL NOT NULL,
    obs_date TEXT NOT NULL,        -- YYYY-MM-DD
    fetch_time TEXT NOT NULL,
    metric TEXT NOT NULL,
    value REAL NOT NULL,
    unit TEXT,
    source TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS analysis_results (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    created_at TEXT NOT NULL,
    city TEXT NOT NULL,
    question TEXT NOT NULL,
    target_date TEXT NOT NULL,
    model_probability REAL NOT NULL,
    confidence_low REAL,
    confidence_high REAL,
    market_price REAL,
    edge REAL,
    kelly_fraction REAL,
    kelly_bet REAL,
    expected_value REAL,
    details_json TEXT
);

CREATE INDEX IF NOT EXISTS idx_forecasts_lookup
    ON forecasts(city, target_date, metric, source);
CREATE INDEX IF NOT EXISTS idx_forecasts_fetch
    ON forecasts(city, fetch_time);
CREATE INDEX IF NOT EXISTS idx_observations_lookup
    ON observations(city, obs_date, metric);
CREATE INDEX IF NOT EXISTS idx_analysis_date
    ON analysis_results(target_date, city);
"""


class WeatherDB:
    """Manages all SQLite operations for weather-edge."""

    def __init__(self, db_path: Path | str | None = None):
        self.db_path = Path(db_path) if db_path else DEFAULT_DB_PATH
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._init_schema()

    def _init_schema(self) -> None:
        with self._conn() as conn:
            conn.executescript(SCHEMA)

    @contextmanager
    def _conn(self):
        conn = sqlite3.connect(str(self.db_path))
        conn.row_factory = sqlite3.Row
        try:
            yield conn
            conn.commit()
        finally:
            conn.close()

    # ── Forecast storage ─────────────────────────────────────────────

    def store_forecasts(self, rows: list[dict[str, Any]]) -> int:
        """Insert forecast rows. Returns count inserted."""
        if not rows:
            return 0
        with self._conn() as conn:
            conn.executemany(
                """INSERT INTO forecasts
                   (source, city, latitude, longitude, target_date, fetch_time,
                    lead_hours, metric, value, unit, ensemble_member, raw_json)
                   VALUES (:source, :city, :latitude, :longitude, :target_date,
                           :fetch_time, :lead_hours, :metric, :value, :unit,
                           :ensemble_member, :raw_json)""",
                rows,
            )
        return len(rows)

    def get_forecasts(
        self,
        city: str,
        target_date: str,
        metric: str,
        source: str | None = None,
    ) -> list[dict]:
        """Retrieve forecasts matching filters."""
        query = """SELECT * FROM forecasts
                   WHERE city = ? AND target_date = ? AND metric = ?"""
        params: list[Any] = [city, target_date, metric]
        if source:
            query += " AND source = ?"
            params.append(source)
        query += " ORDER BY fetch_time DESC"
        with self._conn() as conn:
            rows = conn.execute(query, params).fetchall()
        return [dict(r) for r in rows]

    def get_latest_forecasts(
        self,
        city: str,
        target_date: str,
        metric: str,
    ) -> list[dict]:
        """Get the most recent fetch batch of forecasts per source."""
        query = """
            SELECT f.* FROM forecasts f
            INNER JOIN (
                SELECT source, MAX(fetch_time) as max_ft
                FROM forecasts
                WHERE city = ? AND target_date = ? AND metric = ?
                GROUP BY source
            ) latest ON f.source = latest.source AND f.fetch_time = latest.max_ft
            WHERE f.city = ? AND f.target_date = ? AND f.metric = ?
            ORDER BY f.source, f.ensemble_member
        """
        params = [city, target_date, metric] * 2
        with self._conn() as conn:
            rows = conn.execute(query, params).fetchall()
        return [dict(r) for r in rows]

    # ── Observation storage ──────────────────────────────────────────

    def store_observations(self, rows: list[dict[str, Any]]) -> int:
        if not rows:
            return 0
        with self._conn() as conn:
            conn.executemany(
                """INSERT INTO observations
                   (city, latitude, longitude, obs_date, fetch_time, metric, value, unit, source)
                   VALUES (:city, :latitude, :longitude, :obs_date, :fetch_time,
                           :metric, :value, :unit, :source)""",
                rows,
            )
        return len(rows)

    def get_observations(
        self, city: str, metric: str, start_date: str, end_date: str
    ) -> list[dict]:
        query = """SELECT * FROM observations
                   WHERE city = ? AND metric = ? AND obs_date BETWEEN ? AND ?
                   ORDER BY obs_date"""
        with self._conn() as conn:
            rows = conn.execute(query, [city, metric, start_date, end_date]).fetchall()
        return [dict(r) for r in rows]

    # ── Analysis results ─────────────────────────────────────────────

    def store_analysis(self, result: dict[str, Any]) -> int:
        result["created_at"] = datetime.utcnow().isoformat()
        if "details_json" not in result and "details" in result:
            result["details_json"] = json.dumps(result.pop("details"))
        with self._conn() as conn:
            cur = conn.execute(
                """INSERT INTO analysis_results
                   (created_at, city, question, target_date, model_probability,
                    confidence_low, confidence_high, market_price, edge,
                    kelly_fraction, kelly_bet, expected_value, details_json)
                   VALUES (:created_at, :city, :question, :target_date,
                           :model_probability, :confidence_low, :confidence_high,
                           :market_price, :edge, :kelly_fraction, :kelly_bet,
                           :expected_value, :details_json)""",
                result,
            )
        return cur.lastrowid  # type: ignore[return-value]

    def get_recent_analyses(self, limit: int = 20) -> list[dict]:
        with self._conn() as conn:
            rows = conn.execute(
                "SELECT * FROM analysis_results ORDER BY created_at DESC LIMIT ?",
                [limit],
            ).fetchall()
        return [dict(r) for r in rows]

    # ── Backtest helpers ─────────────────────────────────────────────

    def get_forecast_vs_actual(
        self, city: str, metric: str, start_date: str, end_date: str
    ) -> list[dict]:
        """Join forecasts with observations for accuracy analysis."""
        query = """
            SELECT
                f.source,
                f.target_date,
                f.lead_hours,
                f.value AS forecast_value,
                o.value AS actual_value,
                f.fetch_time
            FROM forecasts f
            JOIN observations o
                ON f.city = o.city
                AND f.target_date = o.obs_date
                AND f.metric = o.metric
            WHERE f.city = ?
                AND f.metric = ?
                AND f.target_date BETWEEN ? AND ?
                AND f.ensemble_member IS NULL
            ORDER BY f.target_date, f.source
        """
        with self._conn() as conn:
            rows = conn.execute(query, [city, metric, start_date, end_date]).fetchall()
        return [dict(r) for r in rows]
