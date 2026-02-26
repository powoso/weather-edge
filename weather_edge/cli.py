"""CLI interface for weather-edge."""

import json
import logging
import sys
from datetime import datetime, timedelta

import click
import numpy as np

from weather_edge.db import WeatherDB
from weather_edge.display import (
    console,
    print_analysis,
    print_backtest,
    print_fetch_summary,
    print_report,
)
from weather_edge.edge import analyze_edge
from weather_edge.engine import compute_probability
from weather_edge.fetchers import nws, openmeteo


@click.group()
@click.option("--db", "db_path", default=None, help="Path to SQLite database file.")
@click.option("--verbose", "-v", is_flag=True, help="Enable verbose logging.")
@click.pass_context
def cli(ctx: click.Context, db_path: str | None, verbose: bool) -> None:
    """Weather Edge — forecast probability engine for prediction market trading."""
    logging.basicConfig(
        level=logging.DEBUG if verbose else logging.WARNING,
        format="%(levelname)s: %(message)s",
    )
    ctx.ensure_object(dict)
    ctx.obj["db"] = WeatherDB(db_path)


# ── fetch ────────────────────────────────────────────────────────────

@cli.command()
@click.option("--city", required=True, help='City name (e.g., "New York").')
@click.option("--lat", type=float, default=None, help="Latitude (overrides city lookup).")
@click.option("--lon", type=float, default=None, help="Longitude (overrides city lookup).")
@click.option("--days", type=int, default=7, help="Forecast days ahead (default: 7).")
@click.option("--historical/--no-historical", default=True, help="Also fetch historical obs.")
@click.option("--historical-days", type=int, default=90, help="Days of history (default: 90).")
@click.pass_context
def fetch(
    ctx: click.Context,
    city: str,
    lat: float | None,
    lon: float | None,
    days: int,
    historical: bool,
    historical_days: int,
) -> None:
    """Fetch and store weather forecasts and observations."""
    db: WeatherDB = ctx.obj["db"]

    if lat is None or lon is None:
        lat, lon = nws.resolve_city(city)

    city_norm = city.title()
    forecast_count = 0
    ensemble_count = 0
    obs_count = 0

    # NWS forecast (US only — gracefully skip if outside US)
    with console.status("[bold blue]Fetching NWS forecast..."):
        try:
            nws_rows = nws.fetch_forecast(lat, lon, city_norm, days)
            forecast_count += db.store_forecasts(nws_rows)
        except Exception as e:
            console.print(f"[yellow]NWS forecast skipped: {e}[/]")

    # Open-Meteo deterministic (GFS + ECMWF)
    with console.status("[bold blue]Fetching GFS & ECMWF forecasts..."):
        try:
            det_rows = openmeteo.fetch_deterministic(lat, lon, city_norm, days)
            forecast_count += db.store_forecasts(det_rows)
        except Exception as e:
            console.print(f"[yellow]Deterministic forecast failed: {e}[/]")

    # Open-Meteo ensemble
    with console.status("[bold blue]Fetching ensemble forecasts..."):
        try:
            ens_rows = openmeteo.fetch_ensemble(lat, lon, city_norm, days)
            ensemble_count += db.store_forecasts(ens_rows)
        except Exception as e:
            console.print(f"[yellow]Ensemble forecast failed: {e}[/]")

    # Historical observations
    if historical:
        with console.status("[bold blue]Fetching historical observations..."):
            try:
                hist_rows = openmeteo.fetch_historical(lat, lon, city_norm, historical_days)
                obs_count += db.store_observations(hist_rows)
            except Exception as e:
                console.print(f"[yellow]Historical data failed: {e}[/]")

        # Also try NWS observations (usually last ~7 days)
        with console.status("[bold blue]Fetching NWS observations..."):
            try:
                nws_obs = nws.fetch_observations(lat, lon, city_norm)
                obs_count += db.store_observations(nws_obs)
            except Exception as e:
                console.print(f"[yellow]NWS observations skipped: {e}[/]")

    print_fetch_summary(city_norm, forecast_count, obs_count, ensemble_count)


# ── analyze ──────────────────────────────────────────────────────────

@cli.command()
@click.option("--city", default="New York", help="City for analysis.")
@click.option("--question", "-q", required=True, help='Market question (e.g., "High temp above 45F").')
@click.option("--date", "target_date", required=True, help="Target date (YYYY-MM-DD).")
@click.option("--market-price", "-p", required=True, type=float, help="Current market YES price (0-1).")
@click.option("--bankroll", "-b", type=float, default=1000.0, help="Bankroll for Kelly sizing.")
@click.option("--edge-threshold", type=float, default=0.05, help="Minimum edge to flag (default: 5%).")
@click.option("--json", "as_json", is_flag=True, help="Output as JSON.")
@click.pass_context
def analyze(
    ctx: click.Context,
    city: str,
    question: str,
    target_date: str,
    market_price: float,
    bankroll: float,
    edge_threshold: float,
    as_json: bool,
) -> None:
    """Analyze a market question and calculate edge."""
    db: WeatherDB = ctx.obj["db"]
    city_norm = city.title()

    if not (0 < market_price < 1):
        console.print("[red]Market price must be between 0 and 1.[/]")
        sys.exit(1)

    try:
        estimate = compute_probability(db, city_norm, question, target_date)
    except ValueError as e:
        console.print(f"[red]{e}[/]")
        sys.exit(1)

    analysis = analyze_edge(estimate, market_price, bankroll, edge_threshold)

    print_analysis(question, city_norm, target_date, estimate, analysis, as_json)

    # Store the result
    db.store_analysis({
        "city": city_norm,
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


# ── backtest ─────────────────────────────────────────────────────────

@cli.command()
@click.option("--city", required=True, help="City to backtest.")
@click.option("--metric", default="high_temp", type=click.Choice(["high_temp", "low_temp", "precip_amount"]))
@click.option("--days", type=int, default=90, help="Days of history to analyze.")
@click.option("--json", "as_json", is_flag=True, help="Output as JSON.")
@click.pass_context
def backtest(
    ctx: click.Context,
    city: str,
    metric: str,
    days: int,
    as_json: bool,
) -> None:
    """Backtest model accuracy over recent history."""
    db: WeatherDB = ctx.obj["db"]
    city_norm = city.title()

    end_date = datetime.utcnow().strftime("%Y-%m-%d")
    start_date = (datetime.utcnow() - timedelta(days=days)).strftime("%Y-%m-%d")

    comparisons = db.get_forecast_vs_actual(city_norm, metric, start_date, end_date)

    if not comparisons:
        console.print(
            "[yellow]No forecast-vs-actual data. Run 'fetch' with --historical first, "
            "then fetch again later to accumulate forecast data for comparison.[/]"
        )
        return

    # Group by source
    by_source: dict[str, list[dict]] = {}
    for c in comparisons:
        by_source.setdefault(c["source"], []).append(c)

    results = []
    for source, rows in sorted(by_source.items()):
        errors = np.array([r["forecast_value"] - r["actual_value"] for r in rows])
        results.append({
            "source": source,
            "rmse": float(np.sqrt(np.mean(errors ** 2))),
            "mae": float(np.mean(np.abs(errors))),
            "mean_bias": float(np.mean(errors)),
            "n_samples": len(rows),
        })

    print_backtest(city_norm, metric, results, as_json)


# ── report ───────────────────────────────────────────────────────────

@cli.command()
@click.option("--limit", type=int, default=20, help="Number of recent analyses to show.")
@click.option("--json", "as_json", is_flag=True, help="Output as JSON.")
@click.pass_context
def report(ctx: click.Context, limit: int, as_json: bool) -> None:
    """Show a summary of recent analyses and opportunities."""
    db: WeatherDB = ctx.obj["db"]
    analyses = db.get_recent_analyses(limit)
    print_report(analyses, as_json)


def main() -> None:
    cli()


if __name__ == "__main__":
    main()
