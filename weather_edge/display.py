"""Output formatting — JSON and rich terminal tables."""

import json
from dataclasses import asdict

from rich.console import Console
from rich.panel import Panel
from rich.table import Table

from weather_edge.edge import EdgeAnalysis
from weather_edge.engine import ProbabilityEstimate

console = Console()


def print_analysis(
    question: str,
    city: str,
    target_date: str,
    estimate: ProbabilityEstimate,
    analysis: EdgeAnalysis,
    as_json: bool = False,
) -> None:
    """Print a full analysis result as a table or JSON."""
    data = {
        "city": city,
        "target_date": target_date,
        "question": question,
        "model_probability": analysis.model_probability,
        "market_price": analysis.market_price,
        "edge": analysis.edge,
        "edge_pct": analysis.edge_pct,
        "side": analysis.side,
        "expected_value": analysis.expected_value,
        "kelly_fraction": analysis.kelly_fraction,
        "kelly_bet": analysis.kelly_bet,
        "confidence_interval": [analysis.confidence_low, analysis.confidence_high],
        "confidence_level": analysis.confidence_level,
        "is_opportunity": analysis.is_opportunity,
        "raw_ensemble_prob": estimate.raw_ensemble_prob,
        "bias_correction": estimate.bias_correction,
        "model_weights": estimate.model_weights,
        "n_ensemble_members": estimate.n_ensemble_members,
    }

    if as_json:
        console.print_json(json.dumps(data, indent=2))
        return

    # Header
    opp_label = "[bold green]OPPORTUNITY[/]" if analysis.is_opportunity else "[dim]no edge[/]"
    console.print()
    console.print(Panel(
        f"[bold]{question}[/] — {city} on {target_date}  {opp_label}",
        title="Weather Edge Analysis",
        border_style="blue",
    ))

    # Main results table
    table = Table(show_header=True, header_style="bold cyan", box=None, padding=(0, 2))
    table.add_column("Metric", style="bold")
    table.add_column("Value", justify="right")
    table.add_column("Notes", style="dim")

    edge_color = "green" if analysis.edge >= 0.05 else "yellow" if analysis.edge >= 0.02 else "red"

    table.add_row("Model Probability", f"{analysis.model_probability:.1%}", f"CI: [{analysis.confidence_low:.1%}, {analysis.confidence_high:.1%}]")
    table.add_row("Market Price", f"{analysis.market_price:.1%}", "")
    table.add_row("Edge", f"[{edge_color}]{analysis.edge_pct:+.1f}%[/]", f"Side: {analysis.side}")
    table.add_row("Expected Value", f"{analysis.expected_value:+.2f}", "per $1 risked")
    table.add_row("Kelly Fraction", f"{analysis.kelly_fraction:.2%}", f"(quarter-Kelly)")
    table.add_row("Kelly Bet Size", f"${analysis.kelly_bet:,.2f}", "")
    table.add_row("Confidence", analysis.confidence_level, f"{estimate.n_ensemble_members} ensemble members")

    console.print(table)

    # Model weights breakdown
    if estimate.model_weights:
        console.print()
        wt = Table(title="Model Weights", show_header=True, header_style="bold", box=None, padding=(0, 2))
        wt.add_column("Source")
        wt.add_column("Weight", justify="right")
        wt.add_column("Prob", justify="right")
        wt.add_column("Members", justify="right")
        for src, w in sorted(estimate.model_weights.items(), key=lambda x: -x[1]):
            prob = estimate.details.get("source_probabilities", {}).get(src, 0)
            n = estimate.details.get("source_member_counts", {}).get(src, 0)
            wt.add_row(src, f"{w:.1%}", f"{prob:.1%}", str(n))
        console.print(wt)
    console.print()


def print_fetch_summary(
    city: str,
    forecast_count: int,
    observation_count: int,
    ensemble_count: int,
) -> None:
    """Print a summary after fetching data."""
    table = Table(title=f"Fetch Summary — {city}", box=None, padding=(0, 2))
    table.add_column("Data Type")
    table.add_column("Rows Stored", justify="right")
    table.add_row("NWS + Deterministic Forecasts", str(forecast_count))
    table.add_row("Ensemble Members", str(ensemble_count))
    table.add_row("Historical Observations", str(observation_count))
    console.print(table)
    console.print()


def print_backtest(
    city: str,
    metric: str,
    results: list[dict],
    as_json: bool = False,
) -> None:
    """Print backtest accuracy results."""
    if as_json:
        console.print_json(json.dumps(results, indent=2))
        return

    if not results:
        console.print("[yellow]No backtest data available. Fetch historical data first.[/]")
        return

    console.print(Panel(
        f"[bold]Backtest: {metric}[/] — {city}",
        title="Model Accuracy",
        border_style="blue",
    ))

    table = Table(show_header=True, header_style="bold cyan", box=None, padding=(0, 2))
    table.add_column("Source")
    table.add_column("RMSE", justify="right")
    table.add_column("MAE", justify="right")
    table.add_column("Mean Bias", justify="right")
    table.add_column("Samples", justify="right")

    for r in results:
        bias_color = "green" if abs(r["mean_bias"]) < 1.5 else "yellow" if abs(r["mean_bias"]) < 3 else "red"
        table.add_row(
            r["source"],
            f"{r['rmse']:.2f}",
            f"{r['mae']:.2f}",
            f"[{bias_color}]{r['mean_bias']:+.2f}[/]",
            str(r["n_samples"]),
        )
    console.print(table)
    console.print()


def print_report(analyses: list[dict], as_json: bool = False) -> None:
    """Print a summary of recent analysis results."""
    if as_json:
        console.print_json(json.dumps(analyses, indent=2))
        return

    if not analyses:
        console.print("[yellow]No analyses found. Run 'analyze' first.[/]")
        return

    console.print(Panel("[bold]Current Opportunities[/]", title="Weather Edge Report", border_style="blue"))

    table = Table(show_header=True, header_style="bold cyan", box=None, padding=(0, 2))
    table.add_column("Date")
    table.add_column("City")
    table.add_column("Question")
    table.add_column("Model P", justify="right")
    table.add_column("Market", justify="right")
    table.add_column("Edge", justify="right")
    table.add_column("Kelly Bet", justify="right")
    table.add_column("EV", justify="right")

    for a in analyses:
        edge = (a.get("model_probability", 0) - a.get("market_price", 0)) * 100
        edge_color = "green" if abs(edge) >= 5 else "yellow" if abs(edge) >= 2 else "dim"
        table.add_row(
            a.get("target_date", ""),
            a.get("city", ""),
            a.get("question", "")[:30],
            f"{a.get('model_probability', 0):.1%}",
            f"{a.get('market_price', 0):.1%}",
            f"[{edge_color}]{edge:+.1f}%[/]",
            f"${a.get('kelly_bet', 0):,.2f}",
            f"{a.get('expected_value', 0):+.3f}",
        )
    console.print(table)
    console.print()
