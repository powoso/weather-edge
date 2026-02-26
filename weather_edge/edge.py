"""Edge detection — Kelly criterion and expected value calculations."""

from dataclasses import dataclass

from weather_edge.engine import ProbabilityEstimate


@dataclass
class EdgeAnalysis:
    model_probability: float
    market_price: float
    edge: float                 # model_prob - market_price (for YES side)
    edge_pct: float             # edge as percentage
    side: str                   # "YES" or "NO"
    expected_value: float       # EV per dollar risked
    kelly_fraction: float       # optimal fraction of bankroll
    kelly_bet: float            # dollar amount to bet
    confidence_low: float
    confidence_high: float
    confidence_level: str       # "High", "Medium", "Low"
    is_opportunity: bool        # edge exceeds threshold


def analyze_edge(
    estimate: ProbabilityEstimate,
    market_price: float,
    bankroll: float = 1000.0,
    edge_threshold: float = 0.05,
    kelly_multiplier: float = 0.25,  # fractional Kelly for safety
) -> EdgeAnalysis:
    """Compare model probability against market price and compute optimal bet.

    Args:
        estimate: Calibrated probability estimate from the engine.
        market_price: Market's current YES price (0-1).
        bankroll: Total available capital.
        edge_threshold: Minimum edge to flag as opportunity (default 5%).
        kelly_multiplier: Fraction of full Kelly to use (default 25%).
            Full Kelly is theoretically optimal but has high variance;
            quarter-Kelly is standard practice.
    """
    p = estimate.probability
    q = 1.0 - p  # probability of NOT happening

    # Determine which side has edge
    yes_edge = p - market_price
    no_edge = (1.0 - market_price) - q  # equivalent: p - market_price with sign

    if yes_edge >= 0:
        side = "YES"
        edge = yes_edge
        # Binary market payout: risk market_price to win (1 - market_price)
        b = (1.0 - market_price) / market_price  # odds ratio
        ev_per_dollar = p * b - q
    else:
        side = "NO"
        edge = -yes_edge
        # Betting NO: risk (1 - market_price) to win market_price
        b = market_price / (1.0 - market_price)
        ev_per_dollar = q * b - p

    # Kelly criterion: f* = (bp - q) / b
    # where b = odds, p = prob of winning, q = prob of losing
    if side == "YES":
        b = (1.0 - market_price) / market_price
        kelly_full = (b * p - q) / b if b > 0 else 0.0
    else:
        b = market_price / (1.0 - market_price)
        kelly_full = (b * q - p) / b if b > 0 else 0.0

    kelly_full = max(kelly_full, 0.0)  # never recommend negative (don't bet)
    kelly_frac = kelly_full * kelly_multiplier
    kelly_bet = round(bankroll * kelly_frac, 2)

    # Confidence level based on CI width and ensemble size
    ci_width = estimate.confidence_high - estimate.confidence_low
    if ci_width < 0.15 and estimate.n_ensemble_members >= 20:
        confidence_level = "High"
    elif ci_width < 0.30:
        confidence_level = "Medium"
    else:
        confidence_level = "Low"

    is_opportunity = edge >= edge_threshold and kelly_frac > 0.001

    return EdgeAnalysis(
        model_probability=round(p, 4),
        market_price=round(market_price, 4),
        edge=round(edge, 4),
        edge_pct=round(edge * 100, 2),
        side=side,
        expected_value=round(ev_per_dollar, 4),
        kelly_fraction=round(kelly_frac, 4),
        kelly_bet=kelly_bet,
        confidence_low=round(estimate.confidence_low, 4),
        confidence_high=round(estimate.confidence_high, 4),
        confidence_level=confidence_level,
        is_opportunity=is_opportunity,
    )
