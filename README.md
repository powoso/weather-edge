# weather-edge

Forecast probability engine for prediction market trading. Aggregates ensemble weather model data from NWS and Open-Meteo APIs, computes calibrated probabilities, and identifies trading edges using Kelly criterion sizing.

Includes both a CLI and a full web dashboard with interactive charts.

## Setup

Requires Python 3.10+.

```bash
git clone https://github.com/powoso/weather-edge.git
cd weather-edge
python3 -m venv .venv
source .venv/bin/activate
pip install -e .
```

Data is stored in `~/.weather-edge/weather.db` by default. Override with `--db /path/to/db`.

## Web Dashboard

```bash
python -m weather_edge.app
# Open http://localhost:8050
```

Four pages:

- **Dashboard** — overview of all analyses, opportunity table, summary stats
- **Fetch Data** — pull forecasts from NWS, GFS, ECMWF (deterministic + 82 ensemble members), and historical observations
- **Analyze** — enter a market question, get probability estimate with ensemble distribution histogram, model weights chart, and Kelly bet sizing
- **Backtest** — evaluate model accuracy (RMSE, MAE, bias) with grouped bar charts

Set a custom port with `PORT=9000 python -m weather_edge.app`.

## CLI Quick Start

```bash
# 1. Fetch forecast + historical data for a city
weather-edge fetch --city "New York" --days 7

# 2. Analyze a specific market question
weather-edge analyze \
  --city "New York" \
  --question "High temp above 45F" \
  --date 2026-02-28 \
  --market-price 0.62 \
  --bankroll 1000

# 3. View model accuracy backtest
weather-edge backtest --city "New York" --metric high_temp --days 90

# 4. See all recent analyses
weather-edge report
```

## Commands

### `fetch`

Pulls forecast data from NWS, GFS, ECMWF (deterministic + ensemble), and historical observations.

| Option | Default | Description |
|--------|---------|-------------|
| `--city` | (required) | City name |
| `--lat` / `--lon` | auto-resolved | Override coordinates |
| `--days` | 7 | Forecast horizon |
| `--historical/--no-historical` | yes | Fetch historical obs |
| `--historical-days` | 90 | Days of history |

### `analyze`

Computes probability and edge for a market question.

| Option | Default | Description |
|--------|---------|-------------|
| `--question`, `-q` | (required) | E.g., "High temp above 45F" |
| `--date` | (required) | Target date YYYY-MM-DD |
| `--market-price`, `-p` | (required) | Market YES price (0-1) |
| `--bankroll`, `-b` | 1000 | Capital for Kelly sizing |
| `--edge-threshold` | 0.05 | Min edge to flag opportunity |
| `--json` | false | JSON output |

### `backtest`

Shows forecast accuracy (RMSE, MAE, bias) per model over recent history.

### `report`

Displays a table of all recent analyses with edge and Kelly sizing.

## How It Works

1. **Ensemble aggregation**: GFS (31 members) and ECMWF (51 members) ensemble forecasts are fetched. The fraction of members exceeding a threshold becomes the raw probability.

2. **Model weighting**: Models are weighted by inverse RMSE from the last 30 days of forecast-vs-actual comparisons. More accurate models get higher weight.

3. **Bias correction**: Systematic forecast errors (e.g., GFS running 2°F warm) are converted to probability adjustments and applied.

4. **Confidence intervals**: Beta-binomial confidence intervals account for limited effective sample size (ensemble members are correlated within a model).

5. **Kelly criterion**: Quarter-Kelly sizing balances growth rate against variance. The tool recommends a dollar bet size and flags opportunities above the configured edge threshold.

## Data Sources

- **NWS API** (api.weather.gov) — US-only deterministic forecasts + station observations
- **Open-Meteo Forecast API** — GFS and ECMWF deterministic global forecasts
- **Open-Meteo Ensemble API** — GFS (31 members) and ECMWF (51 members) ensemble forecasts
- **Open-Meteo Archive API** — Historical daily observations for backtesting

## Supported Cities

Built-in coordinate lookup for 20 major US cities. Use `--lat`/`--lon` for other locations.

## Output

Add `--json` to any analysis command for machine-readable output. Default output is a formatted terminal table using Rich.

## Limitations

- NWS data only covers the US
- Ensemble forecasts max out at ~15 days
- Bias correction requires accumulated historical data (run `fetch` regularly)
- Quarter-Kelly sizing is conservative by design — adjust `kelly_multiplier` in code for more aggressive sizing
