# yolo-at-risk

A Python command-line tool that simulates the value of a stock portfolio, replays it over historical periods and writes the results to charts and a PDF report. Prices come from Yahoo Finance through `yfinance`.

This is a learning project. The models are simple and their output is not investment advice.

![Histogram of simulated one-year portfolio returns from the jump diffusion model, with the 95% VaR marked](docs/jump_diffusion_returns.png)

The chart above comes from one run with the default `config.yaml`. Simulations are not seeded, so numbers change between runs.

## Requirements

- Python 3.9 or newer (tried with 3.9.6 and 3.15.2 on macOS)
- An internet connection, to download prices

## Install and run

```bash
git clone https://github.com/Cr4tus/yolo-at-risk.git
cd yolo-at-risk
python3 -m venv venv
source venv/bin/activate
pip install --upgrade pip
pip install -e .
simulate
```

On Windows, create the environment with `python -m venv venv` and activate it with `.\venv\Scripts\activate`. The Windows steps have not been tested.

`python src/simulator/main.py` does the same as `simulate`. Install with `-e`, because the program looks for `config.yaml` in the project folder.

Results go to `output/`:

- `portfolio_risk_report.pdf`, with a table of expected return, VaR, CVaR and maximum drawdown for each model
- a path chart and a return histogram for each model
- a correlation heatmap, a comparison with the benchmarks and a stress test chart

## Configuration

Everything is set in `config.yaml`.

| Key | Meaning |
|---|---|
| `portfolio.stocks`, `portfolio.weights` | Tickers and their weights. Weights that do not sum to 1 are normalized for the simulations. |
| `portfolio.benchmarks` | Indices to compare against. |
| `simulation.n_simulations`, `simulation.days_ahead` | Number of paths and their length in trading days. |
| `simulation.calibration_window` | Dates of the price history used to estimate the models. |
| `simulation.active_engines` | Any of `geometric_brownian`, `historical_bootstrap`, `jump_diffusion`. |
| `simulation.jump` | `lambda` (expected jumps per year for each stock), `mu` and `sigma` (mean and standard deviation of the log jump size). |
| `stress_tests.scenarios` | Named date ranges to replay. |
| `output` | Output folder, image format and resolution, report name. |

The output folder must be inside the project. With `clear_on_start: true`, everything in it is deleted at the start of each run.

## Models

All three start each stock at 1 and simulate daily steps. The portfolio is bought once with the configured weights and not rebalanced, so its value is $V_t = \sum_i w_i S_{i,t}$.

### Geometric Brownian motion

Each stock follows

```math
dS_i = \mu_i S_i \, dt + \sigma_i S_i \, dW_i
```

with correlated Wiener processes $W_i$. In daily steps, the vector of log returns is

```math
r_t = m + L Z_t, \qquad Z_t \sim \mathcal{N}(0, I)
```

where $m$ is the mean historical daily log return and $L$ is the Cholesky factor of the historical covariance matrix.

### Historical bootstrap

Each simulated day is a historical day drawn at random with replacement. All stocks take their returns from the same day, which keeps the relationship between them. No distribution is assumed, and days are treated as independent.

### Merton jump diffusion

Adds jumps to geometric Brownian motion:

```math
\frac{dS_i}{S_i} = (\mu_i - \lambda \kappa) \, dt + \sigma_i \, dW_i + (Y - 1) \, dN_i, \qquad \ln Y \sim \mathcal{N}(\mu_J, \sigma_J^2), \qquad \kappa = e^{\mu_J + \sigma_J^2 / 2} - 1
```

$N_i$ is a Poisson process with rate $\lambda$. The term $\lambda \kappa$ offsets the average effect of the jumps, so the expected price matches geometric Brownian motion and the jumps only change the spread and the tails.

Two limits apply. The jump parameters are assumptions from the config file and are not fitted to data, while $\sigma_i$ is estimated from all historical returns, including any large moves already in them. Jumps are also independent between stocks, so the model has no market-wide crash.

### Risk metrics

With $R = V_T - 1$, the total return at the end of a path:

- VaR (95%) is the 5th percentile of $R$.
- CVaR (95%) is the mean of $R$ over the paths at or below the VaR.
- Maximum drawdown is the largest fall from a peak, taken over all simulated paths, so it is a worst case and not an average.

### Stress tests and benchmarks

These use actual prices. Unlike the simulations, they apply the configured weights to each day's returns, which amounts to rebalancing daily. A scenario is measured from the first closing price in its date range, and it needs data for every ticker.

## Tests

```bash
python -m unittest discover -s tests
```

The tests use generated data and do not need a connection.

## Project layout

```
config.yaml             settings
src/simulator/main.py   entry point
src/simulator/data/     price download and result models
src/simulator/engine/   the three models
src/simulator/utils/    metrics, charts and PDF report
tests/                  unit tests
```

## License

[MIT](LICENSE)
