import unittest
from unittest.mock import patch

import numpy as np
import pandas as pd
from box import Box

from simulator.engine import simulator_factory
from simulator.utils.functions import setup_workspace
from simulator.utils.processor import PortfolioProcessor, StressTester

TICKERS = ["AAA", "BBB", "CCC", "DDD"]


def make_data():
    rng = np.random.default_rng(1)
    cov = np.full((4, 4), 0.8) + 0.2 * np.eye(4)
    returns = rng.multivariate_normal(np.zeros(4), cov * 0.0001, size=500)
    return pd.DataFrame(100 * np.exp(returns.cumsum(axis=0)), columns=TICKERS)


def make_config(lam=0.0, mu=-0.05, sigma=0.1):
    return Box({
        "portfolio": {"stocks": TICKERS, "benchmarks": []},
        "simulation": {"jump": {"lambda": lam, "mu": mu, "sigma": sigma}},
    })


class EngineTests(unittest.TestCase):
    def setUp(self):
        np.random.seed(0)

    def run_engine(self, name, config, n=2000, days=50):
        return simulator_factory(name, make_data(), config).run(n, days)

    def test_every_engine_returns_paths_per_asset(self):
        for name in ("geometric_brownian", "historical_bootstrap", "jump_diffusion"):
            self.assertEqual(self.run_engine(name, make_config(), n=3, days=5).shape, (3, 5, 4))

    def test_jump_diffusion_keeps_assets_correlated(self):
        paths = self.run_engine("jump_diffusion", make_config())
        correlation = np.corrcoef(np.log(paths[:, -1]).T)
        self.assertGreater(correlation[0, 1], 0.7)

    def test_jumps_are_compensated(self):
        without = self.run_engine("jump_diffusion", make_config(lam=0.0), n=20000)
        np.random.seed(0)
        frequent = self.run_engine("jump_diffusion", make_config(lam=5.0), n=20000)
        np.testing.assert_allclose(frequent[:, -1].mean(axis=0), without[:, -1].mean(axis=0), rtol=0.01)
        # The settings are read from the config, so the spread grows with lambda
        self.assertGreater(frequent[:, -1].std(), without[:, -1].std() * 1.2)


class ProcessorTests(unittest.TestCase):
    def test_stress_weights_follow_ticker_order(self):
        data = pd.DataFrame({"AAA": [1.0, 2.0], "BBB": [1.0, 1.0], "CCC": [1.0, 1.0], "DDD": [1.0, 1.0]})
        config = Box({"scenarios": [{"name": "s", "start": "", "end": ""}]})
        with patch("simulator.utils.processor.fetch_portfolio_data", return_value=data):
            portfolio, _ = StressTester(config, "").run_stress_tests([0.7, 0.1, 0.1, 0.1], TICKERS, [])
        self.assertAlmostEqual(portfolio["s"], 0.7)

    def test_max_drawdown_counts_from_the_starting_value(self):
        processor = PortfolioProcessor(np.zeros((1, 2, 1)), ["AAA"], [1.0])
        metrics = processor.calculate_risk_metrics(np.array([[0.8, 0.9], [1.0, 1.1]]))
        self.assertAlmostEqual(metrics.max_drawdown, -0.2)


class WorkspaceTests(unittest.TestCase):
    def test_output_directory_must_be_inside_the_project(self):
        for directory in (".", "..", "/"):
            with self.assertRaises(ValueError):
                setup_workspace(Box({"root_directory": directory, "clear_on_start": False}))


if __name__ == "__main__":
    unittest.main()
