import numpy as np
import logging
from simulator.engine.base import BaseSimulator


logger = logging.getLogger(__name__)


class JumpDiffusionSimulator(BaseSimulator):
    def run(self, n_simulations: int, days: int):
        """
        Merton jump diffusion: correlated GBM plus independent Poisson jumps per asset.

        Daily log return: m - lambda * kappa * dt + diffusion + jumps, where m is the
        historical mean daily log return and kappa = E[Y - 1]. The compensator makes
        the jumps leave the expected price unchanged.
        """

        logger.info("Starting Merton Jump-Diffusion simulation.")

        asset_data = self.data[self.tickers]
        returns = np.log(asset_data / asset_data.shift(1)).dropna()

        # Already a log drift, so no further -0.5 * sigma^2 correction
        log_drift = returns.mean().values
        cholesky = np.linalg.cholesky(returns.cov().values)

        # lambda = expected jumps per year; mu and sigma describe the log jump size
        jump_config = self.config.simulation.jump
        daily_lambda = jump_config['lambda'] / 252
        j_mu = jump_config['mu']
        j_sigma = jump_config['sigma']

        kappa = np.exp(j_mu + 0.5 * j_sigma**2) - 1
        drift = log_drift - daily_lambda * kappa

        shape = (days, len(self.tickers))
        results = []

        for _ in range(n_simulations):
            diffusion = np.random.normal(0, 1, shape) @ cholesky.T

            # The sum of N normal log jumps has mean N * mu and variance N * sigma^2
            jump_counts = np.random.poisson(daily_lambda, shape)
            jumps = jump_counts * j_mu + np.sqrt(jump_counts) * j_sigma * np.random.normal(0, 1, shape)

            price_paths = np.cumprod(np.exp(drift + diffusion + jumps), axis=0)
            results.append(price_paths)

        return np.array(results)
