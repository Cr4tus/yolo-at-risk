import numpy as np
import logging
from simulator.engine.base import BaseSimulator


logger = logging.getLogger(__name__)


class HistoricalBootstrapSimulator(BaseSimulator):
    def run(self, n_simulations: int, days: int):
        """
        Resamples whole historical return days with replacement.
        """

        logger.info(f"Starting historical bootstrap on {len(self.tickers)} assets.")

        returns = self.data[self.tickers].pct_change().dropna().values
        results = []


        for _ in range(n_simulations):
            indices = np.random.choice(len(returns), size=days, replace=True)
            sampled_returns = returns[indices]
            
            # price_path = (1 + r1) * (1 + r2) ...
            price_paths = np.cumprod(1 + sampled_returns, axis=0)
            results.append(price_paths)


        return np.array(results)