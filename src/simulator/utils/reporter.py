from __future__ import annotations

import datetime

from fpdf import FPDF
from pathlib import Path

from simulator.data.model.simulation_engine_result import SimulationEngineResult


class RiskReporter(FPDF):
    def __init__(self, cfg):
        super().__init__()
        self.cfg = cfg
        self.set_auto_page_break(auto=True, margin=15)


    def header(self):
        if self.page_no() > 1:
            self.set_font('helvetica', 'I', 8)
            self.cell(0, 10, f"Portfolio Risk Report - {', '.join(self.cfg.portfolio.stocks)}", 0, 0, 'R')
            self.ln(10)


    def footer(self):
        self.set_y(-15)
        self.set_font('helvetica', 'I', 8)
        self.cell(0, 10, f'Page {self.page_no()}', 0, 0, 'C')


    def add_title_page(self):
        self.add_page()
        self.set_font('helvetica', 'B', 24)
        self.set_y(60)
        self.cell(0, 20, "Quantitative Risk Analysis Report", 0, 1, 'C')
        self.set_font('helvetica', '', 16)
        self.cell(0, 10, f"Portfolio: {', '.join(self.cfg.portfolio.stocks)}", 0, 1, 'C')
        self.ln(20)
        self.set_font('helvetica', 'I', 12)
        self.cell(0, 10, f"Generated on: {datetime.date.today().strftime('%B %d, %Y')}", 0, 1, 'C')


    def add_introduction(self, start_date: str, end_date: str):
        self.add_page()
        self.set_font('helvetica', 'B', 16)
        self.cell(0, 10, "1. Executive Summary & Methodology", align='C')
        self.ln(20)
        self.set_font('helvetica', '', 11)
        intro_text = (
            "This report simulates the target portfolio with three models and replays it over historical periods. "
            "The models are correlated geometric Brownian motion (GBM), a bootstrap that resamples historical "
            "return days, and Merton jump diffusion (correlated GBM plus independent jumps per asset, with jump "
            "parameters taken from the configuration and not fitted to data)."
            f"\n\nHistorical data calibration period: {start_date} to {end_date}."
        )
        self.multi_cell(0, 7, intro_text)

        self.ln(5)
        self.set_font('helvetica', 'B', 12)
        self.cell(0, 10, "Primary Risk Metric: Value at Risk (VaR)", 0, 1, 'L')
        self.set_font('times', 'I', 12)
        self.cell(0, 7, "VaR_95 = 5th percentile of the simulated total return R", 0, 1)
        self.cell(0, 7, "CVaR_95 = E[ R | R <= VaR_95 ]")


    def add_correlation_heatmap_visual_and_simulations_comparison(self,
                                   correlation_heatmap_visual_filepath: str,
                                   engine_to_results_map: dict[str, SimulationEngineResult]):
        self.add_page()
        self.set_font('helvetica', 'B', 16)
        self.cell(0, 10, "2. Portfolio Analysis", 0, 1, 'C')
        
        # Correlation Heatmap
        self.set_font('helvetica', 'B', 12)
        self.cell(0, 10, "Asset Correlations", 0, 1, 'L')
        self.image(correlation_heatmap_visual_filepath, x=10, w=100)
        self.ln(5)
        
        # Comparison Table
        self.cell(0, 10, "Simulations Comparison", 0, 1, 'L')
        self.set_y(self.get_y() + 5)
        self.set_font('helvetica', 'B', 11)
        self.cell(40, 10, "Engine", 1)
        self.cell(37, 10, "Exp. Return", 1)
        self.cell(37, 10, "95% VaR", 1)
        self.cell(37, 10, "95% CVaR", 1)
        self.cell(39, 10, "Max Drawdown", 1)
        self.ln()
        
        self.set_font('helvetica', '', 11)
        for engine, data in engine_to_results_map.items():
            self.cell(40, 10, engine.replace('_', ' ').title(), 1)
            self.cell(37, 10, f"{data.metrics.expected_return:.2%}", 1)
            self.cell(37, 10, f"{data.metrics.var_95:.2%}", 1)
            self.cell(37, 10, f"{data.metrics.cvar_95:.2%}", 1)
            self.cell(39, 10, f"{data.metrics.max_drawdown:.2%}", 1)
            self.ln()


    def add_pages_for_engines_results(self, engine_to_results_map: dict[str, SimulationEngineResult]):
        for engine, data in engine_to_results_map.items():
            self.add_page()
            self.set_font('helvetica', 'B', 14)
            self.cell(0, 10, f"{engine.replace('_', ' ').title()} Simulation", 0, 1, align='C')
            self.image(str(data.simulation_visual_filepath), x=10, w=180)
            self.ln(5)
            self.image(str(data.return_distribution_visual_filepath), x=10, w=180)


    def add_portfolio_vs_benchmarks_and_stress_tests_visuals(self,
                                                            portfolio_vs_benchmarks_visual_filepath: str,
                                                            stress_test_visual_filepath: Path | None):
        self.add_page()
        self.set_font('helvetica', 'B', 16)
        self.cell(0, 10, "3. Historical Benchmarking & Stress Testing", 0, 1, 'C')
        
        self.set_font('helvetica', 'B', 12)
        self.cell(0, 10, "Performance vs. Benchmarks", 0, 1, 'L')
        self.image(portfolio_vs_benchmarks_visual_filepath, x=10, w=180)
        
        # No chart when every stress scenario failed
        if stress_test_visual_filepath is None:
            return

        self.ln(10)
        self.cell(0, 10, "Crisis Scenarios:", 0, 1, 'L')
        self.image(str(stress_test_visual_filepath), x=10, w=180)
