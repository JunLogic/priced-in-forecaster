"""Evaluation: metrics, price-path information test (E1), outcome backtests (E2/E3),
and synthetic universes for validating the harness itself (E5)."""

from .backtest import nearest_market_predictor, outcome_backtest, own_price_predictor
from .metrics import BootstrapResult, brier, ece, interval_coverage, log_score, paired_bootstrap, reliability
from .pricepath import PricePathResult, align_series, compare_selectors, pricepath_score
from .synthetic import SyntheticUniverse, make_universe, selectors_for

__all__ = [
    "BootstrapResult", "PricePathResult", "SyntheticUniverse",
    "align_series", "brier", "compare_selectors", "ece", "interval_coverage", "log_score",
    "make_universe", "nearest_market_predictor", "outcome_backtest", "own_price_predictor",
    "paired_bootstrap", "pricepath_score", "reliability", "selectors_for",
]
