"""Compatibility imports for the evaluation package."""
from .evaluation import Paths, ValidationResult, performance_summary, valid_strategy, validate_strategy
from .evaluation.bootstrap import bootstrap_sharpe, block_bootstrap_sharpe
from .evaluation.costs import calculate_fees
from .evaluation.plots import equity_curve, returns_distribution, visualize_weights
