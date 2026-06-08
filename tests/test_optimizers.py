"""
test_optimizers.py
==================
Validates the optimizers' core mathematical properties.

Run:  python tests/test_optimizers.py
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

import numpy as np

from data_loader import synthetic_panel
from frontier import estimate_inputs
from optimizers import max_sharpe, min_variance, risk_parity, equal_weight


def _inputs():
    return estimate_inputs(synthetic_panel(seed=21))


def test_weights_sum_to_one():
    mu, cov = _inputs()
    for fn in (max_sharpe, min_variance, risk_parity, equal_weight):
        w = fn(mu, cov).weights
        assert abs(w.sum() - 1.0) < 1e-4, fn.__name__


def test_long_only():
    mu, cov = _inputs()
    for fn in (max_sharpe, min_variance, risk_parity, equal_weight):
        w = fn(mu, cov).weights
        assert (w >= -1e-6).all(), fn.__name__


def test_min_variance_has_lowest_vol():
    """Min-variance portfolio should not have higher vol than equal weight."""
    mu, cov = _inputs()
    mv = min_variance(mu, cov).volatility
    ew = equal_weight(mu, cov).volatility
    assert mv <= ew + 1e-8


def test_max_sharpe_beats_equal_weight():
    """Tangency portfolio Sharpe >= equal-weight Sharpe (in-sample)."""
    mu, cov = _inputs()
    ms = max_sharpe(mu, cov).sharpe
    ew = equal_weight(mu, cov).sharpe
    assert ms >= ew - 1e-8


def test_risk_parity_equalizes_contributions():
    """Risk contributions should be approximately equal across assets."""
    mu, cov = _inputs()
    w = risk_parity(mu, cov).weights
    contrib = w * (cov @ w)
    # Coefficient of variation of risk contributions should be small.
    cv = contrib.std() / contrib.mean()
    assert cv < 0.15


if __name__ == "__main__":
    test_weights_sum_to_one()
    test_long_only()
    test_min_variance_has_lowest_vol()
    test_max_sharpe_beats_equal_weight()
    test_risk_parity_equalizes_contributions()
    print("All tests passed - optimizers satisfy their mathematical properties.")
