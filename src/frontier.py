"""
frontier.py
===========
Estimate annualized expected returns and covariance from price data, and trace
the mean-variance efficient frontier.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

TRADING_DAYS = 252


def estimate_inputs(prices: pd.DataFrame) -> tuple[np.ndarray, np.ndarray]:
    """
    From a DataFrame of asset prices (columns = assets), estimate annualized
    expected returns (mean) and covariance matrix of daily returns.
    """
    daily = prices.pct_change().dropna()
    mu = daily.mean().to_numpy() * TRADING_DAYS
    cov = daily.cov().to_numpy() * TRADING_DAYS
    return mu, cov


def efficient_frontier(mu, cov, n_points: int = 40):
    """
    Trace the long-only efficient frontier by minimizing variance for a grid of
    target returns. Returns (vols, rets) arrays for plotting.
    """
    try:
        from scipy.optimize import minimize
    except ImportError:  # pragma: no cover
        return np.array([]), np.array([])

    n = len(mu)
    targets = np.linspace(mu.min(), mu.max(), n_points)
    vols, rets = [], []

    for target in targets:
        constraints = (
            {"type": "eq", "fun": lambda w: np.sum(w) - 1.0},
            {"type": "eq", "fun": lambda w, t=target: w @ mu - t},
        )
        bounds = tuple((0.0, 1.0) for _ in range(n))
        res = minimize(lambda w: w @ cov @ w, np.repeat(1.0 / n, n),
                       method="SLSQP", bounds=bounds, constraints=constraints)
        if res.success:
            vols.append(float(np.sqrt(res.x @ cov @ res.x)))
            rets.append(float(target))

    return np.array(vols), np.array(rets)
