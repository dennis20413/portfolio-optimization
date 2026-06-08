"""
optimizers.py
=============
Portfolio construction methods on a set of assets, given their expected returns
and covariance matrix.

Implemented:
  * max_sharpe         - mean-variance tangency portfolio (Markowitz)
  * min_variance       - global minimum-variance portfolio
  * risk_parity        - equal risk contribution from each asset
  * equal_weight       - 1/N benchmark

All weights are long-only and sum to 1 (configurable for max_sharpe / min_var).
Returns and covariance are expected in ANNUALIZED terms.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

try:
    from scipy.optimize import minimize
    _HAVE_SCIPY = True
except ImportError:  # pragma: no cover
    _HAVE_SCIPY = False


@dataclass
class Portfolio:
    weights: np.ndarray
    expected_return: float
    volatility: float
    sharpe: float

    def summary(self, names=None) -> str:
        names = names or [f"A{i}" for i in range(len(self.weights))]
        lines = [f"  {n:<8} {w:6.1%}" for n, w in zip(names, self.weights)]
        return (
            "weights:\n" + "\n".join(lines) +
            f"\nexp. return : {self.expected_return:6.2%}"
            f"\nvolatility  : {self.volatility:6.2%}"
            f"\nSharpe      : {self.sharpe:6.2f}"
        )


def _portfolio_stats(w, mu, cov, rf=0.0):
    ret = float(w @ mu)
    vol = float(np.sqrt(w @ cov @ w))
    sharpe = (ret - rf) / vol if vol > 0 else 0.0
    return ret, vol, sharpe


def _make_portfolio(w, mu, cov, rf=0.0) -> Portfolio:
    ret, vol, sharpe = _portfolio_stats(w, mu, cov, rf)
    return Portfolio(weights=w, expected_return=ret, volatility=vol, sharpe=sharpe)


def equal_weight(mu, cov, rf: float = 0.0) -> Portfolio:
    n = len(mu)
    return _make_portfolio(np.repeat(1.0 / n, n), mu, cov, rf)


def max_sharpe(mu, cov, rf: float = 0.0) -> Portfolio:
    """Mean-variance tangency portfolio (long-only, fully invested)."""
    n = len(mu)
    if not _HAVE_SCIPY:  # pragma: no cover
        return equal_weight(mu, cov, rf)

    def neg_sharpe(w):
        _, _, s = _portfolio_stats(w, mu, cov, rf)
        return -s

    constraints = ({"type": "eq", "fun": lambda w: np.sum(w) - 1.0},)
    bounds = tuple((0.0, 1.0) for _ in range(n))
    res = minimize(neg_sharpe, np.repeat(1.0 / n, n),
                   method="SLSQP", bounds=bounds, constraints=constraints)
    return _make_portfolio(res.x, mu, cov, rf)


def min_variance(mu, cov, rf: float = 0.0) -> Portfolio:
    """Global minimum-variance portfolio (long-only, fully invested)."""
    n = len(mu)
    if not _HAVE_SCIPY:  # pragma: no cover
        return equal_weight(mu, cov, rf)

    def variance(w):
        return float(w @ cov @ w)

    constraints = ({"type": "eq", "fun": lambda w: np.sum(w) - 1.0},)
    bounds = tuple((0.0, 1.0) for _ in range(n))
    res = minimize(variance, np.repeat(1.0 / n, n),
                   method="SLSQP", bounds=bounds, constraints=constraints)
    return _make_portfolio(res.x, mu, cov, rf)


def risk_parity(mu, cov, rf: float = 0.0) -> Portfolio:
    """
    Risk-parity portfolio: each asset contributes equally to total portfolio
    risk. Solved by minimizing the dispersion of risk contributions.
    """
    n = len(mu)
    if not _HAVE_SCIPY:  # pragma: no cover
        # Fallback: inverse-volatility weights (a common RP approximation).
        inv_vol = 1.0 / np.sqrt(np.diag(cov))
        w = inv_vol / inv_vol.sum()
        return _make_portfolio(w, mu, cov, rf)

    def risk_contrib_dispersion(w):
        port_var = w @ cov @ w
        marginal = cov @ w
        contrib = w * marginal                      # risk contribution per asset
        rc = contrib / port_var                     # normalized to sum to 1
        return float(np.sum((rc - 1.0 / n) ** 2))   # dispersion from equal share

    # Start from inverse-volatility weights (a strong risk-parity warm start).
    inv_vol = 1.0 / np.sqrt(np.diag(cov))
    w0 = inv_vol / inv_vol.sum()

    constraints = ({"type": "eq", "fun": lambda w: np.sum(w) - 1.0},)
    bounds = tuple((1e-4, 1.0) for _ in range(n))
    res = minimize(risk_contrib_dispersion, w0,
                   method="SLSQP", bounds=bounds, constraints=constraints,
                   options={"maxiter": 1000, "ftol": 1e-12})
    return _make_portfolio(res.x, mu, cov, rf)


METHODS = {
    "Equal Weight": equal_weight,
    "Max Sharpe": max_sharpe,
    "Min Variance": min_variance,
    "Risk Parity": risk_parity,
}
