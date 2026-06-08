"""
optimize_portfolio.py
=====================
Estimate inputs from prices, build portfolios with each method, and compare
their risk/return/Sharpe side by side.

Usage:
    python optimize_portfolio.py                               # synthetic panel
    python optimize_portfolio.py --tickers SPY TLT GLD QQQ IWM \
        --start 2018-01-01 --end 2024-12-31
"""

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

import pandas as pd

from data_loader import load_prices, synthetic_panel
from frontier import estimate_inputs
from optimizers import METHODS


def main() -> None:
    p = argparse.ArgumentParser(description="Compare portfolio optimization methods.")
    p.add_argument("--tickers", nargs="+", help="Asset tickers (requires yfinance).")
    p.add_argument("--start", default="2018-01-01")
    p.add_argument("--end", default="2024-12-31")
    p.add_argument("--rf", type=float, default=0.0, help="Annual risk-free rate.")
    args = p.parse_args()

    if args.tickers:
        prices = load_prices(args.tickers, args.start, args.end)
        names = list(prices.columns)
    else:
        prices = synthetic_panel()
        names = list(prices.columns)

    mu, cov = estimate_inputs(prices)

    rows = []
    weight_table = {}
    for method_name, fn in METHODS.items():
        port = fn(mu, cov, rf=args.rf)
        rows.append({
            "Method": method_name,
            "Exp Return": port.expected_return,
            "Volatility": port.volatility,
            "Sharpe": port.sharpe,
        })
        weight_table[method_name] = port.weights

    summary = pd.DataFrame(rows).set_index("Method")
    fmt = summary.copy()
    fmt["Exp Return"] = (fmt["Exp Return"] * 100).map(lambda v: f"{v:6.1f}%")
    fmt["Volatility"] = (fmt["Volatility"] * 100).map(lambda v: f"{v:6.1f}%")
    fmt["Sharpe"] = fmt["Sharpe"].map(lambda v: f"{v:6.2f}")

    print(f"\nPortfolio optimization — {len(names)} assets, {len(prices)} days\n")
    print(fmt.to_string())

    print("\nWeights by method (%):")
    w_df = pd.DataFrame(weight_table, index=names).T
    print((w_df * 100).round(1).to_string())

    print("\nNote: inputs estimated from historical data; illustrative only.")


if __name__ == "__main__":
    main()
