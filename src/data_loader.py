"""
data_loader.py
==============
Load a multi-asset price panel from Yahoo! Finance, or generate a deterministic
synthetic panel with realistic correlation structure for offline use.
"""

from __future__ import annotations

import numpy as np
import pandas as pd


def load_prices(tickers: list[str], start: str, end: str) -> pd.DataFrame:
    """Download adjusted close prices for several tickers. Requires yfinance."""
    try:
        import yfinance as yf
    except ImportError as exc:  # pragma: no cover
        raise ImportError("pip install yfinance to download live data") from exc

    raw = yf.download(tickers, start=start, end=end, progress=False)
    close = raw["Close"].dropna()
    return close[tickers]


def synthetic_panel(n: int = 750, n_assets: int = 5, seed: int = 21) -> pd.DataFrame:
    """
    Synthetic price panel for several assets with distinct risk/return profiles
    and a shared market factor (so the covariance matrix is non-trivial).
    """
    rng = np.random.default_rng(seed)
    dates = pd.bdate_range("2023-01-02", periods=n)

    market = rng.normal(0.0004, 0.010, n)        # common factor
    names = [f"ASSET_{i+1}" for i in range(n_assets)]

    # Per-asset beta to the market, idiosyncratic drift and vol.
    betas = np.linspace(0.6, 1.4, n_assets)
    drifts = rng.uniform(-0.0001, 0.0006, n_assets)
    idio_vol = rng.uniform(0.006, 0.014, n_assets)

    cols = {}
    for i, name in enumerate(names):
        idio = rng.normal(0, idio_vol[i], n)
        daily_ret = drifts[i] + betas[i] * market + idio
        cols[name] = 100.0 * np.exp(np.cumsum(daily_ret))

    return pd.DataFrame(cols, index=dates)
