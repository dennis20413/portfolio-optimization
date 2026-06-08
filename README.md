# Portfolio Optimization — Mean-Variance & Risk Parity

Construct and compare multi-asset portfolios using four allocation methods, then
evaluate their risk/return trade-offs. Covers the core toolkit a quant analyst
uses for asset allocation and risk budgeting.

> ⚠️ Academic / personal research project. Not investment advice.

---

## 🧠 Methods

| Method | Objective |
|--------|-----------|
| **Max Sharpe** | Mean-variance tangency portfolio (Markowitz) — maximize return per unit of risk |
| **Min Variance** | Global minimum-variance portfolio |
| **Risk Parity** | Equalize each asset's contribution to total portfolio risk |
| **Equal Weight** | 1/N benchmark |

All portfolios are long-only and fully invested. Expected returns and covariance
are estimated from historical daily returns and annualized (252 days).

## 📊 Example output (synthetic 5-asset panel)

```
             Exp Return Volatility  Sharpe
Equal Weight      25.3%      16.1%    1.57
Max Sharpe        49.3%      16.2%    3.05
Min Variance      34.1%      14.1%    2.41
Risk Parity       26.3%      15.5%    1.69
```

## 💡 An honest caveat (and why it matters)

In the example, **Max Sharpe concentrates 100% in a single asset**. This is the
well-known fragility of mean-variance optimization: it is extremely sensitive to
estimation error in expected returns, and happily makes extreme bets on whatever
asset *looked* best in-sample. **Risk parity** and **min variance** depend only
on the (more stable) covariance matrix and produce far more diversified, robust
allocations — which is exactly why practitioners often prefer them. Recognizing
this trade-off is the point of the project.

## 🛡️ What's implemented carefully

- **Constrained optimization** via SLSQP with explicit long-only and budget
  constraints.
- **Risk parity** solved by minimizing the dispersion of normalized risk
  contributions, warm-started from inverse-volatility weights.
- **Efficient frontier** tracer (`frontier.py`) for the full risk/return curve.
- **Unit tests** assert weights sum to one, long-only holds, min-variance has the
  lowest volatility, and risk contributions are equalized.

## ⚙️ Install & run

```bash
pip install -r requirements.txt

# Synthetic 5-asset panel (no network)
python examples/optimize_portfolio.py

# Real assets, e.g. a multi-asset ETF set
python examples/optimize_portfolio.py --tickers SPY TLT GLD QQQ IWM \
    --start 2018-01-01 --end 2024-12-31
```

```python
from frontier import estimate_inputs
from optimizers import max_sharpe, risk_parity

mu, cov = estimate_inputs(prices)        # annualized
tangency = max_sharpe(mu, cov)
rp = risk_parity(mu, cov)
print(tangency.summary(names=prices.columns))
```

## ✅ Validation

```bash
python tests/test_optimizers.py
```

## 🗂️ Project layout

```
src/
  optimizers.py     # max-Sharpe, min-variance, risk-parity, equal-weight
  frontier.py       # input estimation + efficient frontier
  data_loader.py    # Yahoo! Finance + synthetic multi-asset panel
examples/
  optimize_portfolio.py   # side-by-side method comparison
tests/
  test_optimizers.py      # mathematical-property checks
```

## 🔭 Roadmap
- [ ] Shrinkage covariance (Ledoit-Wolf) to tame estimation error
- [ ] Black-Litterman to blend views with market equilibrium
- [ ] Out-of-sample rebalancing backtest of each method

---
**Author:** Dennis Chen (陳雲皓) · [LinkedIn](https://linkedin.com/in/dennischen2507) · [GitHub](https://github.com/dennis20413)
