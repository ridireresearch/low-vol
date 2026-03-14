# Deconstructing the Low-Vol Anomaly: An Open-Source Implementation

This repository provides a robust, production-ready implementation of the equity market strategy described in the influential paper **Deconstructing the Low-Vol Anomaly** (Beveratos et al., 2017).

The low-volatility anomaly—the counter-intuitive empirical observation that low-volatility stocks tend to have higher risk-adjusted returns than high-volatility stocks—challenges traditional CAPM theories. This package implements the exact cross-sectional ranking system, beta derivations, and market-neutral portfolio construction methods laid out in the paper so they can be readily integrated globally across different asset universes.

## Key Features

1. **250-Day Rolling Volatility**: A reliable, lagged inverse-volatility signal.
2. **Robust Beta Estimation**: Calculates Beta using 3-day overlapping returns over a 5-year rolling window to effectively capture low-liquidity and non-synchronous asset pricing correlations, per Frazzini & Pedersen (2014).
3. **Bayesian Shrinkage**: Shrinks extreme beta values toward the market mean of 1 (`0.6 * beta + 0.4`), reducing sample noise.
4. **Market Neutrality Balancing**: A portfolio construction methodology that dynamically releverages the long-leg of low-volatility stocks against the short-leg, producing a strictly zero-beta portfolio.
5. **Lagging Mechanisms**: Enforces a strict 20-day lag on cross-sectional signals to prevent capturing transient short-term mean reversion anomalies.

## Installation

You can install the dependencies via `pip`:

```bash
pip install -r requirements.txt
```

Minimal requirements are Python 3.8+, `pandas`, and `numpy`.

## Usage & API

The library provides an intuitive `LowVolStrategy` wrapper that constructs the Frazzini-Pedersen based market-neutral weights by processing raw total return prices.

```python
import pandas as pd
import numpy as np
from lowvol.strategy import LowVolStrategy

# 1. Prepare Data
# `prices`: A pandas DataFrame of daily stock prices (Total Return)
# `index_prices`: A pandas Series of the benchmark/index daily prices
dates = pd.date_range("2015-01-01", periods=2000, freq="B")
prices = pd.DataFrame(np.random.normal(1.0, 0.02, size=(2000, 500)).cumprod(axis=0), index=dates)
index_prices = pd.Series(np.random.normal(1.0, 0.015, size=2000).cumprod(), index=dates)

# 2. Initialize the Strategy
# Default parameters exactly match the 2017 paper's methodology.
strategy = LowVolStrategy(
    vol_window=250,      # 250-day stdev of log total returns
    corr_window=1250,    # 5-year rolling correlations
    overlap_days=3,      # 3-day overlapping returns for correlation
    lag_days=20          # 20-day signal lag
)

# 3. Generate Weights
# Returns a DataFrame of cross-sectional asset weights tailored to ensure 
# zero net-beta exposure.
target_weights = strategy.generate_weights(prices, index_prices)

print(target_weights.tail())
```

### Diving deeper into the components

If you need partial components of the pipeline (e.g. only estimating the Shrunken Betas or scaling cross-sectional signals), you can import the modularized functions:

```python
from lowvol.metrics import get_beta, get_volatility_signal
from lowvol.portfolio import calculate_signal

# Calculate purely the 5-year overlapping-return Beta
betas = get_beta(prices, index_prices, vol_window=250, corr_window=1250)

# Retrieve rank-normalized signals scaled between [-1, 1]
raw_vols = get_volatility_signal(prices)
signals = calculate_signal(raw_vols, ascending=True)
```

## Methodology Notes

* **Dividend Bias**: The original paper emphasizes that a large portion of the true low-volatility anomaly yield comes from dividend exposure. As such, users should feed *Total Return Prices* (inclusive of dividends) into `calculate_log_returns` to ensure the strategy accurately exploits the anomaly.
* **Risk Premia Evaluation**: The constructed signal natively balances to beta=0. In live deployment, ensure you budget for financing costs, as releveraging the long leg intrinsically produces a net-long bias in invested capital (not in Beta) which requires funding.

## Paper Reference

* Beveratos, A., Bouchaud, J. P., Ciliberti, S., Laloux, L., Lempérière, Y., Potters, M., & Simon, G. (2017). *Deconstructing the Low-Vol Anomaly*. The Journal of Portfolio Management.
