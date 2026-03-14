import numpy as np
import pandas as pd

def rank_signal(metric: pd.Series, ascending: bool = True) -> pd.Series:
    """
    Cross-sectionally rank a metric and rescale between -1 and 1.
    If ascending = True, smaller values get a positive signal (e.g. for low volatility).
    If ascending = False, larger values get a positive signal.
    """
    # Drop NAs for ranking
    valid = metric.dropna()
    if valid.empty:
        return pd.Series(index=metric.index, dtype=float)
        
    n = len(valid)
    if n == 1:
        # Cannot rescale 1 item to [-1, 1] symmetrically meaningful unless it's 0.
        res = pd.Series(0.0, index=valid.index)
        return res.reindex(metric.index)
        
    # Rank 1 to N
    ranks = valid.rank(ascending=ascending, method='first')
    
    # Rescale to [-1, 1], where rank 1 goes to +1, rank N goes to -1
    # Actually, if ascending=True and we want lowest vol to be Long (+1),
    # we should map Rank 1 to +1 and Rank N to -1.
    # Formula: 1 - 2 * (Rank - 1) / (N - 1)
    
    scaled = 1 - 2 * (ranks - 1) / (n - 1)
    return scaled.reindex(metric.index)

def calculate_signal(metrics_df: pd.DataFrame, ascending: bool = True) -> pd.DataFrame:
    """
    Apply rank_signal cross-sectionally to a DataFrame of metrics.
    """
    return metrics_df.apply(lambda row: rank_signal(row, ascending=ascending), axis=1)

def build_market_neutral_portfolio(signal_row: pd.Series, beta_row: pd.Series) -> pd.Series:
    """
    Given cross-sectional signals [-1, 1] and asset betas,
    return portfolio weights that are market neutral.
    
    Per the paper:
    1. Long leg: weights = s_i for s_i > 0
    2. Short leg: weights = s_i for s_i < 0
    3. Both legs must have the same market exposure. The short legs exposure is sum(s_i * beta_i) for s_i < 0.
       To match this exposure, the long leg is releveraged by an adjustment factor K = -beta_H / beta_L.
       
    Returns the balanced weights.
    """
    s = signal_row.dropna()
    b = beta_row.reindex(s.index).dropna()
    
    # Intersect valid data
    common_idx = s.index.intersection(b.index)
    s = s.loc[common_idx]
    b = b.loc[common_idx]
    
    if s.empty:
        return pd.Series(index=signal_row.index, dtype=float)
        
    weights = s.copy()
    
    long_mask = weights > 0
    short_mask = weights < 0
    
    # Beta exposures
    beta_L = (weights[long_mask] * b[long_mask]).sum()
    beta_H = (weights[short_mask] * b[short_mask]).sum() # Note: weights are negative, so beta_H is negative
    
    if beta_L != 0 and beta_H != 0:
        # Releverage the long leg to neutralize beta
        leverage_factor = -beta_H / beta_L
        weights[long_mask] = weights[long_mask] * leverage_factor
        
    return weights.reindex(signal_row.index)

def construct_weights(signals: pd.DataFrame, betas: pd.DataFrame) -> pd.DataFrame:
    """
    Constructs Beta-neutral cross-sectional weights over time.
    """
    # Align shapes
    signals, betas = signals.align(betas, join='inner')
    
    weights = []
    # Process cross-section day by day
    for date in signals.index:
        w = build_market_neutral_portfolio(signals.loc[date], betas.loc[date])
        weights.append(w)
        
    df = pd.DataFrame(weights, index=signals.index)
    return df
