import numpy as np
import pandas as pd

def calculate_log_returns(prices: pd.DataFrame) -> pd.DataFrame:
    """Calculate daily log returns from total return prices."""
    return np.log(prices / prices.shift(1))

def calculate_volatility(log_returns: pd.DataFrame, window: int = 250) -> pd.DataFrame:
    """
    Calculate rolling standard deviation of daily log returns.
    
    Args:
        log_returns: Daily log returns.
        window: Rolling window size (default 250 days).
        
    Returns:
        DataFrame of rolling volatilities.
    """
    return log_returns.rolling(window=window, min_periods=window//2).std()

def calculate_overlapping_returns(log_returns: pd.DataFrame, days: int = 3) -> pd.DataFrame:
    """
    Calculate n-day overlapping log returns.
    
    Args:
        log_returns: Daily log returns.
        days: Number of days to overlap.
        
    Returns:
        DataFrame of overlapping log returns.
    """
    return log_returns.rolling(window=days).sum()

def calculate_correlation(asset_returns: pd.DataFrame, index_returns: pd.Series, window: int = 1250) -> pd.DataFrame:
    """
    Calculate rolling correlation between assets and an index.
    
    Args:
        asset_returns: DataFrame of asset returns (typically overlapping).
        index_returns: Series of index returns (matching frequency).
        window: Rolling window size (e.g., 1250 days for 5 years).
        
    Returns:
        DataFrame of rolling correlations.
    """
    # Align data
    aligned_assets, aligned_index = asset_returns.align(index_returns, axis=0, join='inner')
    
    # Calculate rolling correlation
    return aligned_assets.rolling(window=window, min_periods=window//2).corr(aligned_index)

def calculate_beta(volatility: pd.DataFrame, index_volatility: pd.Series, correlation: pd.DataFrame) -> pd.DataFrame:
    """
    Calculate raw beta as: Correlation * (Asset Volatility / Index Volatility)
    """
    aligned_vol, aligned_idx_vol = volatility.align(index_volatility, axis=0, join='inner')
    # Divide asset vol by index vol explicitly matching index
    rel_vol = aligned_vol.divide(aligned_idx_vol, axis=0)
    
    aligned_corr, rel_vol = correlation.align(rel_vol, axis=0, join='inner')
    return aligned_corr * rel_vol

def shrink_beta(beta: pd.DataFrame, weight_beta: float = 0.6, weight_mean: float = 0.4, mean_target: float = 1.0) -> pd.DataFrame:
    """
    Apply Bayesian shrinkage to beta estimates.
    Standard shrinkage: 0.6 * beta + 0.4 * 1.0
    """
    return weight_beta * beta + weight_mean * mean_target

def get_beta(prices: pd.DataFrame, index_prices: pd.Series, 
             vol_window: int = 250, corr_window: int = 1250, 
             overlap_days: int = 3, lag_days: int = 20) -> pd.DataFrame:
    """
    End-to-end wrapper to calculate the finalized Beta, per the paper's methodology.
    Includes overlapping returns, scaling from 250-vol, shrinkage, and 20-day lag.
    """
    ret = calculate_log_returns(prices)
    idx_ret = np.log(index_prices / index_prices.shift(1))
    
    # Volatility
    vol = calculate_volatility(ret, window=vol_window)
    idx_vol = idx_ret.rolling(window=vol_window, min_periods=vol_window//2).std()
    
    # 3-day overlapping returns
    ret_3d = calculate_overlapping_returns(ret, overlap_days)
    idx_ret_3d = calculate_overlapping_returns(idx_ret, overlap_days)
    
    # Correlation based on 3-day returns over 5 years
    corr = calculate_correlation(ret_3d, idx_ret_3d, window=corr_window)
    
    # Raw Beta
    beta_raw = calculate_beta(vol, idx_vol, corr)
    
    # Shrunken Beta
    beta_shrunk = shrink_beta(beta_raw)
    
    # Lag by 20 days as per the paper to avoid short-term reversal effects
    return beta_shrunk.shift(lag_days)

def get_volatility_signal(prices: pd.DataFrame, vol_window: int = 250, lag_days: int = 20) -> pd.DataFrame:
    """
    Returns the basic volatility measure used for ranking, matching the paper's 20-day lag.
    """
    ret = calculate_log_returns(prices)
    vol = calculate_volatility(ret, window=vol_window)
    return vol.shift(lag_days)
