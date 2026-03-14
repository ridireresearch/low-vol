import pandas as pd
from typing import Tuple

from .metrics import get_volatility_signal, get_beta
from .portfolio import calculate_signal, construct_weights

class LowVolStrategy:
    """
    Main entrypoint for constructing the Low-Volatility stock market anomaly
    as described in "Deconstructing the Low-Vol Anomaly".
    
    This class handles end-to-end processing from daily total return prices 
    to computing market-neutral target portfolio weights.
    """
    
    def __init__(self, vol_window: int = 250, corr_window: int = 1250, 
                 overlap_days: int = 3, lag_days: int = 20):
        """
        Initialize the strategy parameters.
        
        Args:
            vol_window: Window size for volatility calculation (default 250 days)
            corr_window: Window size for correlation calculation (default 1250 days)
            overlap_days: Days for overlapping returns (default 3 days)
            lag_days: Lag applied to signals to avoid reversal effects (default 20 days)
        """
        self.vol_window = vol_window
        self.corr_window = corr_window
        self.overlap_days = overlap_days
        self.lag_days = lag_days
        
    def generate_signals_and_betas(self, prices: pd.DataFrame, index_prices: pd.Series) -> Tuple[pd.DataFrame, pd.DataFrame]:
        """
        Calculates raw volatility, cross-sectional ranking signals, and Betas.
        
        Args:
            prices: DataFrame of daily stock prices (Total Return).
            index_prices: Series of daily index prices.
            
        Returns:
            Tuple of DataFrames: (Target Signal Weights [-1, 1], Beta exposure)
        """
        # Calculate lagged raw vol
        vol = get_volatility_signal(prices, self.vol_window, self.lag_days)
        
        # Calculate cross-sectional signal (-1 to 1) targeting LOW VOLATILITY = Positive Signal
        # ascending=True indicates that lower vol goes to +1
        signals = calculate_signal(vol, ascending=True)
        
        # Calculate lagged shrunken beta
        betas = get_beta(
            prices=prices, 
            index_prices=index_prices, 
            vol_window=self.vol_window,
            corr_window=self.corr_window,
            overlap_days=self.overlap_days,
            lag_days=self.lag_days
        )
        
        return signals, betas
        
    def generate_weights(self, prices: pd.DataFrame, index_prices: pd.Series) -> pd.DataFrame:
        """
        End-to-end calculation from prices to market-neutral portfolio weights.
        
        Args:
            prices: DataFrame of daily stock prices (Total Return).
            index_prices: Series of daily index prices.
            
        Returns:
            DataFrame of portfolio unit weights (sum of long leg and short leg depend on Beta adjustments).
        """
        signals, betas = self.generate_signals_and_betas(prices, index_prices)
        weights = construct_weights(signals, betas)
        return weights
