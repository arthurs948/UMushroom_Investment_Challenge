import numpy as np
from scipy import optimize as sco
import pandas as pd

class MonteC:
    def __init__(self):
        pass
    
    def mon(self, custom_cov, log_returns, mid_prices):
        num_portfolios = 25000
        cov_matrix = custom_cov * 252
        risk_free_rate = 0.04
        # returns_mean = returns.mean() * 252
        mean_daily_returns = log_returns.mean()
        cov_matrix = log_returns.cov()


        num_assets = 13
        np.random.seed(42)

        # Generate random weights and normalize so each row sums to 1
        weights = np.random.random((num_portfolios, num_assets))
        weights /= np.sum(weights, axis=1)[:, np.newaxis]

        # Calculate annualised return, volatility, and Sharpe ratio (252 trading days)
        port_returns = np.sum(weights * mean_daily_returns.values * 252, axis=1)
        port_volatility = np.sqrt(
            np.einsum("ij,jk,ik->i", weights, cov_matrix.values * 252, weights)
        )
        sharpe_ratios = (port_returns - risk_free_rate) / port_volatility

        max_sharpe_idx = np.argmax(sharpe_ratios)
        min_vol_idx = np.argmin(port_volatility)
    
        optimal_weights = pd.Series(weights[max_sharpe_idx], index=mid_prices.columns)
        min_vol_weights = pd.Series(weights[min_vol_idx], index=mid_prices.columns)
        
        metrics = {
            "p_returns_msi": float(port_returns[max_sharpe_idx]),
            "p_vol_msi": float(port_volatility[max_sharpe_idx]),
            "sratio_msi": float(sharpe_ratios[max_sharpe_idx]),
            "optimal_w": optimal_weights
        }
        optimal_weights_df = optimal_weights.to_frame(name="Weight")
        # metrics['p_returns_msi'] = port_returns[max_sharpe_idx]
        # metrics['p_vol_msi'] = port_volatility[max_sharpe_idx]
        # metrics['sratio_msi'] = sharpe_ratios[max_sharpe_idx]
        # metrics['optimal_w'] = optimal_weights

        return metrics, optimal_weights_df