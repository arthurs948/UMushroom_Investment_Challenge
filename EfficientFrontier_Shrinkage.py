import numpy as np
from scipy import optimize as sco

class EfficientF:
    def __init__(self):
        pass



    def ef_strat(self, returns, custom_cov, metrics):
        cov_matrix = custom_cov * 252

        risk_free_rate = 0.01
        returns_mean = returns.mean() * 252

        # Shrinkage tool
        shrinkage_intensity_returns = 0.90 # 30% blend toward global mean
        adjusted_mean_returns = (1 - shrinkage_intensity_returns) * returns_mean + shrinkage_intensity_returns * risk_free_rate
        # print(returns_mean)
        # print(adjusted_mean_returns)
        cov_matrix = custom_cov * 252

        # Define portfolio performance functions
        def portfolio_performance(weights, adjusted_mean_returns, cov_matrix):
            p_returns = np.sum(adjusted_mean_returns * weights)
            p_stddev = np.sqrt(np.dot(weights.T, np.dot(cov_matrix, weights)))
            return p_returns, p_stddev


        def negative_sharpe_ratio(weights, adjusted_mean_returns, cov_matrix, risk_free_rate=0.03):
            p_ret, p_std = portfolio_performance(weights, adjusted_mean_returns, cov_matrix)
            # Negative Sharpe ratio because we want to minimize the negative (maximize the positive)
            return -(p_ret - risk_free_rate) / p_std


        # Update asset count dynamically
        num_assets = len(adjusted_mean_returns)
        args = (adjusted_mean_returns, cov_matrix)

        # Set constraints and initial guess
        constraints = {'type': 'eq', 'fun': lambda x: np.sum(x) - 1}

        max_weight = 0.10 # for each asset

        bounds = tuple((0, max_weight) for _ in range(num_assets))
        init_guess = num_assets * [1.0 / num_assets]

        # Run the optimization
        optimized_results = sco.minimize(
            negative_sharpe_ratio,
            init_guess,
            args=args,
            method='SLSQP',
            bounds=bounds,
            constraints=constraints,
        )

        # Output the optimal portfolio
        metrics['opt_weights'] = optimized_results.x
        metrics['opt_return'], metrics['opt_stddev'] = portfolio_performance(metrics['opt_weights'], adjusted_mean_returns, cov_matrix)
        metrics['opt_sharpe'] = (metrics['opt_return'] - 0.03) / metrics['opt_stddev']
        return metrics
