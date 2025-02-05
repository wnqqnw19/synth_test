import numpy as np
import requests
from properscoring import crps_ensemble
from scipy import stats

def get_asset_price(asset="BTC"):
    """
    Retrieves the current price of the specified asset.
    Currently, supports BTC via Pyth Network.

    Returns:
        float: Current asset price.
    """
    if asset == "BTC":
        btc_price_id = (
            "e62df6c8b4a85fe1a67db44dc12de5db330f7ac66b72dc658afedf0f4a415b43"
        )
        endpoint = f"https://hermes.pyth.network/api/latest_price_feeds?ids[]={btc_price_id}"  # TODO: this endpoint is deprecated
        try:
            response = requests.get(endpoint)
            response.raise_for_status()
            data = response.json()
            if not data or len(data) == 0:
                raise ValueError("No price data received")
            price_feed = data[0]
            price = float(price_feed["price"]["price"]) / (10**8)
            return price
        except Exception as e:
            print(f"Error fetching {asset} price: {str(e)}")
            return None
    else:
        # For other assets, implement accordingly
        print(f"Asset '{asset}' not supported.")
        return None

def calculate_moving_averages(price_path, short_window=12, long_window=36):
    """
    Calculate short and long-term moving averages.
    Args:
        price_path: Array of prices
        short_window: Window for short-term MA (default: 1 hour = 12 * 5min)
        long_window: Window for long-term MA (default: 3 hours = 36 * 5min)
    Returns:
        tuple: (short_ma, long_ma)
    """
    short_ma = np.convolve(price_path, np.ones(short_window)/short_window, mode='valid')
    long_ma = np.convolve(price_path, np.ones(long_window)/long_window, mode='valid')
    return short_ma, long_ma

def calculate_confidence_intervals(price_paths, confidence=0.95):
    """
    Calculate confidence intervals for price paths.
    Args:
        price_paths: Array of price paths
        confidence: Confidence level (default: 0.95 for 95% CI)
    Returns:
        tuple: (mean_path, lower_bound, upper_bound)
    """
    mean_path = np.mean(price_paths, axis=0)
    std_path = np.std(price_paths, axis=0)
    z_score = stats.norm.ppf((1 + confidence) / 2)
    margin = z_score * std_path
    return mean_path, mean_path - margin, mean_path + margin

def calculate_price_statistics(price_paths):
    """
    Calculate various statistics for price paths.
    Args:
        price_paths: Array of price paths
    Returns:
        dict: Dictionary containing various statistics
    """
    final_prices = price_paths[:, -1]
    return {
        'mean': np.mean(final_prices),
        'std': np.std(final_prices),
        'min': np.min(final_prices),
        'max': np.max(final_prices),
        'percentile_25': np.percentile(final_prices, 25),
        'median': np.median(final_prices),
        'percentile_75': np.percentile(final_prices, 75),
        'skewness': stats.skew(final_prices),
        'kurtosis': stats.kurtosis(final_prices)
    }

def simulate_single_price_path(current_price, time_increment, time_length, sigma):
    """
    Simulate a single crypto asset price path using Geometric Brownian Motion (GBM).
    Args:
        current_price (float): Initial price of the asset.
        time_increment (int): Time step size in seconds.
        time_length (int): Total simulation duration in seconds.
        sigma (float): Volatility parameter.
    Returns:
        float: Predicted price after time_length seconds.
    """
    one_hour = 3600
    dt = time_increment / one_hour
    num_steps = int(time_length / time_increment)
    std_dev = sigma * np.sqrt(dt)
    price_change_pcts = np.random.normal(0, std_dev, size=num_steps)
    cumulative_returns = np.cumprod(1 + price_change_pcts)
    cumulative_returns = np.insert(cumulative_returns, 0, 1.0)
    price_path = current_price * cumulative_returns
    return price_path

def simulate_crypto_price_paths(
    current_price, time_increment, time_length, num_simulations, sigma
):
    """
    Simulate multiple crypto asset price paths with statistical analysis.
    Returns:
        tuple: (price_paths, statistics, confidence_intervals, moving_averages)
    """
    price_paths = []
    for _ in range(num_simulations):
        price_path = simulate_single_price_path(
            current_price, time_increment, time_length, sigma
        )
        price_paths.append(price_path)
    
    price_paths = np.array(price_paths)
    
    # Calculate statistics and analysis
    stats_dict = calculate_price_statistics(price_paths)
    mean_path, lower_ci, upper_ci = calculate_confidence_intervals(price_paths)
    
    # Calculate moving averages for the mean path
    short_ma, long_ma = calculate_moving_averages(mean_path)
    
    return {
        'price_paths': price_paths,
        'statistics': stats_dict,
        'confidence_intervals': {
            'mean': mean_path,
            'lower': lower_ci,
            'upper': upper_ci
        },
        'moving_averages': {
            'short_term': short_ma,
            'long_term': long_ma
        }
    }

def evaluate_simulation(price_paths, actual_prices=None, confidence_level=0.95):
    """
    Evaluate the quality of price path simulations using various metrics.
    
    Args:
        price_paths (np.ndarray): Simulated price paths (n_simulations x n_timesteps)
        actual_prices (np.ndarray, optional): Actual price trajectory for comparison
        confidence_level (float): Confidence level for interval evaluation (default: 0.95)
    
    Returns:
        dict: Dictionary containing various evaluation metrics
    """
    n_sims, n_steps = price_paths.shape
    
    # 1. Statistical Properties
    final_prices = price_paths[:, -1]
    mean_path = np.mean(price_paths, axis=0)
    std_path = np.std(price_paths, axis=0)
    
    # Calculate confidence intervals
    z_score = stats.norm.ppf((1 + confidence_level) / 2)
    upper_bound = mean_path + z_score * std_path
    lower_bound = mean_path - z_score * std_path
    
    # 2. Distribution Analysis
    final_price_stats = {
        'mean': np.mean(final_prices),
        'median': np.median(final_prices),
        'std': np.std(final_prices),
        'skewness': stats.skew(final_prices),
        'kurtosis': stats.kurtosis(final_prices),
        'normality_test': stats.normaltest(final_prices)
    }
    
    # 3. Path Properties
    path_properties = {
        'mean_volatility': np.mean(np.std(np.diff(price_paths, axis=1) / price_paths[:, :-1], axis=1)),
        'max_drawdown': np.mean([np.max((np.maximum.accumulate(path) - path) / np.maximum.accumulate(path)) 
                                for path in price_paths]),
        'path_diversity': np.mean(np.std(price_paths, axis=0) / mean_path)
    }
    
    # 4. Confidence Interval Analysis
    ci_properties = {
        'ci_width_mean': np.mean(upper_bound - lower_bound),
        'ci_width_std': np.std(upper_bound - lower_bound),
        'ci_range_ratio': (np.max(upper_bound) - np.min(lower_bound)) / mean_path[0]
    }
    
    # 5. Compare with actual prices if available
    forecast_evaluation = {}
    if actual_prices is not None:
        # Ensure actual_prices length matches simulation length
        actual_prices = actual_prices[:n_steps]
        
        # Calculate error metrics
        forecast_evaluation = {
            'mape': np.mean(np.abs((actual_prices - mean_path) / actual_prices)) * 100,
            'rmse': np.sqrt(np.mean((actual_prices - mean_path) ** 2)),
            'ci_coverage': np.mean((actual_prices >= lower_bound) & (actual_prices <= upper_bound)),
            'crps': np.mean([crps_ensemble(actual_prices[i], price_paths[:, i]) 
                           for i in range(len(actual_prices))])
        }
    
    return {
        'distribution_stats': final_price_stats,
        'path_properties': path_properties,
        'confidence_intervals': ci_properties,
        'forecast_evaluation': forecast_evaluation
    }

def print_evaluation_report(eval_results):
    """
    Print a formatted report of the evaluation metrics.
    """
    print("\n=== Simulation Evaluation Report ===\n")
    
    print("1. Final Price Distribution Statistics:")
    print(f"   Mean: ${eval_results['distribution_stats']['mean']:,.2f}")
    print(f"   Median: ${eval_results['distribution_stats']['median']:,.2f}")
    print(f"   Standard Deviation: ${eval_results['distribution_stats']['std']:,.2f}")
    print(f"   Skewness: {eval_results['distribution_stats']['skewness']:.3f}")
    print(f"   Kurtosis: {eval_results['distribution_stats']['kurtosis']:.3f}")
    
    print("\n2. Path Properties:")
    print(f"   Mean Volatility: {eval_results['path_properties']['mean_volatility']:.3f}")
    print(f"   Average Max Drawdown: {eval_results['path_properties']['max_drawdown']:.3f}")
    print(f"   Path Diversity: {eval_results['path_properties']['path_diversity']:.3f}")
    
    print("\n3. Confidence Interval Analysis:")
    print(f"   Mean CI Width: ${eval_results['confidence_intervals']['ci_width_mean']:,.2f}")
    print(f"   CI Width Std: ${eval_results['confidence_intervals']['ci_width_std']:,.2f}")
    print(f"   CI Range Ratio: {eval_results['confidence_intervals']['ci_range_ratio']:.3f}")
    
    if eval_results['forecast_evaluation']:
        print("\n4. Forecast Accuracy (vs Actual Prices):")
        print(f"   MAPE: {eval_results['forecast_evaluation']['mape']:.2f}%")
        print(f"   RMSE: ${eval_results['forecast_evaluation']['rmse']:,.2f}")
        print(f"   CI Coverage: {eval_results['forecast_evaluation']['ci_coverage']:.2%}")
        print(f"   CRPS: {eval_results['forecast_evaluation']['crps']:.3f}")
