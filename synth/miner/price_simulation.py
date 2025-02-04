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
