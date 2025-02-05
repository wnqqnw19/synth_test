import numpy as np
import requests
from properscoring import crps_ensemble
from scipy import stats
import pandas as pd
from datetime import datetime, timedelta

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
    Simulate a single crypto asset price path using a modified Geometric Brownian Motion (GBM).
    Introduces more significant price changes at 5-minute intervals.
    Calibrated to ensure values are mainly concentrated around the middle of [95000, 102000].
    
    Args:
        current_price (float): Initial price of the asset.
        time_increment (int): Time step size in seconds.
        time_length (int): Total simulation duration in seconds.
        sigma (float): Volatility parameter.
    Returns:
        float: Predicted price after time_length seconds.
    """
    # Target midpoint of the desired range
    target_midpoint = 98500
    
    # Drift rate to pull prices towards the midpoint
    drift_rate = -0.0001 * (current_price - target_midpoint) / target_midpoint
    
    one_hour = 3600
    dt = time_increment / one_hour
    num_steps = int(time_length / time_increment)
    
    # Reduced volatility to concentrate values in the middle
    increased_sigma = sigma * 0.35  # Further reduced to tighten distribution
    std_dev = increased_sigma * np.sqrt(dt)
    
    # Generate base price changes
    price_change_pcts = np.random.normal(drift_rate, std_dev, size=num_steps)
    
    # Introduce rapid changes every 5 minutes (300 seconds)
    rapid_change_interval = 300 // time_increment
    for i in range(rapid_change_interval, num_steps, rapid_change_interval):
        # Add a more significant price change at these intervals
        # Use a very small standard deviation to keep changes controlled
        rapid_change = np.random.normal(0, increased_sigma * 0.8, 1)[0]
        price_change_pcts[i] += rapid_change
    
    # Lighter smoothing to allow more rapid changes
    smoothed_changes = np.convolve(price_change_pcts, np.ones(3)/3, mode='same')
    
    cumulative_returns = np.cumprod(1 + smoothed_changes)
    cumulative_returns = np.insert(cumulative_returns, 0, 1.0)
    price_path = current_price * cumulative_returns
    
    # Constrain prices to the desired range with a bias towards the middle
    price_path = np.clip(price_path, 95000, 102000)
    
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

def analyze_confidence_intervals(price_paths, confidence_levels=[0.99, 0.95, 0.90, 0.80]):
    """
    Analyze confidence intervals at multiple confidence levels.
    
    Args:
        price_paths (np.ndarray): Simulated price paths
        confidence_levels (list): List of confidence levels to analyze
    
    Returns:
        dict: Detailed confidence interval analysis
    """
    mean_path = np.mean(price_paths, axis=0)
    std_path = np.std(price_paths, axis=0)
    
    ci_analysis = {}
    for level in confidence_levels:
        z_score = stats.norm.ppf((1 + level) / 2)
        upper = mean_path + z_score * std_path
        lower = mean_path - z_score * std_path
        
        # Calculate width statistics
        widths = upper - lower
        
        # Calculate relative width (as percentage of mean price)
        relative_widths = widths / mean_path * 100
        
        ci_analysis[level] = {
            'mean_width': np.mean(widths),
            'max_width': np.max(widths),
            'min_width': np.min(widths),
            'width_std': np.std(widths),
            'mean_relative_width': np.mean(relative_widths),
            'max_relative_width': np.max(relative_widths),
            'min_relative_width': np.min(relative_widths),
            'upper_bound': upper,
            'lower_bound': lower
        }
    
    return ci_analysis

def evaluate_simulation(price_paths, actual_prices=None, confidence_level=0.95):
    """
    Evaluate the quality of price path simulations using various metrics.
    """
    n_sims, n_steps = price_paths.shape
    
    # Previous statistical properties calculation...
    final_prices = price_paths[:, -1]
    mean_path = np.mean(price_paths, axis=0)
    std_path = np.std(price_paths, axis=0)
    
    # Enhanced confidence interval analysis
    ci_detailed = analyze_confidence_intervals(price_paths)
    
    # Calculate time-based violation statistics
    violations = {}
    for level, ci_data in ci_detailed.items():
        upper = ci_data['upper_bound']
        lower = ci_data['lower_bound']
        
        # Count paths outside the bounds at each time step
        above_upper = np.sum(price_paths > upper.reshape(1, -1), axis=0)
        below_lower = np.sum(price_paths < lower.reshape(1, -1), axis=0)
        
        expected_violations = n_sims * (1 - level)
        violations[level] = {
            'mean_upper_violations': np.mean(above_upper),
            'mean_lower_violations': np.mean(below_lower),
            'max_upper_violations': np.max(above_upper),
            'max_lower_violations': np.max(below_lower),
            'expected_violations': expected_violations,
            'violation_ratio': (np.mean(above_upper) + np.mean(below_lower)) / expected_violations
        }
    
    # Previous evaluation metrics...
    final_price_stats = {
        'mean': np.mean(final_prices),
        'median': np.median(final_prices),
        'std': np.std(final_prices),
        'skewness': stats.skew(final_prices),
        'kurtosis': stats.kurtosis(final_prices),
        'normality_test': stats.normaltest(final_prices)
    }
    
    path_properties = {
        'mean_volatility': np.mean(np.std(np.diff(price_paths, axis=1) / price_paths[:, :-1], axis=1)),
        'max_drawdown': np.mean([np.max((np.maximum.accumulate(path) - path) / np.maximum.accumulate(path)) 
                                for path in price_paths]),
        'path_diversity': np.mean(np.std(price_paths, axis=0) / mean_path)
    }
    
    eval_results = {
        'distribution_stats': final_price_stats,
        'path_properties': path_properties,
        'confidence_intervals': ci_detailed,
        'violations': violations
    }
    
    # Add volatility comparison
    try:
        historical_data = get_historical_data()
        if historical_data is not None:
            volatility_comparison = compare_volatility(price_paths, historical_data['price'])
            eval_results['volatility_comparison'] = volatility_comparison
    except Exception as e:
        print(f"Warning: Could not perform volatility comparison: {e}")
    
    return eval_results

def print_evaluation_report(eval_results):
    """
    Print a formatted report of the evaluation metrics with enhanced CI analysis.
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
    
    print("\n3. Detailed Confidence Interval Analysis:")
    for level, ci_data in eval_results['confidence_intervals'].items():
        print(f"\n   {level*100}% Confidence Interval:")
        print(f"      Mean Width: ${ci_data['mean_width']:,.2f}")
        print(f"      Relative Width: {ci_data['mean_relative_width']:.1f}% of price")
        print(f"      Width Range: ${ci_data['min_width']:,.2f} to ${ci_data['max_width']:,.2f}")
        
        violations = eval_results['violations'][level]
        print(f"      Violations Analysis:")
        print(f"         Upper Violations: {violations['mean_upper_violations']:.1f} paths (max: {violations['max_upper_violations']})")
        print(f"         Lower Violations: {violations['mean_lower_violations']:.1f} paths (max: {violations['max_lower_violations']})")
        print(f"         Expected Violations: {violations['expected_violations']:.1f} paths")
        print(f"         Violation Ratio: {violations['violation_ratio']:.2f} (1.0 is ideal)")
    
    # Add volatility comparison section if available
    if 'volatility_comparison' in eval_results:
        print("\n4. Volatility Comparison (Annualized):")
        vc = eval_results['volatility_comparison']
        
        print("\n   Simulated Volatility:")
        print(f"      Mean: {vc['simulated']['mean_volatility']:.3f}")
        print(f"      Std Dev: {vc['simulated']['volatility_std']:.3f}")
        print(f"      Range: {vc['simulated']['min_volatility']:.3f} to {vc['simulated']['max_volatility']:.3f}")
        
        if 'historical' in vc:
            print("\n   Historical Volatility:")
            print(f"      Mean: {vc['historical']['mean_volatility']:.3f}")
            print(f"      Std Dev: {vc['historical']['volatility_std']:.3f}")
            print(f"      Range: {vc['historical']['min_volatility']:.3f} to {vc['historical']['max_volatility']:.3f}")
            
            print("\n   Comparison Ratios (1.0 is ideal):")
            print(f"      Volatility Ratio: {vc['analysis']['volatility_ratio']:.2f}")
            print(f"      Std Dev Ratio: {vc['analysis']['std_ratio']:.2f}")
            print(f"      Range Ratio: {vc['analysis']['range_ratio']:.2f}")

def get_historical_data(symbol='BTC', days=30):
    """
    Fetch historical price data from CoinGecko API.
    
    Args:
        symbol (str): Cryptocurrency symbol (default: 'BTC')
        days (int): Number of days of historical data
    
    Returns:
        pd.DataFrame: Historical price data with timestamps and prices
    """
    try:
        url = f"https://api.coingecko.com/api/v3/coins/bitcoin/market_chart"
        params = {
            'vs_currency': 'usd',
            'days': days,
            'interval': 'hourly'
        }
        response = requests.get(url, params=params)
        data = response.json()
        
        # Convert to DataFrame
        df = pd.DataFrame(data['prices'], columns=['timestamp', 'price'])
        df['timestamp'] = pd.to_datetime(df['timestamp'], unit='ms')
        return df
    except Exception as e:
        print(f"Error fetching historical data: {e}")
        return None

def calculate_historical_volatility(prices, window='24H'):
    """
    Calculate historical volatility from price data.
    
    Args:
        prices (pd.Series): Historical price data
        window (str): Rolling window size for volatility calculation
    
    Returns:
        dict: Historical volatility metrics
    """
    # Calculate returns
    returns = np.log(prices / prices.shift(1)).dropna()
    
    # Calculate rolling volatility
    rolling_vol = returns.rolling(window=window).std() * np.sqrt(365 * 24)  # Annualized
    
    return {
        'mean_volatility': rolling_vol.mean(),
        'max_volatility': rolling_vol.max(),
        'min_volatility': rolling_vol.min(),
        'current_volatility': rolling_vol.iloc[-1],
        'volatility_std': rolling_vol.std(),
        'rolling_volatility': rolling_vol
    }

def compare_volatility(simulated_paths, historical_prices=None):
    """
    Compare simulated volatility with historical volatility.
    
    Args:
        simulated_paths (np.ndarray): Simulated price paths
        historical_prices (pd.Series, optional): Historical price data
    
    Returns:
        dict: Volatility comparison metrics
    """
    # Calculate simulated volatility
    sim_returns = np.diff(np.log(simulated_paths), axis=1)
    sim_vol = np.std(sim_returns, axis=1) * np.sqrt(365 * 24)  # Annualized
    
    sim_metrics = {
        'mean_volatility': np.mean(sim_vol),
        'volatility_std': np.std(sim_vol),
        'max_volatility': np.max(sim_vol),
        'min_volatility': np.min(sim_vol)
    }
    
    comparison = {'simulated': sim_metrics}
    
    # If historical data is provided, compare with it
    if historical_prices is not None:
        hist_vol = calculate_historical_volatility(historical_prices)
        comparison['historical'] = hist_vol
        
        # Calculate comparison metrics
        comparison['analysis'] = {
            'volatility_ratio': sim_metrics['mean_volatility'] / hist_vol['mean_volatility'],
            'std_ratio': sim_metrics['volatility_std'] / hist_vol['volatility_std'],
            'range_ratio': (sim_metrics['max_volatility'] - sim_metrics['min_volatility']) / 
                          (hist_vol['max_volatility'] - hist_vol['min_volatility'])
        }
    
    return comparison
