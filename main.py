import numpy as np
import matplotlib
import matplotlib.pyplot as plt
from synth.miner.price_simulation import simulate_single_price_path

# Use interactive backend
matplotlib.use('TkAgg')

try:
    # Simulation parameters
    current_price = 100  # Starting price
    time_increment = 300  # 5 minutes in seconds
    time_length = 24 * 3600  # 24 hours in seconds
    sigma = 0.5  # Annual volatility

    # Create time array for x-axis (in hours)
    num_points = int(time_length / time_increment) + 1
    time_hours = np.linspace(0, time_length / 3600, num_points)

    # Simulate multiple price paths
    num_simulations = 5
    plt.figure(figsize=(12, 6))

    for i in range(num_simulations):
        price_path = simulate_single_price_path(current_price, time_increment, time_length, sigma)
        if price_path is None or len(price_path) == 0:
            raise ValueError(f"Simulation {i+1} returned an empty price path. Check the function implementation.")
        
        print(f"Simulation {i+1} Price Path: {price_path[:5]} ...")  # Print first few values
        plt.plot(time_hours, price_path, label=f'Simulation {i+1}', alpha=0.7)

    plt.title('Simulated Crypto Price Paths')
    plt.xlabel('Time (hours)')
    plt.ylabel('Price')
    plt.grid(True)
    plt.legend()

    plt.show()

except Exception as e:
    print(f"Error: {e}")
