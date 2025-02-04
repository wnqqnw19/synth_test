import numpy as np
import matplotlib.pyplot as plt
import mplcursors
from synth.miner.price_simulation import simulate_crypto_price_paths, get_asset_price

def plot_price_analysis(results, current_price, time_increment, time_length):
    """
    Create comprehensive price analysis plots.
    """
    # Create time array for x-axis (in hours)
    num_points = int(time_length / time_increment) + 1
    time_hours = np.linspace(0, time_length / 3600, num_points)
    
    # Create subplots
    fig = plt.figure(figsize=(15, 12))
    
    # Plot 1: Price Paths with Interactive Features
    ax1 = plt.subplot(2, 1, 1)
    price_paths = results['price_paths']
    
    # Store lines for cursor interaction
    lines = []
    
    # Plot all paths with different colors
    for i, path in enumerate(price_paths):
        line, = ax1.plot(time_hours, path, alpha=0.5, linewidth=1, label=f'Sim {i+1}')
        lines.append(line)
    
    # Plot current price as red dot
    ax1.scatter(0, current_price, color='red', s=80, zorder=3)
    
    # Add current price text box
    price_text = plt.figtext(
        0.228, 0.98,
        f"Current BTC Price: ${current_price:.2f}",
        fontsize=10, color="white",
        bbox=dict(facecolor="red", edgecolor="black", boxstyle="round,pad=0.3"),
        ha="center", va="top"
    )
    
    ax1.grid(True)
    ax1.set_title('Simulated BTC Price Paths for 24 Hours')
    ax1.set_xlabel('Time (hours)')
    ax1.set_ylabel('Price')
    
    # Add interactive tooltips
    cursor = mplcursors.cursor(lines, hover=True)
    
    @cursor.connect("add")
    def on_hover(sel):
        line = sel.artist
        line.set_linewidth(2)
        line.set_alpha(1.0)
        
        time_val = sel.target[0]
        price_val = sel.target[1]
        sel.annotation.set_text(f"Time: {time_val:.2f} hrs\nPrice: ${price_val:.2f}")
        sel.annotation.get_bbox_patch().set(fc="gray", alpha=0.8)
        sel.annotation.set_color("white")
        plt.draw()
    
    @cursor.connect("remove")
    def on_leave(sel):
        line = sel.artist
        line.set_linewidth(1)
        line.set_alpha(0.5)
        plt.draw()
    
    # Plot 2: Moving Averages
    ax2 = plt.subplot(2, 2, 3)
    ma = results['moving_averages']
    ma_time_short = time_hours[11:]
    ma_time_long = time_hours[35:]
    
    ax2.plot(ma_time_short, ma['short_term'], 'g-', label='1h MA')
    ax2.plot(ma_time_long, ma['long_term'], 'r-', label='3h MA')
    ax2.grid(True)
    ax2.set_title('Moving Averages')
    ax2.set_xlabel('Time (hours)')
    ax2.set_ylabel('Price')
    ax2.legend()
    
    # Plot 3: Final Price Distribution
    ax3 = plt.subplot(2, 2, 4)
    final_prices = price_paths[:, -1]
    ax3.hist(final_prices, bins=30, density=True, alpha=0.7)
    ax3.axvline(current_price, color='k', linestyle='--', label='Start Price')
    ax3.grid(True)
    ax3.set_title('Final Price Distribution')
    ax3.set_xlabel('Price')
    ax3.set_ylabel('Density')
    ax3.legend()
    
    # Add statistics text box
    stats = results['statistics']
    stats_text = f"""Price Statistics:
    Initial Price: ${current_price:,.2f}
    Mean Final Price: ${stats['mean']:,.2f}
    Std Dev: ${stats['std']:,.2f}
    Median: ${stats['median']:,.2f}
    95% Range: [${stats['percentile_25']:,.2f}, ${stats['percentile_75']:,.2f}]
    Max Price: ${stats['max']:,.2f}
    Min Price: ${stats['min']:,.2f}
    Skewness: {stats['skewness']:.3f}
    Kurtosis: {stats['kurtosis']:.3f}"""
    
    plt.figtext(0.02, 0.02, stats_text, fontsize=10, bbox=dict(facecolor='white', alpha=0.8))
    
    plt.tight_layout()
    return fig

if __name__ == "__main__":
    try:
        # Get the current BTC price
        current_price = get_asset_price("BTC")
        if current_price is None:
            raise ValueError("Failed to fetch the current BTC price.")

        print(f"Current BTC price: ${current_price:.2f}")

        # Simulation parameters
        time_increment = 300   # 5 minutes in seconds
        time_length = 24 * 3600  # 24 hours in seconds
        sigma = 0.0079        # Volatility
        num_simulations = 100  # Number of paths to simulate
        
        # Run simulation with enhanced analysis
        results = simulate_crypto_price_paths(
            current_price, time_increment, time_length, num_simulations, sigma
        )
        
        # Create and show the analysis plots
        fig = plot_price_analysis(results, current_price, time_increment, time_length)
        plt.show()
        
        # Print additional statistics
        stats = results['statistics']
        print("\nDetailed Price Statistics:")
        print(f"Mean Final Price: ${stats['mean']:,.2f}")
        print(f"Standard Deviation: ${stats['std']:,.2f}")
        print(f"Median Final Price: ${stats['median']:,.2f}")
        print(f"Price Range: ${stats['min']:,.2f} to ${stats['max']:,.2f}")
        print(f"Interquartile Range: ${stats['percentile_25']:,.2f} to ${stats['percentile_75']:,.2f}")
        print(f"Distribution Skewness: {stats['skewness']:.3f}")
        print(f"Distribution Kurtosis: {stats['kurtosis']:.3f}")
    
    except Exception as e:
        print(f"Error: {e}")
