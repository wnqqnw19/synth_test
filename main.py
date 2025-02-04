import numpy as np
import matplotlib
import matplotlib.pyplot as plt
import mplcursors
from synth.miner.price_simulation import simulate_single_price_path, get_asset_price

# Use interactive backend
matplotlib.use('TkAgg')

try:
    # Get the current BTC price
    current_price = get_asset_price("BTC")
    if current_price is None:
        raise ValueError("Failed to fetch the current BTC price.")

    print(f"Current BTC price: ${current_price:.2f}")

    # Simulation parameters
    time_increment = 300        # 5 minutes in seconds
    time_length = 24 * 3600     # 24 hours in seconds
    # sigma = 0.01                # Annual volatility

    sigma = 0.0079
    # Create time array for x-axis (in hours)
    num_points = int(time_length / time_increment) + 1
    time_hours = np.linspace(0, time_length / 3600, num_points)

    # Simulate multiple price paths
    num_simulations = 100
    plt.figure(figsize=(12, 6))

    lines = []  # Store line objects for adding cursor tooltips

    for i in range(num_simulations):
        price_path = simulate_single_price_path(current_price, time_increment, time_length, sigma)

        if price_path is None or len(price_path) == 0:
            raise ValueError(f"Simulation {i+1} returned an empty price path. Check the function implementation.")

        predicted_price = price_path[-1]
        print(f"Simulation {i+1} - Predicted BTC Price After 24 Hours: ${predicted_price:.2f}")

        line, = plt.plot(time_hours, price_path, alpha=0.5, linewidth=1, label=f"Sim {i+1}")
        lines.append(line)

    # Plot the current price as a red dot at time = 0
    plt.scatter(0, current_price, color='red', s=80, label="Current Price", zorder=3)

    # Create a text annotation to display the current price
    price_text = plt.text(
        0.228, 0.98,  # Position (relative to figure)
        f"Current BTC Price: ${current_price:.2f}",
        fontsize=10, color="white",
        bbox=dict(facecolor="red", edgecolor="black", boxstyle="round,pad=0.3"),
        transform=plt.gcf().transFigure,  # Makes it float with the figure
        ha="center", va="top"
    )

    # Title and labels
    plt.title('Simulated BTC Price Paths for 24 Hours')
    plt.xlabel('Time (hours)')
    plt.ylabel('Price')
    plt.grid(True)
    plt.legend()

    # Add tooltip functionality with line highlighting
    cursor = mplcursors.cursor(lines, hover=True)

    @cursor.connect("add")
    def on_hover(sel):
        line = sel.artist  # Get the hovered line
        line.set_linewidth(2)  # Increase line width
        line.set_alpha(1.0)  # Make it fully visible

        time_val = sel.target[0]
        price_val = sel.target[1]
        sel.annotation.set_text(f"Time: {time_val:.2f} hrs\nPrice: ${price_val:.2f}")
        sel.annotation.get_bbox_patch().set(fc="gray", alpha=0.8)  # Tooltip background
        sel.annotation.set_color("white")  # Text color

        plt.draw()  # Redraw the plot to apply changes

    @cursor.connect("remove")
    def on_leave(sel):
        line = sel.artist  # Get the hovered line
        line.set_linewidth(1)  # Reset line width
        line.set_alpha(0.5)  # Restore default opacity

        plt.draw()  # Redraw the plot to apply changes

    # Show plot
    plt.show()

except Exception as e:
    print(f"Error: {e}")
