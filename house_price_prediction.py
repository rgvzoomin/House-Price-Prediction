"""
House Price Prediction (Beginner-Friendly)
-----------------------------------------
This script demonstrates a very simple machine learning project using:
- pandas for tabular data
- numpy for numeric arrays
- matplotlib for plotting
- scikit-learn for linear regression

Goal:
Predict house prices from house size using a Linear Regression model.
"""

# Import common beginner-friendly libraries
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score


# -----------------------------------------------------------------------------
# 1) Create a small, easy-to-understand dataset
# -----------------------------------------------------------------------------
# We keep the dataset directly in code so beginners can read it quickly.
# "size_sqft" = house size in square feet
# "price_usd" = house price in USD
house_data = {
    "size_sqft": [600, 800, 1000, 1200, 1400, 1600, 1800, 2000, 2200, 2400],
    "price_usd": [155000, 180000, 210000, 245000, 275000, 305000, 335000, 370000, 395000, 430000],
}

# Convert dictionary to a pandas DataFrame
# A DataFrame is like a spreadsheet table.
df = pd.DataFrame(house_data)


# -----------------------------------------------------------------------------
# 2) Prepare features (X) and target (y)
# -----------------------------------------------------------------------------
# X must be 2D for scikit-learn, so we select the column as a DataFrame.
X = df[["size_sqft"]]

# y is the value we want to predict (house price).
y = df["price_usd"]


# -----------------------------------------------------------------------------
# 3) Train a Linear Regression model
# -----------------------------------------------------------------------------
model = LinearRegression()
model.fit(X, y)

# Use the model to predict prices for our existing inputs
predicted_prices = model.predict(X)


# -----------------------------------------------------------------------------
# 4) Evaluate model performance (simple metrics)
# -----------------------------------------------------------------------------
mae = mean_absolute_error(y, predicted_prices)
mse = mean_squared_error(y, predicted_prices)
r2 = r2_score(y, predicted_prices)

print("Linear Regression Model Summary")
print("-" * 35)
print(f"Intercept: {model.intercept_:.2f}")
print(f"Slope (price per sqft): {model.coef_[0]:.2f}")
print(f"MAE: {mae:.2f}")
print(f"MSE: {mse:.2f}")
print(f"R^2 Score: {r2:.4f}")


# -----------------------------------------------------------------------------
# 5) Predict the price of a new house (example)
# -----------------------------------------------------------------------------
# Example: predict price for a 1500 sqft house
new_house_size = np.array([[1500]])
new_price_prediction = model.predict(new_house_size)[0]
print(f"\nPredicted price for 1500 sqft house: ${new_price_prediction:,.2f}")


# -----------------------------------------------------------------------------
# 6) Plot scatter points + regression line
# -----------------------------------------------------------------------------
plt.figure(figsize=(8, 5))

# Scatter plot: actual data points
plt.scatter(df["size_sqft"], y, color="blue", label="Actual house prices")

# Regression line: model predictions
# Sorting keeps the line visually clean from left to right.
sorted_index = np.argsort(df["size_sqft"].values)
sorted_sizes = df["size_sqft"].values[sorted_index]
sorted_predictions = predicted_prices[sorted_index]
plt.plot(sorted_sizes, sorted_predictions, color="red", linewidth=2, label="Regression line")

# Add title and labels for clarity
plt.title("House Price Prediction with Linear Regression")
plt.xlabel("House Size (sqft)")
plt.ylabel("Price (USD)")
plt.legend()
plt.grid(alpha=0.3)
plt.tight_layout()

# Save the chart so users can see output even in headless environments
plot_file = "house_price_regression_plot.png"
plt.savefig(plot_file, dpi=150)
print(f"Plot saved to: {plot_file}")

# Optional: uncomment below to display interactive window in local desktop environments
# plt.show()
