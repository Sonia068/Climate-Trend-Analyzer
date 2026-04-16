"""
forecast.py
Forecasts future temperature trend using:
 - Linear Regression (simple trend)
 - Optional: ARIMA (time-series forecasting)
Outputs:
 - Forecast plot for next 10 years
 - forecast_results.csv
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.linear_model import LinearRegression
import os

os.makedirs("outputs/plots", exist_ok=True)
os.makedirs("outputs/tables", exist_ok=True)

def forecast_temperature(path="data/processed/cleaned_climate.csv", years_ahead=10):
    df = pd.read_csv(path, parse_dates=["Date"])

    # Use year + month as numeric feature
    df["Time_Index"] = (df["Year"] - df["Year"].min()) * 12 + df["Month"]

    X = df[["Time_Index"]].values
    y = df["Temperature_C"].values

    # Fit linear regression
    model = LinearRegression()
    model.fit(X, y)

    print(f"Linear trend: {model.coef_[0]:.4f} C per month")
    print(f"Intercept: {model.intercept_:.2f}")

    # Predict future
    last_idx = df["Time_Index"].max()
    future_indices = np.arange(last_idx + 1, last_idx + 1 + years_ahead * 12).reshape(-1, 1)
    future_preds = model.predict(future_indices)

    # Build future date range
    last_date = df["Date"].max()
    future_dates = pd.date_range(
        start=last_date + pd.DateOffset(months=1),
        periods=years_ahead * 12,
        freq="MS"
    )

    forecast_df = pd.DataFrame({
        "Date": future_dates,
        "Forecast_Temp_C": np.round(future_preds, 2)
    })
    forecast_df.to_csv("outputs/tables/forecast_results.csv", index=False)
    print(f"Forecast saved: {len(forecast_df)} months ahead")

    # Plot
    fig, ax = plt.subplots(figsize=(14, 5))
    ax.plot(df["Date"], df["Temperature_C"], color="#378ADD", alpha=0.5, label="Historical Temp")
    ax.plot(df["Date"], model.predict(X), color="#1D9E75", linewidth=1.5, label="Fitted Trend")
    ax.plot(future_dates, future_preds, color="#D85A30", linewidth=2,
            linestyle="--", label=f"Forecast ({years_ahead} Years)")
    ax.axvline(x=df["Date"].max(), color="gray", linestyle=":", linewidth=1)
    ax.set_title(f"Temperature Forecast — Next {years_ahead} Years (Linear Regression)")
    ax.set_xlabel("Year")
    ax.set_ylabel("Temperature (°C)")
    ax.legend()
    ax.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig("outputs/plots/07_temperature_forecast.png", dpi=150)
    plt.close()
    print("Saved: 07_temperature_forecast.png")
    return forecast_df

if __name__ == "__main__":
    df = forecast_temperature()
    print(df.head())