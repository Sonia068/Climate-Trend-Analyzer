"""
city_forecast.py
City-level temperature forecasting using Linear Regression.
Generates:
 - Combined forecast chart for all 5 cities
 - Individual city forecast CSV files
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.linear_model import LinearRegression
import os

os.makedirs("outputs/plots", exist_ok=True)
os.makedirs("outputs/tables", exist_ok=True)

CITIES = ["Mumbai", "London", "New York", "Nairobi", "Sydney"]
COLORS = ["#378ADD", "#1D9E75", "#D85A30", "#7F77DD", "#EF9F27"]
YEARS_AHEAD = 10

def forecast_city(df_city, city_name, color, ax_hist, ax_fore, years_ahead=YEARS_AHEAD):
    df_city = df_city.sort_values("Date").reset_index(drop=True)
    df_city["idx"] = range(len(df_city))

    X = df_city[["idx"]].values
    y = df_city["Temperature_C"].values
    model = LinearRegression().fit(X, y)

    last_idx = df_city["idx"].max()
    future_idx = np.arange(last_idx + 1, last_idx + 1 + years_ahead * 12).reshape(-1, 1)
    future_pred = model.predict(future_idx)
    future_dates = pd.date_range(
        start=df_city["Date"].max() + pd.DateOffset(months=1),
        periods=years_ahead * 12, freq="MS"
    )

    # Rolling for display
    rolling = pd.Series(y).rolling(12).mean()

    ax_hist.plot(df_city["Date"], rolling, color=color, linewidth=1.8, label=city_name)
    ax_fore.plot(future_dates, future_pred, color=color, linewidth=2,
                 linestyle="--", label=city_name)

    fc_df = pd.DataFrame({
        "Date": future_dates,
        "City": city_name,
        "Forecast_Temp_C": np.round(future_pred, 2)
    })
    fc_df.to_csv(f"outputs/tables/forecast_{city_name.replace(' ','_')}.csv", index=False)
    slope_per_decade = round(model.coef_[0] * 120, 3)
    print(f"{city_name}: warming {slope_per_decade}°C/decade | 2033 forecast: {round(future_pred[-1], 2)}°C")
    return fc_df

def run_city_forecast(path="data/raw/climate_data_v2.csv"):
    df = pd.read_csv(path, parse_dates=["Date"])
    df_cities = df[df["City"].notna()]

    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(14, 10), sharex=False)
    ax1.set_title("City-Level Historical Temperature Trend (Rolling 12-Month)", fontsize=13)
    ax1.set_ylabel("Temperature (°C)")
    ax1.grid(True, alpha=0.3)

    ax2.set_title(f"City-Level Temperature Forecast — Next {YEARS_AHEAD} Years", fontsize=13)
    ax2.set_ylabel("Forecast Temperature (°C)")
    ax2.set_xlabel("Year")
    ax2.grid(True, alpha=0.3)

    all_forecasts = []
    for city, color in zip(CITIES, COLORS):
        sub = df_cities[df_cities["City"] == city].copy()
        if sub.empty:
            continue
        fc = forecast_city(sub, city, color, ax1, ax2)
        all_forecasts.append(fc)

    ax1.legend(fontsize=10)
    ax2.legend(fontsize=10)
    plt.tight_layout()
    plt.savefig("outputs/plots/12_city_forecast.png", dpi=150)
    plt.close()
    print("Saved: 12_city_forecast.png")

    pd.concat(all_forecasts).to_csv("outputs/tables/all_city_forecasts.csv", index=False)

if __name__ == "__main__":
    run_city_forecast()