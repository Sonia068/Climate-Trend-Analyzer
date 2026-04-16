"""
generate_dataset.py
Creates a synthetic climate dataset (1950-2023) with:
- Monthly temperature, rainfall, humidity, CO2 levels
- Realistic long-term warming trend
- Seasonal variation
- Random noise and anomaly years
"""

import pandas as pd
import numpy as np

np.random.seed(42)

def generate_climate_data(start_year=1950, end_year=2023):
    dates = pd.date_range(start=f"{start_year}-01-01",
                          end=f"{end_year}-12-31",
                          freq="MS")  # Month Start

    n = len(dates)
    years_elapsed = np.array([(d.year - start_year) for d in dates])
    months = np.array([d.month for d in dates])

    # Long-term warming trend (~0.02 C per year)
    warming_trend = years_elapsed * 0.02

    # Seasonal variation (cooler in winter, warmer in summer)
    seasonal = 5 * np.sin(2 * np.pi * (months - 3) / 12)

    # Random noise
    noise = np.random.normal(0, 0.5, n)

    # Base temperature 14 C (global average)
    temperature = 14.0 + warming_trend + seasonal + noise

    # Anomaly years: spike temperature in specific years
    anomaly_years = [1998, 2010, 2016, 2020, 2022]
    for yr in anomaly_years:
        mask = [d.year == yr for d in dates]
        temperature[mask] += np.random.uniform(0.8, 1.5)

    # Rainfall (mm) - seasonal pattern, higher in monsoon months
    rainfall_base = 80
    rainfall_seasonal = 40 * np.sin(2 * np.pi * (months - 6) / 12)
    rainfall_noise = np.random.normal(0, 15, n)
    rainfall = np.clip(rainfall_base + rainfall_seasonal + rainfall_noise, 0, None)

    # Humidity (%)
    humidity = 60 + 15 * np.sin(2 * np.pi * (months - 7) / 12) + np.random.normal(0, 5, n)
    humidity = np.clip(humidity, 20, 100)

    # CO2 levels (ppm) - steady increase from 310 to 420
    co2 = 310 + years_elapsed * 1.7 + np.random.normal(0, 0.5, n)

    df = pd.DataFrame({
        "Date": dates,
        "Year": [d.year for d in dates],
        "Month": months,
        "Temperature_C": np.round(temperature, 2),
        "Rainfall_mm": np.round(rainfall, 2),
        "Humidity_pct": np.round(humidity, 2),
        "CO2_ppm": np.round(co2, 2)
    })

    df.to_csv("data/raw/climate_data.csv", index=False)
    print(f"Dataset saved: {len(df)} rows, {df.columns.tolist()}")
    return df

if __name__ == "__main__":
    df = generate_climate_data()
    print(df.head(10))