"""
generate_dataset_v2.py
Extended synthetic climate dataset with:
- 6 regions: Asia, Europe, Africa, Americas, Arctic, Oceania
- 5 cities: Mumbai, London, New York, Nairobi, Sydney
- Pollution columns: PM2.5, AQI, NO2
"""

import pandas as pd
import numpy as np
import os

np.random.seed(42)
os.makedirs("data/raw", exist_ok=True)

REGIONS = {
    "Asia":     {"base_temp": 18.0, "warming": 0.022, "rain_base": 100},
    "Europe":   {"base_temp": 10.0, "warming": 0.018, "rain_base": 70},
    "Africa":   {"base_temp": 22.0, "warming": 0.025, "rain_base": 60},
    "Americas": {"base_temp": 15.0, "warming": 0.020, "rain_base": 85},
    "Arctic":   {"base_temp": -8.0, "warming": 0.040, "rain_base": 30},
    "Oceania":  {"base_temp": 17.0, "warming": 0.016, "rain_base": 75},
}

CITIES = {
    "Mumbai":   {"region": "Asia",     "offset": 3.0},
    "London":   {"region": "Europe",   "offset": -2.0},
    "New York": {"region": "Americas", "offset": -1.5},
    "Nairobi":  {"region": "Africa",   "offset": -4.0},
    "Sydney":   {"region": "Oceania",  "offset": 1.0},
}

def generate_for_region(region, cfg, dates):
    n = len(dates)
    yrs = np.array([(d.year - 1950) for d in dates])
    mos = np.array([d.month for d in dates])
    warming = yrs * cfg["warming"]
    seasonal = 5 * np.sin(2 * np.pi * (mos - 3) / 12)
    noise = np.random.normal(0, 0.6, n)
    temp = cfg["base_temp"] + warming + seasonal + noise
    rain = np.clip(cfg["rain_base"] + 35 * np.sin(2 * np.pi * (mos - 6) / 12)
                   + np.random.normal(0, 12, n), 0, None)
    humidity = np.clip(60 + 12 * np.sin(2 * np.pi * (mos - 7) / 12)
                       + np.random.normal(0, 4, n), 20, 100)
    co2 = 310 + yrs * 1.7 + np.random.normal(0, 0.4, n)
    # Pollution: higher in industrial regions
    pollution_factor = {"Asia": 1.4, "Europe": 0.9, "Africa": 1.1,
                        "Americas": 1.0, "Arctic": 0.3, "Oceania": 0.6}
    pf = pollution_factor[region]
    pm25 = np.clip(20 * pf + 0.15 * yrs * pf + np.random.normal(0, 5, n), 1, None)
    aqi  = np.clip(50 * pf + 0.3  * yrs * pf + np.random.normal(0, 10, n), 0, 500)
    no2  = np.clip(15 * pf + 0.1  * yrs * pf + np.random.normal(0, 3, n), 0, None)
    return temp, rain, humidity, co2, pm25, aqi, no2

def generate_climate_data_v2(start=1950, end=2023):
    dates = pd.date_range(f"{start}-01-01", f"{end}-12-31", freq="MS")
    rows = []
    for region, cfg in REGIONS.items():
        temp, rain, hum, co2, pm25, aqi, no2 = generate_for_region(region, cfg, dates)
        for i, d in enumerate(dates):
            rows.append({
                "Date": d, "Year": d.year, "Month": d.month,
                "Region": region, "City": None,
                "Temperature_C": round(temp[i], 2),
                "Rainfall_mm":   round(rain[i], 2),
                "Humidity_pct":  round(hum[i], 2),
                "CO2_ppm":       round(co2[i], 2),
                "PM25":          round(pm25[i], 2),
                "AQI":           round(aqi[i], 2),
                "NO2":           round(no2[i], 2),
            })

    for city, meta in CITIES.items():
        cfg = REGIONS[meta["region"]].copy()
        cfg["base_temp"] += meta["offset"]
        temp, rain, hum, co2, pm25, aqi, no2 = generate_for_region(meta["region"], cfg, dates)
        for i, d in enumerate(dates):
            rows.append({
                "Date": d, "Year": d.year, "Month": d.month,
                "Region": meta["region"], "City": city,
                "Temperature_C": round(temp[i], 2),
                "Rainfall_mm":   round(rain[i], 2),
                "Humidity_pct":  round(hum[i], 2),
                "CO2_ppm":       round(co2[i], 2),
                "PM25":          round(pm25[i], 2),
                "AQI":           round(aqi[i], 2),
                "NO2":           round(no2[i], 2),
            })

    df = pd.DataFrame(rows)
    df.to_csv("data/raw/climate_data_v2.csv", index=False)
    print(f"Dataset saved: {len(df)} rows | Regions: {df['Region'].nunique()} | Cities: {df['City'].nunique()-1}")
    return df

if __name__ == "__main__":
    df = generate_climate_data_v2()
    print(df.head())