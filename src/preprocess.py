"""
preprocess.py
Loads raw climate dataset, cleans it, and saves processed version.
Steps:
 1. Load CSV
 2. Parse dates
 3. Handle missing values
 4. Remove outliers (IQR method)
 5. Save cleaned data
"""

import pandas as pd
import numpy as np
import os

def load_and_clean(input_path="data/raw/climate_data.csv",
                   output_path="data/processed/cleaned_climate.csv"):

    df = pd.read_csv(input_path)
    print(f"Loaded {len(df)} rows.")

    # Parse dates
    df["Date"] = pd.to_datetime(df["Date"])
    df = df.sort_values("Date").reset_index(drop=True)

    # Check missing values
    print("Missing values before cleaning:")
    print(df.isnull().sum())

    # Fill missing with column mean (if any)
    for col in ["Temperature_C", "Rainfall_mm", "Humidity_pct", "CO2_ppm"]:
        df[col] = df[col].fillna(df[col].mean())

    # Remove outliers using IQR for Temperature
    Q1 = df["Temperature_C"].quantile(0.25)
    Q3 = df["Temperature_C"].quantile(0.75)
    IQR = Q3 - Q1
    before = len(df)
    df = df[
        (df["Temperature_C"] >= Q1 - 1.5 * IQR) &
        (df["Temperature_C"] <= Q3 + 1.5 * IQR)
    ]
    print(f"Outliers removed: {before - len(df)} rows.")

    # Rolling average for smoothing
    df["Temp_Rolling_12M"] = df["Temperature_C"].rolling(window=12).mean()

    os.makedirs("data/processed", exist_ok=True)
    df.to_csv(output_path, index=False)
    print(f"Cleaned data saved to {output_path} ({len(df)} rows).")
    return df

if __name__ == "__main__":
    df = load_and_clean()
    print(df.describe())