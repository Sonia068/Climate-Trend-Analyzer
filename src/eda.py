"""
eda.py
Exploratory Data Analysis for climate dataset.
Generates:
 - Temperature trend over time
 - Rainfall distribution
 - Seasonal heatmap
 - CO2 vs Temperature scatter
 - Yearly average comparisons
"""

import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import os

os.makedirs("outputs/plots", exist_ok=True)

def run_eda(path="data/processed/cleaned_climate.csv"):
    df = pd.read_csv(path, parse_dates=["Date"])

    # --- 1. Temperature Trend ---
    fig, ax = plt.subplots(figsize=(14, 5))
    ax.plot(df["Date"], df["Temperature_C"], alpha=0.4, color="#378ADD", label="Monthly Temp")
    ax.plot(df["Date"], df["Temp_Rolling_12M"], color="#D85A30", linewidth=2, label="12-Month Rolling Avg")
    ax.set_title("Global Temperature Trend (1950–2023)", fontsize=14)
    ax.set_xlabel("Year")
    ax.set_ylabel("Temperature (°C)")
    ax.legend()
    ax.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig("outputs/plots/01_temperature_trend.png", dpi=150)
    plt.close()
    print("Saved: 01_temperature_trend.png")

    # --- 2. Rainfall Distribution ---
    fig, ax = plt.subplots(figsize=(8, 5))
    df["Rainfall_mm"].plot(kind="hist", bins=30, color="#1D9E75", edgecolor="white", ax=ax)
    ax.set_title("Rainfall Distribution (1950–2023)")
    ax.set_xlabel("Rainfall (mm)")
    plt.tight_layout()
    plt.savefig("outputs/plots/02_rainfall_distribution.png", dpi=150)
    plt.close()
    print("Saved: 02_rainfall_distribution.png")

    # --- 3. Seasonal Heatmap ---
    pivot = df.pivot_table(index="Month", columns="Year", values="Temperature_C")
    fig, ax = plt.subplots(figsize=(20, 6))
    sns.heatmap(pivot, cmap="coolwarm", ax=ax, linewidths=0, cbar_kws={"label": "Temp (°C)"})
    ax.set_title("Monthly Temperature Heatmap (All Years)")
    ax.set_xlabel("Year")
    ax.set_ylabel("Month")
    plt.tight_layout()
    plt.savefig("outputs/plots/03_seasonal_heatmap.png", dpi=150)
    plt.close()
    print("Saved: 03_seasonal_heatmap.png")

    # --- 4. CO2 vs Temperature ---
    fig, ax = plt.subplots(figsize=(8, 5))
    ax.scatter(df["CO2_ppm"], df["Temperature_C"], alpha=0.3, color="#7F77DD", s=10)
    ax.set_title("CO₂ Levels vs Temperature")
    ax.set_xlabel("CO₂ (ppm)")
    ax.set_ylabel("Temperature (°C)")
    ax.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig("outputs/plots/04_co2_vs_temp.png", dpi=150)
    plt.close()
    print("Saved: 04_co2_vs_temp.png")

    # --- 5. Yearly Average Temperature ---
    yearly = df.groupby("Year")["Temperature_C"].mean()
    fig, ax = plt.subplots(figsize=(14, 5))
    ax.bar(yearly.index, yearly.values, color="#FAC775", edgecolor="white")
    ax.set_title("Yearly Average Temperature (1950–2023)")
    ax.set_xlabel("Year")
    ax.set_ylabel("Avg Temperature (°C)")
    plt.tight_layout()
    plt.savefig("outputs/plots/05_yearly_avg_temp.png", dpi=150)
    plt.close()
    print("Saved: 05_yearly_avg_temp.png")

if __name__ == "__main__":
    run_eda()