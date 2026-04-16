"""
pollution_climate.py
Analyzes the relationship between pollution (PM2.5, AQI, NO2)
and climate variables (Temperature, CO2).
Generates:
 - Correlation heatmap
 - PM2.5 vs Temperature scatter (by region)
 - Yearly average AQI trend
 - AQI vs CO2 scatter
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import os

os.makedirs("outputs/plots", exist_ok=True)
os.makedirs("outputs/tables", exist_ok=True)

REGION_COLORS = {
    "Asia": "#378ADD", "Europe": "#1D9E75", "Africa": "#D85A30",
    "Americas": "#7F77DD", "Arctic": "#E24B4A", "Oceania": "#EF9F27"
}

def run_pollution_analysis(path="data/raw/climate_data_v2.csv"):
    df = pd.read_csv(path, parse_dates=["Date"])
    df_reg = df[df["City"].isna()].copy()

    # --- 1. Correlation heatmap ---
    corr_cols = ["Temperature_C", "Rainfall_mm", "CO2_ppm", "PM25", "AQI", "NO2"]
    corr = df_reg[corr_cols].corr()
    corr.to_csv("outputs/tables/pollution_correlation.csv")

    fig, ax = plt.subplots(figsize=(8, 6))
    sns.heatmap(corr, annot=True, fmt=".2f", cmap="coolwarm",
                linewidths=0.5, ax=ax, cbar_kws={"shrink": 0.8})
    ax.set_title("Correlation: Climate vs Pollution Variables")
    plt.tight_layout()
    plt.savefig("outputs/plots/13_pollution_correlation_heatmap.png", dpi=150)
    plt.close()
    print("Saved: 13_pollution_correlation_heatmap.png")

    # --- 2. PM2.5 vs Temperature scatter by region ---
    fig, ax = plt.subplots(figsize=(10, 6))
    for region, color in REGION_COLORS.items():
        sub = df_reg[df_reg["Region"] == region]
        ax.scatter(sub["Temperature_C"], sub["PM25"],
                   alpha=0.25, s=8, color=color, label=region)
    ax.set_title("PM2.5 vs Temperature (by Region)")
    ax.set_xlabel("Temperature (°C)")
    ax.set_ylabel("PM2.5 (µg/m³)")
    ax.legend(fontsize=9, markerscale=3)
    ax.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig("outputs/plots/14_pm25_vs_temp.png", dpi=150)
    plt.close()
    print("Saved: 14_pm25_vs_temp.png")

    # --- 3. Yearly AQI trend per region ---
    yearly_aqi = df_reg.groupby(["Year", "Region"])["AQI"].mean().reset_index()
    fig, ax = plt.subplots(figsize=(14, 5))
    for region, color in REGION_COLORS.items():
        sub = yearly_aqi[yearly_aqi["Region"] == region]
        ax.plot(sub["Year"], sub["AQI"], label=region, color=color, linewidth=1.8)
    ax.set_title("Yearly Average AQI by Region (1950–2023)")
    ax.set_xlabel("Year")
    ax.set_ylabel("Air Quality Index (AQI)")
    ax.legend(fontsize=9)
    ax.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig("outputs/plots/15_yearly_aqi_trend.png", dpi=150)
    plt.close()
    print("Saved: 15_yearly_aqi_trend.png")

    # --- 4. AQI vs CO2 scatter ---
    fig, ax = plt.subplots(figsize=(8, 5))
    ax.scatter(df_reg["CO2_ppm"], df_reg["AQI"],
               alpha=0.15, s=8, color="#7F77DD")
    ax.set_title("CO₂ Levels vs AQI")
    ax.set_xlabel("CO₂ (ppm)")
    ax.set_ylabel("AQI")
    ax.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig("outputs/plots/16_co2_vs_aqi.png", dpi=150)
    plt.close()
    print("Saved: 16_co2_vs_aqi.png")

    # Summary table
    summary = df_reg.groupby("Region")[["PM25","AQI","NO2","Temperature_C"]].mean().round(2)
    summary.to_csv("outputs/tables/pollution_summary_by_region.csv")
    print("Pollution Summary by Region:")
    print(summary)

if __name__ == "__main__":
    run_pollution_analysis()