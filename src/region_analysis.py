"""
region_analysis.py
Region-wise climate comparison.
Generates:
 - Multi-region temperature trend lines
 - Region average temperature bar chart
 - Regional warming rate comparison
 - Regional heatmap
"""

import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import numpy as np
import os

os.makedirs("outputs/plots", exist_ok=True)
os.makedirs("outputs/tables", exist_ok=True)

COLORS = ["#378ADD","#1D9E75","#D85A30","#7F77DD","#E24B4A","#EF9F27"]

def run_region_analysis(path="data/raw/climate_data_v2.csv"):
    df = pd.read_csv(path, parse_dates=["Date"])
    # Only region-level rows (no specific city)
    df_reg = df[df["City"].isna()].copy()
    regions = df_reg["Region"].unique()

    # --- 1. Multi-region temperature trend ---
    fig, ax = plt.subplots(figsize=(14, 6))
    for i, region in enumerate(regions):
        sub = df_reg[df_reg["Region"] == region].copy()
        sub["Rolling"] = sub["Temperature_C"].rolling(12).mean()
        ax.plot(sub["Date"], sub["Rolling"], label=region,
                color=COLORS[i % len(COLORS)], linewidth=2)
    ax.set_title("Region-wise Temperature Trend (12-Month Rolling Avg)", fontsize=13)
    ax.set_xlabel("Year")
    ax.set_ylabel("Temperature (°C)")
    ax.legend(loc="upper left", fontsize=10)
    ax.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig("outputs/plots/08_region_temp_trend.png", dpi=150)
    plt.close()
    print("Saved: 08_region_temp_trend.png")

    # --- 2. Regional average temperature bar chart ---
    avg = df_reg.groupby("Region")["Temperature_C"].mean().sort_values(ascending=False)
    fig, ax = plt.subplots(figsize=(9, 5))
    bars = ax.bar(avg.index, avg.values,
                  color=[COLORS[i % len(COLORS)] for i in range(len(avg))],
                  edgecolor="white")
    ax.bar_label(bars, fmt="%.1f°C", padding=3, fontsize=11)
    ax.set_title("Average Temperature by Region (1950–2023)")
    ax.set_ylabel("Avg Temperature (°C)")
    ax.grid(True, axis="y", alpha=0.3)
    plt.tight_layout()
    plt.savefig("outputs/plots/09_region_avg_temp.png", dpi=150)
    plt.close()
    print("Saved: 09_region_avg_temp.png")

    # --- 3. Warming rate per region (slope of linear trend) ---
    from sklearn.linear_model import LinearRegression
    rates = {}
    for region in regions:
        sub = df_reg[df_reg["Region"] == region].copy()
        sub["idx"] = range(len(sub))
        X = sub[["idx"]].values
        y = sub["Temperature_C"].values
        m = LinearRegression().fit(X, y)
        rates[region] = round(m.coef_[0] * 120, 3)  # per decade

    rate_df = pd.DataFrame(list(rates.items()), columns=["Region", "Warming_per_decade_C"])
    rate_df = rate_df.sort_values("Warming_per_decade_C", ascending=False)
    rate_df.to_csv("outputs/tables/region_warming_rates.csv", index=False)

    fig, ax = plt.subplots(figsize=(9, 5))
    ax.barh(rate_df["Region"], rate_df["Warming_per_decade_C"],
            color=COLORS[:len(rate_df)], edgecolor="white")
    ax.set_title("Warming Rate by Region (°C per Decade)")
    ax.set_xlabel("°C per Decade")
    ax.grid(True, axis="x", alpha=0.3)
    plt.tight_layout()
    plt.savefig("outputs/plots/10_region_warming_rate.png", dpi=150)
    plt.close()
    print("Saved: 10_region_warming_rate.png")
    print(rate_df)

    # --- 4. Regional rainfall comparison ---
    rain_avg = df_reg.groupby("Region")["Rainfall_mm"].mean().sort_values(ascending=False)
    fig, ax = plt.subplots(figsize=(9, 5))
    ax.bar(rain_avg.index, rain_avg.values,
           color=[COLORS[i % len(COLORS)] for i in range(len(rain_avg))],
           edgecolor="white")
    ax.set_title("Average Rainfall by Region (1950–2023)")
    ax.set_ylabel("Avg Rainfall (mm)")
    ax.grid(True, axis="y", alpha=0.3)
    plt.tight_layout()
    plt.savefig("outputs/plots/11_region_rainfall.png", dpi=150)
    plt.close()
    print("Saved: 11_region_rainfall.png")


if __name__ == "__main__":
    run_region_analysis()