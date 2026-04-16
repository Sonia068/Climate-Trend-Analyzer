"""
anomaly_detection.py
Detects anomalous months where temperature or rainfall
deviates significantly from the historical mean.
Method: Z-score threshold (|z| > 2.5 = anomaly)
Output:
 - anomalies.csv saved to outputs/
 - Anomaly plot saved to outputs/plots/
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import os

os.makedirs("outputs/plots", exist_ok=True)
os.makedirs("outputs/tables", exist_ok=True)

def detect_anomalies(path="data/processed/cleaned_climate.csv", threshold=2.5):
    df = pd.read_csv(path, parse_dates=["Date"])

    # Z-score for temperature
    df["Temp_Mean"] = df["Temperature_C"].mean()
    df["Temp_Std"] = df["Temperature_C"].std()
    df["Temp_Zscore"] = (df["Temperature_C"] - df["Temp_Mean"]) / df["Temp_Std"]

    # Z-score for rainfall
    df["Rain_Mean"] = df["Rainfall_mm"].mean()
    df["Rain_Std"] = df["Rainfall_mm"].std()
    df["Rain_Zscore"] = (df["Rainfall_mm"] - df["Rain_Mean"]) / df["Rain_Std"]

    # Flag anomalies
    df["Temp_Anomaly"] = df["Temp_Zscore"].abs() > threshold
    df["Rain_Anomaly"] = df["Rain_Zscore"].abs() > threshold

    anomalies = df[(df["Temp_Anomaly"]) | (df["Rain_Anomaly"])][
        ["Date", "Year", "Month", "Temperature_C", "Temp_Zscore",
         "Rainfall_mm", "Rain_Zscore", "Temp_Anomaly", "Rain_Anomaly"]
    ]
    anomalies.to_csv("outputs/tables/anomalies.csv", index=False)
    print(f"Anomalies detected: {len(anomalies)}")
    print(anomalies.head(10))

    # Plot anomalies on temperature chart
    fig, ax = plt.subplots(figsize=(14, 5))
    ax.plot(df["Date"], df["Temperature_C"], color="#378ADD", alpha=0.5, label="Temperature")
    ax.plot(df["Date"], df["Temp_Rolling_12M"], color="gray", linewidth=1.5,
            label="Rolling Avg") if "Temp_Rolling_12M" in df.columns else None
    ax.scatter(
        df.loc[df["Temp_Anomaly"], "Date"],
        df.loc[df["Temp_Anomaly"], "Temperature_C"],
        color="#E24B4A", s=40, zorder=5, label="Temp Anomaly"
    )
    ax.scatter(
        df.loc[df["Rain_Anomaly"], "Date"],
        df.loc[df["Rain_Anomaly"], "Temperature_C"],
        color="#EF9F27", s=40, zorder=5, marker="^", label="Rain Anomaly"
    )
    ax.set_title("Climate Anomalies Detected (Z-score > 2.5)")
    ax.set_xlabel("Year")
    ax.set_ylabel("Temperature (°C)")
    ax.legend()
    ax.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig("outputs/plots/06_anomaly_detection.png", dpi=150)
    plt.close()
    print("Saved: 06_anomaly_detection.png")
    return anomalies

if __name__ == "__main__":
    detect_anomalies()