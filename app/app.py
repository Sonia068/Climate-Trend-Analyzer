"""
app_v2.py — Enhanced Streamlit Dashboard
4 tabs: Overview | Region Comparison | City Forecast | Pollution Analysis
Run: streamlit run app/app_v2.py
"""

import streamlit as st
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import numpy as np
from sklearn.linear_model import LinearRegression
import os

st.set_page_config(page_title="Climate Trend Analyzer v2", layout="wide")
st.title("Climate Trend Analyzer — Enhanced Dashboard")
st.caption("Region-wise comparison | City-level forecasting | Pollution & climate analysis")

DATA_PATH = "data/raw/climate_data_v2.csv"
if not os.path.exists(DATA_PATH):
    st.error("Run: python src/generate_dataset_v2.py first")
    st.stop()

df = pd.read_csv(DATA_PATH, parse_dates=["Date"])
df_reg  = df[df["City"].isna()].copy()
df_city = df[df["City"].notna()].copy()

REGION_COLORS = ["#378ADD","#1D9E75","#D85A30","#7F77DD","#E24B4A","#EF9F27"]

# Sidebar
st.sidebar.header("Filters")
all_regions = sorted(df_reg["Region"].unique())
sel_regions = st.sidebar.multiselect("Regions", all_regions, default=all_regions)
all_cities  = sorted(df_city["City"].unique())
sel_city    = st.sidebar.selectbox("City (for forecast)", all_cities)
year_range  = st.sidebar.slider("Year range", 1950, 2023, (1970, 2023))

df_reg_f  = df_reg[(df_reg["Region"].isin(sel_regions)) &
                   (df_reg["Year"] >= year_range[0]) &
                   (df_reg["Year"] <= year_range[1])]
df_city_f = df_city[(df_city["City"] == sel_city) &
                    (df_city["Year"] >= year_range[0]) &
                    (df_city["Year"] <= year_range[1])]

tabs = st.tabs(["Overview", "Region Comparison", "City Forecast", "Pollution Analysis"])

# ── TAB 1: OVERVIEW ──────────────────────────────────────────
with tabs[0]:
    st.subheader("Global summary")
    c1,c2,c3,c4 = st.columns(4)
    c1.metric("Avg Temperature", f"{df_reg_f['Temperature_C'].mean():.2f} °C")
    c2.metric("Avg Rainfall",    f"{df_reg_f['Rainfall_mm'].mean():.1f} mm")
    c3.metric("Avg CO₂",        f"{df_reg_f['CO2_ppm'].mean():.1f} ppm")
    c4.metric("Avg AQI",        f"{df_reg_f['AQI'].mean():.1f}")

    st.markdown("**Temperature trend (all selected regions combined)**")
    overall = df_reg_f.groupby("Date")["Temperature_C"].mean().reset_index()
    overall["Rolling"] = overall["Temperature_C"].rolling(12).mean()
    fig, ax = plt.subplots(figsize=(12,4))
    ax.plot(overall["Date"], overall["Temperature_C"], alpha=0.3, color="#378ADD")
    ax.plot(overall["Date"], overall["Rolling"], color="#D85A30", linewidth=2)
    ax.grid(True, alpha=0.3)
    st.pyplot(fig); plt.close()

# ── TAB 2: REGION COMPARISON ─────────────────────────────────
with tabs[1]:
    st.subheader("Region-wise temperature trends")
    fig, ax = plt.subplots(figsize=(13,5))
    for i, region in enumerate(sel_regions):
        sub = df_reg_f[df_reg_f["Region"]==region].copy()
        sub["roll"] = sub["Temperature_C"].rolling(12).mean()
        ax.plot(sub["Date"], sub["roll"], label=region,
                color=REGION_COLORS[i % len(REGION_COLORS)], linewidth=2)
    ax.set_ylabel("Temperature (°C)"); ax.legend(); ax.grid(True, alpha=0.3)
    st.pyplot(fig); plt.close()

    st.subheader("Warming rate by region (°C per decade)")
    rates = {}
    for region in sel_regions:
        sub = df_reg_f[df_reg_f["Region"]==region].reset_index()
        if len(sub) < 10: continue
        sub["idx"] = range(len(sub))
        m = LinearRegression().fit(sub[["idx"]], sub["Temperature_C"])
        rates[region] = round(m.coef_[0]*120, 3)
    rate_df = pd.DataFrame(list(rates.items()), columns=["Region","°C/decade"]).sort_values("°C/decade", ascending=False)
    st.dataframe(rate_df, use_container_width=True)

    st.subheader("Average rainfall by region")
    rain = df_reg_f.groupby("Region")["Rainfall_mm"].mean().reindex(sel_regions)
    fig2, ax2 = plt.subplots(figsize=(8,4))
    ax2.bar(rain.index, rain.values,
            color=[REGION_COLORS[i%len(REGION_COLORS)] for i in range(len(rain))],
            edgecolor="white")
    ax2.set_ylabel("Rainfall (mm)"); ax2.grid(True, axis="y", alpha=0.3)
    st.pyplot(fig2); plt.close()

# ── TAB 3: CITY FORECAST ─────────────────────────────────────
with tabs[2]:
    st.subheader(f"Temperature forecast — {sel_city}")
    sub = df_city[df_city["City"]==sel_city].sort_values("Date").reset_index(drop=True)
    sub["idx"] = range(len(sub))
    model = LinearRegression().fit(sub[["idx"]], sub["Temperature_C"])
    years_fwd = st.slider("Forecast years ahead", 5, 20, 10)
    last_idx = sub["idx"].max()
    fi = np.arange(last_idx+1, last_idx+1+years_fwd*12).reshape(-1,1)
    fp = model.predict(fi)
    fd = pd.date_range(sub["Date"].max()+pd.DateOffset(months=1), periods=years_fwd*12, freq="MS")

    fig, ax = plt.subplots(figsize=(13,5))
    rolling = sub["Temperature_C"].rolling(12).mean()
    ax.plot(sub["Date"], rolling, color="#378ADD", linewidth=1.8, label="Historical (rolling)")
    ax.plot(fd, fp, color="#D85A30", linewidth=2, linestyle="--", label=f"Forecast ({years_fwd}yr)")
    ax.axvline(sub["Date"].max(), color="gray", linestyle=":", linewidth=1)
    ax.legend(); ax.grid(True, alpha=0.3)
    ax.set_ylabel("Temperature (°C)")
    st.pyplot(fig); plt.close()

    slope = round(model.coef_[0]*120, 3)
    st.info(f"Warming trend for {sel_city}: **{slope}°C per decade** | Forecast end temp: **{round(fp[-1],2)}°C**")

    fc_df = pd.DataFrame({"Date": fd, "Forecast_Temp_C": np.round(fp,2)})
    st.dataframe(fc_df.head(24), use_container_width=True)

# ── TAB 4: POLLUTION ANALYSIS ────────────────────────────────
with tabs[3]:
    st.subheader("Pollution vs climate correlation")
    corr_cols = ["Temperature_C","CO2_ppm","PM25","AQI","NO2","Rainfall_mm"]
    corr = df_reg_f[corr_cols].corr()
    fig, ax = plt.subplots(figsize=(7,5))
    sns.heatmap(corr, annot=True, fmt=".2f", cmap="coolwarm", ax=ax,
                linewidths=0.5, cbar_kws={"shrink":0.8})
    st.pyplot(fig); plt.close()

    st.subheader("PM2.5 by region")
    pm_avg = df_reg_f.groupby("Region")["PM25"].mean().sort_values(ascending=False)
    fig2, ax2 = plt.subplots(figsize=(8,4))

    ax2.bar(pm_avg.index, pm_avg.values,
            color=[REGION_COLORS[i%len(REGION_COLORS)] for i in range(len(pm_avg))],
            edgecolor="white")
    ax2.set_ylabel("Avg PM2.5 (µg/m³)"); ax2.grid(True, axis="y", alpha=0.3)
    st.pyplot(fig2); plt.close()

    st.subheader("Yearly AQI trend")
    yearly_aqi = df_reg_f.groupby(["Year","Region"])["AQI"].mean().reset_index()
    fig3, ax3 = plt.subplots(figsize=(13,4))
    for i, region in enumerate(sel_regions):
        sub = yearly_aqi[yearly_aqi["Region"]==region]
        ax3.plot(sub["Year"], sub["AQI"], label=region,
                 color=REGION_COLORS[i%len(REGION_COLORS)], linewidth=1.8)
    ax3.set_ylabel("AQI"); ax3.legend(fontsize=9); ax3.grid(True, alpha=0.3)
    st.pyplot(fig3); plt.close()

    st.subheader("Pollution summary table")
    summary = df_reg_f.groupby("Region")[["PM25","AQI","NO2"]].mean().round(2)
    st.dataframe(summary, use_container_width=True)