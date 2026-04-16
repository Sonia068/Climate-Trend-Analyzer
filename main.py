"""
main_v2.py — Enhanced pipeline runner
Runs all steps including new region, city, and pollution modules.
"""

import os
os.makedirs("data/raw", exist_ok=True)
os.makedirs("data/processed", exist_ok=True)
os.makedirs("outputs/plots", exist_ok=True)
os.makedirs("outputs/tables", exist_ok=True)

print("=" * 55)
print("  CLIMATE TREND ANALYZER v2 — Enhanced Pipeline")
print("=" * 55)

print("\n[Step 1] Generating extended dataset (regions + cities + pollution)...")
from src.generate_dataset_v2 import generate_climate_data_v2
generate_climate_data_v2()

print("\n[Step 2] Region-wise climate analysis...")
from src.region_analysis import run_region_analysis
run_region_analysis()

print("\n[Step 3] City-level forecasting...")
from src.city_forecast import run_city_forecast
run_city_forecast()

print("\n[Step 4] Pollution & climate relationship analysis...")
from src.pollution_climate import run_pollution_analysis
run_pollution_analysis()

print("\n" + "=" * 55)
print("  PIPELINE COMPLETE!")
print("  New plots saved: outputs/plots/08 through 16")
print("  Run dashboard: streamlit run app/app_v2.py")
print("=" * 55)