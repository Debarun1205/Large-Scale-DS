"""
BCG — Customer Churn Prediction
Feature Engineering Script
=================================
Framework:
  1. Drop irrelevant / redundant columns
  2. Date-derived features
  3. Consumption & margin features
  4. Price sensitivity features
  5. Categorical encoding
  6. Log transforms for skewed distributions
  7. Final clean-up & export
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import warnings
warnings.filterwarnings("ignore")

pd.set_option("display.max_columns", None)
pd.set_option("display.float_format", "{:.4f}".format)

# ─────────────────────────────────────────────
# 0. LOAD DATA
# ─────────────────────────────────────────────
print("=" * 60)
print("STEP 0 — Loading data")
print("=" * 60)

df = pd.read_csv("clean_data_after_eda.csv")
print(f"  Input shape: {df.shape[0]:,} rows × {df.shape[1]} columns")

# Parse date columns up-front
date_cols = ["date_activ", "date_end", "date_modif_prod", "date_renewal"]
for col in date_cols:
    df[col] = pd.to_datetime(df[col], errors="coerce")

# Reference date: use the most common contract-end year as anchor
# (dataset appears to be a Jan-2016 snapshot)
REFERENCE_DATE = pd.Timestamp("2016-01-01")
print(f"  Reference date for date features: {REFERENCE_DATE.date()}")

# ─────────────────────────────────────────────
# 1. DROP IRRELEVANT / REDUNDANT COLUMNS
# ─────────────────────────────────────────────
print("\n" + "=" * 60)
print("STEP 1 — Dropping irrelevant / redundant columns")
print("=" * 60)

cols_before = df.shape[1]

# Drop columns with only 1 unique value
single_val = [c for c in df.columns if df[c].nunique() <= 1]
print(f"  Single-value columns dropped: {single_val}")

# forecast_cons_year is nearly identical to forecast_cons_12m (annual ≈ 12m)
# imp_cons is often 0 and duplicates cons_last_month information
# id is not a predictor (keep temporarily for merging, drop at end)
cols_to_drop = single_val + ["forecast_cons_year", "imp_cons"]

df.drop(columns=[c for c in cols_to_drop if c in df.columns], inplace=True)
print(f"  Additional redundant columns dropped: ['forecast_cons_year', 'imp_cons']")
print(f"  Columns: {cols_before} → {df.shape[1]}")

# ─────────────────────────────────────────────
# 2. DATE-DERIVED FEATURES
# ─────────────────────────────────────────────
print("\n" + "=" * 60)
print("STEP 2 — Date-derived features")
print("=" * 60)

# Days since activation (customer age in days)
df["tenure_days"] = (REFERENCE_DATE - df["date_activ"]).dt.days
print("  ✓ tenure_days — days since contract activation")

# Days until contract ends (negative = already expired)
df["days_to_end"] = (df["date_end"] - REFERENCE_DATE).dt.days
print("  ✓ days_to_end — days until contract expiry")

# Days until next renewal
df["days_to_renewal"] = (df["date_renewal"] - REFERENCE_DATE).dt.days
print("  ✓ days_to_renewal — days until next renewal")

# Days since last product modification
df["days_since_modif"] = (REFERENCE_DATE - df["date_modif_prod"]).dt.days
print("  ✓ days_since_modif — days since last product change")

# Month of activation (seasonality)
df["month_activ"] = df["date_activ"].dt.month
print("  ✓ month_activ — month contract was activated (seasonality)")

# Flag: contract modified in last 6 months (customer may be re-evaluating)
df["recently_modified"] = (df["days_since_modif"] <= 180).astype(int)
print("  ✓ recently_modified — product changed in last 6 months (0/1)")

# Flag: contract ending soon (within 3 months = at-risk window)
df["contract_ending_soon"] = (
    (df["days_to_end"] >= 0) & (df["days_to_end"] <= 90)
).astype(int)
print("  ✓ contract_ending_soon — contract expires within 90 days (0/1)")

# Drop raw date columns — model cannot use datetime objects directly
df.drop(columns=date_cols, inplace=True)
print(f"\n  Raw date columns removed. Shape: {df.shape}")

# ─────────────────────────────────────────────
# 3. CONSUMPTION & MARGIN FEATURES
# ─────────────────────────────────────────────
print("\n" + "=" * 60)
print("STEP 3 — Consumption & margin features")
print("=" * 60)

# Gas consumption ratio — are they a heavy gas user?
df["gas_consumption_ratio"] = df["cons_gas_12m"] / (
    df["cons_12m"] + df["cons_gas_12m"] + 1e-9
)
print("  ✓ gas_consumption_ratio — gas share of total energy consumption")

# Consumption change: last month vs monthly average over 12m
df["monthly_avg_12m"] = df["cons_12m"] / 12
df["cons_last_month_vs_avg"] = df["cons_last_month"] - df["monthly_avg_12m"]
print("  ✓ cons_last_month_vs_avg — last month vs 12m average (deviation)")

# Forecast vs actual ratio: are they consuming more than expected?
df["forecast_vs_actual_ratio"] = df["forecast_cons_12m"] / (df["cons_12m"] + 1e-9)
print("  ✓ forecast_vs_actual_ratio — forecasted vs actual 12m consumption")

# Gross margin per unit of subscribed power
df["margin_per_pow"] = df["margin_gross_pow_ele"] / (df["pow_max"] + 1e-9)
print("  ✓ margin_per_pow — gross power margin per kW subscribed")

# Net vs gross margin ratio (proxy for cost burden)
df["net_gross_margin_ratio"] = df["margin_net_pow_ele"] / (
    df["margin_gross_pow_ele"].abs() + 1e-9
)
print("  ✓ net_gross_margin_ratio — net / gross margin ratio")

# Net margin per product (engagement quality)
df["net_margin_per_product"] = df["net_margin"] / (df["nb_prod_act"] + 1e-9)
print("  ✓ net_margin_per_product — total net margin ÷ active products")

# Drop intermediate helper column
df.drop(columns=["monthly_avg_12m"], inplace=True)

# ─────────────────────────────────────────────
# 4. PRICE SENSITIVITY FEATURES
# ─────────────────────────────────────────────
print("\n" + "=" * 60)
print("STEP 4 — Price sensitivity features")
print("=" * 60)

# Spread between peak and off-peak variable price
# (large spread = customer is exposed to high peak costs)
df["price_spread_peak_offpeak"] = (
    df["forecast_price_energy_peak"] - df["forecast_price_energy_off_peak"]
)
print("  ✓ price_spread_peak_offpeak — peak minus off-peak energy price")

# Ratio of energy vs power component of bill (structure of spend)
df["energy_power_price_ratio"] = df["forecast_price_energy_off_peak"] / (
    df["forecast_price_pow_off_peak"] + 1e-9
)
print("  ✓ energy_power_price_ratio — energy price / power price")

# Estimated annual energy cost (off-peak is dominant for most customers)
df["est_annual_energy_cost"] = (
    df["forecast_price_energy_off_peak"] * df["forecast_cons_12m"]
)
print("  ✓ est_annual_energy_cost — estimated yearly energy cost")

# Meter rental as share of total margin (high ratio = low-value customer)
df["meter_rent_to_margin"] = df["forecast_meter_rent_12m"] / (
    df["net_margin"].abs() + 1e-9
)
print("  ✓ meter_rent_to_margin — meter rental cost / net margin")

# Absolute year-on-year off-peak price change (main price exposure)
df["abs_price_change_offpeak"] = df["var_year_price_off_peak_var"].abs()
print("  ✓ abs_price_change_offpeak — absolute YoY change in off-peak variable price")

# Max 6-month price change across all period types (maximum exposure)
price_6m_cols = [
    "var_6m_price_off_peak_var", "var_6m_price_peak_var",
    "var_6m_price_mid_peak_var", "var_6m_price_off_peak_fix",
    "var_6m_price_peak_fix", "var_6m_price_mid_peak_fix",
]
df["max_6m_price_change"] = df[price_6m_cols].abs().max(axis=1)
print("  ✓ max_6m_price_change — max absolute 6-month price change (any component)")

# Max 1-year price change across all period types
price_yr_cols = [
    "var_year_price_off_peak_var", "var_year_price_peak_var",
    "var_year_price_mid_peak_var", "var_year_price_off_peak_fix",
    "var_year_price_peak_fix", "var_year_price_mid_peak_fix",
]
df["max_year_price_change"] = df[price_yr_cols].abs().max(axis=1)
print("  ✓ max_year_price_change — max absolute 1-year price change (any component)")

# Has any price decreased year-on-year? (price relief flag)
df["has_price_decrease"] = (df[price_yr_cols] < 0).any(axis=1).astype(int)
print("  ✓ has_price_decrease — any price component fell YoY (0/1)")

# ─────────────────────────────────────────────
# 5. CATEGORICAL ENCODING
# ─────────────────────────────────────────────
print("\n" + "=" * 60)
print("STEP 5 — Categorical encoding")
print("=" * 60)

# has_gas: t/f → 1/0
df["has_gas"] = (df["has_gas"] == "t").astype(int)
print("  ✓ has_gas encoded: t→1, f→0")

# channel_sales & origin_up — hashed strings, use frequency encoding
# (rare categories are naturally grouped near 0)
for col in ["channel_sales", "origin_up"]:
    freq = df[col].value_counts(normalize=True)
    df[f"{col}_freq"] = df[col].map(freq)
    print(f"  ✓ {col}_freq — frequency encoding of {col}")

# Churn rate encoding for channel_sales (target encoding with global mean)
global_churn_rate = df["churn"].mean()
churn_by_channel = df.groupby("channel_sales")["churn"].mean()
df["channel_sales_churn_rate"] = df["channel_sales"].map(churn_by_channel).fillna(global_churn_rate)
print("  ✓ channel_sales_churn_rate — historical churn rate per sales channel")

# Drop raw string columns (model cannot use them directly)
df.drop(columns=["channel_sales", "origin_up", "id"], inplace=True)
print("\n  Dropped: channel_sales, origin_up, id (raw strings / identifier)")

# ─────────────────────────────────────────────
# 6. LOG TRANSFORMS FOR SKEWED DISTRIBUTIONS
# ─────────────────────────────────────────────
print("\n" + "=" * 60)
print("STEP 6 — Log transforms (right-skewed consumption/margin columns)")
print("=" * 60)

skewed_cols = [
    "cons_12m", "cons_gas_12m", "cons_last_month",
    "forecast_cons_12m", "pow_max",
    "net_margin", "margin_gross_pow_ele", "margin_net_pow_ele",
    "est_annual_energy_cost",
]

for col in skewed_cols:
    if col in df.columns:
        # log1p handles zeros safely; for negatives use signed log
        if df[col].min() >= 0:
            df[f"log_{col}"] = np.log1p(df[col])
        else:
            df[f"log_{col}"] = np.sign(df[col]) * np.log1p(df[col].abs())
        print(f"  ✓ log_{col}")

# ─────────────────────────────────────────────
# 7. FINAL CHECK & EXPORT
# ─────────────────────────────────────────────
print("\n" + "=" * 60)
print("STEP 7 — Final validation & export")
print("=" * 60)

# Fill any remaining NaNs that arose from division / date parsing
null_counts = df.isnull().sum()
cols_with_nulls = null_counts[null_counts > 0]
if not cols_with_nulls.empty:
    print(f"  Columns with remaining nulls:\n{cols_with_nulls}")
    df.fillna(df.median(numeric_only=True), inplace=True)
    print("  → Filled with column median")
else:
    print("  No remaining nulls ✓")

print(f"\n  Final shape: {df.shape[0]:,} rows × {df.shape[1]} columns")
print(f"  Churn rate preserved: {df['churn'].mean():.4f}")

# Summary of new vs original features
original_features = 44  # columns in input file
new_features = df.shape[1] - original_features
print(f"\n  Net new features created: +{df.shape[1] - original_features}")

# Export
out_path = "engineered_features.csv"
df.to_csv(out_path, index=False)
print(f"\n  Saved → {out_path}")

# ─────────────────────────────────────────────
# 8. FEATURE IMPORTANCE PREVIEW (quick RF)
# ─────────────────────────────────────────────
print("\n" + "=" * 60)
print("STEP 8 — Quick feature importance preview (Random Forest)")
print("=" * 60)

from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import StandardScaler

X = df.drop(columns=["churn"])
y = df["churn"]

# Scale for display only — RF doesn't strictly need it
rf = RandomForestClassifier(n_estimators=100, max_depth=8,
                             class_weight="balanced", random_state=42, n_jobs=-1)
rf.fit(X, y)

importance = pd.Series(rf.feature_importances_, index=X.columns) \
               .sort_values(ascending=False)

print("\n  Top 20 features by importance:")
print(importance.head(20).to_string())

# ─── Plot ───────────────────────────────────────────────────────────────────
plt.rcParams["axes.spines.top"] = False
plt.rcParams["axes.spines.right"] = False

fig, ax = plt.subplots(figsize=(10, 10))
top20 = importance.head(20)
colors = ["#e07b54" if "log_" in c or any(k in c for k in [
    "price", "margin", "cost", "tenure", "days"
]) else "#5b9bd5" for c in top20.index]

ax.barh(top20.index[::-1], top20.values[::-1], color=colors[::-1])
ax.set_xlabel("Feature Importance (Gini)")
ax.set_title("Top 20 Feature Importances — Random Forest\n(orange = engineered feature)",
             fontweight="bold")
plt.tight_layout()
plt.savefig("feature_importance.png", dpi=130, bbox_inches="tight")
plt.show()
print("\n  Chart saved → feature_importance.png")

# ─── Feature category summary ────────────────────────────────────────────────
print("\n" + "=" * 60)
print("FEATURE ENGINEERING SUMMARY")
print("=" * 60)
categories = {
    "Date-derived":       [c for c in df.columns if any(k in c for k in ["tenure", "days", "month", "recently", "ending"])],
    "Consumption":        [c for c in df.columns if "cons" in c and c != "churn"],
    "Margin / Revenue":   [c for c in df.columns if "margin" in c or "cost" in c or "rent" in c],
    "Price sensitivity":  [c for c in df.columns if "price" in c or "peak" in c],
    "Log transforms":     [c for c in df.columns if c.startswith("log_")],
    "Categorical enc.":   [c for c in df.columns if "freq" in c or "churn_rate" in c or c == "has_gas"],
    "Other engineered":   [c for c in df.columns if "ratio" in c or "spread" in c or "per_" in c or "max_" in c or "abs_" in c or "has_price" in c or "forecast_vs" in c],
}
for cat, cols in categories.items():
    print(f"\n  {cat} ({len(cols)}):")
    for c in cols:
        print(f"    • {c}")

print("\n✅  Feature engineering complete.")
