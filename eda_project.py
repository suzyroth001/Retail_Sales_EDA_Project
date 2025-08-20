# eda_project.py
# Retail Sales EDA — complete, polished, and presentation-ready

import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

# -------------------------------
# CONFIG
# -------------------------------
DATASET_1 = "dataset1.csv"
DATASET_2 = "dataset2.csv"
MERGE_LEFT_KEY = "Product Category"   # in dataset1
MERGE_RIGHT_KEY = "Category"          # in dataset2
DATE_COL = "Date"
AMOUNT_COL = "Total Amount"
CUSTOMER_ID_COL = "Customer ID"       # optional
OUTPUT_DIR = "eda_outputs"
os.makedirs(OUTPUT_DIR, exist_ok=True)

# Consistent style
sns.set(context="notebook", style="whitegrid")

def save_fig(name):
    path = os.path.join(OUTPUT_DIR, name)
    plt.tight_layout()
    plt.savefig(path, dpi=300, bbox_inches="tight")
    plt.show()
    print(f"📸 Saved figure -> {path}")

# -------------------------------
# 1) DATA LOADING & CLEANING
# -------------------------------
print("🔹 Loading datasets...")
df1 = pd.read_csv(DATASET_1)
df2 = pd.read_csv(DATASET_2)

print("\nDataset 1 columns:", df1.columns.tolist())
print("Dataset 2 columns:", df2.columns.tolist())

# Merge (left join keeps all rows from sales table)
df = pd.merge(df1, df2, left_on=MERGE_LEFT_KEY, right_on=MERGE_RIGHT_KEY, how="left")

# Handle missing values
df.replace([np.inf, -np.inf], np.nan, inplace=True)
df.fillna(0, inplace=True)

# Date conversion
if DATE_COL in df.columns:
    df[DATE_COL] = pd.to_datetime(df[DATE_COL], errors="coerce")
else:
    raise ValueError(f"Expected a '{DATE_COL}' column for time series analysis.")

# Ensure numeric for key columns
if AMOUNT_COL in df.columns:
    df[AMOUNT_COL] = pd.to_numeric(df[AMOUNT_COL], errors="coerce").fillna(0)
else:
    raise ValueError(f"Expected a '{AMOUNT_COL}' column representing sales amount.")

# Persist cleaned data
clean_path = os.path.join(OUTPUT_DIR, "merged_cleaned_data.csv")
df.to_csv(clean_path, index=False)
print(f"✅ Cleaned & merged data saved -> {clean_path}")

# -------------------------------
# 2) DESCRIPTIVE STATISTICS
# -------------------------------
print("\n📊 DESCRIPTIVE STATISTICS")

numeric_cols = df.select_dtypes(include=[np.number]).columns
desc = df[numeric_cols].describe().T  # mean, std, min, 25%, 50%, 75%, max
desc["median"] = df[numeric_cols].median()
desc = desc[["mean", "median", "std", "min", "25%", "50%", "75%", "max"]]
stats_path = os.path.join(OUTPUT_DIR, "descriptive_statistics.csv")
desc.to_csv(stats_path)
print(desc.round(2))
print(f"📝 Saved descriptive statistics -> {stats_path}")

# Categorical modes (helpful for product/customer attributes)
cat_cols = df.select_dtypes(include="object").columns
modes = {c: (df[c].mode().iat[0] if not df[c].mode().empty else None) for c in cat_cols}
mode_df = pd.DataFrame.from_dict(modes, orient="index", columns=["mode"]).sort_index()
mode_path = os.path.join(OUTPUT_DIR, "categorical_modes.csv")
mode_df.to_csv(mode_path)
print(f"\nMost frequent values (categorical):\n{mode_df}")
print(f"📝 Saved categorical modes -> {mode_path}")

# -------------------------------
# 3) TIME SERIES ANALYSIS
# -------------------------------
print("\n⏱ TIME SERIES ANALYSIS")

# Daily sales
daily = df.groupby(DATE_COL, dropna=True)[AMOUNT_COL].sum().sort_index()

plt.figure(figsize=(12,6))
daily.plot(marker="o", linewidth=1)
plt.title("Total Sales Over Time")
plt.xlabel("Date")
plt.ylabel("Total Amount")
plt.grid(True, linestyle="--", alpha=0.6)
save_fig("timeseries_daily_sales.png")

# Monthly trend (smoother)
monthly = daily.resample("M").sum()
plt.figure(figsize=(12,6))
monthly.plot(marker="o")
plt.title("Monthly Sales Trend")
plt.xlabel("Month")
plt.ylabel("Total Amount")
plt.grid(True, linestyle="--", alpha=0.6)
save_fig("timeseries_monthly_sales.png")

# Weekday pattern (optional but insightful)
weekday_map = {0:"Mon",1:"Tue",2:"Wed",3:"Thu",4:"Fri",5:"Sat",6:"Sun"}
wd = df.dropna(subset=[DATE_COL]).copy()
wd["Weekday"] = wd[DATE_COL].dt.weekday.map(weekday_map)
weekday_sales = wd.groupby("Weekday")[AMOUNT_COL].sum().reindex(["Mon","Tue","Wed","Thu","Fri","Sat","Sun"])

plt.figure(figsize=(8,5))
sns.barplot(x=weekday_sales.index, y=weekday_sales.values)
plt.title("Sales by Weekday")
plt.xlabel("Weekday")
plt.ylabel("Total Amount")
save_fig("sales_by_weekday.png")

# -------------------------------
# 4) CUSTOMER & PRODUCT ANALYSIS
# -------------------------------
print("\n🧑‍🤝‍🧑 CUSTOMER & 🛍 PRODUCT ANALYSIS")

# Top product categories
top_categories = df.groupby(MERGE_LEFT_KEY)[AMOUNT_COL].sum().sort_values(ascending=False).head(10)
plt.figure(figsize=(10,6))
sns.barplot(y=top_categories.index, x=top_categories.values)
plt.title("Top 10 Product Categories by Sales")
plt.xlabel("Total Sales")
plt.ylabel("Product Category")
save_fig("top10_categories.png")

# Top customers (if available)
if CUSTOMER_ID_COL in df.columns:
    top_customers = df.groupby(CUSTOMER_ID_COL)[AMOUNT_COL].sum().sort_values(ascending=False).head(10)
    plt.figure(figsize=(10,6))
    sns.barplot(y=top_customers.index.astype(str), x=top_customers.values)
    plt.title("Top 10 Customers by Purchase Amount")
    plt.xlabel("Total Amount")
    plt.ylabel("Customer ID")
    save_fig("top10_customers.png")

# Simple demographics (if present)
if "Gender" in df.columns:
    plt.figure(figsize=(7,5))
    gender_sales = df.groupby("Gender")[AMOUNT_COL].sum().sort_index()
    sns.barplot(x=gender_sales.index.astype(str), y=gender_sales.values)
    plt.title("Sales by Gender")
    plt.xlabel("Gender"); plt.ylabel("Total Amount")
    save_fig("sales_by_gender.png")

if "Age" in df.columns:
    plt.figure(figsize=(10,5))
    # Age bins for readability
    bins = [0,18,25,35,45,60,120]
    labels = ["<18","18-24","25-34","35-44","45-59","60+"]
    ageb = pd.cut(pd.to_numeric(df["Age"], errors="coerce"), bins=bins, labels=labels, right=False)
    age_sales = df.groupby(ageb)[AMOUNT_COL].sum().reindex(labels)
    sns.barplot(x=age_sales.index.astype(str), y=age_sales.values)
    plt.title("Sales by Age Group")
    plt.xlabel("Age Group"); plt.ylabel("Total Amount")
    save_fig("sales_by_age_group.png")

if "City" in df.columns:
    city_sales = df.groupby("City")[AMOUNT_COL].sum().sort_values(ascending=False).head(10)
    plt.figure(figsize=(10,6))
    sns.barplot(y=city_sales.index.astype(str), x=city_sales.values)
    plt.title("Top Cities by Sales")
    plt.xlabel("Total Amount"); plt.ylabel("City")
    save_fig("sales_by_city.png")

# -------------------------------
# 5) VISUALIZATION — NEAT CORRELATION HEATMAP
# -------------------------------
print("\n🧩 CORRELATION HEATMAP")

corr = df.select_dtypes(include=[np.number]).corr()

# mask upper triangle for a cleaner, non-duplicated view
mask = np.triu(np.ones_like(corr, dtype=bool))

plt.figure(figsize=(12,10))
ax = sns.heatmap(
    corr,
    mask=mask,
    annot=True,
    fmt=".2f",
    cmap="RdYlBu_r",
    center=0,
    linewidths=1,
    linecolor="white",
    cbar_kws={"shrink": .8, "label": "Correlation"},
    annot_kws={"size":10}
)
plt.title("Correlation Heatmap of Numeric Features", fontsize=16)
plt.xticks(rotation=45, ha="right")
plt.yticks(rotation=0)
save_fig("correlation_heatmap.png")

# -------------------------------
# 6) ACTIONABLE RECOMMENDATIONS
# -------------------------------
print("\n✅ RECOMMENDATIONS (auto-generated summary)")

recs = []
# Growth / momentum hint
if len(monthly) >= 3:
    recent = monthly.iloc[-3:].mean()
    prior  = monthly.iloc[:-3].mean() if len(monthly) > 3 else monthly.iloc[-3:].mean()
    if prior and prior != 0:
        growth = ((recent - prior) / abs(prior)) * 100
        if growth > 5:
            recs.append(f"Recent 3-month average sales are trending up by ~{growth:.1f}%. Scale inventory and campaigns accordingly.")
        elif growth < -5:
            recs.append(f"Recent 3-month average sales dipped by ~{abs(growth):.1f}%. Investigate causes (pricing, seasonality, competition).")

# Category focus
if not top_categories.empty:
    top_cat = top_categories.index[0]
    share = top_categories.iloc[0] / top_categories.sum() * 100 if top_categories.sum() else 0
    recs.append(f"Double-down on '{top_cat}' (≈{share:.1f}% of top-10 category revenue) with bundles or cross-sell.")

# Weekday optimization
best_day = weekday_sales.idxmax() if weekday_sales.sum() > 0 else None
if best_day:
    recs.append(f"Run promo launches on **{best_day}**, historically the strongest weekday.")

# Customer strategy
if CUSTOMER_ID_COL in df.columns:
    recs.append("Create a loyalty tier for top 5–10 customers (early access, coupons) to lift repeat purchases.")

# Inventory/correlation hint
if corr.shape[0] >= 2:
    # find strong absolute correlations (excluding diagonal)
    strong = (corr.where(~np.eye(corr.shape[0], dtype=bool)).abs() >= 0.7).stack()
    if strong.any():
        recs.append("Leverage strongly correlated metrics for forecasting and inventory planning; avoid over-indexing on single KPIs.")

# Generic best practices
recs.append("Use monthly forecasting (e.g., moving average) for procurement and staffing.")
recs.append("Standardize data capture (dates, IDs, categories) to reduce missing/dirty records.")

# Print and save
for i, r in enumerate(recs, 1):
    print(f"{i}. {r}")

with open(os.path.join(OUTPUT_DIR, "recommendations.txt"), "w", encoding="utf-8") as f:
    for i, r in enumerate(recs, 1):
        f.write(f"{i}. {r}\n")
print(f"🗒 Saved recommendations -> {os.path.join(OUTPUT_DIR, 'recommendations.txt')}")

print("\n🎉 EDA complete. All figures and reports are in:", OUTPUT_DIR)
