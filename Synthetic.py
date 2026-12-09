#!/usr/bin/env python
# coding: utf-8

# ## Synthetic
# 
# null

# Cell 1: Configuration

# In[1]:


from pathlib import Path
import numpy as np
import pandas as pd
from pyspark.sql import functions as F
from pyspark.sql.window import Window

# Reproducibility & horizon
SEED = 42
START_DATE = "2021-01-01"
END_DATE = "2025-12-01"   # 60 continuous months (5 years)
TXNS_PER_CELL = 1         # 6 countries x 4 segments x 5 categories x 60 months = 7,200 rows
BRONZE_DIR = Path("/lakehouse/default/Files/bronze")
BRONZE_DIR.mkdir(parents=True, exist_ok=True)

# Dimension parameters (TM / Credence enterprise & digital services)
GEOGRAPHY = [
    ("APAC", "Malaysia", 1.15, 0.015),
    ("APAC", "Singapore", 1.10, 0.018),
    ("EMEA", "United Kingdom", 1.00, 0.010),
    ("EMEA", "Germany", 1.05, 0.012),
    ("North America", "United States", 1.35, 0.016),
    ("North America", "Canada", 0.90, 0.011),
]

SEGMENTS = {
    "Enterprise":  {"scale": 1.65, "discount_mean": 0.08, "q4_boost": 0.14},
    "Government":  {"scale": 1.40, "discount_mean": 0.05, "q4_boost": 0.20},
    "SME":         {"scale": 0.85, "discount_mean": 0.06, "q4_boost": 0.08},
    "Consumer":    {"scale": 0.55, "discount_mean": 0.04, "q4_boost": 0.10},
}

PRODUCTS = {
    "Cloud Services": {
        "service_line": "Digital & Cloud",
        "unit_of_measure": "Cloud Compute Packs",
        "base_price": 420.0, "base_units": 38, "annual_growth": 0.14,
        "cogs_ratio": 0.38, "opex_ratio": 0.19, "mkt_ratio": 0.09,
    },
    "Cybersecurity": {
        "service_line": "Digital & Cloud",
        "unit_of_measure": "Protected Nodes",
        "base_price": 510.0, "base_units": 26, "annual_growth": 0.16,
        "cogs_ratio": 0.32, "opex_ratio": 0.21, "mkt_ratio": 0.10,
    },
    "Connectivity & Broadband": {
        "service_line": "Core Telecom",
        "unit_of_measure": "Active Circuits",
        "base_price": 180.0, "base_units": 95, "annual_growth": 0.05,
        "cogs_ratio": 0.48, "opex_ratio": 0.18, "mkt_ratio": 0.06,
    },
    "Data Centre": {
        "service_line": "Infrastructure",
        "unit_of_measure": "Server Racks",
        "base_price": 680.0, "base_units": 24, "annual_growth": 0.11,
        "cogs_ratio": 0.52, "opex_ratio": 0.20, "mkt_ratio": 0.05,
    },
    "Managed IT & Analytics": {
        "service_line": "Digital & Cloud",
        "unit_of_measure": "Managed Instances",
        "base_price": 460.0, "base_units": 30, "annual_growth": 0.13,
        "cogs_ratio": 0.42, "opex_ratio": 0.20, "mkt_ratio": 0.08,
    },
}

print("Configuration loaded.")


# Cell 2: Bronze Layer — Generate Raw Synthetic Data

# In[2]:


def seasonal_multiplier(month: int, q4_boost: float) -> float:
    wave = 1.0 + 0.06 * np.sin(2 * np.pi * (month - 3) / 12.0)
    if month in (1, 2):
        wave *= 0.93
    elif month in (11, 12):
        wave *= (1.0 + q4_boost)
    return float(wave)


def generate_baseline_data() -> pd.DataFrame:
    rng = np.random.default_rng(SEED)
    months = pd.date_range(START_DATE, END_DATE, freq="MS")
    records = []
    txn_counter = 1

    for m_idx, month_start in enumerate(months):
        year = month_start.year
        month = month_start.month
        quarter = f"Q{(month - 1) // 3 + 1}"
        year_month = month_start.strftime("%Y-%m")
        days_in_month = month_start.days_in_month
        t_years = m_idx / 12.0
        macro_factor = 1.0 + 0.025 * np.sin(2 * np.pi * t_years / 3.5)

        for region, country, geo_scale, geo_growth in GEOGRAPHY:
            for segment, seg_cfg in SEGMENTS.items():
                season_mult = seasonal_multiplier(month, seg_cfg["q4_boost"])

                for product, prod_cfg in PRODUCTS.items():
                    for _ in range(TXNS_PER_CELL):
                        day = int(rng.integers(1, days_in_month + 1))
                        order_date = pd.Timestamp(year=year, month=month, day=day)

                        total_growth = prod_cfg["annual_growth"] + geo_growth
                        growth_mult = (1.0 + total_growth) ** t_years
                        price_inflation = (1.025) ** t_years

                        expected_units = (
                            prod_cfg["base_units"]
                            * geo_scale
                            * seg_cfg["scale"]
                            * growth_mult
                            * season_mult
                            * macro_factor
                            / TXNS_PER_CELL
                        )
                        expected_price = prod_cfg["base_price"] * price_inflation
                        expected_net_rev = expected_units * expected_price * (1.0 - seg_cfg["discount_mean"])

                        # Anomaly #1: Q4 2024 Cloud Services campaign push
                        mkt_campaign_mult = 1.25 if (year == 2024 and quarter == "Q4" and product == "Cloud Services") else 1.0
                        mkt_noise = rng.normal(1.0, 0.08)
                        marketing_spend = max(
                            50.0,
                            round(expected_net_rev * prod_cfg["mkt_ratio"] * mkt_campaign_mult * mkt_noise, 2),
                        )

                        mkt_lift = 1.0 + 0.22 * ((mkt_campaign_mult * mkt_noise) - 1.0)
                        units_sold = max(1, int(round(expected_units * mkt_lift * rng.normal(1.0, 0.065))))
                        unit_price = round(expected_price * rng.normal(1.0, 0.02), 2)

                        gross_revenue = round(units_sold * unit_price, 2)
                        discount_rate = float(np.clip(rng.normal(seg_cfg["discount_mean"], 0.015), 0.0, 0.20))
                        discount_amount = round(gross_revenue * discount_rate, 2)
                        revenue = round(gross_revenue - discount_amount, 2)

                        cogs_eff = max(0.20, prod_cfg["cogs_ratio"] - 0.004 * t_years)
                        cogs_rate = float(np.clip(rng.normal(cogs_eff, 0.025), 0.15, 0.75))
                        direct_cost = round(revenue * cogs_rate, 2)
                        gross_profit = round(revenue - direct_cost, 2)

                        # Anomaly #2: Q3 2023 Data Centre energy/infra OpEx spike
                        opex_shock = 1.22 if (year == 2023 and quarter == "Q3" and product == "Data Centre") else 1.0
                        opex_rate = float(np.clip(rng.normal(prod_cfg["opex_ratio"], 0.02), 0.08, 0.45))
                        operating_expense = round(revenue * opex_rate * opex_shock, 2)

                        net_profit = round(gross_profit - operating_expense - marketing_spend, 2)

                        non_cash_dep = revenue * 0.035
                        wc_shift = revenue * rng.normal(0.01, 0.03)
                        operating_cash_flow = round(net_profit + non_cash_dep - wc_shift, 2)
                        sales_target = round(expected_net_rev * rng.uniform(1.01, 1.05), 2)

                        records.append({
                            "transaction_id": f"TXN-{year}-{txn_counter:05d}",
                            "order_date": order_date.strftime("%Y-%m-%d"),
                            "year": year,
                            "quarter": quarter,
                            "month": month,
                            "year_month": year_month,
                            "region": region,
                            "country": country,
                            "customer_segment": segment,
                            "product_category": product,
                            "units_sold": units_sold,
                            "unit_price": unit_price,
                            "gross_revenue": gross_revenue,
                            "discount_amount": discount_amount,
                            "revenue": revenue,
                            "direct_cost": direct_cost,
                            "gross_profit": gross_profit,
                            "operating_expense": operating_expense,
                            "marketing_spend": marketing_spend,
                            "net_profit": net_profit,
                            "operating_cash_flow": operating_cash_flow,
                            "sales_target": sales_target,
                        })
                        txn_counter += 1

    return pd.DataFrame(records)


def inject_bronze_defects(df: pd.DataFrame) -> pd.DataFrame:
    rng = np.random.default_rng(SEED + 100)
    bronze = df.copy()
    n = len(bronze)

    # 1. Inject ~1% missing values
    for col in ("marketing_spend", "operating_expense"):
        null_idx = rng.choice(n, size=int(0.01 * n), replace=False)
        bronze.loc[null_idx, col] = np.nan

    # 2. Inject ~2% whitespace & casing inconsistencies
    messy_region_idx = rng.choice(n, size=int(0.02 * n), replace=False)
    bronze.loc[messy_region_idx, "region"] = " " + bronze.loc[messy_region_idx, "region"].str.lower() + " "

    messy_prod_idx = rng.choice(n, size=int(0.02 * n), replace=False)
    bronze.loc[messy_prod_idx, "product_category"] = bronze.loc[messy_prod_idx, "product_category"].str.upper()

    # 3. Append ~1% duplicates and shuffle
    dupes = bronze.sample(frac=0.01, random_state=SEED)
    bronze = pd.concat([bronze, dupes], ignore_index=True)
    return bronze.sample(frac=1.0, random_state=SEED).reset_index(drop=True)


# Execute Bronze ingestion
baseline_df = generate_baseline_data()
bronze_df = inject_bronze_defects(baseline_df)

bronze_csv_path = BRONZE_DIR / "bronze_business_finance_raw.csv"
bronze_df.to_csv(bronze_csv_path, index=False)

# Also register as a Bronze Delta table in Lakehouse
spark.createDataFrame(bronze_df).write.mode("overwrite").format("delta").saveAsTable("bronze_business_finance_raw")

print(f"BRONZE READY: {len(bronze_df):,} raw rows written to:")
print(f"  - CSV   : {bronze_csv_path}")
print(f"  - Table : bronze_business_finance_raw")
print(f"  - Nulls : marketing_spend={bronze_df['marketing_spend'].isna().sum()}, operating_expense={bronze_df['operating_expense'].isna().sum()}")


# Cell 3: Silver Layer — PySpark Cleaning, Imputation & Reconciliation

# In[3]:


# 1. Read raw Bronze CSV from OneLake
df_bronze = (
    spark.read
    .option("header", "true")
    .option("inferSchema", "true")
    .csv("Files/bronze/bronze_business_finance_raw.csv")
)

bronze_count = df_bronze.count()

# 2. Deduplicate on transaction_id
df_silver = df_bronze.dropDuplicates(["transaction_id"])

# 3. Trim & standardize region and product_category casing
df_silver = (
    df_silver
    .withColumn("region", F.trim(F.col("region")))
    .withColumn(
        "region",
        F.when(F.lower(F.col("region")) == "apac", "APAC")
         .when(F.lower(F.col("region")) == "emea", "EMEA")
         .when(F.lower(F.col("region")) == "north america", "North America")
         .otherwise(F.col("region"))
    )
    .withColumn("product_category", F.trim(F.col("product_category")))
    .withColumn(
        "product_category",
        F.when(F.lower(F.col("product_category")) == "cloud services", "Cloud Services")
         .when(F.lower(F.col("product_category")) == "cybersecurity", "Cybersecurity")
         .when(F.lower(F.col("product_category")) == "connectivity & broadband", "Connectivity & Broadband")
         .when(F.lower(F.col("product_category")) == "data centre", "Data Centre")
         .when(F.lower(F.col("product_category")) == "managed it & analytics", "Managed IT & Analytics")
         .otherwise(F.col("product_category"))
    )
)

# 4. Compute category average cost-to-revenue ratios as fallback for rare double-null rows
cat_ratios = (
    df_silver.groupBy("product_category")
    .agg(
        F.avg(F.col("marketing_spend") / F.col("revenue")).alias("avg_mkt_ratio"),
        F.avg(F.col("operating_expense") / F.col("revenue")).alias("avg_opex_ratio"),
    )
)
df_silver = df_silver.join(cat_ratios, on="product_category", how="left")

# 5. Impute missing expenses: exact accounting identity first, category ratio fallback second
df_silver = (
    df_silver
    .withColumn(
        "marketing_spend",
        F.when(
            F.col("marketing_spend").isNull() & F.col("operating_expense").isNotNull(),
            F.round(F.col("gross_profit") - F.col("operating_expense") - F.col("net_profit"), 2)
        ).when(
            F.col("marketing_spend").isNull(),
            F.round(F.col("revenue") * F.col("avg_mkt_ratio"), 2)
        ).otherwise(F.col("marketing_spend"))
    )
    .withColumn(
        "operating_expense",
        F.when(
            F.col("operating_expense").isNull() & F.col("marketing_spend").isNotNull(),
            F.round(F.col("gross_profit") - F.col("marketing_spend") - F.col("net_profit"), 2)
        ).when(
            F.col("operating_expense").isNull(),
            F.round(F.col("revenue") * F.col("avg_opex_ratio"), 2)
        ).otherwise(F.col("operating_expense"))
    )
    .drop("avg_mkt_ratio", "avg_opex_ratio")
)

# 6. Cast date types and enforce exact P&L identities
df_silver = (
    df_silver
    .withColumn("order_date", F.to_date("order_date", "yyyy-MM-dd"))
    .withColumn("revenue", F.round(F.col("gross_revenue") - F.col("discount_amount"), 2))
    .withColumn("gross_profit", F.round(F.col("revenue") - F.col("direct_cost"), 2))
    .withColumn("net_profit", F.round(F.col("gross_profit") - F.col("operating_expense") - F.col("marketing_spend"), 2))
)

# 7. Save curated Silver Delta table
df_silver.write.mode("overwrite").format("delta").saveAsTable("silver_business_finance")

# Verification
silver_count = df_silver.count()
null_check = df_silver.filter(F.col("marketing_spend").isNull() | F.col("operating_expense").isNull()).count()

print("=== SILVER LAYER VERIFIED ===")
print(f"Bronze rows -> Silver rows : {bronze_count:,} -> {silver_count:,} (removed {bronze_count - silver_count:,} duplicates)")
print(f"Remaining nulls            : {null_check}")
print(f"Distinct regions           : {[r['region'] for r in df_silver.select('region').distinct().collect()]}")
print(f"Distinct categories        : {[r['product_category'] for r in df_silver.select('product_category').distinct().collect()]}")


# Cell 4: Gold Layer — Star Schema Modeling

# In[4]:


df = spark.table("silver_business_finance")

# 1. dim_date (full continuous daily calendar 2021-2026 so 2026 forecasts join cleanly)
all_dates = pd.date_range("2021-01-01", "2026-12-31", freq="D")
dim_date_pdf = pd.DataFrame({
    "date_key": all_dates.strftime("%Y%m%d").astype(int),
    "order_date": all_dates.strftime("%Y-%m-%d"),
    "year": all_dates.year,
    "quarter": "Q" + all_dates.quarter.astype(str),
    "month": all_dates.month,
    "month_name": all_dates.strftime("%B"),
    "year_month": all_dates.strftime("%Y-%m"),
    "is_forecast_year": all_dates.year == 2026,
})
dim_date = spark.createDataFrame(dim_date_pdf).withColumn("order_date", F.to_date("order_date", "yyyy-MM-dd"))

# 2. dim_geography
dim_geo = (
    df.select("region", "country").distinct()
    .withColumn("geo_id", F.row_number().over(Window.orderBy("region", "country")))
    .select("geo_id", "region", "country")
)

# 3. dim_segment
dim_seg = (
    df.select("customer_segment").distinct()
    .withColumn("segment_id", F.row_number().over(Window.orderBy("customer_segment")))
    .select("segment_id", "customer_segment")
)

# 4. dim_product (enriched with service_line and unit_of_measure)
dim_prod_pdf = pd.DataFrame([
    (i + 1, name, cfg["service_line"], cfg["unit_of_measure"])
    for i, (name, cfg) in enumerate(PRODUCTS.items())
], columns=["product_id", "product_category", "service_line", "unit_of_measure"])
dim_prod = spark.createDataFrame(dim_prod_pdf)

# 5. fact_finance
fact_finance = (
    df.join(dim_date.select("date_key", "order_date"), on="order_date", how="left")
      .join(dim_geo, on=["region", "country"], how="left")
      .join(dim_seg, on="customer_segment", how="left")
      .join(dim_prod.select("product_id", "product_category"), on="product_category", how="left")
      .select(
          "transaction_id", "date_key", "geo_id", "segment_id", "product_id",
          "units_sold", "unit_price", "gross_revenue", "discount_amount",
          "revenue", "direct_cost", "gross_profit", "operating_expense",
          "marketing_spend", "net_profit", "operating_cash_flow", "sales_target"
      )
)

# Save all Gold Delta tables
gold_tables = {
    "dim_date": dim_date,
    "dim_geography": dim_geo,
    "dim_segment": dim_seg,
    "dim_product": dim_prod,
    "fact_finance": fact_finance,
}

print("=== GOLD LAYER TABLES SAVED ===")
for name, tbl in gold_tables.items():
    tbl.write.mode("overwrite").format("delta").saveAsTable(name)
    print(f"  - {name:<16}: {tbl.count():,} rows")


# Cell 5: Predictive Modeling — Holt-Winters Validation (2021–2024 Train vs. 2025 Test)

# In[5]:


# Note: statsmodels is pre-installed in Microsoft Fabric Spark runtimes.
# If your custom environment lacks it, run `# The command is not a standard IPython magic command. It is designed for use within Fabric notebooks only.
# %pip install statsmodels` in a cell above.
from statsmodels.tsa.holtwinters import ExponentialSmoothing
from sklearn.metrics import mean_absolute_error, root_mean_squared_error

# Query monthly totals directly from Gold Star Schema
monthly_sdf = spark.sql("""
    SELECT
        d.year_month,
        p.product_category,
        SUM(f.revenue) AS revenue,
        SUM(f.net_profit) AS net_profit
    FROM fact_finance f
    JOIN dim_date d ON f.date_key = d.date_key
    JOIN dim_product p ON f.product_id = p.product_id
    GROUP BY d.year_month, p.product_category
    ORDER BY d.year_month, p.product_category
""")
monthly_pdf = monthly_sdf.toPandas()
monthly_pdf["month_date"] = pd.to_datetime(monthly_pdf["year_month"] + "-01")


def evaluate_holt_winters(series: pd.Series, label: str):
    series = series.asfreq("MS")
    train = series.loc[:"2024-12-01"]   # 48 months
    test = series.loc["2025-01-01":]    # 12 months

    seasonal_type = "mul" if (train > 0).all() else "add"
    model = ExponentialSmoothing(
        train,
        trend="add",
        seasonal=seasonal_type,
        seasonal_periods=12,
        initialization_method="estimated",
    ).fit(optimized=True)

    preds = model.forecast(len(test))
    mae = mean_absolute_error(test, preds)
    rmse = root_mean_squared_error(test, preds)
    mape = np.mean(np.abs((test - preds) / test)) * 100

    return {
        "slice": label,
        "mae": round(mae, 2),
        "rmse": round(rmse, 2),
        "mape_pct": round(mape, 2),
        "train": train,
        "test": test,
        "test_preds": preds,
    }


# 1. Company-wide total evaluation
total_ts = monthly_pdf.groupby("month_date")[["revenue", "net_profit"]].sum()
rev_eval = evaluate_holt_winters(total_ts["revenue"], "All Categories — Revenue")
np_eval = evaluate_holt_winters(total_ts["net_profit"], "All Categories — Net Profit")

# 2. Per-product-category revenue evaluation
eval_rows = [rev_eval, np_eval]
for cat, grp in monthly_pdf.groupby("product_category"):
    cat_ts = grp.set_index("month_date")["revenue"].sort_index()
    eval_rows.append(evaluate_holt_winters(cat_ts, f"{cat} — Revenue"))

eval_summary = pd.DataFrame([
    {"Slice": r["slice"], "MAE ($)": r["mae"], "RMSE ($)": r["rmse"], "MAPE (%)": r["mape_pct"]}
    for r in eval_rows
])

print("=== HOLT-WINTERS 2025 HOLDOUT EVALUATION (Train: 2021-2024 | Test: 2025) ===")
print(eval_summary.to_string(index=False))


# Cell 6: Predictive Modeling — Generate 2026 Forecasts & Save to Gold Table

# In[6]:


def fit_and_forecast_2026(series: pd.Series, horizon: int = 12):
    series = series.asfreq("MS")
    seasonal_type = "mul" if (series > 0).all() else "add"

    fit = ExponentialSmoothing(
        series,
        trend="add",
        seasonal=seasonal_type,
        seasonal_periods=12,
        initialization_method="estimated",
    ).fit(optimized=True)

    fc = fit.forecast(horizon)
    resid_std = float(fit.resid.std(ddof=1))
    # Uncertainty widens slightly over the 12-month horizon
    steps = np.sqrt(np.arange(1, horizon + 1))
    margin = 1.96 * resid_std * (0.65 + 0.35 * steps / steps[-1])

    return fc, fc - margin, fc + margin


# Map 2025 test MAPE per slice for governance metadata
mape_lookup = {r["slice"]: r["mape_pct"] for r in eval_rows}

forecast_records = []
forecast_dates = pd.date_range("2026-01-01", periods=12, freq="MS")

# Build forecasts for Total + each Product Category
slices = [("All Categories", total_ts)] + [
    (cat, grp.set_index("month_date")[["revenue", "net_profit"]].sort_index())
    for cat, grp in monthly_pdf.groupby("product_category")
]

for slice_name, ts_df in slices:
    rev_fc, rev_lo, rev_hi = fit_and_forecast_2026(ts_df["revenue"], 12)
    np_fc, np_lo, np_hi = fit_and_forecast_2026(ts_df["net_profit"], 12)

    for dt in forecast_dates:
        forecast_records.append({
            "date_key": int(dt.strftime("%Y%m%d")),
            "forecast_month": dt.strftime("%Y-%m-%d"),
            "year": dt.year,
            "quarter": f"Q{(dt.month - 1) // 3 + 1}",
            "month": dt.month,
            "year_month": dt.strftime("%Y-%m"),
            "product_category": slice_name,
            "forecast_revenue": round(float(rev_fc.loc[dt]), 2),
            "revenue_lower_95": round(float(rev_lo.loc[dt]), 2),
            "revenue_upper_95": round(float(rev_hi.loc[dt]), 2),
            "forecast_net_profit": round(float(np_fc.loc[dt]), 2),
            "net_profit_lower_95": round(float(np_lo.loc[dt]), 2),
            "net_profit_upper_95": round(float(np_hi.loc[dt]), 2),
            "model_name": "Holt-Winters (Add Trend, Mul Seasonal)",
            "holdout_2025_mape_pct": mape_lookup.get(f"{slice_name} — Revenue", np.nan),
        })

forecast_pdf = pd.DataFrame(forecast_records)

# Write 2026 forecast to Gold Delta table
forecast_sdf = (
    spark.createDataFrame(forecast_pdf)
    .withColumn("forecast_month", F.to_date("forecast_month", "yyyy-MM-dd"))
)
forecast_sdf.write.mode("overwrite").format("delta").saveAsTable("gold_holt_winters_forecast")

print(f"GOLD FORECAST READY: {len(forecast_pdf)} monthly rows saved to 'gold_holt_winters_forecast'")
print("\n--- 2026 Company-Wide Forecast Preview ---")
print(
    forecast_pdf[forecast_pdf["product_category"] == "All Categories"][
        ["year_month", "forecast_revenue", "revenue_lower_95", "revenue_upper_95", "forecast_net_profit"]
    ].to_string(index=False)
)


# Cell 7: Visualization — Historical Actuals, 2025 Validation & 2026 Forecast

# In[7]:


import matplotlib.pyplot as plt
import matplotlib.ticker as mtick

fig, axes = plt.subplots(2, 1, figsize=(13, 9), gridspec_kw={"height_ratios": [1.2, 1]})

# --- Panel 1: Company-Wide Revenue (Actual + 2025 Test + 2026 Forecast) ---
ax = axes[0]
tot_fc = forecast_pdf[forecast_pdf["product_category"] == "All Categories"].copy()
tot_fc["month_date"] = pd.to_datetime(tot_fc["forecast_month"])

ax.plot(rev_eval["train"].index, rev_eval["train"].values, label="Historical Train (2021–2024)", color="#1f77b4", linewidth=2)
ax.plot(rev_eval["test"].index, rev_eval["test"].values, label="Actual 2025 (Holdout)", color="#2ca02c", linewidth=2)
ax.plot(rev_eval["test_preds"].index, rev_eval["test_preds"].values, label=f"2025 Backtest Forecast (MAPE: {rev_eval['mape_pct']}%)", color="#ff7f0e", linestyle="--", linewidth=2)
ax.plot(tot_fc["month_date"], tot_fc["forecast_revenue"], label="2026 Holt-Winters Forecast", color="#d62728", linewidth=2.2)
ax.fill_between(
    tot_fc["month_date"],
    tot_fc["revenue_lower_95"],
    tot_fc["revenue_upper_95"],
    color="#d62728", alpha=0.15, label="95% Confidence Interval"
)

ax.set_title("Monthly Total Revenue: Historical Actuals, 2025 Validation & 2026 Holt-Winters Forecast", fontsize=12, fontweight="bold")
ax.yaxis.set_major_formatter(mtick.StrMethodFormatter("${x:,.0f}"))
ax.grid(True, linestyle=":", alpha=0.6)
ax.legend(loc="upper left", ncol=2, fontsize=9)

# --- Panel 2: 2026 Monthly Revenue Forecast by Product Category ---
ax2 = axes[1]
cat_fc = forecast_pdf[forecast_pdf["product_category"] != "All Categories"].copy()
cat_fc["month_date"] = pd.to_datetime(cat_fc["forecast_month"])

for cat, grp in cat_fc.groupby("product_category"):
    ax2.plot(grp["month_date"], grp["forecast_revenue"], marker="o", linewidth=2, label=cat)

ax2.set_title("2026 Monthly Revenue Forecast by Product Category", fontsize=12, fontweight="bold")
ax2.yaxis.set_major_formatter(mtick.StrMethodFormatter("${x:,.0f}"))
ax2.grid(True, linestyle=":", alpha=0.6)
ax2.legend(loc="upper left", ncol=3, fontsize=9)

plt.tight_layout()
plt.show()

