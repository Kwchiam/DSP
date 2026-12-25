#!/usr/bin/env python
# coding: utf-8

# ## Synthetic
# 
# null

# Cell 1: Configuration

# In[2]:


# Cell 1: Configuration & Enterprise Galaxy Schema Master Data

from pathlib import Path
import numpy as np
import pandas as pd
from pyspark.sql import functions as F
from pyspark.sql.window import Window

# Reproducibility & horizon
SEED = 42
START_DATE = "2021-01-01"
END_DATE = "2025-12-01"   # 60 continuous months (5 years)
BRONZE_DIR = Path("/lakehouse/default/Files/bronze")
BRONZE_DIR.mkdir(parents=True, exist_ok=True)

# 1. Geography & Legal Subsidiary Entities (TM / Credence MYR Reporting)
GEOGRAPHY = [
    (1, "APAC",          "Malaysia",       "TM Malaysia Sdn Bhd",  1.15, 0.015),
    (2, "APAC",          "Singapore",      "Credence SG Pte Ltd",  1.10, 0.018),
    (3, "EMEA",          "United Kingdom", "TM UK Enterprise Ltd", 1.00, 0.010),
    (4, "EMEA",          "Germany",        "TM DACH GmbH",         1.05, 0.012),
    (5, "North America", "United States",  "Credence US Inc.",     1.35, 0.016),
    (6, "North America", "Canada",         "TM Canada Corp.",      0.90, 0.011),
]

# 2. Customer Segments
SEGMENTS = {
    "Enterprise": {"id": 1, "scale": 1.65, "discount_mean": 0.08, "q4_boost": 0.14},
    "Government": {"id": 2, "scale": 1.40, "discount_mean": 0.05, "q4_boost": 0.20},
    "SME":        {"id": 3, "scale": 0.85, "discount_mean": 0.06, "q4_boost": 0.08},
    "Consumer":   {"id": 4, "scale": 0.55, "discount_mean": 0.04, "q4_boost": 0.10},
}

# 3. Commercial Sales Channels (Asymmetric dimension: joins only to fact_sales)
CHANNELS = [
    (1, "Direct Enterprise",  0.030),
    (2, "Partner & Reseller", 0.075),
    (3, "Digital Self-Serve", 0.015),
    (4, "Government Tender",  0.020),
]

SEGMENT_CHANNEL_PROBS = {
    "Enterprise": [0.60, 0.30, 0.10, 0.00],
    "Government": [0.25, 0.15, 0.00, 0.60],
    "SME":        [0.20, 0.45, 0.35, 0.00],
    "Consumer":   [0.05, 0.25, 0.70, 0.00],
}

# 4. Product Portfolio & Mapped Cost Centers
PRODUCTS = {
    "Cloud Services": {
        "id": 1, "service_line": "Digital & Cloud", "unit_of_measure": "Cloud Compute Packs",
        "base_price": 420.0, "base_units": 38, "annual_growth": 0.14,
        "cogs_ratio": 0.38, "opex_ratio": 0.19, "mkt_ratio": 0.09,
        "cost_center_code": "CC-101", "rev_recurring_share": 0.75,
    },
    "Cybersecurity": {
        "id": 2, "service_line": "Digital & Cloud", "unit_of_measure": "Protected Nodes",
        "base_price": 510.0, "base_units": 26, "annual_growth": 0.16,
        "cogs_ratio": 0.32, "opex_ratio": 0.21, "mkt_ratio": 0.10,
        "cost_center_code": "CC-102", "rev_recurring_share": 0.80,
    },
    "Connectivity & Broadband": {
        "id": 3, "service_line": "Core Telecom", "unit_of_measure": "Active Circuits",
        "base_price": 180.0, "base_units": 95, "annual_growth": 0.05,
        "cogs_ratio": 0.48, "opex_ratio": 0.18, "mkt_ratio": 0.06,
        "cost_center_code": "CC-201", "rev_recurring_share": 0.85,
    },
    "Data Centre": {
        "id": 4, "service_line": "Infrastructure", "unit_of_measure": "Server Racks",
        "base_price": 680.0, "base_units": 24, "annual_growth": 0.11,
        "cogs_ratio": 0.52, "opex_ratio": 0.20, "mkt_ratio": 0.05,
        "cost_center_code": "CC-202", "rev_recurring_share": 0.70,
    },
    "Managed IT & Analytics": {
        "id": 5, "service_line": "Digital & Cloud", "unit_of_measure": "Managed Instances",
        "base_price": 460.0, "base_units": 30, "annual_growth": 0.13,
        "cogs_ratio": 0.42, "opex_ratio": 0.20, "mkt_ratio": 0.08,
        "cost_center_code": "CC-103", "rev_recurring_share": 0.65,
    },
}

# 5. Organizational Cost Centers (joins to fact_gl_entries & fact_budget)
COST_CENTERS = [
    (1, "CC-101", "Cloud Engineering",      "Credence Digital",  "Revenue-Generating"),
    (2, "CC-102", "Cyber Defence Ops",      "Credence Digital",  "Revenue-Generating"),
    (3, "CC-103", "Managed Analytics",      "Credence Digital",  "Revenue-Generating"),
    (4, "CC-201", "Network Operations",     "TM One Enterprise", "Revenue-Generating"),
    (5, "CC-202", "Data Centre Facilities", "Core Infra",        "Revenue-Generating"),
    (6, "CC-301", "Growth Marketing",       "Commercial HQ",     "Shared Commercial"),
    (7, "CC-401", "Group Finance & Legal",  "Group Corporate",   "Corporate Overhead"),
]

# 6. Chart of Accounts Hierarchy (joins to fact_gl_entries & fact_budget)
CHART_OF_ACCOUNTS = [
    # (account_id, account_code, account_name, account_category, account_type, statement_type, pnl_sign)
    (1,  "4100", "Subscription & Recurring Revenue", "Operating Revenue",  "Revenue",       "Income Statement",  1),
    (2,  "4200", "Usage & Project Revenue",          "Operating Revenue",  "Revenue",       "Income Statement",  1),
    (3,  "4900", "Sales Discounts & Rebates",        "Contra-Revenue",     "Revenue",       "Income Statement", -1),
    (4,  "5100", "Cloud & Network Direct Costs",     "Cost of Goods Sold", "COGS",          "Income Statement", -1),
    (5,  "5200", "Data Centre Power & Cooling",      "Cost of Goods Sold", "COGS",          "Income Statement", -1),
    (6,  "6100", "Staff Salaries & Benefits",        "Operating Expense",  "OpEx",          "Income Statement", -1),
    (7,  "6200", "Digital & Campaign Marketing",     "Operating Expense",  "OpEx",          "Income Statement", -1),
    (8,  "6300", "IT Infrastructure & Licensing",    "Operating Expense",  "OpEx",          "Income Statement", -1),
    (9,  "6400", "Corporate Legal & Admin",          "Overhead",           "OpEx",          "Income Statement", -1),
    (10, "7100", "Depreciation & Amortization",      "Non-Cash Expense",   "Non-Operating", "Income Statement", -1),
    (11, "8100", "Working Capital Adjustments",      "Cash Flow Bridge",   "Cash Flow",     "Cash Flow",        -1),
]

print(
    f"Configuration loaded: {len(GEOGRAPHY)} geos, {len(PRODUCTS)} products, "
    f"{len(CHANNELS)} channels, {len(COST_CENTERS)} cost centers, {len(CHART_OF_ACCOUNTS)} CoA accounts."
)


# Cell 2: Bronze Layer — Generate Raw Synthetic Data

# In[2]:


# Cell 2: Bronze Layer — Generate Raw Sales, General Ledger (CoA) & Monthly Budget Feeds

def seasonal_multiplier(month: int, q4_boost: float) -> float:
    wave = 1.0 + 0.06 * np.sin(2 * np.pi * (month - 3) / 12.0)
    if month in (1, 2):
        wave *= 0.93
    elif month in (11, 12):
        wave *= (1.0 + q4_boost)
    return float(wave)


def generate_multi_fact_data():
    rng = np.random.default_rng(SEED)
    months = pd.date_range(START_DATE, END_DATE, freq="MS")

    sales_rows = []
    gl_rows = []
    budget_rows = []

    sale_counter = 1
    gl_counter = 1
    budget_counter = 1

    chan_names = [c[1] for c in CHANNELS]
    chan_comm = {c[1]: c[2] for c in CHANNELS}

    for m_idx, month_start in enumerate(months):
        year = month_start.year
        month = month_start.month
        quarter = f"Q{(month - 1) // 3 + 1}"
        month_end = month_start + pd.offsets.MonthEnd(0)
        days_in_month = month_start.days_in_month
        t_years = m_idx / 12.0
        macro_factor = 1.0 + 0.025 * np.sin(2 * np.pi * t_years / 3.5)

        post_date = month_end.strftime("%Y-%m-%d")
        budget_date = month_start.strftime("%Y-%m-%d")

        for _, region, country, _, geo_scale, geo_growth in GEOGRAPHY:
            geo_monthly_rev = 0.0
            geo_monthly_exp_rev = 0.0

            for product, prod_cfg in PRODUCTS.items():
                prod_cc = prod_cfg["cost_center_code"]
                prod_month_gross_rev = 0.0
                prod_month_discount = 0.0
                prod_month_net_rev = 0.0
                prod_month_cogs = 0.0
                prod_month_exp_net_rev = 0.0

                # --- FACT 1: Daily Commercial Sales Transactions ---
                for segment, seg_cfg in SEGMENTS.items():
                    season_mult = seasonal_multiplier(month, seg_cfg["q4_boost"])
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
                    )
                    expected_price = prod_cfg["base_price"] * price_inflation
                    expected_net_rev = expected_units * expected_price * (1.0 - seg_cfg["discount_mean"])
                    prod_month_exp_net_rev += expected_net_rev

                    # Anomaly #1: Q4 2024 Cloud Services Marketing Push (moderate volume lift)
                    mkt_campaign_mult = 1.28 if (year == 2024 and quarter == "Q4" and product == "Cloud Services") else 1.0
                    mkt_lift = 1.0 + 0.14 * (mkt_campaign_mult - 1.0)

                    units_sold = max(1, int(round(expected_units * mkt_lift * rng.normal(1.0, 0.055))))
                    unit_price = round(expected_price * rng.normal(1.0, 0.02), 2)
                    gross_revenue = round(units_sold * unit_price, 2)

                    discount_rate = float(np.clip(rng.normal(seg_cfg["discount_mean"], 0.015), 0.0, 0.20))
                    discount_amount = round(gross_revenue * discount_rate, 2)
                    net_revenue = round(gross_revenue - discount_amount, 2)

                    # Anomaly #2: Q3 2023 Data Centre Energy/Cooling COGS Shock
                    cogs_eff = max(0.20, prod_cfg["cogs_ratio"] - 0.004 * t_years)
                    energy_shock = 1.24 if (year == 2023 and quarter == "Q3" and product == "Data Centre") else 1.0
                    cogs_rate = float(np.clip(rng.normal(cogs_eff, 0.022), 0.15, 0.78))
                    direct_cost = round(net_revenue * cogs_rate * energy_shock, 2)
                    gross_profit = round(net_revenue - direct_cost, 2)

                    channel = str(rng.choice(chan_names, p=SEGMENT_CHANNEL_PROBS[segment]))
                    channel_commission = round(net_revenue * chan_comm[channel], 2)

                    sales_rows.append({
                        "sale_id": f"SLS-{year}-{sale_counter:05d}",
                        "order_date": order_date.strftime("%Y-%m-%d"),
                        "region": region,
                        "country": country,
                        "customer_segment": segment,
                        "product_category": product,
                        "sales_channel": channel,
                        "units_sold": units_sold,
                        "unit_price": unit_price,
                        "gross_revenue": gross_revenue,
                        "discount_amount": discount_amount,
                        "net_revenue": net_revenue,
                        "direct_cost": direct_cost,
                        "channel_commission": channel_commission,
                        "gross_profit": gross_profit,
                    })
                    sale_counter += 1

                    prod_month_gross_rev += gross_revenue
                    prod_month_discount += discount_amount
                    prod_month_net_rev += net_revenue
                    prod_month_cogs += direct_cost

                geo_monthly_rev += prod_month_net_rev
                geo_monthly_exp_rev += prod_month_exp_net_rev

                # --- FACT 2: General Ledger (CoA) Postings (Reconciles Exactly to Sales) ---
                rec_share = prod_cfg["rev_recurring_share"]
                rec_rev = round(prod_month_gross_rev * rec_share, 2)
                usage_rev = round(prod_month_gross_rev - rec_rev, 2)

                # Revenue & Contra-Revenue Accounts (4100, 4200, 4900)
                gl_rows.extend([
                    {
                        "gl_entry_id": f"GL-{year}-{gl_counter:06d}", "posting_date": post_date,
                        "account_code": "4100", "cost_center_code": prod_cc,
                        "region": region, "country": country, "product_category": product,
                        "debit_amount": 0.0, "credit_amount": rec_rev,
                    },
                    {
                        "gl_entry_id": f"GL-{year}-{gl_counter+1:06d}", "posting_date": post_date,
                        "account_code": "4200", "cost_center_code": prod_cc,
                        "region": region, "country": country, "product_category": product,
                        "debit_amount": 0.0, "credit_amount": usage_rev,
                    },
                    {
                        "gl_entry_id": f"GL-{year}-{gl_counter+2:06d}", "posting_date": post_date,
                        "account_code": "4900", "cost_center_code": prod_cc,
                        "region": region, "country": country, "product_category": product,
                        "debit_amount": round(prod_month_discount, 2), "credit_amount": 0.0,
                    },
                ])
                gl_counter += 3

                # COGS Accounts (5100 & 5200 — Data Centre separates Power & Cooling)
                if product == "Data Centre":
                    power_share = 0.52 if (year == 2023 and quarter == "Q3") else 0.38
                    dc_power = round(prod_month_cogs * power_share, 2)
                    dc_other = round(prod_month_cogs - dc_power, 2)
                    gl_rows.extend([
                        {
                            "gl_entry_id": f"GL-{year}-{gl_counter:06d}", "posting_date": post_date,
                            "account_code": "5200", "cost_center_code": prod_cc,
                            "region": region, "country": country, "product_category": product,
                            "debit_amount": dc_power, "credit_amount": 0.0,
                        },
                        {
                            "gl_entry_id": f"GL-{year}-{gl_counter+1:06d}", "posting_date": post_date,
                            "account_code": "5100", "cost_center_code": prod_cc,
                            "region": region, "country": country, "product_category": product,
                            "debit_amount": dc_other, "credit_amount": 0.0,
                        },
                    ])
                    gl_counter += 2
                else:
                    gl_rows.append({
                        "gl_entry_id": f"GL-{year}-{gl_counter:06d}", "posting_date": post_date,
                        "account_code": "5100", "cost_center_code": prod_cc,
                        "region": region, "country": country, "product_category": product,
                        "debit_amount": round(prod_month_cogs, 2), "credit_amount": 0.0,
                    })
                    gl_counter += 1

                # Product-Attributed OpEx (6100 Salaries, 6300 IT & Licensing)
                opex_total = round(
                    prod_month_net_rev * float(np.clip(rng.normal(prod_cfg["opex_ratio"] * 0.82, 0.015), 0.06, 0.35)),
                    2,
                )
                salaries = round(opex_total * 0.65, 2)
                it_lic = round(opex_total - salaries, 2)

                # Marketing Expense (6200 under CC-301 Growth Marketing) — Anomaly #1 Q4 2024 Cloud push
                mkt_mult = 1.28 if (year == 2024 and quarter == "Q4" and product == "Cloud Services") else 1.0
                mkt_spend = round(prod_month_exp_net_rev * prod_cfg["mkt_ratio"] * mkt_mult * rng.normal(1.0, 0.05), 2)

                # Depreciation & Amortization (7100, non-cash)
                dep = round(prod_month_net_rev * 0.032, 2)

                gl_rows.extend([
                    {
                        "gl_entry_id": f"GL-{year}-{gl_counter:06d}", "posting_date": post_date,
                        "account_code": "6100", "cost_center_code": prod_cc,
                        "region": region, "country": country, "product_category": product,
                        "debit_amount": salaries, "credit_amount": 0.0,
                    },
                    {
                        "gl_entry_id": f"GL-{year}-{gl_counter+1:06d}", "posting_date": post_date,
                        "account_code": "6300", "cost_center_code": prod_cc,
                        "region": region, "country": country, "product_category": product,
                        "debit_amount": it_lic, "credit_amount": 0.0,
                    },
                    {
                        "gl_entry_id": f"GL-{year}-{gl_counter+2:06d}", "posting_date": post_date,
                        "account_code": "6200", "cost_center_code": "CC-301",
                        "region": region, "country": country, "product_category": product,
                        "debit_amount": mkt_spend, "credit_amount": 0.0,
                    },
                    {
                        "gl_entry_id": f"GL-{year}-{gl_counter+3:06d}", "posting_date": post_date,
                        "account_code": "7100", "cost_center_code": prod_cc,
                        "region": region, "country": country, "product_category": product,
                        "debit_amount": dep, "credit_amount": 0.0,
                    },
                ])
                gl_counter += 4

                # --- FACT 3: Monthly Financial Budgets (Does NOT anticipate Anomaly #1 or #2) ---
                b_net_rev = round(prod_month_exp_net_rev * rng.uniform(1.01, 1.04), 2)
                b_cogs = round(prod_month_exp_net_rev * max(0.20, prod_cfg["cogs_ratio"] - 0.004 * t_years) * rng.uniform(0.98, 1.02), 2)
                b_salaries = round(prod_month_exp_net_rev * prod_cfg["opex_ratio"] * 0.82 * 0.65, 2)
                b_it_lic = round(prod_month_exp_net_rev * prod_cfg["opex_ratio"] * 0.82 * 0.35, 2)
                b_mkt = round(prod_month_exp_net_rev * prod_cfg["mkt_ratio"] * rng.uniform(0.98, 1.03), 2)

                prod_budgets = [
                    ("4100", prod_cc, round(b_net_rev * rec_share, 2)),
                    ("4200", prod_cc, round(b_net_rev * (1.0 - rec_share), 2)),
                    ("6100", prod_cc, b_salaries),
                    ("6300", prod_cc, b_it_lic),
                    ("6200", "CC-301", b_mkt),
                ]
                if product == "Data Centre":
                    prod_budgets.extend([
                        ("5200", prod_cc, round(b_cogs * 0.38, 2)),
                        ("5100", prod_cc, round(b_cogs * 0.62, 2)),
                    ])
                else:
                    prod_budgets.append(("5100", prod_cc, b_cogs))

                for acct_code, cc_code, b_amt in prod_budgets:
                    budget_rows.append({
                        "budget_id": f"BDG-{year}-{budget_counter:06d}",
                        "budget_date": budget_date,
                        "account_code": acct_code,
                        "cost_center_code": cc_code,
                        "region": region,
                        "country": country,
                        "product_category": product,
                        "budget_amount": b_amt,
                    })
                    budget_counter += 1

            # --- Unallocated Corporate HQ Overhead & Cash Flow Bridge (product_category = None) ---
            hq_overhead = round(geo_monthly_rev * rng.normal(0.036, 0.003), 2)
            wc_adj = round(geo_monthly_rev * rng.normal(0.012, 0.008), 2)

            gl_rows.extend([
                {
                    "gl_entry_id": f"GL-{year}-{gl_counter:06d}", "posting_date": post_date,
                    "account_code": "6400", "cost_center_code": "CC-401",
                    "region": region, "country": country, "product_category": None,
                    "debit_amount": hq_overhead, "credit_amount": 0.0,
                },
                {
                    "gl_entry_id": f"GL-{year}-{gl_counter+1:06d}", "posting_date": post_date,
                    "account_code": "8100", "cost_center_code": "CC-401",
                    "region": region, "country": country, "product_category": None,
                    "debit_amount": max(0.0, wc_adj), "credit_amount": max(0.0, -wc_adj),
                },
            ])
            gl_counter += 2

            budget_rows.append({
                "budget_id": f"BDG-{year}-{budget_counter:06d}",
                "budget_date": budget_date,
                "account_code": "6400",
                "cost_center_code": "CC-401",
                "region": region,
                "country": country,
                "product_category": None,
                "budget_amount": round(geo_monthly_exp_rev * 0.036, 2),
            })
            budget_counter += 1

    return pd.DataFrame(sales_rows), pd.DataFrame(gl_rows), pd.DataFrame(budget_rows)


def inject_bronze_defects(sales_df: pd.DataFrame, gl_df: pd.DataFrame, budget_df: pd.DataFrame):
    rng = np.random.default_rng(SEED + 100)

    # 1. Sales defects: ~1% null direct_cost, ~2% messy casing/spaces, ~1% duplicates
    b_sales = sales_df.copy()
    null_idx = rng.choice(len(b_sales), size=int(0.01 * len(b_sales)), replace=False)
    b_sales.loc[null_idx, "direct_cost"] = np.nan

    messy_reg = rng.choice(len(b_sales), size=int(0.02 * len(b_sales)), replace=False)
    b_sales.loc[messy_reg, "region"] = " " + b_sales.loc[messy_reg, "region"].str.lower() + " "

    messy_prod = rng.choice(len(b_sales), size=int(0.02 * len(b_sales)), replace=False)
    b_sales.loc[messy_prod, "product_category"] = b_sales.loc[messy_prod, "product_category"].str.upper()

    b_sales = pd.concat([b_sales, b_sales.sample(frac=0.01, random_state=SEED)], ignore_index=True)
    b_sales = b_sales.sample(frac=1.0, random_state=SEED).reset_index(drop=True)

    # 2. GL defects: ~2% messy region/category casing (preserving true NULLs), ~1% duplicates
    b_gl = gl_df.copy()
    messy_gl_reg = rng.choice(len(b_gl), size=int(0.02 * len(b_gl)), replace=False)
    b_gl.loc[messy_gl_reg, "region"] = " " + b_gl.loc[messy_gl_reg, "region"].str.lower() + " "

    non_null_prod = b_gl.index[b_gl["product_category"].notna()].to_numpy()
    messy_gl_prod = rng.choice(non_null_prod, size=int(0.02 * len(non_null_prod)), replace=False)
    b_gl.loc[messy_gl_prod, "product_category"] = b_gl.loc[messy_gl_prod, "product_category"].str.upper()

    b_gl = pd.concat([b_gl, b_gl.sample(frac=0.01, random_state=SEED)], ignore_index=True)
    b_gl = b_gl.sample(frac=1.0, random_state=SEED).reset_index(drop=True)

    # 3. Budget defects: ~1% duplicates & whitespace on region
    b_budget = budget_df.copy()
    messy_b_reg = rng.choice(len(b_budget), size=int(0.02 * len(b_budget)), replace=False)
    b_budget.loc[messy_b_reg, "region"] = " " + b_budget.loc[messy_b_reg, "region"].str.lower() + " "

    b_budget = pd.concat([b_budget, b_budget.sample(frac=0.01, random_state=SEED)], ignore_index=True)
    b_budget = b_budget.sample(frac=1.0, random_state=SEED).reset_index(drop=True)

    return b_sales, b_gl, b_budget


# Execute Bronze ingestion
base_sales, base_gl, base_budget = generate_multi_fact_data()
bronze_sales, bronze_gl, bronze_budget = inject_bronze_defects(base_sales, base_gl, base_budget)

bronze_feeds = {
    "bronze_sales_raw":      bronze_sales,
    "bronze_gl_entries_raw": bronze_gl,
    "bronze_budget_raw":     bronze_budget,
}

print("=== BRONZE LAYER READY ===")
for name, pdf in bronze_feeds.items():
    csv_path = BRONZE_DIR / f"{name}.csv"
    pdf.to_csv(csv_path, index=False)
    # Read back via Spark CSV to ensure consistent nullable typing for Delta tables
    sdf = spark.read.option("header", "true").option("inferSchema", "true").csv(f"Files/bronze/{name}.csv")
    sdf.write.mode("overwrite").format("delta").saveAsTable(name)
    print(f"  - {name:<24}: {len(pdf):,} raw rows saved to CSV & Delta")


# Cell 3: Silver Layer — PySpark Cleaning, Imputation & Reconciliation

# In[3]:


# Cell 3: Silver Layer — PySpark Deduplication, Standardization & Reconciliation

def standardize_text_cols(df):
    """Normalizes region and product_category while preserving true NULLs for HQ overhead."""
    return (
        df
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
            F.when(F.col("product_category").isNull() | (F.col("product_category") == ""), F.lit(None).cast("string"))
             .when(F.lower(F.col("product_category")) == "cloud services", "Cloud Services")
             .when(F.lower(F.col("product_category")) == "cybersecurity", "Cybersecurity")
             .when(F.lower(F.col("product_category")) == "connectivity & broadband", "Connectivity & Broadband")
             .when(F.lower(F.col("product_category")) == "data centre", "Data Centre")
             .when(F.lower(F.col("product_category")) == "managed it & analytics", "Managed IT & Analytics")
             .otherwise(F.col("product_category"))
        )
    )


# 1. Clean Silver Sales
b_sales = spark.read.option("header", "true").option("inferSchema", "true").csv("Files/bronze/bronze_sales_raw.csv")
s_sales = standardize_text_cols(b_sales.dropDuplicates(["sale_id"]))

# Impute missing direct_cost using exact accounting identity (net_revenue - gross_profit)
s_sales = (
    s_sales
    .withColumn("order_date", F.to_date("order_date", "yyyy-MM-dd"))
    .withColumn("net_revenue", F.round(F.col("gross_revenue") - F.col("discount_amount"), 2))
    .withColumn(
        "direct_cost",
        F.when(
            F.col("direct_cost").isNull(),
            F.round(F.col("net_revenue") - F.col("gross_profit"), 2)
        ).otherwise(F.round(F.col("direct_cost"), 2))
    )
    .withColumn("gross_profit", F.round(F.col("net_revenue") - F.col("direct_cost"), 2))
)
s_sales.write.mode("overwrite").format("delta").saveAsTable("silver_sales")

# 2. Clean Silver General Ledger Entries
b_gl = spark.read.option("header", "true").option("inferSchema", "true").csv("Files/bronze/bronze_gl_entries_raw.csv")
s_gl = (
    standardize_text_cols(b_gl.dropDuplicates(["gl_entry_id"]))
    .withColumn("posting_date", F.to_date("posting_date", "yyyy-MM-dd"))
    .withColumn("account_code", F.col("account_code").cast("string"))
    .withColumn("debit_amount", F.round(F.coalesce(F.col("debit_amount"), F.lit(0.0)), 2))
    .withColumn("credit_amount", F.round(F.coalesce(F.col("credit_amount"), F.lit(0.0)), 2))
)
s_gl.write.mode("overwrite").format("delta").saveAsTable("silver_gl_entries")

# 3. Clean Silver Monthly Budgets
b_budget = spark.read.option("header", "true").option("inferSchema", "true").csv("Files/bronze/bronze_budget_raw.csv")
s_budget = (
    standardize_text_cols(b_budget.dropDuplicates(["budget_id"]))
    .withColumn("budget_date", F.to_date("budget_date", "yyyy-MM-dd"))
    .withColumn("account_code", F.col("account_code").cast("string"))
    .withColumn("budget_amount", F.round(F.coalesce(F.col("budget_amount"), F.lit(0.0)), 2))
)
s_budget.write.mode("overwrite").format("delta").saveAsTable("silver_budget")

print("=== SILVER LAYER VERIFIED ===")
print(f"Sales  : {b_sales.count():,} -> {s_sales.count():,} rows | Null direct_cost: {s_sales.filter(F.col('direct_cost').isNull()).count()}")
print(f"GL     : {b_gl.count():,} -> {s_gl.count():,} rows | Unallocated HQ rows (product=NULL): {s_gl.filter(F.col('product_category').isNull()).count():,}")
print(f"Budget : {b_budget.count():,} -> {s_budget.count():,} rows")
print(f"Regions: {[r['region'] for r in s_sales.select('region').distinct().orderBy('region').collect()]}")


# In[8]:


from pyspark.sql import functions as F

ff = spark.table("fact_financial_forecast")

# 1. Integrity check (duplicates, NULLs, negatives, inverted 95% CIs)
print("Total rows:", ff.count(), "| Distinct forecast_id:", ff.select("forecast_id").distinct().count())
ff.groupBy("model_name").agg(
    F.count("*").alias("rows"),
    F.round(F.min("forecast_revenue"), 2).alias("min_rev"),
    F.round(F.min("forecast_net_profit"), 2).alias("min_np"),
    F.sum(F.when(F.col("revenue_lower_95") > F.col("revenue_upper_95"), 1).otherwise(0)).alias("bad_rev_ci"),
    F.sum(F.when(F.col("net_profit_lower_95") > F.col("net_profit_upper_95"), 1).otherwise(0)).alias("bad_np_ci"),
    F.sum(F.when(F.col("forecast_revenue").isNull() | F.col("forecast_net_profit").isNull(), 1).otherwise(0)).alias("nulls"),
).show(truncate=False)

# 2. Side-by-side 2025 holdout Revenue MAPE (HW vs. LSTM) for Chapter 4
(
    ff.join(spark.table("dim_product"), "product_id")
    .groupBy("product_id", "product_category")
    .pivot("model_name", ["Holt-Winters", "LSTM"])
    .agg(F.first("holdout_2025_mape_pct"))
    .orderBy("product_id")
    .show(truncate=False)
)

# 3. Inspect Data Centre 2026 monthly LSTM net profit (since holdout MAPE was 16.12%)
(
    ff.filter((F.col("model_name") == "LSTM") & (F.col("product_id") == 4))
    .select("year_month", "forecast_revenue", "forecast_net_profit", "net_profit_lower_95", "net_profit_upper_95")
    .orderBy("month")
    .show(12, truncate=False)
)


# Cell 4: Gold Layer — Build 7 Dimensions + 3 Historical Fact Tables & Audit Reconciliation

# In[5]:


# Cell 4: Gold Layer — Galaxy Schema (7 Dimensions + 3 Historical Facts)

s_sales  = spark.table("silver_sales")
s_gl     = spark.table("silver_gl_entries")
s_budget = spark.table("silver_budget")

# =============================================================================
# A. BUILD 7 CONFORMED & ASYMMETRIC DIMENSION TABLES
# =============================================================================

# 1. dim_date (Continuous daily calendar 2021-2026 for actuals, GL closes, budgets & forecasts)
all_dates = pd.date_range("2021-01-01", "2026-12-31", freq="D")
dim_date_pdf = pd.DataFrame({
    "date_key": all_dates.strftime("%Y%m%d").astype(int),
    "order_date": all_dates.strftime("%Y-%m-%d"),
    "year": all_dates.year,
    "fiscal_year": "FY" + all_dates.year.astype(str),
    "quarter": "Q" + all_dates.quarter.astype(str),
    "month": all_dates.month,
    "month_name": all_dates.strftime("%B"),
    "year_month": all_dates.strftime("%Y-%m"),
    "is_month_end": all_dates.is_month_end,
    "is_forecast_year": all_dates.year == 2026,
})
dim_date = spark.createDataFrame(dim_date_pdf).withColumn("order_date", F.to_date("order_date", "yyyy-MM-dd"))

# 2. dim_geography (with legal subsidiary entity)
dim_geo_pdf = pd.DataFrame(
    [(g[0], g[1], g[2], g[3]) for g in GEOGRAPHY],
    columns=["geo_id", "region", "country", "subsidiary_entity"],
)
dim_geography = spark.createDataFrame(dim_geo_pdf)

# 3. dim_product
dim_prod_pdf = pd.DataFrame(
    [(cfg["id"], name, cfg["service_line"], cfg["unit_of_measure"]) for name, cfg in PRODUCTS.items()],
    columns=["product_id", "product_category", "service_line", "unit_of_measure"],
)
dim_product = spark.createDataFrame(dim_prod_pdf)

# 4. dim_segment
dim_seg_pdf = pd.DataFrame(
    [(cfg["id"], name) for name, cfg in SEGMENTS.items()],
    columns=["segment_id", "customer_segment"],
)
dim_segment = spark.createDataFrame(dim_seg_pdf)

# 5. dim_channel (Sales-specific dimension)
dim_chan_pdf = pd.DataFrame(CHANNELS, columns=["channel_id", "sales_channel", "commission_rate"])
dim_channel = spark.createDataFrame(dim_chan_pdf)

# 6. dim_account (Chart of Accounts Hierarchy)
dim_acct_pdf = pd.DataFrame(
    CHART_OF_ACCOUNTS,
    columns=["account_id", "account_code", "account_name", "account_category", "account_type", "statement_type", "pnl_sign"],
)
dim_account = spark.createDataFrame(dim_acct_pdf)

# 7. dim_cost_center (Organizational Hierarchy)
dim_cc_pdf = pd.DataFrame(
    COST_CENTERS,
    columns=["cost_center_id", "cost_center_code", "department", "business_unit", "cost_center_type"],
)
dim_cost_center = spark.createDataFrame(dim_cc_pdf)

# =============================================================================
# B. BUILD 3 HISTORICAL FACT TABLES (MULTI-GRAIN CONSTELLATION)
# =============================================================================

# Fact 1: fact_sales (Daily Commercial Grain)
fact_sales = (
    s_sales
    .join(dim_date.select("date_key", "order_date"), on="order_date", how="left")
    .join(dim_geography.select("geo_id", "region", "country"), on=["region", "country"], how="left")
    .join(dim_segment, on="customer_segment", how="left")
    .join(dim_product.select("product_id", "product_category"), on="product_category", how="left")
    .join(dim_channel.select("channel_id", "sales_channel"), on="sales_channel", how="left")
    .select(
        "sale_id", "date_key", "geo_id", "segment_id", "product_id", "channel_id",
        "units_sold", "unit_price", "gross_revenue", "discount_amount",
        "net_revenue", "direct_cost", "channel_commission", "gross_profit",
    )
)

# Fact 2: fact_gl_entries (Chart of Accounts General Ledger Grain; product_id NULL for HQ overhead)
fact_gl_entries = (
    s_gl
    .join(dim_date.select("date_key", F.col("order_date").alias("posting_date")), on="posting_date", how="left")
    .join(dim_account.select("account_id", "account_code", "statement_type"), on="account_code", how="left")
    .join(dim_cost_center.select("cost_center_id", "cost_center_code"), on="cost_center_code", how="left")
    .join(dim_geography.select("geo_id", "region", "country"), on=["region", "country"], how="left")
    .join(dim_product.select("product_id", "product_category"), on="product_category", how="left")
    .withColumn("net_amount", F.round(F.col("debit_amount") + F.col("credit_amount"), 2))
    .withColumn(
        "signed_pnl_amount",
        F.when(
            F.col("statement_type") == "Income Statement",
            F.round(F.col("credit_amount") - F.col("debit_amount"), 2)
        ).otherwise(F.lit(0.0))
    )
    .select(
        "gl_entry_id", "date_key", "account_id", "cost_center_id", "geo_id", "product_id",
        "debit_amount", "credit_amount", "net_amount", "signed_pnl_amount",
    )
)

# Fact 3: fact_budget (Monthly CoA Financial Plan Grain)
fact_budget = (
    s_budget
    .join(dim_date.select("date_key", F.col("order_date").alias("budget_date")), on="budget_date", how="left")
    .join(dim_account.select("account_id", "account_code", "pnl_sign"), on="account_code", how="left")
    .join(dim_cost_center.select("cost_center_id", "cost_center_code"), on="cost_center_code", how="left")
    .join(dim_geography.select("geo_id", "region", "country"), on=["region", "country"], how="left")
    .join(dim_product.select("product_id", "product_category"), on="product_category", how="left")
    .withColumn("signed_budget_amount", F.round(F.col("budget_amount") * F.col("pnl_sign"), 2))
    .select(
        "budget_id", "date_key", "account_id", "cost_center_id", "geo_id", "product_id",
        "budget_amount", "signed_budget_amount",
    )
)

# Optional: remove old Star Schema tables so only the 11 Galaxy tables remain
for old_tbl in [
    "fact_finance",
    "gold_holt_winters_forecast",
    "bronze_business_finance_raw",
    "silver_business_finance",
]:
    spark.sql(f"DROP TABLE IF EXISTS {old_tbl}")

# Save 10 Gold Delta tables (11th table fact_holt_winters_forecast is created in Cell 6)
gold_tables = {
    "dim_date":        dim_date,
    "dim_geography":   dim_geography,
    "dim_product":     dim_product,
    "dim_segment":     dim_segment,
    "dim_channel":     dim_channel,
    "dim_account":     dim_account,
    "dim_cost_center": dim_cost_center,
    "fact_sales":      fact_sales,
    "fact_gl_entries": fact_gl_entries,
    "fact_budget":     fact_budget,
}

print("=== GOLD GALAXY SCHEMA TABLES SAVED (10 of 11) ===")
for name, tbl in gold_tables.items():
    tbl.write.mode("overwrite").option("overwriteSchema", "true").format("delta").saveAsTable(name)
    print(f"  - {name:<18}: {tbl.count():,} rows")

# Cross-Fact Accounting Reconciliation Audit
recon = spark.sql("""
    WITH sales_tot AS (
        SELECT ROUND(SUM(net_revenue), 2) AS sales_net_rev, ROUND(SUM(direct_cost), 2) AS sales_cogs
        FROM fact_sales
    ),
    gl_tot AS (
        SELECT
            ROUND(SUM(CASE WHEN a.account_type = 'Revenue' THEN f.signed_pnl_amount ELSE 0 END), 2) AS gl_net_rev,
            ROUND(SUM(CASE WHEN a.account_type = 'COGS'    THEN -f.signed_pnl_amount ELSE 0 END), 2) AS gl_cogs,
            ROUND(SUM(f.signed_pnl_amount), 2) AS gl_net_profit
        FROM fact_gl_entries f
        JOIN dim_account a ON f.account_id = a.account_id
    )
    SELECT * FROM sales_tot CROSS JOIN gl_tot
""").collect()[0]

print("\n=== CROSS-FACT RECONCILIATION AUDIT (MYR) ===")
print(f"  Sales Net Revenue : RM {recon['sales_net_rev']:,.2f}  | GL Net Revenue : RM {recon['gl_net_rev']:,.2f}")
print(f"  Sales COGS        : RM {recon['sales_cogs']:,.2f}   | GL COGS        : RM {recon['gl_cogs']:,.2f}")
print(f"  Company Net Profit (incl. HQ Overhead & Depr.): RM {recon['gl_net_profit']:,.2f} ({recon['gl_net_profit']/recon['gl_net_rev']*100:.2f}%)")


# Cell 5: Predictive Modeling — Holt-Winters Validation (2021–2024 Train vs. 2025 Test)

# In[6]:


# Cell 5: Predictive Modeling — Holt-Winters Backtest on Galaxy Gold Tables

import warnings
from statsmodels.tsa.holtwinters import ExponentialSmoothing
from sklearn.metrics import mean_absolute_error, root_mean_squared_error

warnings.filterwarnings("ignore")

# Query product-level monthly revenue & operating net profit directly from the Galaxy Schema
monthly_prod_sdf = spark.sql("""
    SELECT
        d.year_month,
        p.product_id,
        p.product_category,
        ROUND(SUM(CASE WHEN a.account_type = 'Revenue' THEN f.signed_pnl_amount ELSE 0 END), 2) AS revenue,
        ROUND(SUM(f.signed_pnl_amount), 2) AS net_profit
    FROM fact_gl_entries f
    JOIN dim_date d    ON f.date_key = d.date_key
    JOIN dim_account a ON f.account_id = a.account_id
    JOIN dim_product p ON f.product_id = p.product_id
    WHERE a.statement_type = 'Income Statement'
    GROUP BY d.year_month, p.product_id, p.product_category
    ORDER BY d.year_month, p.product_id
""")
monthly_prod_pdf = monthly_prod_sdf.toPandas()
monthly_prod_pdf["month_date"] = pd.to_datetime(monthly_prod_pdf["year_month"] + "-01")

# Company-wide total (including Corporate HQ overhead) for macro validation
monthly_total_pdf = spark.sql("""
    SELECT
        d.year_month,
        ROUND(SUM(CASE WHEN a.account_type = 'Revenue' THEN f.signed_pnl_amount ELSE 0 END), 2) AS revenue,
        ROUND(SUM(f.signed_pnl_amount), 2) AS net_profit
    FROM fact_gl_entries f
    JOIN dim_date d    ON f.date_key = d.date_key
    JOIN dim_account a ON f.account_id = a.account_id
    WHERE a.statement_type = 'Income Statement'
    GROUP BY d.year_month
    ORDER BY d.year_month
""").toPandas()
monthly_total_pdf["month_date"] = pd.to_datetime(monthly_total_pdf["year_month"] + "-01")
total_ts = monthly_total_pdf.set_index("month_date")[["revenue", "net_profit"]].sort_index()


def evaluate_holt_winters(series: pd.Series, label: str):
    series = series.asfreq("MS")
    train = series.loc[:"2024-12-01"]   # 48 months
    test  = series.loc["2025-01-01":]   # 12 months

    # Scale into RM Millions for clean numerical convergence in statsmodels
    scale = 1e6
    seasonal_type = "mul" if (train > 0).all() else "add"
    model = ExponentialSmoothing(
        train / scale,
        trend="add",
        damped_trend=True,
        seasonal=seasonal_type,
        seasonal_periods=12,
        initialization_method="estimated",
    ).fit(optimized=True)

    preds = model.forecast(len(test)) * scale
    mae = mean_absolute_error(test, preds)
    rmse = root_mean_squared_error(test, preds)
    mape = float(np.mean(np.abs((test - preds) / test)) * 100)

    return {
        "slice": label,
        "mae": round(mae, 2),
        "rmse": round(rmse, 2),
        "mape_pct": round(mape, 2),
        "train": train,
        "test": test,
        "test_preds": preds,
    }


rev_eval = evaluate_holt_winters(total_ts["revenue"], "Company Total — Revenue")
np_eval  = evaluate_holt_winters(total_ts["net_profit"], "Company Total — Net Profit")

eval_rows = [rev_eval, np_eval]
for cat, grp in monthly_prod_pdf.groupby("product_category"):
    cat_ts = grp.set_index("month_date")["revenue"].sort_index()
    eval_rows.append(evaluate_holt_winters(cat_ts, f"{cat} — Revenue"))

eval_summary = pd.DataFrame([
    {"Slice": r["slice"], "MAE (RM)": r["mae"], "RMSE (RM)": r["rmse"], "MAPE (%)": r["mape_pct"]}
    for r in eval_rows
])

print("=== HOLT-WINTERS 2025 HOLDOUT EVALUATION (Train: 2021-2024 | Test: 2025) ===")
print(eval_summary.to_string(index=False))


# Cell 6: Predictive Modeling — Generate 2026 Forecasts & Save to Gold Table

# In[7]:


# Cell 6: Generate 2026 Monthly Forecasts & Save 11th Gold Table (No 'All Categories' Double-Count Rows)

def fit_and_forecast_2026(series: pd.Series, horizon: int = 12):
    series = series.asfreq("MS")
    scale = 1e6
    seasonal_type = "mul" if (series > 0).all() else "add"

    fit = ExponentialSmoothing(
        series / scale,
        trend="add",
        damped_trend=True,
        seasonal=seasonal_type,
        seasonal_periods=12,
        initialization_method="estimated",
    ).fit(optimized=True)

    fc = fit.forecast(horizon) * scale
    resid_std = float((fit.resid * scale).std(ddof=1))
    steps = np.sqrt(np.arange(1, horizon + 1))
    margin = 1.96 * resid_std * (0.65 + 0.35 * steps / steps[-1])

    return fc, fc - margin, fc + margin


mape_lookup = {r["slice"]: r["mape_pct"] for r in eval_rows}
forecast_dates = pd.date_range("2026-01-01", periods=12, freq="MS")

forecast_records = []
fc_counter = 1

# Save ONLY atomic product-level slices with proper product_id FK (prevents Cube Core double-counting!)
for (prod_id, cat), grp in monthly_prod_pdf.groupby(["product_id", "product_category"]):
    ts_df = grp.set_index("month_date")[["revenue", "net_profit"]].sort_index()
    rev_fc, rev_lo, rev_hi = fit_and_forecast_2026(ts_df["revenue"], 12)
    np_fc,  np_lo,  np_hi  = fit_and_forecast_2026(ts_df["net_profit"], 12)

    for dt in forecast_dates:
        forecast_records.append({
            "forecast_id": f"FC-2026-{fc_counter:04d}",
            "date_key": int(dt.strftime("%Y%m%d")),
            "product_id": int(prod_id),
            "forecast_month": dt.strftime("%Y-%m-%d"),
            "year": dt.year,
            "quarter": f"Q{(dt.month - 1) // 3 + 1}",
            "month": dt.month,
            "year_month": dt.strftime("%Y-%m"),
            "product_category": cat,
            "forecast_revenue": round(float(rev_fc.loc[dt]), 2),
            "revenue_lower_95": round(float(rev_lo.loc[dt]), 2),
            "revenue_upper_95": round(float(rev_hi.loc[dt]), 2),
            "forecast_net_profit": round(float(np_fc.loc[dt]), 2),
            "net_profit_lower_95": round(float(np_lo.loc[dt]), 2),
            "net_profit_upper_95": round(float(np_hi.loc[dt]), 2),
            "model_name": "Holt-Winters (Damped Add Trend, Mul Seasonal)",
            "holdout_2025_mape_pct": mape_lookup.get(f"{cat} — Revenue", np.nan),
        })
        fc_counter += 1

forecast_pdf = pd.DataFrame(forecast_records)

# Write 11th Gold Galaxy Table (dropping denormalized product_category in favor of product_id FK)
forecast_sdf = (
    spark.createDataFrame(forecast_pdf.drop(columns=["product_category"]))
    .withColumn("forecast_month", F.to_date("forecast_month", "yyyy-MM-dd"))
)
forecast_sdf.write.mode("overwrite").format("delta").saveAsTable("fact_holt_winters_forecast")

# Preview aggregated 2026 monthly total (bottom-up sum across the 5 product categories)
fc_monthly_tot = (
    forecast_pdf.groupby("year_month", as_index=False)[
        ["forecast_revenue", "revenue_lower_95", "revenue_upper_95", "forecast_net_profit"]
    ].sum()
)

print(f"GOLD TABLE 11 OF 11 READY: {len(forecast_pdf)} atomic rows saved to 'fact_holt_winters_forecast' (5 products x 12 months)")
print("\n--- 2026 Bottom-Up Forecast Preview (RM) ---")
print(fc_monthly_tot.to_string(index=False))


# Cell 7: Visualization — Historical Actuals, 2025 Validation & 2026 Forecast

# In[8]:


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


# Predictive Modelling using LSTM

# In[7]:


import numpy as np
import pandas as pd
import tensorflow as tf
from sklearn.preprocessing import MinMaxScaler
from tensorflow.keras import Input, Sequential
from tensorflow.keras.callbacks import EarlyStopping
from tensorflow.keras.layers import LSTM, Dense, Dropout
from tensorflow.keras.optimizers import Adam
from pyspark.sql import functions as F

SEED = 42
np.random.seed(SEED)
tf.random.set_seed(SEED)

LOOKBACK = 12
HORIZON = 12
MC_SAMPLES = 100

# ------------------------------------------------------------------
# 1. Read exact HW calendar/product slots & target schema
# ------------------------------------------------------------------
hw_raw = spark.table("fact_holt_winters_forecast")
hw_schema = hw_raw.schema

hw_slots_pdf = (
    hw_raw
    .select("product_id", "date_key", "forecast_month", "year", "quarter", "month", "year_month")
    .distinct()
    .orderBy("product_id", "month")
    .toPandas()
)

# ------------------------------------------------------------------
# 2. Load historical monthly GL series (2021–2025) — VERIFIED Option 1
# ------------------------------------------------------------------
rev_expr = F.when(
    F.col("a.account_type") == "Revenue",
    F.col("gl.net_amount") * F.col("a.pnl_sign")
).otherwise(0.0)

np_expr = F.when(
    F.col("a.statement_type") == "Income Statement",
    F.col("gl.net_amount") * F.col("a.pnl_sign")
).otherwise(0.0)

gl_prod = (
    spark.table("fact_gl_entries").alias("gl")
    .join(spark.table("dim_date").alias("d"), "date_key")
    .join(spark.table("dim_account").alias("a"), "account_id")
    .filter(F.col("d.year").between(2021, 2025) & F.col("gl.product_id").isNotNull())
    .join(spark.table("dim_product").alias("p"), "product_id")
    .groupBy("d.year", "d.month", "product_id", "p.product_category")
    .agg(
        F.sum(rev_expr).alias("actual_revenue"),
        F.sum(np_expr).alias("actual_net_profit"),
    )
    .orderBy("product_id", "d.year", "d.month")
    .toPandas()
)

# ------------------------------------------------------------------
# 3. Differenced LSTM + Batched Monte Carlo Dropout (95% CI)
# ------------------------------------------------------------------
def build_lstm(lookback=LOOKBACK, units=24, dropout=0.2):
    model = Sequential([
        Input(shape=(lookback, 1)),
        LSTM(units, activation="tanh"),
        Dropout(dropout),
        Dense(1),
    ])
    model.compile(optimizer=Adam(learning_rate=0.01), loss="mse")
    return model

def fit_and_forecast_lstm(series_values, horizon=HORIZON, lookback=LOOKBACK, n_mc=MC_SAMPLES):
    raw = np.asarray(series_values, dtype=float)
    diff = np.diff(raw)

    scaler = MinMaxScaler(feature_range=(-1, 1))
    scaled_diff = scaler.fit_transform(diff.reshape(-1, 1)).flatten()

    X, y = [], []
    for i in range(lookback, len(scaled_diff)):
        X.append(scaled_diff[i - lookback : i])
        y.append(scaled_diff[i])
    X = np.array(X).reshape(-1, lookback, 1)
    y = np.array(y)

    tf.keras.backend.clear_session()
    tf.random.set_seed(SEED)
    model = build_lstm(lookback=lookback)
    early_stop = EarlyStopping(monitor="loss", patience=15, restore_best_weights=True)
    model.fit(X, y, epochs=150, batch_size=8, verbose=0, callbacks=[early_stop])

    win_batch = np.tile(scaled_diff[-lookback:].reshape(1, lookback, 1), (n_mc, 1, 1))
    vals = np.full(n_mc, raw[-1], dtype=float)
    sim_paths = np.zeros((n_mc, horizon), dtype=float)

    for h in range(horizon):
        pred_s = model(tf.convert_to_tensor(win_batch, dtype=tf.float32), training=True).numpy().reshape(-1)
        pred_diff = scaler.inverse_transform(pred_s.reshape(-1, 1)).reshape(-1)
        vals = vals + pred_diff
        sim_paths[:, h] = vals
        win_batch = np.concatenate([win_batch[:, 1:, :], pred_s.reshape(n_mc, 1, 1)], axis=1)

    return (
        sim_paths.mean(axis=0),
        np.percentile(sim_paths, 2.5, axis=0),
        np.percentile(sim_paths, 97.5, axis=0),
    )

def calc_metrics(y_true, y_pred):
    y_true = np.asarray(y_true, dtype=float)
    y_pred = np.asarray(y_pred, dtype=float)
    mae = float(np.mean(np.abs(y_true - y_pred)))
    rmse = float(np.sqrt(np.mean((y_true - y_pred) ** 2)))
    mask = y_true != 0
    mape = float(np.mean(np.abs((y_true[mask] - y_pred[mask]) / y_true[mask])) * 100.0)
    return round(mae, 2), round(rmse, 2), round(mape, 2)

# ------------------------------------------------------------------
# 4. Train per product_id (2021–24 train / 2025 holdout -> 2026 refit)
# ------------------------------------------------------------------
eval_rows = []
forecast_rows = []

hw_prod_ids = sorted(hw_slots_pdf["product_id"].astype("int64").unique().tolist())

for prod_id in hw_prod_ids:
    grp = gl_prod[gl_prod["product_id"].astype("int64") == prod_id].sort_values(["year", "month"])
    prod_cat = grp["product_category"].iloc[0]
    train = grp[grp["year"] <= 2024]
    test = grp[grp["year"] == 2025]

    assert len(train) == 48 and len(test) == 12, f"Unexpected length for product_id={prod_id}"

    # 2025 Holdout Validation
    rev_test_pred, _, _ = fit_and_forecast_lstm(train["actual_revenue"].values)
    rev_mae, rev_rmse, rev_mape = calc_metrics(test["actual_revenue"].values, rev_test_pred)

    np_test_pred, _, _ = fit_and_forecast_lstm(train["actual_net_profit"].values)
    np_mae, np_rmse, np_mape = calc_metrics(test["actual_net_profit"].values, np_test_pred)

    eval_rows.append({
        "model_name": "LSTM",
        "product_id": int(prod_id),
        "product_category": prod_cat,
        "rev_mae_rm": rev_mae, "rev_rmse_rm": rev_rmse, "rev_mape_pct": rev_mape,
        "np_mae_rm": np_mae,   "np_rmse_rm": np_rmse,   "np_mape_pct": np_mape,
    })

    # Full Refit (2021–2025) -> 2026 Forecast aligned to exact HW slots
    rev_fc, rev_lo, rev_hi = fit_and_forecast_lstm(grp["actual_revenue"].values)
    np_fc, np_lo, np_hi = fit_and_forecast_lstm(grp["actual_net_profit"].values)

    prod_slots = (
        hw_slots_pdf[hw_slots_pdf["product_id"].astype("int64") == prod_id]
        .sort_values("month")
        .reset_index(drop=True)
    )
    assert len(prod_slots) == 12, f"Expected 12 HW slots for product_id={prod_id}"

    for i, slot in prod_slots.iterrows():
        m = int(slot["month"])
        forecast_rows.append({
            "forecast_id": f"LSTM_{prod_id}_2026_{m:02d}",
            "date_key": int(slot["date_key"]),
            "product_id": int(prod_id),
            "forecast_month": pd.to_datetime(slot["forecast_month"]).date(),
            "year": int(slot["year"]),
            "quarter": str(slot["quarter"]),
            "month": m,
            "year_month": str(slot["year_month"]),
            "forecast_revenue": round(float(rev_fc[i]), 2),
            "revenue_lower_95": round(float(rev_lo[i]), 2),
            "revenue_upper_95": round(float(rev_hi[i]), 2),
            "forecast_net_profit": round(float(np_fc[i]), 2),
            "net_profit_lower_95": round(float(np_lo[i]), 2),
            "net_profit_upper_95": round(float(np_hi[i]), 2),
            "model_name": "LSTM",
            "holdout_2025_mape_pct": rev_mape,
        })

eval_pdf = pd.DataFrame(eval_rows)
print("=== LSTM 2025 HOLDOUT EVALUATION ===")
print(eval_pdf.to_string(index=False))

# ------------------------------------------------------------------
# 5. Union into fact_financial_forecast (exact 16 columns & types)
# ------------------------------------------------------------------
hw_clean = (
    hw_raw
    .withColumn("model_name", F.lit("Holt-Winters"))
    .withColumn(
        "forecast_id",
        F.when(F.col("forecast_id").startswith("HW_"), F.col("forecast_id"))
         .otherwise(F.concat(F.lit("HW_"), F.col("forecast_id")))
    )
)

lstm_sdf = spark.createDataFrame(pd.DataFrame(forecast_rows))
casted_cols = [F.col(field.name).cast(field.dataType).alias(field.name) for field in hw_schema.fields]

unified_sdf = (
    hw_clean.select(casted_cols)
    .unionByName(lstm_sdf.select(casted_cols), allowMissingColumns=False)
)

(
    unified_sdf.write
    .mode("overwrite")
    .option("overwriteSchema", "true")
    .format("delta")
    .saveAsTable("fact_financial_forecast")
)

(
    spark.createDataFrame(eval_pdf)
    .write.mode("overwrite")
    .option("overwriteSchema", "true")
    .format("delta")
    .saveAsTable("fact_forecast_evaluation")
)

print("\n=== UNIFIED TABLE SUMMARY ===")
spark.table("fact_financial_forecast").groupBy("model_name").agg(
    F.count("*").alias("rows"),
    F.round(F.sum("forecast_revenue"), 2).alias("total_rev_2026"),
    F.round(F.sum("forecast_net_profit"), 2).alias("total_np_2026"),
    F.round(100.0 * F.sum("forecast_net_profit") / F.sum("forecast_revenue"), 2).alias("margin_pct"),
).show(truncate=False)


# In[5]:


from pathlib import Path
import warnings
import numpy as np
import pandas as pd
from pyspark.sql import functions as F
from statsmodels.tsa.holtwinters import ExponentialSmoothing

def calc_metrics(y_true, y_pred):
    y_true = np.asarray(y_true, dtype=float)
    y_pred = np.asarray(y_pred, dtype=float)
    mae = float(np.mean(np.abs(y_true - y_pred)))
    rmse = float(np.sqrt(np.mean((y_true - y_pred) ** 2)))
    mask = y_true != 0
    mape = float(np.mean(np.abs((y_true[mask] - y_pred[mask]) / y_true[mask])) * 100.0)
    return round(mae, 2), round(rmse, 2), round(mape, 2)

# 1. Load historical monthly GL series (2021-2025, verified Option 1)
rev_expr = F.when(F.col("a.account_type") == "Revenue", F.col("gl.net_amount") * F.col("a.pnl_sign")).otherwise(0.0)
np_expr  = F.when(F.col("a.statement_type") == "Income Statement", F.col("gl.net_amount") * F.col("a.pnl_sign")).otherwise(0.0)

gl_prod = (
    spark.table("fact_gl_entries").alias("gl")
    .join(spark.table("dim_date").alias("d"), "date_key")
    .join(spark.table("dim_account").alias("a"), "account_id")
    .filter(F.col("d.year").between(2021, 2025) & F.col("gl.product_id").isNotNull())
    .join(spark.table("dim_product").alias("p"), "product_id")
    .groupBy("d.year", "d.month", "product_id", "p.product_category")
    .agg(
        F.sum(rev_expr).alias("actual_revenue"),
        F.sum(np_expr).alias("actual_net_profit"),
    )
    .orderBy("product_id", "d.year", "d.month")
    .toPandas()
)

hw_stored_2026 = (
    spark.table("fact_holt_winters_forecast")
    .select("product_id", "month", "forecast_revenue", "forecast_net_profit", "holdout_2025_mape_pct")
    .toPandas()
)
hw_stored_2026["product_id"] = hw_stored_2026["product_id"].astype(int)

# 2. Fit Holt-Winters with exact matching optimizer (use_brute=True, method="least_squares")
hw_rows = []
verify_rows = []

with warnings.catch_warnings():
    warnings.simplefilter("ignore")
    for prod_id, grp in gl_prod.groupby("product_id", sort=True):
        prod_id = int(prod_id)
        grp = grp.sort_values(["year", "month"])
        prod_cat = grp["product_category"].iloc[0]
        train = grp[grp["year"] <= 2024]
        test = grp[grp["year"] == 2025]

        # 2025 holdout evaluation
        rev_fit = ExponentialSmoothing(
            train["actual_revenue"].values,
            trend="add", damped_trend=True, seasonal="mul", seasonal_periods=12
        ).fit(optimized=True, use_brute=True, method="least_squares")
        rev_mae, rev_rmse, rev_mape = calc_metrics(test["actual_revenue"].values, rev_fit.forecast(12))

        np_fit = ExponentialSmoothing(
            train["actual_net_profit"].values,
            trend="add", damped_trend=True, seasonal="mul", seasonal_periods=12
        ).fit(optimized=True, use_brute=True, method="least_squares")
        np_mae, np_rmse, np_mape = calc_metrics(test["actual_net_profit"].values, np_fit.forecast(12))

        # Full 2021-2025 refit check against stored 2026 forecasts
        rev_full = ExponentialSmoothing(
            grp["actual_revenue"].values,
            trend="add", damped_trend=True, seasonal="mul", seasonal_periods=12
        ).fit(optimized=True, use_brute=True, method="least_squares").forecast(12)
        np_full = ExponentialSmoothing(
            grp["actual_net_profit"].values,
            trend="add", damped_trend=True, seasonal="mul", seasonal_periods=12
        ).fit(optimized=True, use_brute=True, method="least_squares").forecast(12)

        s = hw_stored_2026[hw_stored_2026["product_id"] == prod_id].sort_values("month")
        stored_mape = float(s["holdout_2025_mape_pct"].iloc[0])

        verify_rows.append({
            "product_id": prod_id,
            "product_category": prod_cat,
            "rev_mape_pct": rev_mape,
            "stored_hw_mape_pct": stored_mape,
            "mape_diff": round(rev_mape - stored_mape, 4),
            "rev_2026_max_diff_rm": round(float(np.max(np.abs(rev_full - s["forecast_revenue"].values))), 2),
            "np_2026_max_diff_rm": round(float(np.max(np.abs(np_full - s["forecast_net_profit"].values))), 2),
        })

        hw_rows.append({
            "model_name": "Holt-Winters",
            "product_id": prod_id,
            "product_category": prod_cat,
            "rev_mae_rm": rev_mae, "rev_rmse_rm": rev_rmse, "rev_mape_pct": rev_mape,
            "np_mae_rm": np_mae,   "np_rmse_rm": np_rmse,   "np_mape_pct": np_mape,
        })

print("=== EXACT MATCH VERIFICATION (least_squares) ===")
print(pd.DataFrame(verify_rows).to_string(index=False))

# 3. Combine with existing 5 LSTM rows and overwrite Delta table + CSV
cols = [
    "model_name", "product_id", "product_category",
    "rev_mae_rm", "rev_rmse_rm", "rev_mape_pct",
    "np_mae_rm", "np_rmse_rm", "np_mape_pct",
]
hw_eval_pdf = pd.DataFrame(hw_rows)[cols]
lstm_eval_pdf = (
    spark.table("fact_forecast_evaluation")
    .filter(F.col("model_name") == "LSTM")
    .toPandas()[cols]
)
lstm_eval_pdf["product_id"] = lstm_eval_pdf["product_id"].astype(int)

combined_eval_pdf = (
    pd.concat([hw_eval_pdf, lstm_eval_pdf], ignore_index=True)
    .sort_values(["product_id", "model_name"])
    .reset_index(drop=True)
)

(
    spark.createDataFrame(combined_eval_pdf)
    .write.mode("overwrite")
    .option("overwriteSchema", "true")
    .format("delta")
    .saveAsTable("fact_forecast_evaluation")
)

out_csv = Path("/lakehouse/default/Files/export_csv/gold/fact_forecast_evaluation.csv")
out_csv.parent.mkdir(parents=True, exist_ok=True)
combined_eval_pdf.to_csv(out_csv, index=False, encoding="utf-8")

print("\n=== UNIFIED fact_forecast_evaluation (10 ROWS) ===")
print(combined_eval_pdf.to_string(index=False))

print("\n=== 5-CATEGORY AVERAGE SUMMARY (FOR CHAPTER 4) ===")
summary = (
    combined_eval_pdf.groupby("model_name", sort=False)[
        ["rev_mae_rm", "rev_rmse_rm", "rev_mape_pct", "np_mae_rm", "np_rmse_rm", "np_mape_pct"]
    ]
    .mean()
    .round(2)
)
print(summary.to_string())


# In[1]:


from pathlib import Path

gold_dir = Path("/lakehouse/default/Files/export_csv/gold")
gold_dir.mkdir(parents=True, exist_ok=True)

for tbl_name in ["fact_financial_forecast", "fact_forecast_evaluation"]:
    pdf = spark.table(tbl_name).toPandas()
    out_path = gold_dir / f"{tbl_name}.csv"
    pdf.to_csv(out_path, index=False, encoding="utf-8")
    print(f"Exported gold/{tbl_name}.csv ({len(pdf):,} rows)")


# In[ ]:


# Cell 8: Unified CSV Export Script — Bronze (Raw), Silver (Cleaned) & Gold (Galaxy Schema)
from pathlib import Path

BASE_EXPORT_DIR = Path("/lakehouse/default/Files/export_csv")

EXPORT_LAYERS = {
    "bronze": [
        "bronze_sales_raw",
        "bronze_gl_entries_raw",
        "bronze_budget_raw",
    ],
    "silver": [
        "silver_sales",
        "silver_gl_entries",
        "silver_budget",
    ],
    "gold": [
        "dim_date",
        "dim_geography",
        "dim_product",
        "dim_segment",
        "dim_channel",
        "dim_account",
        "dim_cost_center",
        "fact_sales",
        "fact_gl_entries",
        "fact_budget",
        "fact_holt_winters_forecast",
    ],
}

total_files = 0
for layer, tables in EXPORT_LAYERS.items():
    layer_dir = BASE_EXPORT_DIR / layer
    layer_dir.mkdir(parents=True, exist_ok=True)
    print(f"=== EXPORTING {layer.upper()} LAYER ({len(tables)} tables) ===")

    for tbl_name in tables:
        pdf = spark.table(tbl_name).toPandas()
        out_path = layer_dir / f"{tbl_name}.csv"
        pdf.to_csv(out_path, index=False)
        total_files += 1
        print(f"  - {layer}/{tbl_name}.csv ({len(pdf):,} rows)")

print(f"\nALL {total_files} CSV FILES EXPORTED TO: {BASE_EXPORT_DIR}")

